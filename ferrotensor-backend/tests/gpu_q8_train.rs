//! The 8-bit training copy of a weight (`Q8Train`) against a host reference
//! with the same generator and rounding, written independently of the shaders:
//! 64-bit products for Philox, a search over f16 values for the block scale
//! and f64 arithmetic for the rounding and the products.
//!
//! The GPU tests are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_q8_train -- --include-ignored --test-threads=1
//! ```
#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{
    q8, AdamParams, ComputeEngine, Epilogue, Q8Noise, Q8Order, Q8Train, UnifiedTensor, WgpuContext,
};
use gpu_lock::GpuLock;
use std::sync::OnceLock;

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
    q8: Q8Train,
}

fn gpu() -> (GpuLock, &'static Gpu) {
    let lock = gpu_lock::lock();
    static GPU: OnceLock<Gpu> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        let q8 = Q8Train::new(&ctx, &engine).unwrap();
        eprintln!("q8-train tests on {}", ctx.adapter_info());
        Gpu { ctx, engine, q8 }
    });
    (lock, gpu)
}

const NOISE: Q8Noise = Q8Noise {
    seed: 0x0123_4567_89AB_CDEF,
    step: 41,
    stream: 6,
};

// ---------------------------------------------------------------- reference

/// Philox4x32-10 (Salmon et al., SC 2011).
fn philox(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (mut c, mut k) = (counter, key);
    for _ in 0..10 {
        let p0 = u64::from(0xD251_1F53_u32) * u64::from(c[0]);
        let p1 = u64::from(0xCD9E_8D57_u32) * u64::from(c[2]);
        c = [
            (p1 >> 32) as u32 ^ c[1] ^ k[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ c[3] ^ k[1],
            p0 as u32,
        ];
        k = [
            k[0].wrapping_add(0x9E37_79B9),
            k[1].wrapping_add(0xBB67_AE85),
        ];
    }
    c
}

/// The uniform 16-bit number of the weight from input `row` to output `col`.
fn draw(noise: Q8Noise, row: usize, col: usize) -> u32 {
    let out = philox(
        [(row / 8) as u32, col as u32, noise.step, noise.stream],
        [noise.seed as u32, (noise.seed >> 32) as u32],
    );
    (out[(row % 8) / 2] >> (16 * (row % 2))) & 0xffff
}

fn f16_value(bits: u16) -> f64 {
    let exponent = i32::from(bits >> 10) & 31;
    let mantissa = f64::from(bits & 1023);
    if exponent == 0 {
        mantissa * 2f64.powi(-24)
    } else {
        (1024.0 + mantissa) * 2f64.powi(exponent - 25)
    }
}

/// The smallest f16 with `127 * f16 >= amax`, found by value; NaN for a
/// non-finite `amax`, the largest f16 when none is large enough.
fn scale_bits(amax: f32) -> u16 {
    if !amax.is_finite() {
        return 0x7e00;
    }
    let (mut lo, mut hi) = (0u16, 0x7bff_u16);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if f16_value(mid) * 127.0 >= f64::from(amax) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// The stochastically rounded code of `v`: all products here are exact in f64.
fn code(v: f32, scale: u16, uniform: u32) -> i8 {
    if scale == 0 || scale >= 0x7c00 {
        return 0;
    }
    let scale = f16_value(scale);
    let a = f64::from(v.abs());
    let magnitude = if a >= 127.0 * scale {
        127
    } else {
        // x = floor(a / scale * 2^16), corrected for the rounded division.
        let target = a * 65536.0;
        let mut x = (target / scale).floor();
        while x * scale > target {
            x -= 1.0;
        }
        while (x + 1.0) * scale <= target {
            x += 1.0;
        }
        let x = x as u32;
        (x >> 16) + u32::from(uniform < (x & 0xffff))
    };
    let magnitude = i8::try_from(magnitude).unwrap();
    if v.is_sign_negative() {
        -magnitude
    } else {
        magnitude
    }
}

/// The words of the copy of the logical `[k, n]` row-major weight `w`.
fn host_words(w: &[f32], k: usize, n: usize, noise: Q8Noise) -> Vec<u32> {
    host_words_with(w, k, n, |row, col| draw(noise, row, col))
}

/// [`host_words`] with the uniform 16-bit number of each weight from `uniform`.
fn host_words_with(
    w: &[f32],
    k: usize,
    n: usize,
    uniform: impl Fn(usize, usize) -> u32,
) -> Vec<u32> {
    let blocks = k.div_ceil(32);
    let mut words = vec![0u32; q8::packed_words(k, n)];
    for col in 0..n {
        for b in 0..blocks {
            let value = |i: usize| {
                let row = b * 32 + i;
                if row < k {
                    w[row * n + col]
                } else {
                    0.0
                }
            };
            let amax = (0..32)
                .map(|i| value(i).to_bits() & 0x7fff_ffff)
                .max()
                .unwrap();
            let scale = scale_bits(f32::from_bits(amax));
            let block = col * blocks + b;
            for i in 0..32 {
                let c = code(value(i), scale, uniform(b * 32 + i, col));
                words[8 * block + i / 4] |= u32::from(c as u8) << (8 * (i % 4));
            }
            words[n * blocks * 8 + block / 2] |= u32::from(scale) << (16 * (block % 2));
        }
    }
    words
}

/// The weights the words hold, as f64 `[k, n]`.
fn host_decode(words: &[u32], k: usize, n: usize) -> Vec<f64> {
    let blocks = k.div_ceil(32);
    let mut out = vec![0.0; k * n];
    for col in 0..n {
        for row in 0..k {
            let block = col * blocks + row / 32;
            let i = row % 32;
            let c = (words[8 * block + i / 4] >> (8 * (i % 4))) as u8 as i8;
            let scale = (words[n * blocks * 8 + block / 2] >> (16 * (block % 2))) as u16;
            out[row * n + col] = f64::from(c) * f16_value(scale);
        }
    }
    out
}

// ------------------------------------------------------------------ helpers

/// Deterministic values in [-1, 1).
fn values(len: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 40) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

/// A `[k, n]` weight whose neighbouring blocks differ in magnitude by at least
/// a factor of two, so that a block read with another block's scale is far off.
fn graded_weight(k: usize, n: usize, seed: u64) -> Vec<f32> {
    let mut w = values(k * n, seed);
    for (i, v) in w.iter_mut().enumerate() {
        *v *= 0.25 * f32::from(1u8 << ((i % n + i / n / 32) % 5));
    }
    w
}

/// A `[k, n]` weight whose blocks are of every kind: ordinary, all zero, with
/// the smallest f16 scale, subnormal f32, beyond the largest scale, large,
/// with one value, on the code grid, small, and with a subnormal f16 scale.
fn edge_weight(k: usize, n: usize) -> Vec<f32> {
    let mut w = values(k * n, 7);
    for (i, v) in w.iter_mut().enumerate() {
        let (row, col) = (i / n, i % n);
        match (col + 3 * (row / 32)) % 10 {
            1 => *v = 0.0,
            2 => *v *= 1e-6,
            3 => *v *= 1e-41,
            4 => *v *= 1e30,
            5 => *v *= 5e4,
            6 if row % 32 != 0 => *v = -0.0,
            // Multiples of 0.5 up to 63.5: codes with no rounding at all.
            7 => {
                *v = if row % 32 == 0 {
                    63.5
                } else {
                    (*v * 127.0).round() * 0.5
                }
            }
            8 => *v *= 0.02,
            9 => *v *= 1e-3,
            _ => {}
        }
    }
    w
}

fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| w[r * cols + c]))
        .collect()
}

fn tensor(g: &Gpu, data: &[f32], rows: usize, cols: usize) -> UnifiedTensor {
    UnifiedTensor::new(&g.ctx, data, &[rows, cols])
}

/// The f32 master of the logical `[k, n]` weight `w`, stored as `order` says.
fn master(g: &Gpu, w: &[f32], k: usize, n: usize, order: Q8Order) -> UnifiedTensor {
    match order {
        Q8Order::InputsFirst => tensor(g, w, k, n),
        Q8Order::OutputsFirst => tensor(g, &transpose(w, k, n), n, k),
    }
}

fn read(g: &Gpu, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(&g.ctx)).unwrap()
}

fn read_words(g: &Gpu, t: &UnifiedTensor) -> Vec<u32> {
    read(g, t).iter().map(|v| v.to_bits()).collect()
}

/// The GPU's copy of `w`.
fn quantized(g: &Gpu, w: &[f32], k: usize, n: usize, noise: Q8Noise) -> UnifiedTensor {
    let copy = Q8Train::empty_copy(&g.ctx, k, n).unwrap();
    let m = master(g, w, k, n, Q8Order::InputsFirst);
    g.q8.quantize(&g.ctx, &g.engine, &m, &copy, Q8Order::InputsFirst, noise)
        .unwrap();
    copy
}

/// `got[i]` is within `terms + 16` f32 rounding steps of `want[i]`, relative
/// to the sum of the magnitudes of its terms. `terms` is the longest chain of
/// additions of the kernel: the forward sums a block of at most 32 products
/// and then one value per block, the input gradient one product per output
/// column.
fn assert_close(got: &[f32], want: &[(f64, f64)], terms: usize, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let step = (terms + 16) as f64 * f64::from(f32::EPSILON);
    for (i, (&got, &(want, magnitude))) in got.iter().zip(want).enumerate() {
        let bound = step * magnitude + 1e-30;
        assert!(
            (f64::from(got) - want).abs() <= bound,
            "{what}: element {i} is {got}, expected {want} within {bound}"
        );
    }
}

/// `alpha * a @ b + beta * old` in f64 for `a[m, k]`, `b[k, n]`, each element
/// with the sum of the magnitudes of its terms.
fn product(
    a: &[f64],
    b: &[f64],
    [m, k, n]: [usize; 3],
    ep: Epilogue,
    old: &[f32],
) -> Vec<(f64, f64)> {
    let (alpha, beta) = (f64::from(ep.alpha), f64::from(ep.beta));
    (0..m * n)
        .map(|i| {
            let (row, col) = (i / n, i % n);
            let (mut sum, mut magnitude) = (0.0, 0.0);
            for j in 0..k {
                let term = alpha * a[row * k + j] * b[j * n + col];
                sum += term;
                magnitude += term.abs();
            }
            if beta != 0.0 {
                sum += beta * f64::from(old[i]);
                magnitude += (beta * f64::from(old[i])).abs();
            }
            (sum, magnitude)
        })
        .collect()
}

fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

fn transpose64(w: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| w[r * cols + c]))
        .collect()
}

/// `[m, k, n]`: single elements, one block, a block plus one, sizes that are
/// multiples of nothing, several tiles, and a few thousand columns each way.
const SHAPES: [[usize; 3]; 8] = [
    [1, 1, 1],
    [1, 32, 1],
    [3, 33, 2],
    [4, 5, 7],
    [65, 31, 66],
    [67, 97, 129],
    [5, 33, 4101],
    [130, 2051, 3],
];

// -------------------------------------------------------------------- tests

/// Random123's known answers for philox4x32 with 10 rounds: the reference
/// used below is the published generator.
#[test]
fn the_reference_generator_gives_the_published_answers() {
    assert_eq!(
        philox([0; 4], [0; 2]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    assert_eq!(
        philox([u32::MAX; 4], [u32::MAX; 2]),
        [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
    );
    assert_eq!(
        philox(
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0]
        ),
        [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
    );
}

#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn quantize_equals_the_reference_word_for_word() {
    let (_lock, g) = gpu();
    let shapes = [
        (1, 1),
        (32, 1),
        (33, 3),
        (31, 65),
        (64, 64),
        (97, 129),
        (5, 4101),
        (2051, 11),
    ];
    for (k, n) in shapes {
        let w = edge_weight(k, n);
        let want = host_words(&w, k, n, NOISE);
        for order in [Q8Order::InputsFirst, Q8Order::OutputsFirst] {
            let copy = Q8Train::empty_copy(&g.ctx, k, n).unwrap();
            let m = master(g, &w, k, n, order);
            g.q8.quantize(&g.ctx, &g.engine, &m, &copy, order, NOISE)
                .unwrap();
            let got = read_words(g, &copy);
            assert_eq!(got.len(), want.len(), "[{k}, {n}] {order:?}");
            let first = got.iter().zip(&want).position(|(a, b)| a != b);
            assert_eq!(
                first.map(|i| (i, got[i], want[i])),
                None,
                "[{k}, {n}] {order:?}: first wrong word (index, got, want)"
            );
        }
    }
}

/// Rounding to nearest, ties away from zero, is the reference with every
/// uniform number at one half, the same after a stochastic draw.
#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn quantize_nearest_equals_the_reference_word_for_word() {
    let (_lock, g) = gpu();
    for (k, n) in [(1, 1), (33, 3), (64, 64), (97, 129), (5, 4101), (2051, 11)] {
        let w = edge_weight(k, n);
        let want = host_words_with(&w, k, n, |_, _| 0x7fff);
        for order in [Q8Order::InputsFirst, Q8Order::OutputsFirst] {
            let copy = quantized(g, &values(k * n, 4), k, n, NOISE);
            let m = master(g, &w, k, n, order);
            g.q8.quantize_nearest(&g.ctx, &g.engine, &m, &copy, order)
                .unwrap();
            assert_eq!(read_words(g, &copy), want, "[{k}, {n}] {order:?}");
        }
    }
    // Ties away from zero: with a scale of 1, a half rounds up in magnitude.
    let ties = [127.0, 0.5, -0.5, 1.5, -1.5, 2.5, 0.49999997, -126.5];
    let copy = Q8Train::empty_copy(&g.ctx, ties.len(), 1).unwrap();
    let m = master(g, &ties, ties.len(), 1, Q8Order::InputsFirst);
    g.q8.quantize_nearest(&g.ctx, &g.engine, &m, &copy, Q8Order::InputsFirst)
        .unwrap();
    let decoded = host_decode(&read_words(g, &copy), ties.len(), 1);
    assert_eq!(decoded, [127.0, 1.0, -1.0, 2.0, -2.0, 3.0, 0.0, -127.0]);
}

/// A redraw overwrites every code and scale of the copy, and each part of the
/// noise changes it.
#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn a_redraw_overwrites_the_copy_and_follows_the_noise() {
    let (_lock, g) = gpu();
    let (k, n) = (97, 5);
    let w = values(k * n, 3);
    let copy = quantized(g, &values(k * n, 4), k, n, NOISE);
    let m = master(g, &w, k, n, Q8Order::InputsFirst);
    let mut seen = Vec::new();
    for noise in [
        NOISE,
        Q8Noise { step: 42, ..NOISE },
        Q8Noise { stream: 7, ..NOISE },
        Q8Noise {
            seed: NOISE.seed ^ 1,
            ..NOISE
        },
        Q8Noise {
            seed: NOISE.seed ^ (1 << 32),
            ..NOISE
        },
    ] {
        g.q8.quantize(&g.ctx, &g.engine, &m, &copy, Q8Order::InputsFirst, noise)
            .unwrap();
        let got = read_words(g, &copy);
        assert_eq!(got, host_words(&w, k, n, noise), "{noise:?}");
        assert!(!seen.contains(&got), "{noise:?} repeats an earlier draw");
        seen.push(got);
    }
}

#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn dequantize_is_exact() {
    let (_lock, g) = gpu();
    for (k, n) in [(1, 1), (32, 2), (33, 3), (97, 129), (5, 4101), (2051, 11)] {
        let w = edge_weight(k, n);
        let copy = quantized(g, &w, k, n, NOISE);
        let want: Vec<f32> = host_decode(&host_words(&w, k, n, NOISE), k, n)
            .iter()
            .map(|&v| v as f32)
            .collect();
        for order in [Q8Order::InputsFirst, Q8Order::OutputsFirst] {
            let (rows, cols) = match order {
                Q8Order::InputsFirst => (k, n),
                Q8Order::OutputsFirst => (n, k),
            };
            let out = tensor(g, &vec![f32::NAN; k * n], rows, cols);
            g.q8.dequantize(&g.ctx, &g.engine, &copy, &out, order)
                .unwrap();
            let mut got = read(g, &out);
            if order == Q8Order::OutputsFirst {
                got = transpose(&got, n, k);
            }
            assert_eq!(got, want, "[{k}, {n}] {order:?}");
        }
        // The grid blocks of the edge weight come back unchanged.
        for (i, (&v, &q)) in w.iter().zip(&want).enumerate() {
            let (row, col) = (i / n, i % n);
            if (col + 3 * (row / 32)) % 10 == 7 {
                assert_eq!(v, q, "[{k}, {n}] element {i}");
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn products_match_the_dequantized_weight() {
    let (_lock, g) = gpu();
    for [m, k, n] in SHAPES {
        let w = graded_weight(k, n, 11);
        let copy = quantized(g, &w, k, n, NOISE);
        let wq = host_decode(&host_words(&w, k, n, NOISE), k, n);
        let a = values(m * k, 12);
        let grad = values(m * n, 13);
        let a_gpu = tensor(g, &a, m, k);
        let grad_gpu = tensor(g, &grad, m, n);
        // Store over NaN (out must not be read), then accumulate.
        for ep in [
            Epilogue::STORE,
            Epilogue {
                alpha: -1.5,
                beta: 0.25,
            },
        ] {
            let what = format!("[{m}, {k}, {n}] {ep:?}");
            let fill = |len| {
                if ep.beta == 0.0 {
                    vec![f32::NAN; len]
                } else {
                    values(len, 14)
                }
            };

            let old = fill(m * n);
            let out = tensor(g, &old, m, n);
            g.q8.matmul(&g.ctx, &g.engine, &a_gpu, &copy, &out, ep)
                .unwrap();
            let want = product(&wide(&a), &wq, [m, k, n], ep, &old);
            assert_close(
                &read(g, &out),
                &want,
                k.min(32) + k.div_ceil(32),
                &format!("forward {what}"),
            );

            let old = fill(m * k);
            let out = tensor(g, &old, m, k);
            g.q8.input_grad(&g.ctx, &g.engine, &grad_gpu, &copy, &out, ep)
                .unwrap();
            let wt = transpose64(&wq, k, n);
            let want = product(&wide(&grad), &wt, [m, n, k], ep, &old);
            assert_close(&read(g, &out), &want, n, &format!("input grad {what}"));
        }
    }
}

/// The copy is in the format of `q8`, so the kernels for frozen 8-bit weights
/// read it too.
#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn the_frozen_weight_kernels_read_the_copy() {
    let (_lock, g) = gpu();
    if !g.engine.q8_available(&g.ctx) {
        eprintln!("skipped: the device does not run the frozen 8-bit kernels");
        return;
    }
    let [m, k, n] = [65, 97, 66];
    let w = graded_weight(k, n, 21);
    let copy = quantized(g, &w, k, n, NOISE);
    let wq = host_decode(&host_words(&w, k, n, NOISE), k, n);
    let a = values(m * k, 22);
    let grad = values(m * n, 23);

    let out = UnifiedTensor::empty(&g.ctx, &[m, n]);
    g.engine
        .matmul_into(&g.ctx, &tensor(g, &a, m, k), &copy, &out, Epilogue::STORE);
    let want = product(&wide(&a), &wq, [m, k, n], Epilogue::STORE, &[]);
    assert_close(&read(g, &out), &want, k, "frozen forward");

    let out = UnifiedTensor::empty(&g.ctx, &[m, k]);
    g.engine
        .matmul_bt_q8b(&g.ctx, &tensor(g, &grad, m, n), &copy, &out);
    let wt = transpose64(&wq, k, n);
    let want = product(&wide(&grad), &wt, [m, n, k], Epilogue::STORE, &[]);
    assert_close(&read(g, &out), &want, n, "frozen input grad");
}

/// Central differences of `L = sum(out * g)` through the forward that the copy
/// computes (inputs) and through the f32 product with the dequantized weight
/// (weights, which pass straight through to the master).
#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn gradients_match_finite_differences() {
    let (_lock, g) = gpu();
    let [m, k, n] = [3, 33, 5];
    let h = 0.5f32;
    let copy = quantized(g, &values(k * n, 31), k, n, NOISE);
    let a = values(m * k, 32);
    let grad = values(m * n, 33);
    let a_gpu = tensor(g, &a, m, k);
    let grad_gpu = tensor(g, &grad, m, n);
    let close = |analytic: f32, difference: f64, what: String| {
        assert!(
            (f64::from(analytic) - difference).abs() <= 1e-4 * (1.0 + difference.abs()),
            "{what}: {analytic}, finite difference {difference}"
        );
    };

    // Inputs: row 2 * e + s of `moved` is row e / k of a with element e % k
    // moved by +h (s = 0) or -h (s = 1).
    let rows = 2 * m * k;
    let mut moved = vec![0.0; rows * k];
    for (r, row) in moved.chunks_mut(k).enumerate() {
        let e = r / 2;
        row.copy_from_slice(&a[(e / k) * k..(e / k + 1) * k]);
        row[e % k] += if r % 2 == 0 { h } else { -h };
    }
    let out = UnifiedTensor::empty(&g.ctx, &[rows, n]);
    let moved = tensor(g, &moved, rows, k);
    g.q8.matmul(&g.ctx, &g.engine, &moved, &copy, &out, Epilogue::STORE)
        .unwrap();
    let out = read(g, &out);
    let da = UnifiedTensor::empty(&g.ctx, &[m, k]);
    g.q8.input_grad(&g.ctx, &g.engine, &grad_gpu, &copy, &da, Epilogue::STORE)
        .unwrap();
    for (e, &analytic) in read(g, &da).iter().enumerate() {
        let loss = |r: usize| -> f64 {
            (0..n)
                .map(|j| f64::from(out[r * n + j]) * f64::from(grad[(e / k) * n + j]))
                .sum()
        };
        let difference = (loss(2 * e) - loss(2 * e + 1)) / f64::from(2.0 * h);
        close(analytic, difference, format!("input grad {e}"));
    }

    // Weights: column 2 * e + s of `moved` is column e % n of the dequantized
    // weight with input e / n moved by +h or -h.
    let dequantized = UnifiedTensor::empty(&g.ctx, &[k, n]);
    g.q8.dequantize(&g.ctx, &g.engine, &copy, &dequantized, Q8Order::InputsFirst)
        .unwrap();
    let wq = read(g, &dequantized);
    let cols = 2 * k * n;
    let mut moved = vec![0.0; k * cols];
    for c in 0..cols {
        let e = c / 2;
        for row in 0..k {
            moved[row * cols + c] = wq[row * n + e % n];
        }
        moved[(e / n) * cols + c] += if c % 2 == 0 { h } else { -h };
    }
    let out = UnifiedTensor::empty(&g.ctx, &[m, cols]);
    g.engine.matmul_into(
        &g.ctx,
        &a_gpu,
        &tensor(g, &moved, k, cols),
        &out,
        Epilogue::STORE,
    );
    let out = read(g, &out);
    for order in [Q8Order::InputsFirst, Q8Order::OutputsFirst] {
        let shape = match order {
            Q8Order::InputsFirst => [k, n],
            Q8Order::OutputsFirst => [n, k],
        };
        let dw = UnifiedTensor::empty(&g.ctx, &shape);
        g.q8.weight_grad(
            &g.ctx,
            &g.engine,
            &a_gpu,
            &grad_gpu,
            &dw,
            order,
            Epilogue::STORE,
        )
        .unwrap();
        let mut dw = read(g, &dw);
        if order == Q8Order::OutputsFirst {
            dw = transpose(&dw, n, k);
        }
        for (e, &analytic) in dw.iter().enumerate() {
            let loss = |c: usize| -> f64 {
                (0..m)
                    .map(|i| f64::from(out[i * cols + c]) * f64::from(grad[i * n + e % n]))
                    .sum()
            };
            let difference = (loss(2 * e) - loss(2 * e + 1)) / f64::from(2.0 * h);
            close(analytic, difference, format!("weight grad {order:?} {e}"));
        }
    }
}

/// Each weight is drawn 65536 times (4096 equal columns, 16 steps). One draw
/// has a standard deviation of at most half a scale, so the mean has at most
/// scale / 512, and the rounding's own bias is below scale * 2^-16. The bound
/// is six deviations plus that bias; rounding to nearest misses by up to half
/// a scale.
#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn the_mean_of_many_draws_is_the_value() {
    let (_lock, g) = gpu();
    let (k, n, steps) = (32, 4096, 16);
    let mut column = values(k, 41);
    column[0] = 1.0; // fixes the block's scale
    let w: Vec<f32> = column.iter().flat_map(|&v| vec![v; n]).collect();
    let copy = Q8Train::empty_copy(&g.ctx, k, n).unwrap();
    let m = master(g, &w, k, n, Q8Order::InputsFirst);
    let mut sums = vec![0.0f64; k];
    for step in 0..steps {
        let noise = Q8Noise { step, ..NOISE };
        g.q8.quantize(&g.ctx, &g.engine, &m, &copy, Q8Order::InputsFirst, noise)
            .unwrap();
        let drawn = host_decode(&read_words(g, &copy), k, n);
        for (sum, row) in sums.iter_mut().zip(drawn.chunks(n)) {
            *sum += row.iter().sum::<f64>();
        }
    }
    let scale = f16_value(scale_bits(1.0));
    let bound = scale * (6.0 / 512.0 + 2f64.powi(-16));
    for (i, (sum, &v)) in sums.iter().zip(&column).enumerate() {
        let mean = sum / (n * steps as usize) as f64;
        assert!(
            (mean - f64::from(v)).abs() <= bound,
            "weight {i}: mean {mean}, value {v}, bound {bound}"
        );
    }
}

/// All-zero, tiny and huge weights give finite copies and products; a
/// non-finite weight marks its own block with a NaN scale and no other.
#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn zero_tiny_huge_and_non_finite_weights() {
    let (_lock, g) = gpu();
    let (m, k, n) = (3, 40, 5);
    let columns = [0.0, f32::from_bits(1), 1e-30, f32::MAX, 0.5];
    let w: Vec<f32> = (0..k * n)
        .map(|i| columns[i % n] * if (i / n) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let copy = quantized(g, &w, k, n, NOISE);
    assert_eq!(read_words(g, &copy), host_words(&w, k, n, NOISE));
    let a: Vec<f32> = values(m * k, 51).iter().map(|v| v * 1e20).collect();
    let out = UnifiedTensor::empty(&g.ctx, &[m, n]);
    g.q8.matmul(
        &g.ctx,
        &g.engine,
        &tensor(g, &a, m, k),
        &copy,
        &out,
        Epilogue::STORE,
    )
    .unwrap();
    let out = read(g, &out);
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    assert!(out.iter().step_by(n).all(|&v| v == 0.0), "{out:?}");
    let grad = values(m * n, 52);
    let da = UnifiedTensor::empty(&g.ctx, &[m, k]);
    g.q8.input_grad(
        &g.ctx,
        &g.engine,
        &tensor(g, &grad, m, n),
        &copy,
        &da,
        Epilogue::STORE,
    )
    .unwrap();
    assert!(read(g, &da).iter().all(|v| v.is_finite()));

    let mut w = values(k * n, 53);
    w[n + 1] = f32::NAN;
    w[35 * n + 2] = f32::NEG_INFINITY;
    let copy = quantized(g, &w, k, n, NOISE);
    let words = read_words(g, &copy);
    assert_eq!(words, host_words(&w, k, n, NOISE));
    // Two blocks per column; column 1 block 0 and column 2 block 1 are marked.
    let scales: Vec<u32> = (0..2 * n)
        .map(|b| (words[n * 16 + b / 2] >> (16 * (b % 2))) & 0xffff)
        .collect();
    let marked: Vec<usize> = (0..2 * n).filter(|&b| scales[b] == 0x7e00).collect();
    assert_eq!(marked, [2, 5], "{scales:?}");
}

#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn fused_adamw_matches_f64_and_draws_the_updated_master() {
    let (_lock, g) = gpu();
    if g.ctx.device.limits().max_storage_buffers_per_shader_stage < 5 {
        return;
    }
    let (k, n) = (65, 35);
    let w = graded_weight(k, n, 81);
    let grad = values(k * n, 82);
    let m = values(k * n, 83);
    let v: Vec<_> = values(k * n, 84)
        .into_iter()
        .map(|x| x.abs() + 0.01)
        .collect();
    let p = AdamParams {
        lr: 0.03,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-6,
        weight_decay: 0.07,
        t: 41.0,
        _pad: [0.0; 2],
    };
    let factor = 0.125;
    let (b1, b2) = (f64::from(p.beta1), f64::from(p.beta2));
    for order in [Q8Order::InputsFirst, Q8Order::OutputsFirst] {
        let upload = |data: &[f32]| master(g, data, k, n, order);
        let [wg, dg, mg, vg] = [upload(&w), upload(&grad), upload(&m), upload(&v)];
        let copy = quantized(g, &w, k, n, NOISE);
        assert!(g.q8.try_adamw(
            &g.ctx,
            &g.engine,
            [&wg, &dg, &mg, &vg, &copy],
            order,
            NOISE,
            (&p, factor)
        ));
        let logical = |tensor| {
            let data = read(g, tensor);
            match order {
                Q8Order::InputsFirst => data,
                Q8Order::OutputsFirst => transpose(&data, n, k),
            }
        };
        let (updated, first, second) = (logical(&wg), logical(&mg), logical(&vg));
        for i in 0..k * n {
            let d = f64::from(grad[i]) * f64::from(factor);
            let a = b1 * f64::from(m[i]) + (1.0 - b1) * d;
            let b = b2 * f64::from(v[i]) + (1.0 - b2) * d * d;
            let update =
                (a / (1.0 - b1.powi(41))) / ((b / (1.0 - b2.powi(41))).sqrt() + f64::from(p.eps));
            let old = f64::from(w[i]);
            let next = old - f64::from(p.lr) * (update + f64::from(p.weight_decay) * old);
            for (got, want) in [(updated[i], next), (first[i], a), (second[i], b)] {
                assert!(
                    (f64::from(got) - want).abs() <= 2e-6 * (1.0 + want.abs()),
                    "{order:?} {i}: {got} vs {want}"
                );
            }
        }
        assert_eq!(logical(&dg), grad);
        // Check discrete codes against the actual f32 master, so a one-ulp
        // difference from the f64 AdamW oracle cannot move a draw across a tie.
        assert_eq!(read_words(g, &copy), host_words(&updated, k, n, NOISE));
    }
}

/// Independent pack oracle: dequantize each row in f64. The fixtures have
/// power-of-two scales in either orientation, with no halfway values.
/// Integers times a power of two that changes from block to block, with a
/// 127 in every block, so both the int8 and the f16 copy hold them exactly.
/// The first block is all zero.
fn grid_fixture(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut data = values(rows * cols, seed);
    for (i, x) in data.iter_mut().enumerate() {
        let (r, c) = (i / cols, i % cols);
        let scale = f32::from(1u8 << ((r / 32 + 2 * (c / 32)) % 4)) / 128.0;
        *x = if r < 32 && c < 32 {
            0.0
        } else if r.is_multiple_of(32) || c.is_multiple_of(32) {
            127.0_f32.copysign(*x) * scale
        } else {
            (*x * 120.0).floor() * scale
        };
    }
    data
}

#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn unscaled_training_products_match_f64() {
    let (_lock, g) = gpu();
    let [m, k, n] = [129, 131, 133];
    let w = graded_weight(k, n, 71);
    let copy = quantized(g, &w, k, n, NOISE);
    let wq = host_decode(&host_words(&w, k, n, NOISE), k, n);
    let a = values(m * k, 72);
    let dy = values(m * n, 73);
    let x = tensor(g, &a, m, k);
    let grad = tensor(g, &dy, m, n);
    let at = transpose64(&wide(&a), m, k);
    let gt = transpose64(&wide(&dy), m, n);
    for ep in [
        Epilogue::STORE,
        Epilogue {
            alpha: -1.5,
            beta: 0.25,
        },
    ] {
        let fill = |len| {
            if ep.beta == 0.0 {
                vec![f32::NAN; len]
            } else {
                values(len, 74)
            }
        };
        let old = fill(m * n);
        let out = tensor(g, &old, m, n);
        g.q8.train_product(&g.ctx, &g.engine, [&x, &copy, &out], false, false, ep)
            .unwrap();
        let want = product(&wide(&a), &wq, [m, k, n], ep, &old);
        assert_close(&read(g, &out), &want, k, "training forward");
        for order in [Q8Order::InputsFirst, Q8Order::OutputsFirst] {
            let (l, r, rows, cols) = match order {
                Q8Order::InputsFirst => (&at, &gt, k, n),
                Q8Order::OutputsFirst => (&gt, &at, n, k),
            };
            let old = fill(rows * cols);
            let out = tensor(g, &old, rows, cols);
            g.q8.train_weight_grad(&g.ctx, &g.engine, [&x, &grad, &out], order, false, ep)
                .unwrap();
            let want = product(l, &transpose64(r, cols, m), [rows, m, cols], ep, &old);
            assert_close(&read(g, &out), &want, m, "training weight gradient");
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn scaled_training_products_match_f64_on_the_common_grid() {
    let (_lock, g) = gpu();
    // Exact in both staging formats, including the ends of the blocks.
    let [m, k, n] = [128, 160, 192];
    let a = grid_fixture(m, k, 101);
    let dy = grid_fixture(m, n, 102);
    let x = tensor(g, &a, m, k);
    let grad = tensor(g, &dy, m, n);
    let ep = Epilogue {
        alpha: 0.5,
        beta: -0.25,
    };
    // At 2^-12 every f16 scale is subnormal: a path that flushes it reads a
    // block of zeros, which `STORE` keeps from hiding under `beta * old`.
    for (shrink, ep) in [(1.0, ep), (1.0 / 4096.0, Epilogue::STORE)] {
        let w: Vec<f32> = grid_fixture(k, n, 103).iter().map(|v| v * shrink).collect();
        let copy = quantized(g, &w, k, n, NOISE);
        let wq = host_decode(&host_words(&w, k, n, NOISE), k, n);
        assert_eq!(wq, wide(&w), "the copy holds the grid exactly");
        for (lhs, data, rhs, trans, inner, cols) in [
            (&x, wide(&a), wq.clone(), false, k, n),
            (&grad, wide(&dy), transpose64(&wq, k, n), true, n, k),
        ] {
            let old = values(m * cols, 104);
            let out = tensor(g, &old, m, cols);
            g.q8.train_product(&g.ctx, &g.engine, [lhs, &copy, &out], trans, true, ep)
                .unwrap();
            let want = product(&data, &rhs, [m, inner, cols], ep, &old);
            assert_close(&read(g, &out), &want, inner, "scaled product");
        }
    }
    let old = values(k * n, 105);
    let dw = tensor(g, &old, k, n);
    g.q8.train_weight_grad(
        &g.ctx,
        &g.engine,
        [&x, &grad, &dw],
        Q8Order::InputsFirst,
        true,
        ep,
    )
    .unwrap();
    let want = product(
        &transpose64(&wide(&a), m, k),
        &wide(&dy),
        [k, m, n],
        ep,
        &old,
    );
    assert_close(&read(g, &dw), &want, m, "scaled weight gradient");
}

#[test]
#[ignore = "needs a GPU; run with --include-ignored --test-threads=1"]
fn wrong_shapes_are_errors() {
    let (_lock, g) = gpu();
    let (k, n) = (3, 5);
    let copy = Q8Train::empty_copy(&g.ctx, k, n).unwrap();
    let w = tensor(g, &vec![0.0; k * n], k, n);
    let flipped = tensor(g, &vec![0.0; k * n], n, k);
    let quantize =
        |master, copy, order| g.q8.quantize(&g.ctx, &g.engine, master, copy, order, NOISE);
    assert!(quantize(&flipped, &copy, Q8Order::InputsFirst).is_err());
    assert!(quantize(&w, &copy, Q8Order::OutputsFirst).is_err());
    assert!(quantize(&w, &w, Q8Order::InputsFirst).is_err());
    let a = tensor(g, &vec![0.0; 2 * n], 2, n);
    let out = tensor(g, &vec![0.0; 2 * n], 2, n);
    assert!(g
        .q8
        .matmul(&g.ctx, &g.engine, &a, &copy, &out, Epilogue::STORE)
        .is_err());
    assert!(g
        .q8
        .input_grad(&g.ctx, &g.engine, &out, &copy, &a, Epilogue::STORE)
        .is_err());
}

const Q8B: usize = 32;
fn block_quant(
    data: &[f32],
    rows: usize,
    cols: usize,
    col: usize,
    blk: usize,
) -> Result<([i8; 32], f32), ()> {
    let (mut vals, mut amax) = ([0.0f32; 32], 0.0f32);
    for (i, slot) in vals.iter_mut().enumerate() {
        let row = blk * Q8B + i;
        let v = if row < rows {
            data[row * cols + col]
        } else {
            0.0
        };
        if !v.is_finite() {
            return Err(());
        }
        *slot = v;
        amax = amax.max(v.abs());
    }
    let scale = if amax == 0.0 {
        0.0
    } else {
        f16_value(scale_bits(amax)) as f32
    };
    let mut codes = [0i8; 32];
    if scale != 0.0 {
        for (&v, c) in vals.iter().zip(codes.iter_mut()) {
            *c = {
                let m = ((f64::from(v) / f64::from(scale)).abs() + 0.5)
                    .floor()
                    .min(127.0) as i8;
                if v.is_sign_negative() {
                    -m
                } else {
                    m
                }
            };
        }
    }
    Ok((codes, scale))
}
fn all_blocks(data: &[f32], rows: usize, cols: usize) -> Result<Vec<([i8; 32], f32)>, ()> {
    let blocks = rows.div_ceil(Q8B);
    (0..cols * blocks)
        .map(|i| block_quant(data, rows, cols, i / blocks, i % blocks))
        .collect()
}
fn pack_block(codes: &[i8; 32]) -> [u32; 8] {
    std::array::from_fn(|w| {
        (0..4).fold(0u32, |a, l| {
            a | (u32::from(codes[4 * w + l] as u8) << (8 * l))
        })
    })
}
fn unpack_code(word: u32, lane: usize) -> i32 {
    let byte = (word >> (8 * lane)) & 0xff;
    (byte ^ 0x80) as i32 - 0x80
}
fn dequant_w(q: &[([i8; 32], f32)], k: usize, n: usize) -> Vec<f64> {
    let b = k.div_ceil(Q8B);
    (0..k * n)
        .map(|i| {
            let (c, s) = &q[(i % n) * b + (i / n) / Q8B];
            f64::from(c[(i / n) % Q8B]) * f64::from(*s)
        })
        .collect()
}
fn ref_block(
    x: &[f32],
    y: &[f32],
    q: &[([i8; 32], f32)],
    [m, k, n]: [usize; 3],
    orient: usize,
) -> Vec<f64> {
    let blocks = k.div_ceil(Q8B);
    match orient {
        0 => (0..m * n)
            .map(|idx| {
                let (row, col) = (idx / n, idx % n);
                (0..blocks)
                    .map(|blk| {
                        let (codes, scale) = &q[col * blocks + blk];
                        let dot: f64 = (0..Q8B)
                            .filter(|&i| blk * Q8B + i < k)
                            .map(|i| f64::from(x[row * k + blk * Q8B + i]) * f64::from(codes[i]))
                            .sum();
                        dot * f64::from(*scale)
                    })
                    .sum()
            })
            .collect(),
        1 => (0..m * k)
            .map(|idx| {
                let (row, t) = (idx / k, idx % k);
                (0..n)
                    .map(|col| {
                        let (c, s) = &q[col * blocks + t / Q8B];
                        f64::from(y[row * n + col]) * f64::from(c[t % Q8B]) * f64::from(*s)
                    })
                    .sum()
            })
            .collect(),
        2 | 3 => (0..k * n)
            .map(|idx| {
                let (t, col) = if orient == 2 {
                    (idx / n, idx % n)
                } else {
                    (idx % k, idx / k)
                };
                (0..m)
                    .map(|row| f64::from(x[row * k + t]) * f64::from(y[row * n + col]))
                    .sum()
            })
            .collect(),
        _ => Vec::new(),
    }
}
fn close64(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-11 * (1.0 + w.abs()),
            "{what} {i}: {g} vs {w}"
        );
    }
}
#[test]
fn q8_block_zero_extrema_ties_clipping() {
    assert_eq!(
        block_quant(&[0.0; 32], 32, 1, 0, 0).unwrap(),
        ([0i8; 32], 0.0)
    );
    let mut data = [0.0f32; 32];
    data[0] = 127.0;
    for (i, v) in [0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -126.5]
        .into_iter()
        .enumerate()
    {
        data[i + 1] = v;
    }
    let (codes, scale) = block_quant(&data, 32, 1, 0, 0).unwrap();
    assert_eq!(
        (scale, &codes[..9]),
        (1.0, &[127, 1, -1, 2, -2, 3, -3, 127, -127][..])
    );
    let mut huge = [1e30f32; 32];
    huge[1] = -1e30;
    let (clip, big) = block_quant(&huge, 32, 1, 0, 0).unwrap();
    assert_eq!((big, clip[0], clip[1]), (65504.0, 127, -127));
}
#[test]
fn q8_block_partial_width_720() {
    for (rows, cols) in [(1, 1), (31, 3), (33, 2), (720, 3)] {
        let (data, blocks) = (values(rows * cols, 70 + rows as u64), rows.div_ceil(32));
        let q = all_blocks(&data, rows, cols).unwrap();
        assert_eq!(q.len(), cols * blocks);
        for col in 0..cols {
            let real = rows - (blocks - 1) * 32;
            let amax = (0..real)
                .map(|i| data[((blocks - 1) * 32 + i) * cols + col].abs())
                .fold(0.0f32, f32::max);
            let (codes, scale) = &q[col * blocks + blocks - 1];
            assert_eq!(
                *scale,
                f16_value(scale_bits(amax)) as f32,
                "{rows}x{cols} c{col}"
            );
            assert!(
                codes[real..].iter().all(|&c| c == 0),
                "{rows}x{cols} c{col}"
            );
        }
    }
    let mut data = values(33 * 3, 75);
    data[32 * 3 + 1] = 1e6;
    let q = all_blocks(&data, 33, 3).unwrap();
    assert!(q[1].1 < 1.0 && q[3].1 > 100.0 && q[5].1 < 1.0);
}
#[test]
fn q8_block_nonfinite_rejection() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (row, col) in [(0usize, 0usize), (31, 1), (32, 0), (32, 1)] {
            let mut data = values(33 * 2, 90);
            data[row * 2 + col] = bad;
            assert_eq!(all_blocks(&data, 33, 2), Err(()));
            assert!(block_quant(&data, 33, 2, 1 - col, row / 32).is_ok());
            assert!(block_quant(&data, 33, 2, col, usize::from(row < 32)).is_ok());
        }
    }
}
#[test]
fn q8_block_alternating_scales() {
    let w: Vec<f32> = [127.0f32; 32]
        .into_iter()
        .chain([130_048.0f32; 32])
        .collect();
    let q = all_blocks(&w, 64, 1).unwrap();
    assert_eq!((q[0].1, q[1].1), (1.0, 1024.0));
    assert!(q.iter().flat_map(|x| x.0).all(|c| c == 127));
    let (x, y) = (vec![1.0f32; 64], vec![1.0f32]);
    let fwd = ref_block(&x, &y, &q, [1, 64, 1], 0);
    assert_eq!(fwd, vec![32.0 * 127.0 * 1025.0]);
    assert_ne!(fwd, vec![32.0 * 127.0 * 2.0]);
    let ing = ref_block(&x, &y, &q, [1, 64, 1], 1);
    assert!(ing[..32].iter().all(|&v| v == 127.0) && ing[32..].iter().all(|&v| v == 130_048.0));
}
#[test]
fn q8_block_product_orientations() {
    let (m, k, n) = (3, 33, 5);
    let (w, x, y) = (values(k * n, 11), values(m * k, 12), values(m * n, 13));
    let q = all_blocks(&w, k, n).unwrap();
    let wq = dequant_w(&q, k, n);
    let sums = |v: Vec<(f64, f64)>| v.into_iter().map(|(s, _)| s).collect::<Vec<f64>>();
    let fwd = sums(product(&wide(&x), &wq, [m, k, n], Epilogue::STORE, &[]));
    close64(&ref_block(&x, &y, &q, [m, k, n], 0), &fwd, "forward");
    let ing = sums(product(
        &wide(&y),
        &transpose64(&wq, k, n),
        [m, n, k],
        Epilogue::STORE,
        &[],
    ));
    close64(&ref_block(&x, &y, &q, [m, k, n], 1), &ing, "input grad");
    let dw = sums(product(
        &transpose64(&wide(&x), m, k),
        &wide(&y),
        [k, m, n],
        Epilogue::STORE,
        &[],
    ));
    close64(
        &ref_block(&x, &y, &q, [m, k, n], 2),
        &dw,
        "weight grad inputs first",
    );
    close64(
        &ref_block(&x, &y, &q, [m, k, n], 3),
        &transpose64(&dw, k, n),
        "weight grad outputs first",
    );
}
#[test]
fn q8_block_max_accumulation() {
    let (neg, plus) = (
        block_quant(&[-127.0f32; 32], 32, 1, 0, 0).unwrap(),
        block_quant(&[127.0f32; 32], 32, 1, 0, 0).unwrap(),
    );
    assert_eq!((neg.1, plus.1), (1.0, 1.0));
    assert!(neg.0.iter().all(|&c| c == -127) && plus.0.iter().all(|&c| c == 127));
    assert!(neg.0.iter().chain(plus.0.iter()).all(|&c| c != i8::MIN));
    let same: i32 = (0..32)
        .map(|i| i32::from(plus.0[i]) * i32::from(plus.0[i]))
        .sum();
    let cross: i32 = (0..32)
        .map(|i| i32::from(neg.0[i]) * i32::from(plus.0[i]))
        .sum();
    assert_eq!((same, cross.abs()), (32 * 127 * 127, 32 * 127 * 127));
}
#[test]
fn q8_block_packed_order_and_sign() {
    let seq: [i8; 32] = std::array::from_fn(|i| (i as i8) - 16);
    let words = pack_block(&seq);
    assert_eq!(words[0], 0xf3f2_f1f0);
    for (i, &c) in seq.iter().enumerate() {
        assert_eq!(unpack_code(words[i / 4], i % 4), i32::from(c), "code {i}");
    }
    let neg = block_quant(&[-127.0f32; 32], 32, 1, 0, 0).unwrap().0;
    assert!(pack_block(&neg).iter().all(|&w| w == 0x8181_8181));
    assert_eq!(
        (
            unpack_code(0x80, 0),
            unpack_code(0x7f, 0),
            unpack_code(0xff, 0)
        ),
        (-128, 127, -1)
    );
}
#[test]
fn q8_block_dequantised_agreement() {
    for (m, k, n) in [(2usize, 33usize, 4usize), (1, 65, 3)] {
        let (w, x, y) = (
            values(k * n, 200 + k as u64),
            values(m * k, 201),
            values(m * n, 202),
        );
        let q = all_blocks(&w, k, n).unwrap();
        let wq = dequant_w(&q, k, n);
        let sums = |v: Vec<(f64, f64)>| v.into_iter().map(|(s, _)| s).collect::<Vec<f64>>();
        let fwd = sums(product(&wide(&x), &wq, [m, k, n], Epilogue::STORE, &[]));
        close64(
            &ref_block(&x, &y, &q, [m, k, n], 0),
            &fwd,
            "forward vs dequant",
        );
        let ing = sums(product(
            &wide(&y),
            &transpose64(&wq, k, n),
            [m, n, k],
            Epilogue::STORE,
            &[],
        ));
        close64(
            &ref_block(&x, &y, &q, [m, k, n], 1),
            &ing,
            "input grad vs dequant",
        );
    }
}
