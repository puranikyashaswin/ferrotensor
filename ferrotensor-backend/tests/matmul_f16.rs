//! The 16-bit form of the matmul kernels against a host reference in f64.
//!
//! The bound. A product of two halves is exact in f32 and in f64, their
//! significands having 11 bits each. A kernel adds its products in f32, so its
//! sum for an element of k products is within k * 2^-24 * sum |a b| of the
//! true one in any order of summation (Higham, Accuracy and Stability of
//! Numerical Algorithms, 4.2), plus a few such terms for alpha, beta and an
//! f32 operand whose products are rounded. The checked store rounds that sum
//! to the nearest half, at most half a unit of f16 away; an f32 output has no
//! further rounding.
//!
//! The cooperative-matrix kernels are switched off, so every case runs the
//! plain kernels on every GPU.

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{ComputeEngine, DType, Epilogue, UnifiedTensor, WgpuContext};
use half::f16;

/// The unit roundoff of f32.
const U32: f64 = 1.0 / (1u64 << 24) as f64;

/// Every storage of a, b and out with f16 in it.
const MIXES: [[DType; 3]; 7] = [
    [DType::FP16, DType::FP16, DType::FP16],
    [DType::FP16, DType::FP16, DType::FP32],
    [DType::FP16, DType::FP32, DType::FP16],
    [DType::FP32, DType::FP16, DType::FP16],
    [DType::FP16, DType::FP32, DType::FP32],
    [DType::FP32, DType::FP16, DType::FP32],
    [DType::FP32, DType::FP32, DType::FP16],
];

/// `(m, k, n)` of `out[m, n]`: a square case, one by one, wide weights of few
/// rows, sizes that are multiples of neither 4 nor a tile, and a shape whose
/// f32 `b` is the thin side.
const SHAPES: [(usize, usize, usize); 7] = [
    (64, 64, 64),
    (1, 1, 1),
    (1, 333, 517),
    (3, 129, 261),
    (67, 131, 99),
    (129, 77, 65),
    (200, 77, 5),
];

/// Which operand of a product is transposed.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Layout {
    Plain,
    TransposedB,
    TransposedA,
}

/// `n` values in [-2, 2), the same on every run.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let step = |s: u64| {
        s.wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
    };
    let mut s = step(seed);
    (0..n)
        .map(|_| {
            s = step(s);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// `data` as a tensor stored in `dtype`, and the values a kernel reads from it.
fn operand(
    ctx: &WgpuContext,
    data: &[f32],
    shape: &[usize],
    dtype: DType,
) -> (UnifiedTensor, Vec<f64>) {
    if dtype == DType::FP16 {
        let read = data.iter().map(|&v| f16::from_f32(v).to_f64()).collect();
        (UnifiedTensor::from_f32_as_f16(ctx, data, shape), read)
    } else {
        let read = data.iter().map(|&v| f64::from(v)).collect();
        (UnifiedTensor::new(ctx, data, shape), read)
    }
}

/// The values of `tensor`, an f16 one widened.
fn read(ctx: &WgpuContext, tensor: &UnifiedTensor) -> Vec<f64> {
    pollster::block_on(tensor.to_vec_widened(ctx))
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

/// The bits of the elements of an f16 `tensor`.
fn halves(ctx: &WgpuContext, tensor: &UnifiedTensor) -> Vec<u16> {
    pollster::block_on(tensor.to_vec(ctx))
        .unwrap()
        .iter()
        .flat_map(|word| {
            let bits = word.to_bits();
            [bits as u16, (bits >> 16) as u16]
        })
        .take(tensor.shape.iter().product())
        .collect()
}

/// `alpha * op(a) @ op(b) + beta * old`, element by element, each with how far
/// the f32 sum of a kernel may be from it.
fn reference(
    [a, b, old]: [&[f64]; 3],
    (m, k, n): (usize, usize, usize),
    layout: Layout,
    ep: Epilogue,
) -> Vec<(f64, f64)> {
    let (alpha, beta) = (f64::from(ep.alpha), f64::from(ep.beta));
    let mut want = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            let (mut sum, mut size) = (0.0f64, 0.0f64);
            for p in 0..k {
                let x = if layout == Layout::TransposedA {
                    a[p * m + i]
                } else {
                    a[i * k + p]
                };
                let y = if layout == Layout::TransposedB {
                    b[j * k + p]
                } else {
                    b[p * n + j]
                };
                sum += x * y;
                size += (x * y).abs();
            }
            let kept = if beta == 0.0 {
                0.0
            } else {
                beta * old[i * n + j]
            };
            let err = (k + 4) as f64 * U32 * (alpha.abs() * size + kept.abs());
            want.push((alpha * sum + kept, err));
        }
    }
    want
}

/// Half a unit of f16 at size `x`: the most the checked store rounds by.
fn half_unit(x: f64) -> f64 {
    if x < 2.0f64.powi(-14) {
        2.0f64.powi(-25)
    } else {
        2.0f64.powi(x.log2().floor() as i32 - 11)
    }
}

/// The first element of `got` that is farther from its reference than its
/// bound allows, with that element's value and reference.
fn first_wrong(got: &[f64], want: &[(f64, f64)], half: bool) -> Option<(usize, f64, f64)> {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .enumerate()
        .find_map(|(i, (&g, &(w, err)))| {
            let rounding = if half {
                half_unit(w.abs() + err)
            } else {
                U32 * w.abs()
            };
            if (g - w).abs() <= rounding + err {
                None
            } else {
                Some((i, g, w))
            }
        })
}

/// The engines of the two forms of the parameters, with the plain kernels.
fn engines() -> Vec<(WgpuContext, ComputeEngine)> {
    let immediates = pollster::block_on(WgpuContext::new());
    let uniforms = pollster::block_on(WgpuContext::new()).with_uniform_params();
    [immediates, uniforms]
        .into_iter()
        .map(|ctx| {
            let engine = ComputeEngine::new(&ctx);
            engine.disable_coop();
            (ctx, engine)
        })
        .collect()
}

/// Whether the GPU has 16-bit shader floats; says so where it has none.
fn has_f16(ctx: &WgpuContext) -> bool {
    let has = ctx.device.features().contains(wgpu::Features::SHADER_F16);
    if !has {
        eprintln!("skipped: {} has no SHADER_F16", ctx.adapter.get_info().name);
    }
    has
}

/// Runs `out = alpha * op(a) @ op(b) + beta * out` for one case and returns
/// what is wrong with it.
fn check_case(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    (m, k, n): (usize, usize, usize),
    layout: Layout,
    [da, db, dout]: [DType; 3],
    ep: Epilogue,
) -> Option<String> {
    let a_shape = match layout {
        Layout::TransposedA => [k, m],
        _ => [m, k],
    };
    let b_shape = match layout {
        Layout::TransposedB => [n, k],
        _ => [k, n],
    };
    let (a, a_read) = operand(ctx, &values(m * k, 1), &a_shape, da);
    let (b, b_read) = operand(ctx, &values(k * n, 2), &b_shape, db);
    let (out, old) = operand(ctx, &values(m * n, 3), &[m, n], dout);
    match layout {
        Layout::Plain => engine.matmul_into(ctx, &a, &b, &out, ep),
        Layout::TransposedB => engine.matmul_bt_into(ctx, &a, &b, &out, ep),
        Layout::TransposedA => engine.matmul_at_into(ctx, &a, &b, &out, ep),
    }
    let want = reference([&a_read, &b_read, &old], (m, k, n), layout, ep);
    first_wrong(&read(ctx, &out), &want, dout == DType::FP16).map(|(i, got, want)| {
        format!(
            "{m} x {k} x {n} {layout:?} a {da:?} b {db:?} out {dout:?} {ep:?}: element {i} is {got}, the reference {want}"
        )
    })
}

/// Every shape, layout and storage mix, stored and added to what the output
/// holds, against the reference on the values the kernel reads.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_matmuls_match_the_host_reference() {
    let _lock = gpu_lock::lock();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        let mixed = Epilogue {
            alpha: 0.5,
            beta: -1.25,
        };
        let mut wrong = Vec::new();
        for shape in SHAPES {
            for layout in [Layout::Plain, Layout::TransposedB, Layout::TransposedA] {
                for dtypes in MIXES {
                    for ep in [Epilogue::STORE, mixed] {
                        wrong.extend(check_case(&ctx, &engine, shape, layout, dtypes, ep));
                    }
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "immediates {}: {} cases wrong\n{}",
            engine.uses_immediates(),
            wrong.len(),
            wrong.join("\n")
        );
    }
}

/// Long sums of equal products whose exact value is a half, but which a sum
/// kept in f16 gets stuck far below: a 16-bit running sum stops growing once
/// the next term is half a unit of it.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn the_sum_of_an_f16_matmul_is_kept_in_f32() {
    let _lock = gpu_lock::lock();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        // Tiles, the thin kernel and the matvec, each with the products one
        // thread adds: all k in a tile, a sixteenth of them in the other two.
        for (m, k, n, chain) in [
            (65, 8192, 1, 8192),
            (3, 65_536, 40, 4096),
            (1, 65_536, 40, 4096),
        ] {
            let exact = k as f64 * 0.25;
            let mut stalled = f16::ZERO;
            for _ in 0..chain {
                stalled = f16::from_f32(stalled.to_f32() + 0.25);
            }
            // What the product would be if each thread kept its sum in f16
            // and the sums were then added exactly.
            let short = (k / chain) as f64 * stalled.to_f64();
            assert!(short < exact, "{m} x {k} x {n}: {short} for {exact}");
            let a = UnifiedTensor::from_f32_as_f16(&ctx, &vec![0.25; m * k], &[m, k]);
            let b = UnifiedTensor::from_f32_as_f16(&ctx, &vec![1.0; k * n], &[k, n]);
            let out = UnifiedTensor::zeros_f16(&ctx, &[m, n]);
            engine.matmul(&ctx, &a, &b, &out);
            assert_eq!(read(&ctx, &out), vec![exact; m * n], "{m} x {k} x {n}");
        }
    }
}

/// A sum past 65504 is stored as an infinity of its sign, and one at 65504
/// stays finite, in tiles, the thin kernel and the matvec.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn an_f16_product_past_the_largest_half_is_stored_as_infinity() {
    let _lock = gpu_lock::lock();
    // Every row of a is (2047, 1); column j of b is one of these pairs, so
    // every element of that column is 2047 * p + q.
    let columns: [(f32, f32, u16); 7] = [
        (32.0, 0.0, 0x7bff),   // 65504, the largest half
        (32.0, 1.0, 0x7c00),   // 65505
        (-32.0, -1.0, 0xfc00), // -65505
        (-32.0, 0.0, 0xfbff),  // -65504
        (64.0, 0.0, 0x7c00),   // 131008
        (-64.0, 0.0, 0xfc00),  // -131008
        (1.0, 0.0, 0x67ff),    // 2047
    ];
    let n = 70;
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        let want: Vec<u16> = (0..n).map(|j| columns[j % columns.len()].2).collect();
        for m in [1, 3, 65] {
            for [da, db] in [
                [DType::FP16, DType::FP16],
                [DType::FP16, DType::FP32],
                [DType::FP32, DType::FP16],
                [DType::FP32, DType::FP32],
            ] {
                let a: Vec<f32> = [2047.0, 1.0].repeat(m);
                let b: Vec<f32> = (0..n)
                    .map(|j| columns[j % columns.len()].0)
                    .chain((0..n).map(|j| columns[j % columns.len()].1))
                    .collect();
                let (a, _) = operand(&ctx, &a, &[m, 2], da);
                let (b, _) = operand(&ctx, &b, &[2, n], db);
                let out = UnifiedTensor::zeros_f16(&ctx, &[m, n]);
                engine.matmul(&ctx, &a, &b, &out);
                assert_eq!(
                    halves(&ctx, &out),
                    want.repeat(m),
                    "m {m} a {da:?} b {db:?} immediates {}",
                    engine.uses_immediates()
                );
            }
        }
    }
}
