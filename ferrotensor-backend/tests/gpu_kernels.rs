//! GPU-vs-CPU reference tests for every kernel in `ComputeEngine`.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_kernels -- --ignored --test-threads=1
//! ```
//!
//! All tests share one device (creating several wgpu devices concurrently is
//! unreliable on some drivers).

#![allow(clippy::unwrap_used)]

mod common;
#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use common::attention::{causal_rule, cpu_attention, cpu_attention_backward, cpu_attention_lse};
use ferrotensor_backend::{
    q4, q8, AdamParams, AttentionOptions, ComputeEngine, DType, Epilogue, MatmulPath,
    MemoryCategory, SkinnyTile, SmallMTile, UnifiedTensor, WgpuContext, COOP_MIN_ROWS,
    MASKED_CE_SKIP, SUM_SQUARES_CHUNK,
};
use gpu_lock::GpuLock;
use q4::Q4Group;
use std::io::Write as _;
use std::sync::OnceLock;

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

/// The shared GPU and the lock that keeps every other test of this binary
/// off it; hold the lock (`let (_lock, g) = gpu();`) for the whole test.
fn gpu() -> (GpuLock, &'static Gpu) {
    // Take the lock before the first test creates the device.
    let lock = gpu_lock::lock();
    static GPU: OnceLock<Gpu> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        // The f32 tolerances below are for the scalar attention kernels. The
        // matmul stays on the router's choice: cooperative matrices by default
        // on Vulkan NVIDIA, which `maybe_f16` and `coop_active` below allow for.
        engine.set_flash_coop(false);
        Gpu { ctx, engine }
    });
    (lock, gpu)
}

/// Deterministic pseudo-random values in [-1, 1).
fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn upload(data: &[f32], shape: &[usize]) -> UnifiedTensor {
    UnifiedTensor::new(&gpu().1.ctx, data, shape)
}

fn zeros(shape: &[usize]) -> UnifiedTensor {
    UnifiedTensor::zeros(&gpu().1.ctx, shape)
}

fn read(t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(&gpu().1.ctx)).unwrap()
}

#[track_caller]
fn assert_close(name: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        let tol = atol + rtol * w.abs();
        assert!(
            err <= tol && g.is_finite() == w.is_finite(),
            "{name}: index {i}: got {g}, want {w} (err {err}, tol {tol})"
        );
    }
}

// ---------------------------------------------------------------------------
// CPU references
// ---------------------------------------------------------------------------

fn cpu_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += av * b[p * n + j];
            }
        }
    }
    out
}

fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0; a.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = a[r * cols + c];
        }
    }
    t
}

fn cpu_softmax_rows(x: &[f32], len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(len) {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        out.extend(exps.iter().map(|e| e / sum));
    }
    out
}

fn cpu_rms_norm(x: &[f32], w: &[f32], len: usize, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(len) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / len as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        out.extend(row.iter().zip(w).map(|(v, w)| v * inv * w));
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// Matmul
// ---------------------------------------------------------------------------

const MATMUL_SHAPES: &[(usize, usize, usize)] = &[
    (1, 1, 1),
    (1, 7, 1),
    (3, 5, 7),
    (16, 16, 16),
    (17, 33, 9),
    (64, 64, 64),
    (65, 1, 130),
    (127, 129, 65),
    (1, 512, 300),
    (300, 512, 1),
    (256, 384, 128),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_matches_cpu() {
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in MATMUL_SHAPES.iter().enumerate() {
        let a = rand_vec(m * k, seed as u64);
        let b = rand_vec(k * n, 100 + seed as u64);
        let out = zeros(&[m, n]);
        g.engine
            .matmul(&g.ctx, &upload(&a, &[m, k]), &upload(&b, &[k, n]), &out);
        let want = cpu_matmul(&a, &b, m, k, n);
        assert_close(
            &format!("matmul {m}x{k}x{n}"),
            &read(&out),
            &want,
            1e-4,
            1e-4,
        );
    }
}

/// `x` rounded to f16 and back, as the `*_f16b` matmuls see it.
fn f16_round(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

/// `x` as the f16-weight matmuls see it: with the cooperative-matrix kernel
/// routed, `a` is converted to f16, so tests feed values f16 holds exactly.
fn maybe_f16(x: Vec<f32>) -> Vec<f32> {
    if gpu().1.engine.coop_matmul_active() {
        f16_round(&x)
    } else {
        x
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_with_f16_b_matches_cpu() {
    // Odd k * n exercises the padded last word; shapes off the 64x64 tile
    // exercise the edges.
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in MATMUL_SHAPES
        .iter()
        .chain(&[(3, 5, 7), (65, 33, 129)])
        .enumerate()
    {
        let a = maybe_f16(rand_vec(m * k, 300 + seed as u64));
        let b = rand_vec(k * n, 400 + seed as u64);
        let b_h = UnifiedTensor::from_f32_as_f16(&g.ctx, &b, &[k, n]);
        assert!(b_h.size_in_bytes() <= ((k * n * 2).div_ceil(4) * 4).max(4) as u64);
        let out = zeros(&[m, n]);
        g.engine
            .matmul_f16b(&g.ctx, &upload(&a, &[m, k]), &b_h, &out);
        let want = cpu_matmul(&a, &f16_round(&b), m, k, n);
        assert_close(
            &format!("matmul_f16b {m}x{k}x{n}"),
            &read(&out),
            &want,
            1e-4,
            1e-4,
        );

        let bt = transpose(&b, k, n); // [n, k]
        let bt_h = UnifiedTensor::from_f32_as_f16(&g.ctx, &bt, &[n, k]);
        let out = zeros(&[m, n]);
        g.engine
            .matmul_bt_f16b(&g.ctx, &upload(&a, &[m, k]), &bt_h, &out);
        assert_close(
            &format!("matmul_bt_f16b {m}x{k}x{n}"),
            &read(&out),
            &want,
            1e-4,
            1e-4,
        );
    }
}

/// Largest `|got - want|`.
fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max)
}

/// `w` through the 4-bit round trip on the host, as the `*_q4b` matmuls
/// see it.
fn q4_round(w: &[f32], k: usize, n: usize, group: Q4Group) -> Vec<f32> {
    q4::dequantize(&q4::quantize(w, k, n, group).unwrap(), k, n, group)
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_with_q4_b_matches_cpu() {
    // A frozen weight W[k, n] is used twice: forward `y = x W` (mode 0,
    // `matmul_q4b`) and the input gradient `dx = dy W^T` (mode 1,
    // `matmul_bt_q4b`, the same tensor). Both are compared with the same
    // product on the host-dequantised copy of W, never the original W.
    // k * n off a multiple of 64 exercises the padded last group; shapes
    // off the 64x64 tile exercise the edges; (2, 64, 3) has one group per
    // output column.
    let (_lock, g) = gpu();
    let (mut fwd_diff, mut bwd_diff, mut quant_err, mut quant_effect) = (0f32, 0f32, 0f32, 0f32);
    for (seed, &(m, k, n)) in MATMUL_SHAPES
        .iter()
        .chain(&[(3, 5, 7), (65, 33, 129), (2, 64, 3)])
        .enumerate()
    {
        let x = rand_vec(m * k, 500 + seed as u64);
        let w: Vec<f32> = rand_vec(k * n, 600 + seed as u64)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let w_q = UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[k, n], Q4Group::DEFAULT).unwrap();
        assert_eq!(w_q.dtype, DType::Q4);
        assert_eq!(w_q.shape, vec![k, n]);
        assert_eq!(
            w_q.size_in_bytes(),
            4 * q4::packed_words(k, n, Q4Group::DEFAULT) as u64
        );
        let w_dq = q4_round(&w, k, n, Q4Group::DEFAULT);
        quant_err = quant_err.max(max_abs_diff(&w_dq, &w));

        let coop_q4 = g.engine.coop_quant_active() && m >= 2 && k >= 16 && n >= 16;
        let (atol, rtol) = if coop_q4 { (2e-3, 2e-3) } else { (1e-4, 1e-4) };
        let y = zeros(&[m, n]);
        g.engine.matmul_q4b(&g.ctx, &upload(&x, &[m, k]), &w_q, &y);
        let want = cpu_matmul(&x, &w_dq, m, k, n);
        let got = read(&y);
        assert_close(&format!("matmul_q4b {m}x{k}x{n}"), &got, &want, atol, rtol);
        fwd_diff = fwd_diff.max(max_abs_diff(&got, &want));
        quant_effect = quant_effect.max(max_abs_diff(&got, &cpu_matmul(&x, &w, m, k, n)));

        let dy = rand_vec(m * n, 700 + seed as u64);
        let dx = zeros(&[m, k]);
        g.engine
            .matmul_bt_q4b(&g.ctx, &upload(&dy, &[m, n]), &w_q, &dx);
        let want = cpu_matmul(&dy, &transpose(&w_dq, k, n), m, n, k);
        let got = read(&dx);
        assert_close(
            &format!("matmul_bt_q4b {m}x{n}x{k}"),
            &got,
            &want,
            atol,
            rtol,
        );
        bwd_diff = bwd_diff.max(max_abs_diff(&got, &want));
    }
    let _ = writeln!(
        std::io::stderr(),
        "q4 matmul vs host-dequantised f32: forward x W max |diff| {fwd_diff:.3e}, \
         input gradient dy W^T max |diff| {bwd_diff:.3e} (tolerance 1e-4 + 1e-4 |want|); \
         weights in [-0.1, 0.1): max |W - dequant(quant(W))| {quant_err:.3e}, \
         max |x W_q - x W| {quant_effect:.3e} (quantisation effect, not asserted)"
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_with_q4_b_matches_cpu_for_every_group_size() {
    // Each size moves the scale words and the group boundaries, so a kernel
    // that ignored the size would fail every size but 64. Shapes with k a
    // multiple of every size, k off all of them, and k * n off the largest
    // group, in both modes.
    let (_lock, g) = gpu();
    for size in Q4Group::SIZES {
        let group = Q4Group::new(size).unwrap();
        for (seed, &(m, k, n)) in [
            (1, 1, 1),
            (3, 5, 7),
            (17, 128, 9),
            (65, 33, 129),
            (64, 256, 64),
        ]
        .iter()
        .enumerate()
        {
            let x = rand_vec(m * k, 1500 + seed as u64);
            let w: Vec<f32> = rand_vec(k * n, 1600 + seed as u64)
                .iter()
                .map(|v| v * 0.1)
                .collect();
            let w_q = UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[k, n], group).unwrap();
            assert_eq!(w_q.q4_group(), Some(group));
            assert_eq!(
                w_q.size_in_bytes(),
                4 * q4::packed_words(k, n, group) as u64
            );
            let w_dq = q4_round(&w, k, n, group);

            let coop_q4 = g.engine.coop_quant_active() && m >= 2 && k >= 16 && n >= 16;
            let (atol, rtol) = if coop_q4 { (2e-3, 2e-3) } else { (1e-4, 1e-4) };
            let y = zeros(&[m, n]);
            g.engine.matmul_q4b(&g.ctx, &upload(&x, &[m, k]), &w_q, &y);
            assert_close(
                &format!("matmul_q4b G={size} {m}x{k}x{n}"),
                &read(&y),
                &cpu_matmul(&x, &w_dq, m, k, n),
                atol,
                rtol,
            );

            let dy = rand_vec(m * n, 1700 + seed as u64);
            let dx = zeros(&[m, k]);
            g.engine
                .matmul_bt_q4b(&g.ctx, &upload(&dy, &[m, n]), &w_q, &dx);
            assert_close(
                &format!("matmul_bt_q4b G={size} {m}x{n}x{k}"),
                &read(&dx),
                &cpu_matmul(&dy, &transpose(&w_dq, k, n), m, n, k),
                atol,
                rtol,
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q4_weights_take_four_and_a_half_bits_each() {
    // 4-bit codes plus one 32-bit scale/min word per 64 weights, counted by
    // the memory tracker under the current category, apart from f16.
    let (_lock, g) = gpu();
    let (k, n) = (2048, 2048);
    let w = rand_vec(k * n, 800);
    let before = *g
        .ctx
        .memory()
        .current()
        .category(MemoryCategory::BaseWeights);
    let w_q = {
        let _tag = g.ctx.memory().scope(MemoryCategory::BaseWeights);
        UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[k, n], Q4Group::DEFAULT).unwrap()
    };
    let bytes = (k * n / 2 + 4 * (k * n / 64)) as u64;
    assert_eq!(bytes, 2_359_296);
    assert_eq!(w_q.size_in_bytes(), bytes);
    assert_eq!(w_q.memory_category(), MemoryCategory::BaseWeights);
    let after = *g
        .ctx
        .memory()
        .current()
        .category(MemoryCategory::BaseWeights);
    assert_eq!(after.allocated_bytes - before.allocated_bytes, bytes);
    assert_eq!(after.logical_bytes - before.logical_bytes, bytes);
    assert_eq!(after.q4_bytes - before.q4_bytes, bytes);
    assert_eq!(after.f16_bytes, before.f16_bytes);
    drop(w_q);
    let freed = *g
        .ctx
        .memory()
        .current()
        .category(MemoryCategory::BaseWeights);
    assert_eq!(freed.q4_bytes, before.q4_bytes);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn fast_q4_matvec_matches_the_f64_reference_of_the_decoded_weights() {
    // Every variant of the fast 4-bit matvec against an f64 product with the
    // host-decoded weights, for every group size it takes that divides K. The
    // shapes cover one group per column (64, 3 and 256, 3), a K that is not a
    // whole step of the widest variant (1088, 2112, 6656), an N that is not a
    // multiple of the columns of a workgroup, and the model's projections.
    let (_lock, g) = gpu();
    let subgroup_options: &[bool] = if g.engine.q4_fast_subgroups(&g.ctx) {
        &[false, true]
    } else {
        &[false]
    };
    let (mut worst, mut routed) = (0f64, 0f64);
    for (seed, &(k, n)) in [
        (64, 3),
        (256, 3),
        (128, 33),
        (1088, 37),
        (2112, 130),
        (2048, 512),
        (512, 2048),
        (8192, 100),
        (6656, 130),
        (2048, 8192),
    ]
    .iter()
    .enumerate()
    {
        let x = rand_vec(k, 800 + seed as u64);
        let w: Vec<f32> = rand_vec(k * n, 900 + seed as u64)
            .iter()
            .map(|v| v * 0.1 + 0.03)
            .collect();
        let xt = upload(&x, &[1, k]);
        for size in [32usize, 64, 128, 256] {
            if !k.is_multiple_of(size) {
                continue;
            }
            let group = Q4Group::new(size).unwrap();
            let words = q4::quantize(&w, k, n, group).unwrap();
            let w_dq = q4::dequantize(&words, k, n, group);
            let w_q = UnifiedTensor::from_q4_words(&g.ctx, &words, [k, n], group).unwrap();
            let want: Vec<f64> = (0..n)
                .map(|c| {
                    (0..k)
                        .map(|i| f64::from(x[i]) * f64::from(w_dq[i * n + c]))
                        .sum()
                })
                .collect();
            // The variant the router picks.
            let y = zeros(&[1, n]);
            g.engine.matmul_q4b(&g.ctx, &xt, &w_q, &y);
            for (c, (&gv, &wv)) in read(&y).iter().zip(&want).enumerate() {
                let err = (f64::from(gv) - wv).abs();
                routed = routed.max(err);
                assert!(
                    err <= 1e-4 + 1e-4 * wv.abs(),
                    "routed {k}x{n} column {c}: got {gv}, want {wv}"
                );
            }
            for &subgroup in subgroup_options {
                for (rows, simdgroups, blocks) in [
                    (4, 2, 1),
                    (4, 2, 2),
                    (8, 2, 1),
                    (2, 4, 1),
                    (1, 1, 1),
                    (4, 4, 4),
                ] {
                    let config = ferrotensor_backend::Q4FastConfig {
                        rows,
                        simdgroups,
                        blocks,
                        subgroup,
                        group: size as u32,
                    };
                    let y = zeros(&[1, n]);
                    g.engine
                        .matvec_q4_fast_with(&g.ctx, config, (k as u32, n as u32), [&xt, &w_q, &y])
                        .unwrap();
                    let got = read(&y);
                    for (c, (&gv, &wv)) in got.iter().zip(&want).enumerate() {
                        assert!(gv.is_finite(), "{config:?} {k}x{n} column {c}: got {gv}");
                        let err = (f64::from(gv) - wv).abs();
                        worst = worst.max(err);
                        assert!(
                            err <= 1e-4 + 1e-4 * wv.abs(),
                            "{config:?} {k}x{n} column {c}: got {gv}, want {wv}"
                        );
                    }
                }
            }
        }
    }
    eprintln!(
        "fast q4 matvec vs f64 reference of the decoded weights: max |diff| {worst:.3e}, routed {routed:.3e} (tolerance 1e-4 + 1e-4 |want|)"
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn few_row_q4_products_match_the_f64_reference_and_the_one_row_kernel() {
    // `matmul_q4b` of 2 to 20 rows against the exact f64 product with the
    // host-decoded weights (or the exact f64 product of the f16-rounded operands
    // when `FERROTENSOR_COOP_QUANT=1` routes to cooperative decoding tiles), and
    // on an Apple GPU row by row against the one-row kernel, which adds the same
    // sums in the same order: the two differ by the rounding of the compiler's
    // fused multiply-adds only.
    let (_lock, g) = gpu();
    let info = g.ctx.adapter.get_info();
    let apple = info.name.starts_with("Apple");
    // For Q4Group::DEFAULT (64), Apple keeps the few-row matvec up to 16 rows;
    // NVIDIA routes the fast matvec only for group 256, so group 64 enters coop
    // from 2 rows whenever `FERROTENSOR_COOP_QUANT=1` is set.
    let coop_from = if apple { 17 } else { 2 };
    let mut worst = 0f64;
    for (seed, &(k, n)) in [(64, 3), (1088, 37), (2048, 512), (512, 2048), (2048, 8192)]
        .iter()
        .enumerate()
    {
        let w: Vec<f32> = rand_vec(k * n, 1900 + seed as u64)
            .iter()
            .map(|v| v * 0.1 + 0.03)
            .collect();
        let words = q4::quantize(&w, k, n, Q4Group::DEFAULT).unwrap();
        let w_dq = q4::dequantize(&words, k, n, Q4Group::DEFAULT);
        let w_q = UnifiedTensor::from_q4_words(&g.ctx, &words, [k, n], Q4Group::DEFAULT).unwrap();
        for m in [2usize, 3, 4, 5, 8, 9, 16, 17, 20] {
            let coop_q4 = g.engine.coop_quant_active() && m >= coop_from && k >= 16 && n >= 16;
            let tol = 1e-4;
            let x = rand_vec(m * k, 2000 + (seed * 31 + m) as u64);
            let xt = upload(&x, &[m, k]);
            let y = zeros(&[m, n]);
            g.engine.matmul_q4b(&g.ctx, &xt, &w_q, &y);
            let got = read(&y);
            for r in 0..m {
                let xr = upload(&x[r * k..(r + 1) * k], &[1, k]);
                let yr = zeros(&[1, n]);
                g.engine.matmul_q4b(&g.ctx, &xr, &w_q, &yr);
                let one = read(&yr);
                for c in 0..n {
                    let want: f64 = if coop_q4 {
                        (0..k)
                            .map(|i| {
                                f64::from(half::f16::from_f32(x[r * k + i]).to_f32())
                                    * f64::from(half::f16::from_f32(w_dq[i * n + c]).to_f32())
                            })
                            .sum()
                    } else {
                        (0..k)
                            .map(|i| f64::from(x[r * k + i]) * f64::from(w_dq[i * n + c]))
                            .sum()
                    };
                    let gv = got[r * n + c];
                    assert!(
                        gv.is_finite(),
                        "{m}x{k}x{n} row {r} column {c}: non-finite output {gv}"
                    );
                    let err = (f64::from(gv) - want).abs();
                    worst = worst.max(err);
                    assert!(
                        err <= tol + tol * want.abs(),
                        "{m}x{k}x{n} row {r} column {c}: got {gv}, want {want}"
                    );
                    if apple && k % 64 == 0 && !coop_q4 {
                        let diff = (gv - one[c]).abs();
                        assert!(
                            diff <= 1e-5 + 1e-5 * one[c].abs(),
                            "{m}x{k}x{n} row {r} column {c}: {gv} against the one-row kernel's {}",
                            one[c]
                        );
                    }
                }
            }
        }
    }
    eprintln!("few-row q4 products vs f64 reference: max |diff| {worst:.3e}");
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn few_row_q4_group256_matches_f64_reference() {
    let (_lock, g) = gpu();
    let group = Q4Group::new(256).unwrap();
    let mut worst = 0f64;
    for (seed, &(k, n)) in [(256, 3), (512, 37), (1024, 512), (2048, 256)]
        .iter()
        .enumerate()
    {
        let w: Vec<f32> = rand_vec(k * n, 2400 + seed as u64)
            .iter()
            .map(|v| v * 0.1 + 0.03)
            .collect();
        let words = q4::quantize(&w, k, n, group).unwrap();
        let w_dq = q4::dequantize(&words, k, n, group);
        let w_q = UnifiedTensor::from_q4_words(&g.ctx, &words, [k, n], group).unwrap();
        for m in [2usize, 3, 4, 5, 8, 9, 12, 16] {
            let x = rand_vec(m * k, 2500 + (seed * 31 + m) as u64);
            let xt = upload(&x, &[m, k]);
            let y = zeros(&[m, n]);
            g.engine
                .matvec_q4_rows_into(&g.ctx, (m as u32, k as u32, n as u32), [&xt, &w_q, &y])
                .unwrap();
            let got = read(&y);
            let tol = 1e-4;
            for r in 0..m {
                for c in 0..n {
                    let want: f64 = (0..k)
                        .map(|i| f64::from(x[r * k + i]) * f64::from(w_dq[i * n + c]))
                        .sum();
                    let gv = got[r * n + c];
                    assert!(
                        gv.is_finite(),
                        "g256 {m}x{k}x{n} row {r} col {c}: non-finite {gv}"
                    );
                    let err = (f64::from(gv) - want).abs();
                    worst = worst.max(err);
                    assert!(
                        err <= tol + tol * want.abs(),
                        "g256 {m}x{k}x{n} row {r} col {c}: got {gv}, want {want}"
                    );
                }
            }
        }
    }
    eprintln!("few-row q4 group-256 vs f64 reference: max |diff| {worst:.3e}");

    // Direct matvec_q4_fast_with refuses invalid configs (blocks=0, rows=0, rows=64 without subgroups).
    let w = rand_vec(256 * 64, 2600);
    let words = q4::quantize(&w, 256, 64, group).unwrap();
    let w_q = UnifiedTensor::from_q4_words(&g.ctx, &words, [256, 64], group).unwrap();
    let x = upload(&rand_vec(256, 2601), &[1, 256]);
    let y = zeros(&[1, 64]);
    let base = ferrotensor_backend::Q4FastConfig {
        rows: 4,
        simdgroups: 1,
        blocks: 1,
        subgroup: false,
        group: 256,
    };
    assert!(g
        .engine
        .matvec_q4_fast_with(
            &g.ctx,
            ferrotensor_backend::Q4FastConfig { blocks: 0, ..base },
            (256, 64),
            [&x, &w_q, &y]
        )
        .is_err());
    assert!(g
        .engine
        .matvec_q4_fast_with(
            &g.ctx,
            ferrotensor_backend::Q4FastConfig { rows: 0, ..base },
            (256, 64),
            [&x, &w_q, &y]
        )
        .is_err());
    assert!(g
        .engine
        .matvec_q4_fast_with(
            &g.ctx,
            ferrotensor_backend::Q4FastConfig {
                rows: 64,
                subgroup: false,
                ..base
            },
            (256, 64),
            [&x, &w_q, &y]
        )
        .is_err());
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q4_upload_rejects_non_finite_weights() {
    let (_lock, g) = gpu();
    let live = g.ctx.memory().live_bytes();
    let err = UnifiedTensor::from_f32_as_q4(
        &g.ctx,
        &[0.0, f32::NAN, 1.0, 2.0],
        &[2, 2],
        Q4Group::DEFAULT,
    )
    .unwrap_err();
    assert!(
        matches!(err, q4::Q4Error::NonFinite { row: 0, col: 1, .. }),
        "{err:?}"
    );
    assert_eq!(g.ctx.memory().live_bytes(), live, "nothing was uploaded");
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_bt_matches_cpu() {
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in MATMUL_SHAPES.iter().enumerate() {
        let a = rand_vec(m * k, seed as u64);
        let b = rand_vec(k * n, 200 + seed as u64);
        let bt = transpose(&b, k, n); // [n, k]
        let out = zeros(&[m, n]);
        g.engine
            .matmul_bt(&g.ctx, &upload(&a, &[m, k]), &upload(&bt, &[n, k]), &out);
        let want = cpu_matmul(&a, &b, m, k, n);
        assert_close(
            &format!("matmul_bt {m}x{k}x{n}"),
            &read(&out),
            &want,
            1e-4,
            1e-4,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_at_matches_cpu() {
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in MATMUL_SHAPES.iter().enumerate() {
        let a = rand_vec(m * k, seed as u64);
        let b = rand_vec(k * n, 300 + seed as u64);
        let at = transpose(&a, m, k); // [k, m]
        let out = zeros(&[m, n]);
        g.engine
            .matmul_at(&g.ctx, &upload(&at, &[k, m]), &upload(&b, &[k, n]), &out);
        let want = cpu_matmul(&a, &b, m, k, n);
        assert_close(
            &format!("matmul_at {m}x{k}x{n}"),
            &read(&out),
            &want,
            1e-4,
            1e-4,
        );
    }
}

/// `(m, k, n)` of products with a short output side, which run the thin
/// kernel: M of 2, 3, 63 and 64 against wide N; K of 1 and off the 32 a
/// workgroup steps by; N of 1 and wider than a vocabulary block; the LoRA
/// shapes of rank 8 and rank 1 (`x @ A` with 8 or 1 columns, `(x A) @ B`
/// with K of 8 or 1, `dB` with 8 rows).
const THIN_SHAPES: &[(usize, usize, usize)] = &[
    (2, 37, 1),
    (3, 1000, 5000),
    (2, 2049, 7),
    (63, 33, 129),
    (64, 576, 192),
    (200, 576, 8),
    (40, 8, 576),
    (300, 64, 1),
    (40, 1, 576),
    (8, 63, 2048),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn thin_matmul_matches_cpu_in_every_layout() {
    // f32 in all three layouts, and f16 `b` forward and transposed. With f32
    // the short side may be N (the kernel then runs on the transposed
    // product); f16 `b` with few columns takes the tile kernel.
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in THIN_SHAPES.iter().enumerate() {
        let a = maybe_f16(rand_vec(m * k, 3000 + seed as u64));
        let b: Vec<f32> = rand_vec(k * n, 3100 + seed as u64)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let check = |name: &str, out: &UnifiedTensor, b_seen: &[f32]| {
            assert_close(
                &format!("{name} {m}x{k}x{n}"),
                &read(out),
                &cpu_matmul(&a, b_seen, m, k, n),
                1e-4,
                1e-4,
            );
        };
        let (bt, at) = (transpose(&b, k, n), transpose(&a, m, k));
        let a_up = upload(&a, &[m, k]);

        let out = zeros(&[m, n]);
        g.engine.matmul(&g.ctx, &a_up, &upload(&b, &[k, n]), &out);
        check("matmul", &out, &b);
        let out = zeros(&[m, n]);
        g.engine
            .matmul_bt(&g.ctx, &a_up, &upload(&bt, &[n, k]), &out);
        check("matmul_bt", &out, &b);
        let out = zeros(&[m, n]);
        g.engine
            .matmul_at(&g.ctx, &upload(&at, &[k, m]), &upload(&b, &[k, n]), &out);
        check("matmul_at", &out, &b);

        let b_h = UnifiedTensor::from_f32_as_f16(&g.ctx, &b, &[k, n]);
        let out = zeros(&[m, n]);
        g.engine.matmul_f16b(&g.ctx, &a_up, &b_h, &out);
        check("matmul_f16b", &out, &f16_round(&b));
        let bt_h = UnifiedTensor::from_f32_as_f16(&g.ctx, &bt, &[n, k]);
        let out = zeros(&[m, n]);
        g.engine.matmul_bt_f16b(&g.ctx, &a_up, &bt_h, &out);
        check("matmul_bt_f16b", &out, &f16_round(&b));
    }
}

/// `(m, k, n)` for the skinny kernel: the LoRA `x @ A` of rank 8 at 256 and
/// 2048 rows and at the 1.7B MLP's K of 8192, then M, K and N off every
/// tile's multiple, one column, and the widest N it takes.
const SKINNY_SHAPES: &[(usize, usize, usize)] = &[
    (256, 576, 8),
    (2048, 576, 8),
    (256, 8192, 8),
    (200, 40, 8),
    (77, 37, 5),
    (300, 64, 1),
    (130, 1000, 64),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn every_skinny_tile_matches_cpu_in_both_layouts() {
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in SKINNY_SHAPES.iter().enumerate() {
        let a = rand_vec(m * k, 3400 + seed as u64);
        let b: Vec<f32> = rand_vec(k * n, 3500 + seed as u64)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let old = rand_vec(m * n, 3600 + seed as u64);
        let product = cpu_matmul(&a, &b, m, k, n);
        let a_up = upload(&a, &[m, k]);
        let layouts = [
            (false, upload(&b, &[k, n])),
            (true, upload(&transpose(&b, k, n), &[n, k])),
        ];
        for (transposed_b, b_up) in &layouts {
            for tile in SkinnyTile::ALL {
                for (alpha, beta) in [(1.0f32, 0.0f32), (-0.5, 1.0)] {
                    let out = upload(&old, &[m, n]);
                    let ep = Epilogue { alpha, beta };
                    let tensors = [&a_up, b_up, &out];
                    let ran =
                        g.engine
                            .matmul_skinny_into(&g.ctx, *transposed_b, tensors, Some(tile), ep);
                    assert_eq!(ran, Ok(tile));
                    let want: Vec<f32> = product
                        .iter()
                        .zip(&old)
                        .map(|(&p, &o)| alpha * p + beta * o)
                        .collect();
                    // Names the tile, shape, layout, alpha and beta.
                    let name = format!("{tile:?} {m}x{k}x{n} {transposed_b} {alpha} {beta}");
                    assert_close(&name, &read(&out), &want, 1e-4, 1e-4);
                }
            }
        }
    }
}

/// `(m, k, n)` of products whose `b` is stored along k: `a @ b^T` in f32 and
/// f16, and `x @ W` with 4-bit `W`. K is off the 16 the tile kernel stages
/// at a time and N off its 64 columns. M and N above 64 (for f16 and 4-bit
/// `b`, M above 64 alone) take the 64x64-tile kernel; (37, 70, 45) and
/// (1, 33, 17) take the thin and matrix-vector kernels, checked against the
/// same reference.
const ALONG_K_SHAPES: &[(usize, usize, usize)] = &[
    (66, 2048, 96),
    (67, 70, 65),
    (129, 33, 17),
    (65, 1, 130),
    (100, 31, 191),
    (37, 70, 45),
    (1, 33, 17),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_with_b_along_k_matches_cpu_at_odd_shapes() {
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in ALONG_K_SHAPES.iter().enumerate() {
        let a = maybe_f16(rand_vec(m * k, 3200 + seed as u64));
        // Weight-sized values keep the k = 2048 sums near 1, so the
        // tolerance below measures the kernel, not f32 rounding.
        let b: Vec<f32> = rand_vec(k * n, 3300 + seed as u64)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let check = |name: &str, out: &UnifiedTensor, b_seen: &[f32]| {
            assert_close(
                &format!("{name} {m}x{k}x{n}"),
                &read(out),
                &cpu_matmul(&a, b_seen, m, k, n),
                1e-4,
                1e-4,
            );
        };
        let bt = transpose(&b, k, n); // [n, k]
        let a_up = upload(&a, &[m, k]);

        let out = zeros(&[m, n]);
        g.engine
            .matmul_bt(&g.ctx, &a_up, &upload(&bt, &[n, k]), &out);
        check("matmul_bt", &out, &b);

        let bt_h = UnifiedTensor::from_f32_as_f16(&g.ctx, &bt, &[n, k]);
        let out = zeros(&[m, n]);
        g.engine.matmul_bt_f16b(&g.ctx, &a_up, &bt_h, &out);
        check("matmul_bt_f16b", &out, &f16_round(&b));

        // The 4-bit format stores W[k, n] in [n, k] order, so the forward
        // product is the one that reads it along k.
        let w_q = UnifiedTensor::from_f32_as_q4(&g.ctx, &b, &[k, n], Q4Group::DEFAULT).unwrap();
        let out = zeros(&[m, n]);
        g.engine.matmul_q4b(&g.ctx, &a_up, &w_q, &out);
        let q4_dq = q4_round(&b, k, n, Q4Group::DEFAULT);
        if g.engine.coop_quant_active() && m >= 2 && k >= 16 && n >= 16 {
            assert_close(
                &format!("matmul_q4b {m}x{k}x{n}"),
                &read(&out),
                &cpu_matmul(&a, &q4_dq, m, k, n),
                2e-3,
                2e-3,
            );
        } else {
            check("matmul_q4b", &out, &q4_dq);
        }
    }
}

/// `(m, k, n)` of products the small-M kernel takes: M of one and of two row
/// blocks, K and N off the 64 columns and 16 or 32 of K a workgroup steps by.
const SMALL_M_SHAPES: &[(usize, usize, usize)] = &[
    (17, 259, 300),
    (37, 1000, 257),
    (64, 512, 256),
    (100, 333, 321),
    (130, 289, 263),
    (256, 260, 512),
];

/// `b` of a small-M test as `[K, N]` and as `[N, K]`, in f32 and in f16, with
/// the reference product for f32 and for f16 `b`.
struct SmallMWeights {
    weights: Vec<(&'static str, bool, UnifiedTensor)>,
    want: Vec<f32>,
    want_h: Vec<f32>,
}

impl SmallMWeights {
    fn new(a: &[f32], (m, k, n): (usize, usize, usize), seed: u64) -> Self {
        let (_lock, g) = gpu();
        let b: Vec<f32> = rand_vec(k * n, seed).iter().map(|v| v * 0.1).collect();
        let bt = transpose(&b, k, n);
        Self {
            weights: vec![
                ("f32 a@b", false, upload(&b, &[k, n])),
                ("f32 a@bT", true, upload(&bt, &[n, k])),
                (
                    "f16 a@b",
                    false,
                    UnifiedTensor::from_f32_as_f16(&g.ctx, &b, &[k, n]),
                ),
                (
                    "f16 a@bT",
                    true,
                    UnifiedTensor::from_f32_as_f16(&g.ctx, &bt, &[n, k]),
                ),
            ],
            want: cpu_matmul(a, &b, m, k, n),
            want_h: cpu_matmul(a, &f16_round(&b), m, k, n),
        }
    }

    fn want(&self, b: &UnifiedTensor) -> &[f32] {
        if b.dtype == DType::FP16 {
            &self.want_h
        } else {
            &self.want
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn small_m_matmul_matches_cpu_for_every_split() {
    // Both layouts, f32 and f16 b, the split the heuristic picks and 1, 2, 3
    // and 7 slices of K.
    let (_lock, g) = gpu();
    for (seed, &(m, k, n)) in SMALL_M_SHAPES.iter().enumerate() {
        let a = rand_vec(m * k, 5000 + seed as u64);
        let a_up = upload(&a, &[m, k]);
        let w = SmallMWeights::new(&a, (m, k, n), 5100 + seed as u64);
        for (name, transposed_b, b) in &w.weights {
            for split in [None, Some(1), Some(2), Some(3), Some(7)] {
                let out = zeros(&[m, n]);
                let launch = g
                    .engine
                    .matmul_with_path(
                        &g.ctx,
                        *transposed_b,
                        &a_up,
                        b,
                        &out,
                        MatmulPath::SmallM { tile: None, split },
                    )
                    .unwrap()
                    .unwrap();
                // K of 256 or more is at least 8 steps, so 2 slices of whole
                // steps always cover it; 3 and 7 may round down.
                match split {
                    Some(1) => assert_eq!(launch.split, 1),
                    Some(2) => assert_eq!(launch.split, 2),
                    Some(s) => assert!((1..=s).contains(&launch.split), "{launch:?}"),
                    None => assert!(launch.split >= 1),
                }
                assert_close(
                    &format!("small_m {name} {m}x{k}x{n} {launch:?}"),
                    &read(&out),
                    w.want(b),
                    1e-4,
                    1e-4,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn small_m_matmul_matches_cpu_with_odd_tiles() {
    // Two threads along M with K steps of 32; 5 threads along M by 8 along
    // N with 8 columns each, whose 40 threads leave the last round of staged
    // values short; and one thread. All fit in 16 KiB of workgroup memory.
    let (_lock, g) = gpu();
    let tiles = [
        SmallMTile {
            tm: 4,
            tn: 4,
            tx: 8,
            ty: 2,
            bk: 32,
        },
        SmallMTile {
            tm: 3,
            tn: 8,
            tx: 8,
            ty: 5,
            bk: 16,
        },
        SmallMTile {
            tm: 1,
            tn: 4,
            tx: 1,
            ty: 1,
            bk: 4,
        },
    ];
    for (seed, &(m, k, n)) in [(17, 259, 300), (130, 289, 263)].iter().enumerate() {
        let a = rand_vec(m * k, 5200 + seed as u64);
        let a_up = upload(&a, &[m, k]);
        let w = SmallMWeights::new(&a, (m, k, n), 5300 + seed as u64);
        for (name, transposed_b, b) in &w.weights {
            for tile in tiles {
                for split in [Some(1), Some(3)] {
                    let out = zeros(&[m, n]);
                    let path = MatmulPath::SmallM {
                        tile: Some(tile),
                        split,
                    };
                    let launch = g
                        .engine
                        .matmul_with_path(&g.ctx, *transposed_b, &a_up, b, &out, path)
                        .unwrap()
                        .unwrap();
                    assert_eq!(launch.tile, tile);
                    assert_close(
                        &format!("small_m {name} {m}x{k}x{n} {launch:?}"),
                        &read(&out),
                        w.want(b),
                        1e-4,
                        1e-4,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn small_m_matmul_is_deterministic() {
    // The split's partial sums are added in a fixed order, so two runs give
    // the same bits.
    let (_lock, g) = gpu();
    let (m, k, n) = (130, 1000, 263);
    let a = rand_vec(m * k, 5400);
    let a_up = upload(&a, &[m, k]);
    let w = SmallMWeights::new(&a, (m, k, n), 5401);
    for (name, transposed_b, b) in &w.weights {
        for split in [Some(1), Some(5)] {
            let path = MatmulPath::SmallM { tile: None, split };
            let run = || {
                let out = zeros(&[m, n]);
                g.engine
                    .matmul_with_path(&g.ctx, *transposed_b, &a_up, b, &out, path)
                    .unwrap();
                read(&out).iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
            };
            assert_eq!(run(), run(), "small_m {name} split {split:?}");
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_routes_few_rows_against_wide_weights_to_small_m() {
    let (_lock, g) = gpu();
    let route = |(m, k, n): (usize, usize, usize), transposed_b: bool, dtype: DType| {
        let a = upload(&rand_vec(m * k, 5500), &[m, k]);
        let shape = if transposed_b { [n, k] } else { [k, n] };
        let data = rand_vec(k * n, 5501);
        let b = match dtype {
            DType::FP16 => UnifiedTensor::from_f32_as_f16(&g.ctx, &data, &shape),
            _ => upload(&data, &shape),
        };
        let out = zeros(&[m, n]);
        g.engine
            .matmul_with_path(&g.ctx, transposed_b, &a, &b, &out, MatmulPath::Auto)
            .unwrap()
            .map(|launch| launch.tile)
    };
    // 64 rows: 8 threads along M with 8 rows each, 16 along N with 4
    // columns each. K steps of 32 need 36 KiB of workgroup memory (NVIDIA's
    // Vulkan driver has 48), steps of 16 need 20 KiB (Metal and software
    // Vulkan have 32); the router takes no smaller step, so with 16 KiB
    // (DX12 on WARP) the previous kernels run.
    let bytes = g.ctx.device.limits().max_compute_workgroup_storage_size;
    // With the cooperative-matrix kernel routed, f16 weights with 64 or more rows go there first.
    let coop = g.engine.coop_matmul_active();
    let tile = |bk| SmallMTile {
        tm: 8,
        tn: 4,
        tx: 16,
        ty: 8,
        bk,
    };
    // On Metal the router leaves f16 and f32 products to the tile kernels.
    let metal = g.ctx.adapter.get_info().backend == wgpu::Backend::Metal;
    let want = if metal {
        None
    } else if bytes >= 36 * 1024 {
        Some(tile(32))
    } else if bytes >= 20 * 1024 {
        Some(tile(16))
    } else {
        None
    };
    assert_eq!(route((64, 512, 256), true, DType::FP32), want, "{bytes} B");
    assert_eq!(
        route((64, 512, 256), false, DType::FP16),
        if coop { None } else { want },
        "{bytes} B"
    );
    // 160 rows: two row blocks of 80, with K steps of 16 in 22.5 KiB.
    assert_eq!(
        route((160, 256, 300), true, DType::FP16).map(SmallMTile::bm),
        (bytes >= 23_040 && !coop && !metal).then_some(80),
        "{bytes} B"
    );
    // Too narrow, too shallow, too few or too many rows: the previous kernels.
    assert_eq!(route((64, 512, 192), true, DType::FP32), None);
    assert_eq!(route((64, 192, 512), false, DType::FP32), None);
    assert_eq!(route((15, 512, 512), true, DType::FP32), None);
    assert_eq!(route((257, 512, 512), true, DType::FP32), None);
    assert_eq!(route((64, 2048, 8), true, DType::FP32), None);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn small_m_matmul_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let (m, k, n) = (64, 256, 256);
    let a = upload(&rand_vec(m * k, 5600), &[m, k]);
    let data = rand_vec(k * n, 5601);
    let out = zeros(&[m, n]);
    let small_m = |tile| MatmulPath::SmallM { tile, split: None };
    // A 4-bit weight.
    let b_q4 = UnifiedTensor::from_f32_as_q4(&g.ctx, &data, &[k, n], Q4Group::DEFAULT).unwrap();
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &a, &b_q4, &out, small_m(None))
        .is_err());
    let b = upload(&data, &[k, n]);
    // Columns per thread not a multiple of 4, and more threads than a
    // workgroup can have.
    for tile in [
        SmallMTile {
            tm: 8,
            tn: 6,
            tx: 16,
            ty: 8,
            bk: 32,
        },
        SmallMTile {
            tm: 1,
            tn: 4,
            tx: 64,
            ty: 64,
            bk: 4,
        },
    ] {
        assert!(g
            .engine
            .matmul_with_path(&g.ctx, false, &a, &b, &out, small_m(Some(tile)))
            .is_err());
    }
    // Shapes that do not match.
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, true, &a, &b, &zeros(&[m, n + 1]), small_m(None))
        .is_err());
}

/// Linear projections of the SmolLM2 models as (name, input width, output
/// width): the shapes a fine-tune sends through the small-M kernel in a
/// micro-batch of one padded sequence. 135M and 1.7B are controls for 360M.
const SMOLLM2_PROJECTIONS: &[(&str, usize, usize)] = &[
    ("135M q/o", 576, 576),
    ("135M k/v", 576, 192),
    ("135M fused qkv", 576, 960),
    ("135M gate/up", 576, 1536),
    ("135M down", 1536, 576),
    ("135M lm_head", 576, 49152),
    ("360M q/o", 960, 960),
    ("360M k/v", 960, 320),
    ("360M fused qkv", 960, 1600),
    ("360M gate/up", 960, 2560),
    ("360M down", 2560, 960),
    ("360M lm_head", 960, 49152),
    ("1.7B q/k/v/o", 2048, 2048),
    ("1.7B gate/up", 2048, 8192),
    ("1.7B down", 8192, 2048),
];

/// Row counts of the micro-batches under test: one token, a decode batch,
/// the router's lower bound, and the rows around one 32-row padding step.
const SMOLLM2_ROWS: &[usize] = &[1, 8, 16, 31, 32, 48, 63];

/// `a[M, K] @ b` in f64 for `b` stored `[N, K]` (`transposed_b`) or `[K, N]`.
fn f64_matmul(
    a: &[f32],
    b: &[f32],
    (m, k, n): (usize, usize, usize),
    transposed_b: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f64; m * n];
    for (a_row, out_row) in a.chunks(k).zip(out.chunks_mut(n)) {
        if transposed_b {
            for (o, b_row) in out_row.iter_mut().zip(b.chunks(k)) {
                *o = a_row
                    .iter()
                    .zip(b_row)
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum();
            }
        } else {
            for (&x, b_row) in a_row.iter().zip(b.chunks(n)) {
                for (o, &y) in out_row.iter_mut().zip(b_row) {
                    *o += f64::from(x) * f64::from(y);
                }
            }
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn small_m_matmul_matches_f64_at_smollm2_shapes() {
    // One weight W[out, in] gives both products of a linear layer: the
    // forward a[M, in] @ W^T (b stored [N, K]) and the input gradient
    // dy[M, out] @ W (b stored [K, N]). Each runs on the default tile with
    // the heuristic's split, with no split, with 7 slices of K (what an A10G
    // picks for 360M's 960-deep k/v products), and as the router sends it.
    // The reference is f64 on the f16-rounded weight, and the tolerance of
    // 1e-3 + 1e-4 * |want| is far above f32 summation noise (about 1e-5 at
    // K = 8192) and far below the 0.03 a single wrong product would move
    // an output by.
    let (_lock, g) = gpu();
    let paths = [
        MatmulPath::SmallM {
            tile: None,
            split: None,
        },
        MatmulPath::SmallM {
            tile: None,
            split: Some(1),
        },
        MatmulPath::SmallM {
            tile: None,
            split: Some(7),
        },
        MatmulPath::Auto,
    ];
    for (shape_seed, &(name, d_in, d_out)) in SMOLLM2_PROJECTIONS.iter().enumerate() {
        let shape_seed = shape_seed as u64;
        let w: Vec<f32> = rand_vec(d_in * d_out, 7000 + shape_seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let mut weights = vec![(
            "f16",
            UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[d_out, d_in]),
            f16_round(&w),
        )];
        if d_in * d_out <= 4_000_000 {
            weights.push(("f32", upload(&w, &[d_out, d_in]), w.clone()));
        }
        for &m in SMOLLM2_ROWS {
            for (product, transposed_b, k, n) in
                [("a@bT", true, d_in, d_out), ("a@b", false, d_out, d_in)]
            {
                let a = rand_vec(m * k, 7100 + 16 * shape_seed + m as u64);
                let a_up = upload(&a, &[m, k]);
                for (dtype, b, b_ref) in &weights {
                    let want = f64_matmul(&a, b_ref, (m, k, n), transposed_b);
                    // With the cooperative-matrix kernel routed, the router
                    // sends f16 weights with `COOP_MIN_ROWS` or more rows there,
                    // and that kernel reads `a` as f16, so its reference rounds
                    // `a` too. The multi-row kernel, first from 1,016 columns on, does not.
                    let want_coop = (*dtype == "f16"
                        && (transposed_b || m > 16 || n < 1016 || !g.engine.needs_many_groups())
                        && m >= COOP_MIN_ROWS as usize
                        && g.engine.coop_matmul_active())
                    .then(|| f64_matmul(&f16_round(&a), b_ref, (m, k, n), transposed_b));
                    for path in paths {
                        let want = match (&want_coop, path) {
                            (Some(coop), MatmulPath::Auto) => coop,
                            _ => &want,
                        };
                        let out = zeros(&[m, n]);
                        let launch = g
                            .engine
                            .matmul_with_path(&g.ctx, transposed_b, &a_up, b, &out, path)
                            .unwrap();
                        assert_close(
                            &format!("{name} {dtype} {product} {m}x{k}x{n} {path:?} -> {launch:?}"),
                            &read(&out),
                            want,
                            1e-3,
                            1e-4,
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_auto_matches_f64_at_few_rows_against_wide_f16_weights() {
    // The router's own choice for products of 16 to 256 rows (the small-M
    // kernel, or the tile kernels on Metal): the LM-head shape of a batch of
    // 8 with a narrower N, as `a @ b^T`, and a projection as `a @ b`. The
    // reference is f64 on the f16-rounded weight; the tolerance is that of
    // the small-M test above.
    let (_lock, g) = gpu();
    for (seed, (m, k, n, transposed_b)) in [(168, 576, 4096, true), (200, 576, 1536, false)]
        .into_iter()
        .enumerate()
    {
        let seed = 9300 + 10 * seed as u64;
        let a = rand_vec(m * k, seed);
        let w: Vec<f32> = rand_vec(k * n, seed + 1).iter().map(|v| v * 0.1).collect();
        let shape = if transposed_b { [n, k] } else { [k, n] };
        let b = UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &shape);
        let want = f64_matmul(&a, &f16_round(&w), (m, k, n), transposed_b);
        let out = zeros(&[m, n]);
        let launch = g
            .engine
            .matmul_with_path(
                &g.ctx,
                transposed_b,
                &upload(&a, &[m, k]),
                &b,
                &out,
                MatmulPath::Auto,
            )
            .unwrap();
        // With the cooperative-matrix kernel routed, `a` is read as f16.
        let want = if g.engine.coop_matmul_active() && launch.is_none() {
            f64_matmul(&f16_round(&a), &f16_round(&w), (m, k, n), transposed_b)
        } else {
            want
        };
        assert_close(
            &format!("auto f16 {m}x{k}x{n} bT {transposed_b} -> {launch:?}"),
            &read(&out),
            &want,
            1e-3,
            1e-4,
        );
        if g.ctx.adapter.get_info().backend == wgpu::Backend::Metal {
            assert!(launch.is_none(), "{m}x{k}x{n} ran on the small-M kernel");
        }
    }
}

// ---------------------------------------------------------------------------
// Element-wise ops and their backward passes
// ---------------------------------------------------------------------------

const ELEMWISE_LEN: usize = 1000; // not a multiple of the workgroup size

type BinaryOp = fn(&ComputeEngine, &WgpuContext, &UnifiedTensor, &UnifiedTensor, &UnifiedTensor);
type UnaryOp = fn(&ComputeEngine, &WgpuContext, &UnifiedTensor, &UnifiedTensor);
/// (name, GPU op, CPU reference)
type BinaryCase = (&'static str, BinaryOp, fn(f32, f32) -> f32);
type UnaryCase = (&'static str, UnaryOp, fn(f32) -> f32);

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn binary_ops_match_cpu() {
    let (_lock, g) = gpu();
    let n = ELEMWISE_LEN;
    let a = rand_vec(n, 1);
    let b = rand_vec(n, 2);
    let (ta, tb) = (upload(&a, &[n]), upload(&b, &[n]));
    let cases: [BinaryCase; 5] = [
        ("add", ComputeEngine::add, |x, y| x + y),
        ("sub", ComputeEngine::sub, |x, y| x - y),
        ("mul", ComputeEngine::mul, |x, y| x * y),
        ("silu_gate", ComputeEngine::silu_gate_fused, |u, g| {
            u * sigmoid(u) * g
        }),
        ("mse_loss", ComputeEngine::mse_loss, |p, t| {
            0.5 * (p - t) * (p - t)
        }),
    ];
    for (name, op, f) in cases {
        let out = zeros(&[n]);
        op(&g.engine, &g.ctx, &ta, &tb, &out);
        let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| f(*x, *y)).collect();
        assert_close(name, &read(&out), &want, 1e-6, 1e-5);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn unary_ops_match_cpu() {
    let (_lock, g) = gpu();
    let n = ELEMWISE_LEN;
    let x: Vec<f32> = rand_vec(n, 3).iter().map(|v| v * 8.0).collect();
    let tx = upload(&x, &[n]);
    let cases: [UnaryCase; 3] = [
        ("silu", ComputeEngine::silu, |v| v * sigmoid(v)),
        ("relu", ComputeEngine::relu, |v| v.max(0.0)),
        ("grad_norm_sq", ComputeEngine::gradient_norm_squared, |v| {
            v * v
        }),
    ];
    for (name, op, f) in cases {
        let out = zeros(&[n]);
        op(&g.engine, &g.ctx, &tx, &out);
        let want: Vec<f32> = x.iter().map(|v| f(*v)).collect();
        assert_close(name, &read(&out), &want, 1e-5, 1e-5);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn elementwise_backward_matches_cpu() {
    let (_lock, g) = gpu();
    let n = ELEMWISE_LEN;
    let go = rand_vec(n, 4);
    let a: Vec<f32> = rand_vec(n, 5).iter().map(|v| v * 4.0).collect();
    let b = rand_vec(n, 6);
    let (tgo, ta, tb) = (upload(&go, &[n]), upload(&a, &[n]), upload(&b, &[n]));

    let (ga, gb) = (zeros(&[n]), zeros(&[n]));
    g.engine.add_backward(&g.ctx, &tgo, &ga, &gb);
    assert_close("add_bw a", &read(&ga), &go, 0.0, 0.0);
    assert_close("add_bw b", &read(&gb), &go, 0.0, 0.0);

    g.engine.sub_backward(&g.ctx, &tgo, &ga, &gb);
    let neg: Vec<f32> = go.iter().map(|v| -v).collect();
    assert_close("sub_bw a", &read(&ga), &go, 0.0, 0.0);
    assert_close("sub_bw b", &read(&gb), &neg, 0.0, 0.0);

    g.engine.mul_backward(&g.ctx, &tgo, &ta, &tb, &ga, &gb);
    let want_a: Vec<f32> = go.iter().zip(&b).map(|(g, b)| g * b).collect();
    let want_b: Vec<f32> = go.iter().zip(&a).map(|(g, a)| g * a).collect();
    assert_close("mul_bw a", &read(&ga), &want_a, 1e-6, 1e-6);
    assert_close("mul_bw b", &read(&gb), &want_b, 1e-6, 1e-6);

    let gi = zeros(&[n]);
    g.engine.silu_backward(&g.ctx, &tgo, &ta, &gi);
    let want: Vec<f32> = go
        .iter()
        .zip(&a)
        .map(|(g, x)| {
            let s = sigmoid(*x);
            g * s * (1.0 + x * (1.0 - s))
        })
        .collect();
    assert_close("silu_bw", &read(&gi), &want, 1e-5, 1e-5);

    g.engine.relu_backward(&g.ctx, &tgo, &ta, &gi);
    let want: Vec<f32> = go
        .iter()
        .zip(&a)
        .map(|(g, x)| if *x > 0.0 { *g } else { 0.0 })
        .collect();
    assert_close("relu_bw", &read(&gi), &want, 0.0, 0.0);

    g.engine
        .silu_gate_backward(&g.ctx, &ta, &tb, &tgo, &ga, &gb);
    let want_up: Vec<f32> = (0..n)
        .map(|i| {
            let s = sigmoid(a[i]);
            go[i] * b[i] * s * (1.0 + a[i] * (1.0 - s))
        })
        .collect();
    let want_gate: Vec<f32> = (0..n).map(|i| go[i] * a[i] * sigmoid(a[i])).collect();
    assert_close("silu_gate_bw up", &read(&ga), &want_up, 1e-5, 1e-5);
    assert_close("silu_gate_bw gate", &read(&gb), &want_gate, 1e-5, 1e-5);

    g.engine.mse_loss_backward(&g.ctx, &ta, &tb, &gi);
    let want: Vec<f32> = a.iter().zip(&b).map(|(p, t)| p - t).collect();
    assert_close("mse_bw", &read(&gi), &want, 1e-6, 1e-6);
}

// ---------------------------------------------------------------------------
// Softmax and normalisation
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn softmax_matches_cpu() {
    let (_lock, g) = gpu();
    for &(rows, len, scale, offset) in &[
        (1, 1, 1.0, 0.0),
        (3, 7, 1.0, 0.0),
        (5, 1000, 10.0, 0.0),
        (2, 4096, 1.0, 0.0),
        (4, 33, 1.0, -5000.0), // large negative logits
        (4, 33, 30.0, 2000.0), // large positive logits
    ] {
        let x: Vec<f32> = rand_vec(rows * len, len as u64)
            .iter()
            .map(|v| v * scale + offset)
            .collect();
        let out = zeros(&[rows, len]);
        g.engine.softmax(&g.ctx, &upload(&x, &[rows, len]), &out);
        let want = cpu_softmax_rows(&x, len);
        assert_close(
            &format!("softmax {rows}x{len}"),
            &read(&out),
            &want,
            1e-6,
            1e-4,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn softmax_backward_matches_cpu() {
    let (_lock, g) = gpu();
    let (rows, len) = (6, 300);
    let s = cpu_softmax_rows(&rand_vec(rows * len, 7), len);
    let go = rand_vec(rows * len, 8);
    let gi = zeros(&[rows, len]);
    g.engine.softmax_backward(
        &g.ctx,
        &upload(&go, &[rows, len]),
        &upload(&s, &[rows, len]),
        &gi,
    );
    let mut want = Vec::new();
    for (sr, gr) in s.chunks(len).zip(go.chunks(len)) {
        let dot: f32 = sr.iter().zip(gr).map(|(a, b)| a * b).sum();
        want.extend(sr.iter().zip(gr).map(|(s, g)| s * (g - dot)));
    }
    assert_close("softmax_bw", &read(&gi), &want, 1e-6, 1e-4);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rms_norm_matches_cpu() {
    let (_lock, g) = gpu();
    for &(rows, len) in &[(1, 1), (5, 37), (3, 64), (2, 4096), (130, 256)] {
        let x = rand_vec(rows * len, len as u64);
        let w = rand_vec(len, 1 + len as u64);
        let out = zeros(&[rows, len]);
        g.engine
            .rms_norm(&g.ctx, &upload(&x, &[rows, len]), &upload(&w, &[len]), &out);
        let want = cpu_rms_norm(&x, &w, len, 1e-5);
        assert_close(
            &format!("rms_norm {rows}x{len}"),
            &read(&out),
            &want,
            1e-5,
            1e-4,
        );
    }
    let (rows, len) = (4, 96);
    let x: Vec<f32> = rand_vec(rows * len, 60).iter().map(|v| v * 0.01).collect();
    let w = rand_vec(len, 61);
    let out = zeros(&[rows, len]);
    g.engine.rms_norm_eps(
        &g.ctx,
        &upload(&x, &[rows, len]),
        &upload(&w, &[len]),
        &out,
        1e-2,
    );
    let want = cpu_rms_norm(&x, &w, len, 1e-2);
    assert_close("rms_norm_eps", &read(&out), &want, 1e-5, 1e-4);
}

/// `add_rms_norm` against an f64 reference and against `add` followed by
/// `rms_norm_eps`: odd and wide row lengths, one row, seven rows, 256 rows,
/// two values of eps. The sum is the f32 sum, and both outputs have the same
/// bits as the two separate kernels.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn add_rms_norm_matches_f64_and_the_two_kernels() {
    let (_lock, g) = gpu();
    let cases = [
        (1, 1, 1e-5),
        (1, 37, 1e-5),
        (7, 63, 1e-5),
        (7, 255, 1e-2),
        (256, 257, 1e-5),
        (256, 576, 1e-5),
        (3, 1000, 1e-5),
        (2, 4100, 1e-2),
    ];
    for (n, &(rows, len, eps)) in cases.iter().enumerate() {
        let a = rand_vec(rows * len, 100 + n as u64);
        let b = rand_vec(rows * len, 200 + n as u64);
        let w = rand_vec(len, 300 + n as u64);
        let (au, bu, wu) = (
            upload(&a, &[rows, len]),
            upload(&b, &[rows, len]),
            upload(&w, &[len]),
        );
        let sum = zeros(&[rows, len]);
        let out = zeros(&[rows, len]);
        g.engine
            .add_rms_norm(&g.ctx, &au, &bu, &wu, &sum, &out, eps);
        let (got_sum, got_out) = (read(&sum), read(&out));

        let want_sum: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        assert_eq!(got_sum, want_sum, "sum {rows}x{len}");
        let mut want = Vec::new();
        for row in want_sum.chunks(len) {
            let ss: f64 = row.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            let inv = 1.0 / (ss / len as f64 + f64::from(eps)).sqrt();
            want.extend(
                row.iter()
                    .zip(&w)
                    .map(|(v, wi)| (f64::from(*v) * inv * f64::from(*wi)) as f32),
            );
        }
        assert_close(
            &format!("add_rms_norm {rows}x{len}"),
            &got_out,
            &want,
            1e-5,
            1e-4,
        );

        let h = zeros(&[rows, len]);
        let normed = zeros(&[rows, len]);
        g.engine.add(&g.ctx, &au, &bu, &h);
        g.engine.rms_norm_eps(&g.ctx, &h, &wu, &normed, eps);
        assert_eq!(got_sum, read(&h), "bits of the sum {rows}x{len}");
        assert_eq!(got_out, read(&normed), "bits of the norm {rows}x{len}");
    }
    // Worked by hand: a = [1, 2], b = [2, 2], sum [3, 4], eps 0, weight [1, 2].
    // inv = 1 / sqrt(12.5), so the output is [3, 8] * 0.2828427.
    let (au, bu, wu) = (
        upload(&[1.0, 2.0], &[1, 2]),
        upload(&[2.0, 2.0], &[1, 2]),
        upload(&[1.0, 2.0], &[2]),
    );
    let (sum, out) = (zeros(&[1, 2]), zeros(&[1, 2]));
    g.engine
        .add_rms_norm(&g.ctx, &au, &bu, &wu, &sum, &out, 0.0);
    assert_eq!(read(&sum), vec![3.0, 4.0]);
    assert_close(
        "worked row",
        &read(&out),
        &[0.848_528, 2.262_742],
        1e-5,
        1e-5,
    );
}

/// Gradients of RMSNorm over rows of `len`: `(grad_x, grad_w)`.
fn cpu_rms_norm_backward(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    len: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut gx = vec![0.0f32; x.len()];
    let mut gw = vec![0.0f32; len];
    for ((xr, gr), gxr) in x.chunks(len).zip(g.chunks(len)).zip(gx.chunks_mut(len)) {
        let inv = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / len as f32 + eps).sqrt();
        let dot: f32 = (0..len).map(|i| gr[i] * w[i] * xr[i]).sum();
        for i in 0..len {
            gw[i] += gr[i] * xr[i] * inv;
            gxr[i] = gr[i] * w[i] * inv - xr[i] * dot * inv.powi(3) / len as f32;
        }
    }
    (gx, gw)
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rms_norm_backward_matches_cpu() {
    let (_lock, g) = gpu();
    for &(rows, len, eps) in &[
        (1, 1, 1e-5),
        (5, 37, 1e-5),
        (3, 64, 0.1),
        (2, 4096, 1e-5),
        (130, 576, 1e-5),
    ] {
        let x = rand_vec(rows * len, 70 + len as u64);
        let w = rand_vec(len, 71 + len as u64);
        let go = rand_vec(rows * len, 72 + len as u64);
        let gx = zeros(&[rows, len]);
        let gw = zeros(&[len]);
        let (tx, tw, tgo) = (
            upload(&x, &[rows, len]),
            upload(&w, &[len]),
            upload(&go, &[rows, len]),
        );
        let e = &g.engine;
        e.rms_norm_backward(&g.ctx, &tx, &tw, &tgo, &gx, Some(&gw), eps);
        let (want_x, want_w) = cpu_rms_norm_backward(&x, &go, &w, len, eps);
        let name = format!("rms_norm_backward {rows}x{len}");
        assert_close(&format!("{name} grad_x"), &read(&gx), &want_x, 1e-4, 1e-3);
        assert_close(&format!("{name} grad_w"), &read(&gw), &want_w, 1e-4, 1e-3);
        // A frozen weight gets no gradient: the input gradient is the same.
        let gx_only = zeros(&[rows, len]);
        e.rms_norm_backward(&g.ctx, &tx, &tw, &tgo, &gx_only, None, eps);
        let bits = |t: &UnifiedTensor| read(t).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&gx_only), bits(&gx), "{name} grad_x without grad_w");
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rms_norm_backward_beta_accumulates_into_grad_input() {
    let (_lock, g) = gpu();
    let e = &g.engine;
    for &(rows, len, eps) in &[(1, 1, 1e-5), (5, 37, 1e-5), (3, 64, 0.1), (130, 576, 1e-5)] {
        let x = rand_vec(rows * len, 80 + len as u64);
        let w = rand_vec(len, 81 + len as u64);
        let go = rand_vec(rows * len, 82 + len as u64);
        let old = rand_vec(rows * len, 83 + len as u64);
        let (tx, tw, tgo) = (
            upload(&x, &[rows, len]),
            upload(&w, &[len]),
            upload(&go, &[rows, len]),
        );
        let (want_x, want_w) = cpu_rms_norm_backward(&x, &go, &w, len, eps);
        // The unfused path: the plain kernel into a scratch buffer, then `add`.
        let scratch = zeros(&[rows, len]);
        e.rms_norm_backward(&g.ctx, &tx, &tw, &tgo, &scratch, None, eps);
        let summed = zeros(&[rows, len]);
        e.add(&g.ctx, &upload(&old, &[rows, len]), &scratch, &summed);
        let unfused = read(&summed);

        for beta in [1.0f32, 0.5, -2.0] {
            for with_weight in [true, false] {
                let name = format!("rms_norm_backward_beta {rows}x{len} beta {beta}");
                let gx = upload(&old, &[rows, len]);
                let gw = zeros(&[len]);
                let grad_w = with_weight.then_some(&gw);
                e.rms_norm_backward_beta(&g.ctx, &tx, &tw, &tgo, (&gx, beta), grad_w, eps);
                let want: Vec<f32> = want_x.iter().zip(&old).map(|(n, o)| n + beta * o).collect();
                assert_close(&format!("{name} grad_x"), &read(&gx), &want, 1e-4, 1e-3);
                if beta == 1.0 {
                    assert_close(&format!("{name} vs add"), &read(&gx), &unfused, 1e-6, 1e-6);
                }
                if with_weight {
                    assert_close(&format!("{name} grad_w"), &read(&gw), &want_w, 1e-4, 1e-3);
                }
            }
        }

        // With beta = 0 the old contents are never read: NaN there is gone.
        let nan = upload(&vec![f32::NAN; rows * len], &[rows, len]);
        e.rms_norm_backward_beta(&g.ctx, &tx, &tw, &tgo, (&nan, 0.0), None, eps);
        assert_close("rms_norm_backward_beta 0", &read(&nan), &want_x, 1e-4, 1e-3);
    }
}

/// One row of two values, `eps = 0`, worked by hand: `x = [3, 4]`, `w = [1, 1]`,
/// `g = [1, 0]`, so `inv = 1 / sqrt(12.5)`, `dot = 3`, `grad_x = [0.181019,
/// -0.135764]` and `grad_w = [0.848528, 0]`; with `beta = 1` onto `[10, 20]`.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rms_norm_backward_beta_worked_row() {
    let (_lock, g) = gpu();
    let (tx, tw, tgo) = (
        upload(&[3.0, 4.0], &[1, 2]),
        upload(&[1.0, 1.0], &[2]),
        upload(&[1.0, 0.0], &[1, 2]),
    );
    let gx = upload(&[10.0, 20.0], &[1, 2]);
    let gw = zeros(&[2]);
    g.engine
        .rms_norm_backward_beta(&g.ctx, &tx, &tw, &tgo, (&gx, 1.0), Some(&gw), 0.0);
    assert_close("grad_x", &read(&gx), &[10.181019, 19.864235], 1e-5, 1e-5);
    assert_close("grad_w", &read(&gw), &[0.848528, 0.0], 1e-5, 1e-5);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rms_norm_residual_matches_cpu() {
    let (_lock, g) = gpu();
    let len = 777;
    let x = rand_vec(len, 9);
    let r = rand_vec(len, 10);
    let w = rand_vec(len, 11);
    let out = zeros(&[len]);
    g.engine.rms_norm_residual(
        &g.ctx,
        &upload(&x, &[len]),
        &upload(&r, &[len]),
        &upload(&w, &[len]),
        &out,
    );
    let sum: Vec<f32> = x.iter().zip(&r).map(|(a, b)| a + b).collect();
    let want = cpu_rms_norm(&sum, &w, len, 1e-5);
    assert_close("rms_norm_residual", &read(&out), &want, 1e-5, 1e-4);
}

// --- LayerNorm and GELU against f64 references ---

/// LayerNorm of every row of `len` in f64, from the f32 inputs the kernel
/// reads: `(out, mean, rstd)` per row, the variance taken about the mean.
fn f64_layer_norm(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    len: usize,
    eps: f64,
) -> (Vec<f64>, Vec<(f64, f64)>) {
    let mut out = Vec::with_capacity(x.len());
    let mut stats = Vec::new();
    for row in x.chunks(len) {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / len as f64;
        let var = row
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / len as f64;
        let rstd = 1.0 / (var + eps).sqrt();
        for i in 0..len {
            out.push((f64::from(row[i]) - mean) * rstd * f64::from(w[i]) + f64::from(b[i]));
        }
        stats.push((mean, rstd));
    }
    (out, stats)
}

/// `(grad_x, grad_w, grad_b)` of LayerNorm in f64:
/// `rstd * (gw - mean(gw) - xhat * mean(gw * xhat))` with `gw = g * w`.
fn f64_layer_norm_backward(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    len: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (_, stats) = f64_layer_norm(x, w, &vec![0.0; len], len, eps);
    let mut gx = Vec::with_capacity(x.len());
    let mut gw = vec![0.0f64; len];
    let mut gb = vec![0.0f64; len];
    for ((xr, gr), &(mean, rstd)) in x.chunks(len).zip(g.chunks(len)).zip(&stats) {
        let xhat: Vec<f64> = xr.iter().map(|&v| (f64::from(v) - mean) * rstd).collect();
        let gwv: Vec<f64> = (0..len)
            .map(|i| f64::from(gr[i]) * f64::from(w[i]))
            .collect();
        let m1 = gwv.iter().sum::<f64>() / len as f64;
        let m2 = gwv.iter().zip(&xhat).map(|(a, b)| a * b).sum::<f64>() / len as f64;
        for i in 0..len {
            gx.push(rstd * (gwv[i] - m1 - xhat[i] * m2));
            gw[i] += f64::from(gr[i]) * xhat[i];
            gb[i] += f64::from(gr[i]);
        }
    }
    (gx, gw, gb)
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// Forward and backward of the GPU LayerNorm for `rows` rows of `len`, row
/// `r` shifted by `offsets[r % offsets.len()]`, against the f64 reference.
#[track_caller]
fn check_layer_norm(rows: usize, len: usize, eps: f32, spread: f32, offsets: &[f32], tol: f32) {
    let (_lock, g) = gpu();
    let e = &g.engine;
    let name = format!("layer_norm {rows}x{len} eps {eps} offsets {offsets:?}");
    let seed = (rows * 1000 + len) as u64;
    let mut x = rand_vec(rows * len, seed);
    for (r, row) in x.chunks_mut(len).enumerate() {
        for v in row {
            *v = *v * spread + offsets[r % offsets.len()];
        }
    }
    let w: Vec<f32> = rand_vec(len, seed + 1)
        .iter()
        .map(|v| 1.0 + 0.25 * v)
        .collect();
    let b: Vec<f32> = rand_vec(len, seed + 2).iter().map(|v| 0.5 * v).collect();
    let go = rand_vec(rows * len, seed + 3);
    let (tx, tw, tb, tgo) = (
        upload(&x, &[rows, len]),
        upload(&w, &[len]),
        upload(&b, &[len]),
        upload(&go, &[rows, len]),
    );

    let out = zeros(&[rows, len]);
    let stats = zeros(&[rows, 2]);
    e.layer_norm(&g.ctx, &tx, &tw, &tb, &out, &stats, eps)
        .unwrap();
    let (want, want_stats) = f64_layer_norm(&x, &w, &b, len, f64::from(eps));
    assert_close(
        &format!("{name} out"),
        &read(&out),
        &to_f32(&want),
        tol,
        tol,
    );
    let got_stats = read(&stats);
    let want_mean: Vec<f32> = want_stats.iter().map(|s| s.0 as f32).collect();
    let want_rstd: Vec<f32> = want_stats.iter().map(|s| s.1 as f32).collect();
    let (got_mean, got_rstd): (Vec<f32>, Vec<f32>) =
        got_stats.chunks(2).map(|s| (s[0], s[1])).unzip();
    assert_close(&format!("{name} mean"), &got_mean, &want_mean, tol, tol);
    assert_close(&format!("{name} rstd"), &got_rstd, &want_rstd, tol, tol);

    let gx = zeros(&[rows, len]);
    let gw = zeros(&[len]);
    let gb = zeros(&[len]);
    e.layer_norm_backward(&g.ctx, &tx, &tw, &tgo, &stats, &gx, Some(&gw), Some(&gb));
    let (want_x, want_w, want_b) = f64_layer_norm_backward(&x, &go, &w, len, f64::from(eps));
    // grad_w and grad_b add up every row, so their tolerance grows with them.
    let sum_tol = tol * (rows as f32).sqrt().max(1.0);
    assert_close(
        &format!("{name} grad_x"),
        &read(&gx),
        &to_f32(&want_x),
        tol,
        tol,
    );
    assert_close(
        &format!("{name} grad_w"),
        &read(&gw),
        &to_f32(&want_w),
        sum_tol,
        tol,
    );
    assert_close(
        &format!("{name} grad_b"),
        &read(&gb),
        &to_f32(&want_b),
        sum_tol,
        tol,
    );

    // A frozen weight or bias is not written and changes nothing else.
    let bits = |t: &UnifiedTensor| read(t).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (gx2, gb2) = (zeros(&[rows, len]), zeros(&[len]));
    e.layer_norm_backward(&g.ctx, &tx, &tw, &tgo, &stats, &gx2, None, Some(&gb2));
    assert_eq!(bits(&gx2), bits(&gx), "{name} grad_x without grad_w");
    assert_eq!(bits(&gb2), bits(&gb), "{name} grad_b without grad_w");
    let (gx3, gw3) = (zeros(&[rows, len]), zeros(&[len]));
    e.layer_norm_backward(&g.ctx, &tx, &tw, &tgo, &stats, &gx3, Some(&gw3), None);
    assert_eq!(bits(&gx3), bits(&gx), "{name} grad_x without grad_b");
    assert_eq!(bits(&gw3), bits(&gw), "{name} grad_w without grad_b");
    let gx4 = zeros(&[rows, len]);
    e.layer_norm_backward(&g.ctx, &tx, &tw, &tgo, &stats, &gx4, None, None);
    assert_eq!(bits(&gx4), bits(&gx), "{name} grad_x with both frozen");
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn layer_norm_matches_f64_reference() {
    let _lock = gpu_lock::lock();
    for &rows in &[1, 3, 40] {
        for &len in &[64, 768, 97] {
            check_layer_norm(rows, len, 1e-5, 2.0, &[0.0, 0.3], 5e-5);
        }
    }
}

/// With a spread of 0.01 the variance is below eps, so eps decides the
/// result; with a large eps the output is nearly the centred row.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn layer_norm_eps_matters() {
    let _lock = gpu_lock::lock();
    for &(rows, len, eps, spread) in &[
        (3, 64, 1e-2, 0.01),
        (3, 97, 1e-5, 0.003),
        (1, 768, 0.5, 1.0),
        (40, 768, 1e-6, 1.0),
    ] {
        check_layer_norm(rows, len, eps, spread, &[0.0], 1e-4);
    }
}

/// A one-pass variance, `E[x^2] - mean^2`, is off by about 1e-3 of the
/// variance when the mean is 100 times the spread in f32; the two-pass
/// kernel must stay within f32 rounding of the f64 reference.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn layer_norm_keeps_precision_with_a_large_mean() {
    let _lock = gpu_lock::lock();
    for &len in &[64, 768, 97] {
        check_layer_norm(3, len, 1e-5, 1.0, &[0.0, 100.0, -60.0], 1e-4);
    }
}

/// A weight or bias whose length is not the last dimension is refused before
/// any kernel runs, and the output is left untouched.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn layer_norm_refuses_parameters_of_the_wrong_length() {
    let (_lock, g) = gpu();
    let e = &g.engine;
    let (rows, len) = (3, 64);
    let tx = upload(&rand_vec(rows * len, 1), &[rows, len]);
    let good = upload(&rand_vec(len, 2), &[len]);
    let short = upload(&rand_vec(len - 1, 3), &[len - 1]);
    let long = upload(&rand_vec(len + 1, 4), &[len + 1]);
    let out = zeros(&[rows, len]);
    let stats = zeros(&[rows, 2]);
    let run = |w, b| e.layer_norm(&g.ctx, &tx, w, b, &out, &stats, 1e-5);
    assert!(run(&good, &good).is_ok());
    for (name, w, b) in [
        ("short weight", &short, &good),
        ("long weight", &long, &good),
        ("short bias", &good, &short),
        ("long bias", &good, &long),
        ("a weight and bias that match each other", &short, &short),
    ] {
        let err = run(w, b).unwrap_err();
        assert_eq!(err.size, len, "{name}");
        assert_eq!(err.weight_len, w.shape.iter().product::<usize>(), "{name}");
        assert_eq!(err.bias_len, b.shape.iter().product::<usize>(), "{name}");
    }
    // The refused calls wrote nothing: the output still holds the good run.
    let want = read(&out);
    assert!(run(&short, &long).is_err());
    assert_eq!(read(&out), want);
}

/// `erf` in f64, from the Taylor series below 2.5 and the continued fraction
/// of `erfc` above, so it shares nothing with the kernel's approximation.
fn f64_erf(x: f64) -> f64 {
    let ax = x.abs();
    let value = if ax < 2.5 {
        let mut term = ax;
        let mut sum = ax;
        for n in 1..80 {
            term *= -ax * ax / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        let mut t = ax;
        for k in (1..=120).rev() {
            t = ax + (k as f64 / 2.0) / t;
        }
        1.0 - (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * t)
    };
    value.copysign(x)
}

fn f64_gelu_tanh(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

fn f64_gelu_tanh_slope(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let t = (c * (x + 0.044715 * x * x * x)).tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)
}

fn f64_gelu_erf(x: f64) -> f64 {
    0.5 * x * (1.0 + f64_erf(x / std::f64::consts::SQRT_2))
}

fn f64_gelu_erf_slope(x: f64) -> f64 {
    let phi = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    0.5 * (1.0 + f64_erf(x / std::f64::consts::SQRT_2)) + x * phi
}

/// Points of the GELU tests: around 0, the bend near 1 to 3, both tails far
/// past where the activation is 0 or `x`, and a pseudo-random spread.
fn gelu_points() -> Vec<f32> {
    let mut v: Vec<f32> = vec![
        0.0, 1e-4, -1e-4, 1e-3, -1e-3, 0.05, -0.05, 0.06, -0.07, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0,
        3.0, -3.0, 4.5, -4.5, 6.0, -6.0, 8.0, -8.0, 12.0, -12.0, 20.0, -20.0, 40.0, -40.0, 100.0,
        -100.0, 1e4, -1e4,
    ];
    v.extend(rand_vec(300, 5150).iter().map(|r| r * 5.0));
    v
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn gelu_matches_f64_reference() {
    let (_lock, g) = gpu();
    let e = &g.engine;
    let x = gelu_points();
    let n = x.len();
    let go = rand_vec(n, 5151);
    let (tx, tgo) = (upload(&x, &[n]), upload(&go, &[n]));
    type Form = (&'static str, fn(f64) -> f64, fn(f64) -> f64);
    let forms: [Form; 2] = [
        ("gelu_tanh", f64_gelu_tanh, f64_gelu_tanh_slope),
        ("gelu_erf", f64_gelu_erf, f64_gelu_erf_slope),
    ];
    for (name, value, slope) in forms {
        let out = zeros(&[n]);
        let gi = zeros(&[n]);
        if name == "gelu_tanh" {
            e.gelu_tanh(&g.ctx, &tx, &out);
            e.gelu_tanh_backward(&g.ctx, &tgo, &tx, &gi);
        } else {
            e.gelu_erf(&g.ctx, &tx, &out);
            e.gelu_erf_backward(&g.ctx, &tgo, &tx, &gi);
        }
        let want: Vec<f32> = x.iter().map(|&v| value(f64::from(v)) as f32).collect();
        let want_grad: Vec<f32> = x
            .iter()
            .zip(&go)
            .map(|(&v, &g)| (f64::from(g) * slope(f64::from(v))) as f32)
            .collect();
        // 1e-6 is the bound the erf approximation is held to; the rest is f32
        // rounding, which grows with the value in the tails.
        assert_close(&format!("{name} forward"), &read(&out), &want, 1e-6, 2e-6);
        assert_close(
            &format!("{name} backward"),
            &read(&gi),
            &want_grad,
            1e-6,
            2e-6,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn gelu_worked_values() {
    let (_lock, g) = gpu();
    let e = &g.engine;
    let x = [0.0f32, 1.0, -1.0, 10.0, -10.0];
    let ones = upload(&[1.0; 5], &[5]);
    let tx = upload(&x, &[5]);
    let (out, gi) = (zeros(&[5]), zeros(&[5]));
    // gelu(1) = 0.8413447460685429 (Phi(1) = 0.8413447460685429), gelu'(0) = 0.5,
    // gelu'(1) = Phi(1) + phi(1) = 0.8413447460685429 + 0.24197072451914337.
    e.gelu_erf(&g.ctx, &tx, &out);
    e.gelu_erf_backward(&g.ctx, &ones, &tx, &gi);
    assert_close(
        "gelu_erf",
        &read(&out),
        &to_f32(&[0.0, 0.8413447460685429, -0.15865525393145705, 10.0, 0.0]),
        1e-6,
        1e-6,
    );
    let slopes = read(&gi);
    assert_close(
        "gelu_erf slope",
        &slopes[..3],
        &to_f32(&[0.5, 1.0833154705876864, -0.08331547058768632]),
        1e-6,
        1e-6,
    );
    assert_close(
        "gelu_erf slope tails",
        &slopes[3..],
        &[1.0, 0.0],
        1e-6,
        1e-6,
    );
    // The tanh form at 1 is 0.8411919906082768.
    e.gelu_tanh(&g.ctx, &tx, &out);
    assert_close(
        "gelu_tanh",
        &read(&out),
        &to_f32(&[0.0, 0.8411919906082768, -0.1588080093917233, 10.0, 0.0]),
        1e-6,
        1e-6,
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn masked_cross_entropy_matches_cpu() {
    let (_lock, g) = gpu();
    for &(rows, vocab) in &[(1, 1), (4, 7), (9, 300), (3, 49152)] {
        let logits: Vec<f32> = rand_vec(rows * vocab, 80 + vocab as u64)
            .iter()
            .map(|v| v * 8.0)
            .collect();
        // Every third row is skipped; the others target a varying id.
        let targets: Vec<u32> = (0..rows)
            .map(|r| {
                if r % 3 == 1 {
                    MASKED_CE_SKIP
                } else {
                    ((r * 7919) % vocab) as u32
                }
            })
            .collect();
        let supervised = targets.iter().filter(|&&t| t != MASKED_CE_SKIP).count();
        let inv = 1.0 / supervised as f32;
        let target_buf = UnifiedTensor::from_bytes(&g.ctx, bytemuck::cast_slice(&targets), &[rows]);
        let grad = zeros(&[rows, vocab]);
        let loss = zeros(&[rows]);
        g.engine.masked_cross_entropy(
            &g.ctx,
            &upload(&logits, &[rows, vocab]),
            &target_buf,
            inv,
            &grad,
            &loss,
        );

        let probs = cpu_softmax_rows(&logits, vocab);
        let mut want_grad = vec![0.0f32; rows * vocab];
        let mut want_loss = vec![0.0f32; rows];
        for (r, &t) in targets.iter().enumerate() {
            if t == MASKED_CE_SKIP {
                continue;
            }
            let t = t as usize;
            want_loss[r] = -probs[r * vocab + t].ln();
            for i in 0..vocab {
                want_grad[r * vocab + i] = probs[r * vocab + i] * inv;
            }
            want_grad[r * vocab + t] -= inv;
        }
        let name = format!("masked_cross_entropy {rows}x{vocab}");
        assert_close(
            &format!("{name} loss"),
            &read(&loss),
            &want_loss,
            1e-4,
            1e-4,
        );
        assert_close(
            &format!("{name} grad"),
            &read(&grad),
            &want_grad,
            1e-6,
            1e-3,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn masked_cross_entropy_weighted_scales_each_row() {
    let (_lock, g) = gpu();
    let (rows, vocab) = (6, 97);
    let logits = rand_vec(rows * vocab, 500)
        .iter()
        .map(|v| v * 4.0)
        .collect::<Vec<_>>();
    let targets: Vec<u32> = vec![3, MASKED_CE_SKIP, 50, 96, 0, MASKED_CE_SKIP];
    let weights: Vec<f32> = vec![0.5, 0.5, 0.25, 0.25, 0.25, 1.0];
    let target_buf = UnifiedTensor::from_bytes(&g.ctx, bytemuck::cast_slice(&targets), &[rows]);
    let grad = zeros(&[rows, vocab]);
    let loss = zeros(&[rows]);
    g.engine.masked_cross_entropy_weighted(
        &g.ctx,
        &upload(&logits, &[rows, vocab]),
        &target_buf,
        &upload(&weights, &[rows]),
        &grad,
        &loss,
    );
    let probs = cpu_softmax_rows(&logits, vocab);
    let mut want_grad = vec![0.0f32; rows * vocab];
    let mut want_loss = vec![0.0f32; rows];
    for (r, &t) in targets.iter().enumerate() {
        if t == MASKED_CE_SKIP {
            continue;
        }
        let t = t as usize;
        want_loss[r] = -probs[r * vocab + t].ln();
        for i in 0..vocab {
            want_grad[r * vocab + i] = probs[r * vocab + i] * weights[r];
        }
        want_grad[r * vocab + t] -= weights[r];
    }
    assert_close("weighted loss", &read(&loss), &want_loss, 1e-4, 1e-4);
    assert_close("weighted grad", &read(&grad), &want_grad, 1e-6, 1e-3);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn online_softmax_and_masked_ce_propagate_nan() {
    let (_lock, g) = gpu();
    // Width > 256 so thread 0 visits both a NaN at index 0 and a finite value at index 256.
    let (rows, vocab) = (2, 300);
    let mut logits = vec![0.5f32; rows * vocab];
    logits[0] = f32::NAN;
    for v in &mut logits[vocab..2 * vocab] {
        *v = f32::NAN;
    }
    let logits_gpu = upload(&logits, &[rows, vocab]);

    let sm_out = zeros(&[rows, vocab]);
    g.engine.softmax(&g.ctx, &logits_gpu, &sm_out);
    let sm = read(&sm_out);
    assert!(
        sm.iter().all(|v| v.is_nan()),
        "a NaN logit must poison every softmax output in its row"
    );

    let targets: Vec<u32> = vec![1, 1];
    let weights: Vec<f32> = vec![1.0, 1.0];
    let target_buf = UnifiedTensor::from_bytes(&g.ctx, bytemuck::cast_slice(&targets), &[rows]);
    let grad = zeros(&[rows, vocab]);
    let loss = zeros(&[rows]);
    g.engine.masked_cross_entropy_weighted(
        &g.ctx,
        &logits_gpu,
        &target_buf,
        &upload(&weights, &[rows]),
        &grad,
        &loss,
    );
    let losses = read(&loss);
    assert!(
        losses.iter().all(|v| !v.is_finite()),
        "a NaN logit must yield a non-finite cross-entropy loss even when the target logit is finite: {losses:?}"
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn sum_squares_partial_adds_up_to_the_squared_norm() {
    let (_lock, g) = gpu();
    let sizes = [
        1,
        SUM_SQUARES_CHUNK - 1,
        SUM_SQUARES_CHUNK,
        3 * SUM_SQUARES_CHUNK + 5,
    ];
    let inputs: Vec<Vec<f32>> = sizes.iter().map(|&n| rand_vec(n, 90 + n as u64)).collect();
    let chunks: usize = sizes.iter().map(|n| n.div_ceil(SUM_SQUARES_CHUNK)).sum();
    let out = zeros(&[chunks]);
    let mut offset = 0;
    let mut want = Vec::new();
    for x in &inputs {
        let written = g
            .engine
            .sum_squares_partial(&g.ctx, &upload(x, &[x.len()]), &out, offset);
        assert_eq!(written, x.len().div_ceil(SUM_SQUARES_CHUNK));
        offset += written;
        want.extend(
            x.chunks(SUM_SQUARES_CHUNK)
                .map(|c| c.iter().map(|v| v * v).sum::<f32>()),
        );
    }
    assert_close("sum_squares_partial", &read(&out), &want, 1e-4, 1e-4);
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

/// Rotate-half RoPE over [batch, seq, heads * head_dim]; position of token s
/// is `pos + s` for every head.
fn cpu_rope(x: &[f32], batch: usize, seq: usize, heads: usize, hd: usize, pos: usize) -> Vec<f32> {
    cpu_rope_dir(x, batch, seq, heads, hd, pos, 1.0)
}

/// [`cpu_rope`] rotating by `dir` times the angle (-1.0 is the inverse).
fn cpu_rope_dir(
    x: &[f32],
    batch: usize,
    seq: usize,
    heads: usize,
    hd: usize,
    pos: usize,
    dir: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let half = hd / 2;
    for b in 0..batch {
        for s in 0..seq {
            for h in 0..heads {
                let base = ((b * seq + s) * heads + h) * hd;
                let p = (pos + s) as f32;
                for i in 0..half {
                    let freq = 10000f32.powf(-2.0 * i as f32 / hd as f32);
                    let (sin, cos) = (dir * p * freq).sin_cos();
                    let (x1, x2) = (x[base + i], x[base + i + half]);
                    out[base + i] = x1 * cos - x2 * sin;
                    out[base + i + half] = x1 * sin + x2 * cos;
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rope_matches_cpu() {
    let (_lock, g) = gpu();
    for &(batch, seq, heads, hd, pos) in &[(1, 1, 1, 8, 0), (1, 5, 1, 64, 3), (2, 7, 4, 32, 11)] {
        let x = rand_vec(batch * seq * heads * hd, 12);
        let t = upload(&x, &[batch, seq, heads * hd]);
        g.engine.rope(&g.ctx, &t, hd, pos);
        let want = cpu_rope(&x, batch, seq, heads, hd, pos);
        assert_close(
            &format!("rope b{batch} s{seq} h{heads} d{hd}"),
            &read(&t),
            &want,
            1e-4,
            1e-4,
        );
    }
    // 2-D [seq, heads * head_dim] input: rows are tokens.
    let (seq, heads, hd, pos) = (6, 3, 16, 2);
    let x = rand_vec(seq * heads * hd, 62);
    let t = upload(&x, &[seq, heads * hd]);
    g.engine.rope(&g.ctx, &t, hd, pos);
    let want = cpu_rope(&x, 1, seq, heads, hd, pos);
    assert_close("rope 2-D", &read(&t), &want, 1e-4, 1e-4);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rope_inverse_matches_cpu_and_undoes_rope() {
    let (_lock, g) = gpu();
    for &(batch, seq, heads, hd, pos) in &[(1, 1, 1, 8, 0), (1, 5, 1, 64, 3), (2, 7, 4, 32, 11)] {
        let x = rand_vec(batch * seq * heads * hd, 13);
        let shape = [batch, seq, heads * hd];
        let name = format!("rope inverse b{batch} s{seq} h{heads} d{hd}");

        let t = upload(&x, &shape);
        g.engine.rope_theta_inverse(&g.ctx, &t, hd, pos, 10000.0);
        let want = cpu_rope_dir(&x, batch, seq, heads, hd, pos, -1.0);
        assert_close(&name, &read(&t), &want, 1e-4, 1e-4);

        let t = upload(&x, &shape);
        g.engine.rope(&g.ctx, &t, hd, pos);
        g.engine.rope_theta_inverse(&g.ctx, &t, hd, pos, 10000.0);
        assert_close(&format!("{name} round trip"), &read(&t), &x, 1e-4, 1e-4);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rope_into_a_new_buffer_matches_in_place_and_keeps_the_input() {
    // Against the in-place kernel bit for bit, and the CPU rotation.
    let (_lock, g) = gpu();
    let e = &g.engine;
    let bits = |t: &UnifiedTensor| read(t).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for &(batch, seq, heads, hd, pos) in &[(1, 1, 1, 8, 0), (1, 5, 1, 64, 3), (2, 7, 4, 32, 11)] {
        let x = rand_vec(batch * seq * heads * hd, 14);
        let shape = [batch, seq, heads * hd];
        let input = upload(&x, &shape);
        let x_bits = bits(&input);
        for inverse in [false, true] {
            let name = format!("rope_to {shape:?} inverse {inverse}");
            let in_place = upload(&x, &shape);
            let out = zeros(&shape);
            if inverse {
                e.rope_theta_inverse(&g.ctx, &in_place, hd, pos, 10000.0);
                e.rope_theta_inverse_to(&g.ctx, (&input, &out), hd, pos, 10000.0);
            } else {
                e.rope_theta(&g.ctx, &in_place, hd, pos, 10000.0);
                e.rope_theta_to(&g.ctx, (&input, &out), hd, pos, 10000.0);
            }
            assert_eq!(bits(&out), bits(&in_place), "{name}");
            assert_eq!(bits(&input), x_bits, "{name}: input written");
            let dir = if inverse { -1.0 } else { 1.0 };
            let want = cpu_rope_dir(&x, batch, seq, heads, hd, pos, dir);
            assert_close(&name, &read(&out), &want, 1e-4, 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// Attention
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_single_head_matches_cpu() {
    let (_lock, g) = gpu();
    for &(seq, d, causal) in &[
        (1, 16, false),
        (37, 64, true),
        (100, 64, false),
        (65, 128, true),
    ] {
        let q = rand_vec(seq * d, 13);
        let k = rand_vec(seq * d, 14);
        let v = rand_vec(seq * d, 15);
        let out = zeros(&[seq, d]);
        g.engine.flash_attention(
            &g.ctx,
            &upload(&q, &[seq, d]),
            &upload(&k, &[seq, d]),
            &upload(&v, &[seq, d]),
            &out,
            causal,
        );
        let (want, _) = cpu_attention(
            &q,
            &k,
            &v,
            None,
            (1, seq, seq, 1, 1, d),
            causal_rule(causal),
        );
        assert_close(
            &format!("flash_attention s{seq} d{d} causal={causal}"),
            &read(&out),
            &want,
            1e-5,
            1e-3,
        );
    }
}

/// (batch, seq_q, seq_k, heads, kv_heads, head_dim, causal)
const ATTN_CASES: &[(usize, usize, usize, usize, usize, usize, bool)] = &[
    (1, 1, 1, 1, 1, 16, false),
    (1, 8, 8, 2, 2, 32, true),
    (2, 37, 37, 4, 2, 64, true),
    (1, 70, 70, 2, 1, 64, false),
    (1, 33, 50, 4, 4, 48, false),
    (1, 130, 130, 2, 2, 128, true),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_matches_cpu() {
    let (_lock, g) = gpu();
    for &(b, sq, sk, h, hkv, d, causal) in ATTN_CASES {
        let q = rand_vec(b * sq * h * d, 16);
        let k = rand_vec(b * sk * hkv * d, 17);
        let v = rand_vec(b * sk * hkv * d, 18);
        let out = zeros(&[b, sq, h, d]);
        g.engine.flash_attention_v2(
            &g.ctx,
            &upload(&q, &[b, sq, h, d]),
            &upload(&k, &[b, sk, hkv, d]),
            &upload(&v, &[b, sk, hkv, d]),
            &out,
            causal,
            0.0,
            0,
            None,
        );
        let (want, _) = cpu_attention(
            &q,
            &k,
            &v,
            None,
            (b, sq, sk, h, hkv, d),
            causal_rule(causal),
        );
        assert_close(
            &format!("flash_v2 b{b} q{sq} k{sk} h{h}/{hkv} d{d} causal={causal}"),
            &read(&out),
            &want,
            1e-5,
            1e-3,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_mask_matches_cpu() {
    let (_lock, g) = gpu();
    let (b, sq, sk, h, d) = (2, 19, 23, 2, 32);
    let q = rand_vec(b * sq * h * d, 19);
    let k = rand_vec(b * sk * h * d, 20);
    let v = rand_vec(b * sk * h * d, 21);
    // Padding-style mask: hide the last few keys of batch 1, plus a bias.
    let mut mask = vec![0.0f32; b * h * sq * sk];
    for bi in 0..b {
        for hi in 0..h {
            for i in 0..sq {
                for j in 0..sk {
                    let idx = ((bi * h + hi) * sq + i) * sk + j;
                    mask[idx] = if bi == 1 && j >= 15 {
                        -1e9
                    } else {
                        0.1 * ((i + j) % 3) as f32
                    };
                }
            }
        }
    }
    let out = zeros(&[b, sq, h, d]);
    g.engine.flash_attention_v2(
        &g.ctx,
        &upload(&q, &[b, sq, h, d]),
        &upload(&k, &[b, sk, h, d]),
        &upload(&v, &[b, sk, h, d]),
        &out,
        false,
        0.0,
        0,
        Some(&upload(&mask, &[b, h, sq, sk])),
    );
    let (want, _) = cpu_attention(
        &q,
        &k,
        &v,
        Some(&mask),
        (b, sq, sk, h, h, d),
        causal_rule(false),
    );
    assert_close("flash_v2 mask", &read(&out), &want, 1e-5, 1e-3);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_dropout_keeps_expected_fraction() {
    let (_lock, g) = gpu();
    // With V = 1 everywhere, each output equals sum_j P_ij * keep_ij / (1 - p),
    // whose mean over many rows is 1.
    let (b, s, h, d) = (1, 256, 2, 16);
    let q = rand_vec(b * s * h * d, 22);
    let k = rand_vec(b * s * h * d, 23);
    let v = vec![1.0f32; b * s * h * d];
    let out = zeros(&[b, s, h, d]);
    g.engine.flash_attention_v2(
        &g.ctx,
        &upload(&q, &[b, s, h, d]),
        &upload(&k, &[b, s, h, d]),
        &upload(&v, &[b, s, h, d]),
        &out,
        false,
        0.25,
        1234,
        None,
    );
    let got = read(&out);
    let mean = got.iter().sum::<f32>() / got.len() as f32;
    assert!((mean - 1.0).abs() < 0.05, "dropout mean {mean}");
    assert!(
        got.iter().any(|x| (x - 1.0).abs() > 1e-3),
        "dropout had no effect"
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_backward_matches_cpu() {
    let (_lock, g) = gpu();
    for &(b, sq, sk, h, hkv, d, causal) in ATTN_CASES {
        let dims = (b, sq, sk, h, hkv, d);
        let q = rand_vec(b * sq * h * d, 24);
        let k = rand_vec(b * sk * hkv * d, 25);
        let v = rand_vec(b * sk * hkv * d, 26);
        let dout = rand_vec(b * sq * h * d, 27);
        let (out, probs) = cpu_attention(&q, &k, &v, None, dims, causal_rule(causal));
        let (want_dq, want_dk, want_dv) = cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);

        let (gq, gk, gv) = (
            zeros(&[b, sq, h, d]),
            zeros(&[b, sk, hkv, d]),
            zeros(&[b, sk, hkv, d]),
        );
        g.engine.flash_attention_v2_backward(
            &g.ctx,
            &upload(&q, &[b, sq, h, d]),
            &upload(&k, &[b, sk, hkv, d]),
            &upload(&v, &[b, sk, hkv, d]),
            &upload(&out, &[b, sq, h, d]),
            &upload(&dout, &[b, sq, h, d]),
            &gq,
            &gk,
            &gv,
            causal,
        );
        let name = format!("b{b} q{sq} k{sk} h{h}/{hkv} d{d} causal={causal}");
        assert_close(&format!("dq {name}"), &read(&gq), &want_dq, 1e-4, 1e-3);
        assert_close(&format!("dk {name}"), &read(&gk), &want_dk, 1e-4, 1e-3);
        assert_close(&format!("dv {name}"), &read(&gv), &want_dv, 1e-4, 1e-3);
    }
}

/// Backward with groups of 3 query heads per KV head (the 135M, 360M and
/// 1.7B head counts, and a batch), where dK and dV go through per-head
/// partials and the group sum.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_backward_sums_the_heads_of_a_group() {
    let (_lock, g) = gpu();
    // (batch, seq, heads, kv heads, head_dim)
    let cases: &[(usize, usize, usize, usize, usize)] = &[
        (1, 256, 9, 3, 64),
        (1, 100, 15, 5, 64),
        (2, 45, 6, 2, 64),
        (1, 33, 4, 1, 128),
        (1, 40, 8, 8, 64),
    ];
    for (n, &(b, s, h, hkv, d)) in cases.iter().enumerate() {
        let dims = (b, s, s, h, hkv, d);
        let seed = 200 + 4 * n as u64;
        let q = rand_vec(b * s * h * d, seed);
        let k = rand_vec(b * s * hkv * d, seed + 1);
        let v = rand_vec(b * s * hkv * d, seed + 2);
        let dout = rand_vec(b * s * h * d, seed + 3);
        let (out, probs) = cpu_attention(&q, &k, &v, None, dims, causal_rule(true));
        let (want_dq, want_dk, want_dv) = cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);
        let (gq, gk, gv) = (
            zeros(&[b, s, h, d]),
            zeros(&[b, s, hkv, d]),
            zeros(&[b, s, hkv, d]),
        );
        g.engine.flash_attention_v2_backward(
            &g.ctx,
            &upload(&q, &[b, s, h, d]),
            &upload(&k, &[b, s, hkv, d]),
            &upload(&v, &[b, s, hkv, d]),
            &upload(&out, &[b, s, h, d]),
            &upload(&dout, &[b, s, h, d]),
            &gq,
            &gk,
            &gv,
            true,
        );
        let name = format!("b{b} s{s} h{h}/{hkv} d{d}");
        assert_close(&format!("dq {name}"), &read(&gq), &want_dq, 1e-4, 1e-3);
        assert_close(&format!("dk {name}"), &read(&gk), &want_dk, 1e-4, 1e-3);
        assert_close(&format!("dv {name}"), &read(&gv), &want_dv, 1e-4, 1e-3);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_single_head_backward_matches_cpu() {
    let (_lock, g) = gpu();
    let (s, d) = (45, 32);
    let dims = (1, s, s, 1, 1, d);
    let q = rand_vec(s * d, 28);
    let k = rand_vec(s * d, 29);
    let v = rand_vec(s * d, 30);
    let dout = rand_vec(s * d, 31);
    let (out, probs) = cpu_attention(&q, &k, &v, None, dims, causal_rule(true));
    let (want_dq, want_dk, want_dv) = cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);
    let (gq, gk, gv) = (zeros(&[s, d]), zeros(&[s, d]), zeros(&[s, d]));
    g.engine.flash_attention_backward(
        &g.ctx,
        &upload(&q, &[s, d]),
        &upload(&k, &[s, d]),
        &upload(&v, &[s, d]),
        &upload(&out, &[s, d]),
        &upload(&dout, &[s, d]),
        &gq,
        &gk,
        &gv,
        true,
    );
    assert_close("v1 dq", &read(&gq), &want_dq, 1e-4, 1e-3);
    assert_close("v1 dk", &read(&gk), &want_dk, 1e-4, 1e-3);
    assert_close("v1 dv", &read(&gv), &want_dv, 1e-4, 1e-3);
}

/// (batch, seq, heads, kv_heads, head_dim) for the saved-stats tests: every
/// length is causal, lengths 17, 66 and 130 end inside a 16-row block and
/// 256 fills its blocks exactly.
const SAVED_STATS_CASES: &[(usize, usize, usize, usize, usize)] = &[
    (1, 1, 2, 2, 64),
    (1, 17, 2, 1, 64),
    (1, 66, 4, 4, 64),
    (2, 130, 4, 2, 64),
    (1, 66, 2, 2, 128),
    (1, 130, 2, 2, 96),
    (1, 256, 2, 2, 64),
    (1, 256, 2, 1, 128),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_saved_stats_match_cpu_and_the_recomputing_backward() {
    let (_lock, g) = gpu();
    for (seed, &(b, s, h, hkv, d)) in SAVED_STATS_CASES.iter().enumerate() {
        let dims = (b, s, s, h, hkv, d);
        let seed = 60 + 4 * seed as u64;
        let q = rand_vec(b * s * h * d, seed);
        let k = rand_vec(b * s * hkv * d, seed + 1);
        let v = rand_vec(b * s * hkv * d, seed + 2);
        let dout = rand_vec(b * s * h * d, seed + 3);
        let (want, probs) = cpu_attention(&q, &k, &v, None, dims, causal_rule(true));
        let (want_dq, want_dk, want_dv) = cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);
        let want_lse = cpu_attention_lse(&q, &k, None, dims, causal_rule(true));

        let (tq, tk, tv, tdo) = (
            upload(&q, &[b, s, h, d]),
            upload(&k, &[b, s, hkv, d]),
            upload(&v, &[b, s, hkv, d]),
            upload(&dout, &[b, s, h, d]),
        );
        let opts = AttentionOptions {
            causal: true,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, s, h, d]);
        let stats = zeros(&[b, h, s, 2]);
        g.engine
            .flash_attention_v2_with_stats(&g.ctx, &tq, &tk, &tv, &out, &stats, &opts, None);
        let name = format!("b{b} s{s} h{h}/{hkv} d{d}");
        assert_close(&format!("fwd {name}"), &read(&out), &want, 1e-5, 1e-3);
        let lse: Vec<f32> = read(&stats).iter().skip(1).step_by(2).copied().collect();
        assert_close(&format!("lse {name}"), &lse, &want_lse, 1e-5, 1e-5);

        let grads = || {
            (
                zeros(&[b, s, h, d]),
                zeros(&[b, s, hkv, d]),
                zeros(&[b, s, hkv, d]),
            )
        };
        let (gq, gk, gv) = grads();
        g.engine.flash_attention_v2_backward_with_stats(
            &g.ctx, &tq, &tk, &tv, &out, &tdo, &gq, &gk, &gv, &stats, &opts, None,
        );
        let (rq, rk, rv) = grads();
        g.engine.flash_attention_v2_backward_with(
            &g.ctx, &tq, &tk, &tv, &out, &tdo, &rq, &rk, &rv, &opts, None,
        );
        let (gq, gk, gv) = (read(&gq), read(&gk), read(&gv));
        assert_close(&format!("dq {name}"), &gq, &want_dq, 1e-4, 1e-3);
        assert_close(&format!("dk {name}"), &gk, &want_dk, 1e-4, 1e-3);
        assert_close(&format!("dv {name}"), &gv, &want_dv, 1e-4, 1e-3);
        // The two backward paths differ only in how the log-sum-exp was
        // summed, so they agree far more closely than either with the CPU.
        assert_close(
            &format!("dq vs recompute {name}"),
            &gq,
            &read(&rq),
            1e-5,
            1e-4,
        );
        assert_close(
            &format!("dk vs recompute {name}"),
            &gk,
            &read(&rk),
            1e-5,
            1e-4,
        );
        assert_close(
            &format!("dv vs recompute {name}"),
            &gv,
            &read(&rv),
            1e-5,
            1e-4,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_saved_stats_keep_mask_dropout_and_window() {
    let (_lock, g) = gpu();
    let (b, s, h, hkv, d) = (2, 45, 4, 2, 64);
    let q = rand_vec(b * s * h * d, 80);
    let k = rand_vec(b * s * hkv * d, 81);
    let v = rand_vec(b * s * hkv * d, 82);
    let dout = rand_vec(b * s * h * d, 83);
    // [batch, 1, 1, seq] padding mask: batch 1 hides its last 6 keys, so
    // its first rows still see keys and its later rows lose some.
    let mask: Vec<f32> = (0..b * s)
        .map(|i| {
            if i / s == 1 && i % s >= s - 6 {
                -1e9
            } else {
                0.0
            }
        })
        .collect();
    let (tq, tk, tv, tdo, tmask) = (
        upload(&q, &[b, s, h, d]),
        upload(&k, &[b, s, hkv, d]),
        upload(&v, &[b, s, hkv, d]),
        upload(&dout, &[b, s, h, d]),
        upload(&mask, &[b, 1, 1, s]),
    );
    let opts = AttentionOptions {
        causal: true,
        window: 20,
        dropout_prob: 0.2,
        seed: 0x1234_5678_9ABC_DEF0,
        ..AttentionOptions::default()
    };
    let out = zeros(&[b, s, h, d]);
    let stats = zeros(&[b, h, s, 2]);
    g.engine.flash_attention_v2_with_stats(
        &g.ctx,
        &tq,
        &tk,
        &tv,
        &out,
        &stats,
        &opts,
        Some(&tmask),
    );
    let plain = zeros(&[b, s, h, d]);
    g.engine
        .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &plain, &opts, Some(&tmask));
    assert_eq!(read(&out), read(&plain), "saving stats changed the output");

    let mask_full: Vec<f32> = (0..b * h * s * s)
        .map(|i| mask[(i / (h * s * s)) * s + i % s])
        .collect();
    let visible = |i: usize, j: usize| j <= i && i - j < 20;
    let want_lse = cpu_attention_lse(&q, &k, Some(&mask_full), (b, s, s, h, hkv, d), visible);
    let lse: Vec<f32> = read(&stats).iter().skip(1).step_by(2).copied().collect();
    assert_close("lse mask window", &lse, &want_lse, 1e-5, 1e-5);

    let grads = || {
        (
            zeros(&[b, s, h, d]),
            zeros(&[b, s, hkv, d]),
            zeros(&[b, s, hkv, d]),
        )
    };
    let (gq, gk, gv) = grads();
    g.engine.flash_attention_v2_backward_with_stats(
        &g.ctx,
        &tq,
        &tk,
        &tv,
        &out,
        &tdo,
        &gq,
        &gk,
        &gv,
        &stats,
        &opts,
        Some(&tmask),
    );
    let (rq, rk, rv) = grads();
    g.engine.flash_attention_v2_backward_with(
        &g.ctx,
        &tq,
        &tk,
        &tv,
        &out,
        &tdo,
        &rq,
        &rk,
        &rv,
        &opts,
        Some(&tmask),
    );
    assert_close("dq mask dropout window", &read(&gq), &read(&rq), 1e-5, 1e-4);
    assert_close("dk mask dropout window", &read(&gk), &read(&rk), 1e-5, 1e-4);
    assert_close("dv mask dropout window", &read(&gv), &read(&rv), 1e-5, 1e-4);
}

const WIDE_HEAD_DIMS: [usize; 4] = [128, 132, 192, 256];

/// Checks all elements of `got` against `want`, and for `head_dim > 128` also
/// checks dimensions `128..head_dim` of every row on their own so a broken or
/// zeroed second half fails with its own message.
#[track_caller]
fn assert_attn_and_tail_close(
    name: &str,
    got: &[f32],
    want: &[f32],
    head_dim: usize,
    atol: f32,
    rtol: f32,
) {
    assert_close(name, got, want, atol, rtol);
    if head_dim <= 128 {
        return;
    }
    let tail_len = head_dim - 128;
    let mut tail_got = Vec::with_capacity(got.len() / head_dim * tail_len);
    let mut tail_want = Vec::with_capacity(want.len() / head_dim * tail_len);
    for (g_row, w_row) in got.chunks_exact(head_dim).zip(want.chunks_exact(head_dim)) {
        tail_got.extend_from_slice(&g_row[128..]);
        tail_want.extend_from_slice(&w_row[128..]);
    }
    assert_close(
        &format!("{name} dims 128..{head_dim}"),
        &tail_got,
        &tail_want,
        atol,
        rtol,
    );
    assert!(
        tail_want.iter().any(|&v| v.abs() > 1e-4),
        "{name} dims 128..{head_dim}: reference is all near zero"
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_wide_odd_seq_gqa_and_window_match_cpu() {
    let (_lock, g) = gpu();
    // (batch, seq_q, seq_k, heads, kv_heads, causal, window)
    let shapes = [
        (1usize, 19usize, 19usize, 4usize, 2usize, true, 0u32),
        (1, 17, 23, 4, 1, false, 0),
        (1, 21, 21, 4, 2, true, 7),
        (1, 21, 21, 4, 1, false, 7),
    ];
    for &d in &WIDE_HEAD_DIMS {
        for (i, &(b, sq, sk, h, hkv, causal, window)) in shapes.iter().enumerate() {
            let seed = 4000 + (d * 32 + i * 4) as u64;
            let dims = (b, sq, sk, h, hkv, d);
            let q = rand_vec(b * sq * h * d, seed);
            let k = rand_vec(b * sk * hkv * d, seed + 1);
            let v = rand_vec(b * sk * hkv * d, seed + 2);
            let dout = rand_vec(b * sq * h * d, seed + 3);
            let visible = |qi: usize, kj: usize| {
                (!causal || kj <= qi) && (window == 0 || qi.abs_diff(kj) < window as usize)
            };
            let (want, probs) = cpu_attention(&q, &k, &v, None, dims, visible);
            let (want_dq, want_dk, want_dv) =
                cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);

            let (tq, tk, tv, tdo) = (
                upload(&q, &[b, sq, h, d]),
                upload(&k, &[b, sk, hkv, d]),
                upload(&v, &[b, sk, hkv, d]),
                upload(&dout, &[b, sq, h, d]),
            );
            let opts = AttentionOptions {
                causal,
                window,
                ..AttentionOptions::default()
            };
            let out = zeros(&[b, sq, h, d]);
            g.engine
                .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, None);
            let name = format!("wide q{sq} k{sk} h{h}/{hkv} d{d} causal={causal} win={window}");
            assert_attn_and_tail_close(&format!("fwd {name}"), &read(&out), &want, d, 1e-5, 1e-3);

            let (gq, gk, gv) = (
                zeros(&[b, sq, h, d]),
                zeros(&[b, sk, hkv, d]),
                zeros(&[b, sk, hkv, d]),
            );
            g.engine.flash_attention_v2_backward_with(
                &g.ctx, &tq, &tk, &tv, &out, &tdo, &gq, &gk, &gv, &opts, None,
            );
            assert_attn_and_tail_close(&format!("dq {name}"), &read(&gq), &want_dq, d, 1e-4, 1e-3);
            assert_attn_and_tail_close(&format!("dk {name}"), &read(&gk), &want_dk, d, 1e-4, 1e-3);
            assert_attn_and_tail_close(&format!("dv {name}"), &read(&gv), &want_dv, d, 1e-4, 1e-3);
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_wide_broadcast_masks_match_cpu() {
    let (_lock, g) = gpu();
    for &d in &WIDE_HEAD_DIMS {
        // Padding mask [batch, 1, 1, seq_k], non-causal, GQA 4/2.
        let (b, sq, sk, h, hkv) = (2usize, 19usize, 23usize, 4usize, 2usize);
        let seed = 4500 + (d * 16) as u64;
        let q = rand_vec(b * sq * h * d, seed);
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        let dout = rand_vec(b * sq * h * d, seed + 3);
        let mask: Vec<f32> = (0..b * sk)
            .map(|i| {
                if i / sk == 1 && i % sk >= 17 {
                    -1e9
                } else {
                    0.0
                }
            })
            .collect();
        let mask_full: Vec<f32> = (0..b * h * sq * sk)
            .map(|i| mask[(i / (h * sq * sk)) * sk + i % sk])
            .collect();
        let dims = (b, sq, sk, h, hkv, d);
        let (want, probs) = cpu_attention(&q, &k, &v, Some(&mask_full), dims, causal_rule(false));
        let (want_dq, want_dk, want_dv) = cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);
        let (tq, tk, tv, tdo, tmask) = (
            upload(&q, &[b, sq, h, d]),
            upload(&k, &[b, sk, hkv, d]),
            upload(&v, &[b, sk, hkv, d]),
            upload(&dout, &[b, sq, h, d]),
            upload(&mask, &[b, 1, 1, sk]),
        );
        let opts = AttentionOptions::default();
        let out = zeros(&[b, sq, h, d]);
        g.engine
            .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, Some(&tmask));
        let name = format!("wide pad mask d{d}");
        assert_attn_and_tail_close(&format!("fwd {name}"), &read(&out), &want, d, 1e-5, 1e-3);
        let (gq, gk, gv) = (
            zeros(&[b, sq, h, d]),
            zeros(&[b, sk, hkv, d]),
            zeros(&[b, sk, hkv, d]),
        );
        g.engine.flash_attention_v2_backward_with(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &tdo,
            &gq,
            &gk,
            &gv,
            &opts,
            Some(&tmask),
        );
        assert_attn_and_tail_close(&format!("dq {name}"), &read(&gq), &want_dq, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dk {name}"), &read(&gk), &want_dk, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dv {name}"), &read(&gv), &want_dv, d, 1e-4, 1e-3);

        // ALiBi-style bias [1, heads, seq_q, seq_k], causal, GQA 4/1.
        let (b, sq, sk, h, hkv) = (2usize, 17usize, 17usize, 4usize, 1usize);
        let seed = seed + 8;
        let q = rand_vec(b * sq * h * d, seed);
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        let dout = rand_vec(b * sq * h * d, seed + 3);
        let mut alibi = vec![0.0f32; h * sq * sk];
        for hi in 0..h {
            let slope = 0.05 * (hi + 1) as f32;
            for i in 0..sq {
                for j in 0..=i {
                    alibi[(hi * sq + i) * sk + j] = -slope * (i - j) as f32;
                }
            }
        }
        let alibi_full: Vec<f32> = (0..b * h * sq * sk)
            .map(|i| alibi[i % (h * sq * sk)])
            .collect();
        let dims = (b, sq, sk, h, hkv, d);
        let (want, probs) = cpu_attention(&q, &k, &v, Some(&alibi_full), dims, causal_rule(true));
        let (want_dq, want_dk, want_dv) = cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);
        let (tq, tk, tv, tdo, talibi) = (
            upload(&q, &[b, sq, h, d]),
            upload(&k, &[b, sk, hkv, d]),
            upload(&v, &[b, sk, hkv, d]),
            upload(&dout, &[b, sq, h, d]),
            upload(&alibi, &[1, h, sq, sk]),
        );
        let opts = AttentionOptions {
            causal: true,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, sq, h, d]);
        g.engine
            .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, Some(&talibi));
        let name = format!("wide alibi mask d{d}");
        assert_attn_and_tail_close(&format!("fwd {name}"), &read(&out), &want, d, 1e-5, 1e-3);
        let (gq, gk, gv) = (
            zeros(&[b, sq, h, d]),
            zeros(&[b, sk, hkv, d]),
            zeros(&[b, sk, hkv, d]),
        );
        g.engine.flash_attention_v2_backward_with(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &tdo,
            &gq,
            &gk,
            &gv,
            &opts,
            Some(&talibi),
        );
        assert_attn_and_tail_close(&format!("dq {name}"), &read(&gq), &want_dq, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dk {name}"), &read(&gk), &want_dk, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dv {name}"), &read(&gv), &want_dv, d, 1e-4, 1e-3);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_wide_dropout_and_rope_saved_stats_match_cpu() {
    let (_lock, g) = gpu();
    for &d in &WIDE_HEAD_DIMS {
        // Dropout (prob 0.2, 64-bit seed) with saved stats and padding mask.
        let (b, sq, sk, h, hkv) = (2usize, 19usize, 19usize, 4usize, 2usize);
        let (prob, drop_seed) = (0.2f32, 0x9E37_79B9_0000_004Du64);
        let seed = 5000 + (d * 16) as u64;
        let q = rand_vec(b * sq * h * d, seed);
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        let dout = rand_vec(b * sq * h * d, seed + 3);
        let mask: Vec<f32> = (0..b * sk)
            .map(|i| {
                if i / sk == 1 && i % sk >= 15 {
                    -1e9
                } else {
                    0.0
                }
            })
            .collect();
        let mask_full: Vec<f32> = (0..b * h * sq * sk)
            .map(|i| mask[(i / (h * sq * sk)) * sk + i % sk])
            .collect();
        let dims = (b, sq, sk, h, hkv, d);
        let (_, probs) = cpu_attention(&q, &k, &v, Some(&mask_full), dims, causal_rule(true));
        let want_lse = cpu_attention_lse(&q, &k, Some(&mask_full), dims, causal_rule(true));
        let scale = 1.0 / (d as f32).sqrt();
        let keep = |bh: usize, i: usize, j: usize| {
            if dropout_keep(prob, drop_seed, bh as u32, i as u32, j as u32) {
                1.0 / (1.0 - prob)
            } else {
                0.0
            }
        };
        let mut want_out = vec![0.0f32; q.len()];
        let (mut want_dq, mut want_dk, mut want_dv) = (
            vec![0.0f32; q.len()],
            vec![0.0f32; k.len()],
            vec![0.0f32; v.len()],
        );
        let mut row = 0;
        for bi in 0..b {
            for hi in 0..h {
                let kh = hi / (h / hkv);
                for i in 0..sq {
                    let p = &probs[row];
                    row += 1;
                    let qo = ((bi * sq + i) * h + hi) * d;
                    let kvo = |j: usize| ((bi * sk + j) * hkv + kh) * d;
                    for (j, pj) in p.iter().enumerate() {
                        let m = keep(bi * h + hi, i, j);
                        for x in 0..d {
                            want_out[qo + x] += pj * m * v[kvo(j) + x];
                        }
                    }
                    let delta: f32 = (0..d).map(|x| dout[qo + x] * want_out[qo + x]).sum();
                    for (j, pj) in p.iter().enumerate() {
                        let m = keep(bi * h + hi, i, j);
                        let dov: f32 = (0..d).map(|x| dout[qo + x] * v[kvo(j) + x]).sum();
                        let ds = pj * (m * dov - delta) * scale;
                        for x in 0..d {
                            want_dv[kvo(j) + x] += pj * m * dout[qo + x];
                            want_dq[qo + x] += ds * k[kvo(j) + x];
                            want_dk[kvo(j) + x] += ds * q[qo + x];
                        }
                    }
                }
            }
        }
        let (tq, tk, tv, tdo, tmask) = (
            upload(&q, &[b, sq, h, d]),
            upload(&k, &[b, sk, hkv, d]),
            upload(&v, &[b, sk, hkv, d]),
            upload(&dout, &[b, sq, h, d]),
            upload(&mask, &[b, 1, 1, sk]),
        );
        let opts = AttentionOptions {
            causal: true,
            dropout_prob: prob,
            seed: drop_seed,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, sq, h, d]);
        let stats = zeros(&[b, h, sq, 2]);
        g.engine.flash_attention_v2_with_stats(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &stats,
            &opts,
            Some(&tmask),
        );
        let name = format!("wide dropout d{d}");
        assert_attn_and_tail_close(
            &format!("fwd {name}"),
            &read(&out),
            &want_out,
            d,
            1e-5,
            1e-3,
        );
        let lse: Vec<f32> = read(&stats).iter().skip(1).step_by(2).copied().collect();
        assert_close(&format!("lse {name}"), &lse, &want_lse, 1e-5, 1e-5);
        let (gq, gk, gv) = (
            zeros(&[b, sq, h, d]),
            zeros(&[b, sk, hkv, d]),
            zeros(&[b, sk, hkv, d]),
        );
        g.engine.flash_attention_v2_backward_with_stats(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &tdo,
            &gq,
            &gk,
            &gv,
            &stats,
            &opts,
            Some(&tmask),
        );
        let (rq, rk, rv) = (
            zeros(&[b, sq, h, d]),
            zeros(&[b, sk, hkv, d]),
            zeros(&[b, sk, hkv, d]),
        );
        g.engine.flash_attention_v2_backward_with(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &tdo,
            &rq,
            &rk,
            &rv,
            &opts,
            Some(&tmask),
        );
        let (gq, gk, gv) = (read(&gq), read(&gk), read(&gv));
        assert_attn_and_tail_close(&format!("dq {name}"), &gq, &want_dq, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dk {name}"), &gk, &want_dk, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dv {name}"), &gv, &want_dv, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(
            &format!("dq vs recompute {name}"),
            &gq,
            &read(&rq),
            d,
            1e-5,
            1e-4,
        );
        assert_attn_and_tail_close(
            &format!("dk vs recompute {name}"),
            &gk,
            &read(&rk),
            d,
            1e-5,
            1e-4,
        );
        assert_attn_and_tail_close(
            &format!("dv vs recompute {name}"),
            &gv,
            &read(&rv),
            d,
            1e-5,
            1e-4,
        );

        // RoPE fallback with saved stats (causal, GQA 4/2).
        let (b, sq, sk, h, hkv, pos) = (1usize, 19usize, 19usize, 4usize, 2usize, 5u32);
        let theta = 10_000.0f32;
        let seed = seed + 8;
        let q = rand_vec(b * sq * h * d, seed);
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        let dout = rand_vec(b * sq * h * d, seed + 3);
        let q_rot = cpu_rope_dir(&q, b, sq, h, d, pos as usize, 1.0);
        let k_rot = cpu_rope_dir(&k, b, sk, hkv, d, pos as usize, 1.0);
        let dims = (b, sq, sk, h, hkv, d);
        let (want_out, probs) = cpu_attention(&q_rot, &k_rot, &v, None, dims, causal_rule(true));
        let want_lse = cpu_attention_lse(&q_rot, &k_rot, None, dims, causal_rule(true));
        let (dq_rot, dk_rot, want_dv) =
            cpu_attention_backward(&q_rot, &k_rot, &v, &dout, &probs, dims);
        let want_dq = cpu_rope_dir(&dq_rot, b, sq, h, d, pos as usize, -1.0);
        let want_dk = cpu_rope_dir(&dk_rot, b, sk, hkv, d, pos as usize, -1.0);

        let (tq, tk, tv, tdo) = (
            upload(&q, &[b, sq, h, d]),
            upload(&k, &[b, sk, hkv, d]),
            upload(&v, &[b, sk, hkv, d]),
            upload(&dout, &[b, sq, h, d]),
        );
        let opts = AttentionOptions {
            causal: true,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, sq, h, d]);
        let stats = zeros(&[b, h, sq, 2]);
        g.engine.flash_attention_v2_rope_with_stats(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            Some(&stats),
            &opts,
            (theta, pos, None),
        );
        let name = format!("wide rope saved stats d{d}");
        assert_attn_and_tail_close(
            &format!("fwd {name}"),
            &read(&out),
            &want_out,
            d,
            1e-5,
            1e-3,
        );
        let lse: Vec<f32> = read(&stats).iter().skip(1).step_by(2).copied().collect();
        assert_close(&format!("lse {name}"), &lse, &want_lse, 1e-5, 1e-5);
        let (gq, gk, gv) = (
            zeros(&[b, sq, h, d]),
            zeros(&[b, sk, hkv, d]),
            zeros(&[b, sk, hkv, d]),
        );
        g.engine.flash_attention_v2_rope_backward_with_stats(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &tdo,
            [&gq, &gk, &gv],
            &stats,
            &opts,
            (theta, pos, None),
        );
        assert_attn_and_tail_close(&format!("dq {name}"), &read(&gq), &want_dq, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dk {name}"), &read(&gk), &want_dk, d, 1e-4, 1e-3);
        assert_attn_and_tail_close(&format!("dv {name}"), &read(&gv), &want_dv, d, 1e-4, 1e-3);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_wide_decode_and_f16_fallback_match_cpu() {
    let (_lock, g) = gpu();
    for &d in &WIDE_HEAD_DIMS {
        // One cached token (seq_k = 1, causal_offset = 0, causal, GQA 4/1).
        let (b, sk, pos, h, hkv) = (2usize, 1usize, 0usize, 4usize, 1usize);
        let seed = 5500 + (d * 16) as u64;
        let q = rand_vec(b * h * d, seed);
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        let opts = AttentionOptions {
            causal: true,
            causal_offset: pos as u32,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, 1, h, d]);
        g.engine.flash_attention_v2_with(
            &g.ctx,
            &upload(&q, &[b, 1, h, d]),
            &upload(&k, &[b, sk, hkv, d]),
            &upload(&v, &[b, sk, hkv, d]),
            &out,
            &opts,
            None,
        );
        let (want, _) = cpu_attention(&q, &k, &v, None, (b, 1, sk, h, hkv, d), |_, j| j <= pos);
        assert_attn_and_tail_close(
            &format!("wide decode 1-token d{d}"),
            &read(&out),
            &want,
            d,
            1e-5,
            1e-3,
        );

        // Multi-token cache (seq_k = 37, causal_offset = 36) with window and mask.
        let (b, sk, pos, h, hkv, window) = (2usize, 37usize, 36usize, 4usize, 2usize, 15usize);
        let seed = seed + 4;
        let q = rand_vec(b * h * d, seed);
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        let mut mask = vec![0.0f32; b * h * sk];
        for (i, m) in mask.iter_mut().enumerate() {
            let (batch, j) = (i / (h * sk), i % sk);
            *m = if batch == 1 && j % 7 == 0 {
                -1e9
            } else {
                0.1 * (j % 3) as f32
            };
        }
        let (tq, tk, tv, tmask) = (
            upload(&q, &[b, 1, h, d]),
            upload(&k, &[b, sk, hkv, d]),
            upload(&v, &[b, sk, hkv, d]),
            upload(&mask, &[b, h, 1, sk]),
        );
        for causal in [true, false] {
            let opts = AttentionOptions {
                causal,
                causal_offset: pos as u32,
                window: window as u32,
                ..AttentionOptions::default()
            };
            let out = zeros(&[b, 1, h, d]);
            g.engine
                .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, Some(&tmask));
            let visible = |_: usize, j: usize| (!causal || j <= pos) && pos.abs_diff(j) < window;
            let (want, _) = cpu_attention(&q, &k, &v, Some(&mask), (b, 1, sk, h, hkv, d), visible);
            assert_attn_and_tail_close(
                &format!("wide decode win+mask d{d} causal={causal}"),
                &read(&out),
                &want,
                d,
                1e-5,
                1e-3,
            );
        }

        // A cache of three key tiles whose scores rise, so that every later
        // tile scales down what the earlier ones summed.
        let long = 300usize;
        let q = rand_vec(b * h * d, seed + 3);
        let k = rand_vec(b * long * hkv * d, seed + 4);
        let v = rand_vec(b * long * hkv * d, seed + 5);
        let rising: Vec<f32> = (0..long).map(|j| 0.01 * j as f32).collect();
        let opts = AttentionOptions {
            causal: true,
            causal_offset: long as u32 - 1,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, 1, h, d]);
        g.engine.flash_attention_v2_with(
            &g.ctx,
            &upload(&q, &[b, 1, h, d]),
            &upload(&k, &[b, long, hkv, d]),
            &upload(&v, &[b, long, hkv, d]),
            &out,
            &opts,
            Some(&upload(&rising, &[1, 1, 1, long])),
        );
        let full_mask: Vec<f32> = (0..b * h).flat_map(|_| rising.iter().copied()).collect();
        let (want, _) = cpu_attention(
            &q,
            &k,
            &v,
            Some(&full_mask),
            (b, 1, long, h, hkv, d),
            |_, _| true,
        );
        assert_attn_and_tail_close(
            &format!("wide decode over three key tiles d{d}"),
            &read(&out),
            &want,
            d,
            1e-5,
            1e-3,
        );

        // Split decode and f16 cache readiness decline head_dim > 128.
        let opts = AttentionOptions {
            causal: true,
            causal_offset: pos as u32,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, 1, h, d]);
        let split_ran = g
            .engine
            .flash_attention_decode_split(&g.ctx, [&tq, &tk, &tv, &out], &opts, (128, u32::MAX, 1))
            .unwrap();
        let f16_ready = g.engine.kv_cache_f16_ready(&g.ctx, (h, hkv, d));
        if d > 128 {
            assert!(!split_ran, "decode_split ran at head_dim {d}");
            assert!(!f16_ready, "kv_cache_f16_ready was true at head_dim {d}");
        }
    }

    // Explicit f16 cache at head_dim = 256 widens and matches CPU on rounded K/V.
    let (b, sk, h, hkv, d) = (2usize, 37usize, 4usize, 2usize, 256usize);
    let k = rand_vec(b * sk * hkv * d, 5900);
    let v = rand_vec(b * sk * hkv * d, 5901);
    let k_f16 = UnifiedTensor::from_f32_as_f16(&g.ctx, &k, &[b, sk, hkv, d]);
    let v_f16 = UnifiedTensor::from_f32_as_f16(&g.ctx, &v, &[b, sk, hkv, d]);
    let k_ref = f16_round(&k);
    let v_ref = f16_round(&v);
    for (sq, pos, label) in [(1usize, 36usize, "decode"), (17, 0, "prefill")] {
        let q = rand_vec(b * sq * h * d, 5910 + sq as u64);
        let opts = AttentionOptions {
            causal: true,
            causal_offset: pos as u32,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, sq, h, d]);
        g.engine.flash_attention_v2_with(
            &g.ctx,
            &upload(&q, &[b, sq, h, d]),
            &k_f16,
            &v_f16,
            &out,
            &opts,
            None,
        );
        let (want, _) = cpu_attention(&q, &k_ref, &v_ref, None, (b, sq, sk, h, hkv, d), |i, j| {
            j <= i + pos
        });
        assert_attn_and_tail_close(
            &format!("wide f16 widen {label} d{d}"),
            &read(&out),
            &want,
            d,
            1e-5,
            1e-3,
        );
    }
}

// ---------------------------------------------------------------------------
// Quantisation
// ---------------------------------------------------------------------------

fn bytes_tensor(bytes: &[u8], shape: &[usize]) -> UnifiedTensor {
    UnifiedTensor::from_bytes(&gpu().1.ctx, bytes, shape)
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn dequantize_u8_matches_cpu() {
    let (_lock, g) = gpu();
    let n = 4 * 300;
    let bytes: Vec<u8> = (0..n).map(|i| (i * 37 % 256) as u8).collect();
    let out = zeros(&[n]);
    g.engine
        .dequantize(&g.ctx, &bytes_tensor(&bytes, &[n]), &out);
    let want: Vec<f32> = bytes.iter().map(|b| *b as f32).collect();
    assert_close("dequantize", &read(&out), &want, 0.0, 0.0);
}

fn check_affine_dequant(n: usize) {
    let (_lock, g) = gpu();
    let groups = n.div_ceil(64);
    let bytes: Vec<u8> = (0..n).map(|i| (i * 131 % 256) as u8).collect();
    let scales = rand_vec(groups, 32);
    let biases = rand_vec(groups, 33);
    let w = bytes_tensor(&bytes, &[n / 4]);
    let s = upload(&scales, &[groups]);
    let bi = upload(&biases, &[groups]);
    let out = UnifiedTensor::empty(&g.ctx, &[n]);
    g.engine
        .affine_dequantize(&g.ctx, w.buffer(), s.buffer(), bi.buffer(), &out);
    let want: Vec<f32> = (0..n)
        .map(|i| bytes[i] as f32 * scales[i / 64] + biases[i / 64])
        .collect();
    assert_close(
        &format!("affine_dequantize n={n}"),
        &read(&out),
        &want,
        1e-5,
        1e-5,
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn affine_dequantize_matches_cpu() {
    let _lock = gpu_lock::lock();
    check_affine_dequant(64 * 37);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn affine_dequantize_large_uses_2d_dispatch() {
    let _lock = gpu_lock::lock();
    // More than 65535 workgroups of 64 threads.
    check_affine_dequant(65535 * 64 + 64 * 10);
}

// ---------------------------------------------------------------------------
// Losses, reductions, optimisers and misc
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn cross_entropy_matches_cpu() {
    let (_lock, g) = gpu();
    for &(vocab, target) in &[(1usize, 0u32), (10, 3), (5000, 4321), (32_768, 17_001)] {
        let logits: Vec<f32> = rand_vec(vocab, vocab as u64)
            .iter()
            .map(|v| v * 5.0)
            .collect();
        let tl = upload(&logits, &[vocab]);
        let loss = zeros(&[1]);
        g.engine.cross_entropy_loss(&g.ctx, &tl, target, &loss);
        let p = cpu_softmax_rows(&logits, vocab);
        let want_loss = -p[target as usize].ln();
        assert_close("ce loss", &read(&loss), &[want_loss], 1e-4, 1e-4);

        let grad = zeros(&[vocab]);
        g.engine.cross_entropy_backward(&g.ctx, &tl, target, &grad);
        let mut want = p.clone();
        want[target as usize] -= 1.0;
        assert_close("ce grad", &read(&grad), &want, 1e-6, 1e-4);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn top_k_matches_cpu() {
    let (_lock, g) = gpu();
    let x = rand_vec(500, 34);
    let k = 5;
    let out = zeros(&[k]);
    g.engine.top_k(&g.ctx, &upload(&x, &[500]), &out, k as u32);
    let got: Vec<u32> = read(&out).iter().map(|v| v.to_bits()).collect();
    let mut idx: Vec<u32> = (0..500).collect();
    idx.sort_by(|a, b| x[*b as usize].total_cmp(&x[*a as usize]));
    assert_eq!(got, idx[..k].to_vec());

    // Tied maxima resolve to lower index first across workgroup threads.
    let mut tied = vec![-1.0f32; 600];
    for &pos in &[7usize, 263, 519, 42] {
        tied[pos] = 5.0;
    }
    tied[300] = 9.0;
    let out_tied = zeros(&[5]);
    g.engine.top_k(&g.ctx, &upload(&tied, &[600]), &out_tied, 5);
    let got_tied: Vec<u32> = read(&out_tied).iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_tied, vec![300, 7, 42, 263, 519]);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn conv1d_matches_cpu() {
    let (_lock, g) = gpu();
    let (dim, seq) = (6, 21);
    let x = rand_vec(dim * seq, 35);
    let w = rand_vec(dim * 3, 36);
    let bias = rand_vec(dim, 37);
    let out = zeros(&[dim, seq]);
    g.engine.conv1d(
        &g.ctx,
        &upload(&x, &[dim, seq]),
        &upload(&w, &[dim, 3]),
        &upload(&bias, &[dim]),
        &out,
    );
    // Depthwise, kernel 3, padding 1: y[d,s] = b[d] + sum_k w[d,k] x[d, s+k-1]
    let mut want = vec![0.0; dim * seq];
    for d in 0..dim {
        for s in 0..seq {
            let mut acc = bias[d];
            for kk in 0..3 {
                let i = s as isize + kk as isize - 1;
                if i >= 0 && (i as usize) < seq {
                    acc += w[d * 3 + kk] * x[d * seq + i as usize];
                }
            }
            want[d * seq + s] = acc;
        }
    }
    assert_close("conv1d", &read(&out), &want, 1e-5, 1e-5);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn conv1d_backward_matches_cpu() {
    let (_lock, g) = gpu();
    for (dim, seq, seed) in [(4usize, 1usize, 901u64), (6, 21, 902), (8, 531, 903)] {
        let x = rand_vec(dim * seq, seed);
        let w = rand_vec(dim * 3, seed + 10);
        let go = rand_vec(dim * seq, seed + 20);
        let gx = zeros(&[dim, seq]);
        let gw = zeros(&[dim, 3]);
        let gb = zeros(&[dim]);
        g.engine.conv1d_backward(
            &g.ctx,
            &upload(&x, &[dim, seq]),
            &upload(&w, &[dim, 3]),
            &upload(&go, &[dim, seq]),
            &gx,
            &gw,
            &gb,
        );
        let mut want_gx = vec![0.0f32; dim * seq];
        let mut want_gw = vec![0.0f32; dim * 3];
        let mut want_gb = vec![0.0f32; dim];
        for d in 0..dim {
            let mut b_acc = 0.0f64;
            let mut w_acc = [0.0f64; 3];
            for s in 0..seq {
                let gv = go[d * seq + s] as f64;
                b_acc += gv;
                let mut x_acc = 0.0f64;
                for kk in 0..3 {
                    let i = s as isize + kk as isize - 1;
                    if i >= 0 && (i as usize) < seq {
                        w_acc[kk] += gv * x[d * seq + i as usize] as f64;
                    }
                    let j = s as isize + 1 - kk as isize;
                    if j >= 0 && (j as usize) < seq {
                        x_acc += go[d * seq + j as usize] as f64 * w[d * 3 + kk] as f64;
                    }
                }
                want_gx[d * seq + s] = x_acc as f32;
            }
            for kk in 0..3 {
                want_gw[d * 3 + kk] = w_acc[kk] as f32;
            }
            want_gb[d] = b_acc as f32;
        }
        assert_close("conv1d_bw gx", &read(&gx), &want_gx, 1e-4, 1e-4);
        assert_close("conv1d_bw gw", &read(&gw), &want_gw, 1e-4, 1e-4);
        assert_close("conv1d_bw gb", &read(&gb), &want_gb, 1e-4, 1e-4);
    }
}

/// An input with fewer rows than the weight has: the kernels work on the
/// rows the input holds and touch nothing past them. A backend that clamps
/// an index past the end of a buffer would otherwise write into the last
/// element of the input's own data.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn conv1d_stays_inside_an_input_with_fewer_rows_than_the_weight() {
    let (_lock, g) = gpu();
    let (dim, seq) = (32usize, 32usize);
    for rows in [1usize, 5, 9, 11, 16, 31] {
        let x = rand_vec(rows * seq, 910 + rows as u64);
        let w = rand_vec(dim * 3, 920 + rows as u64);
        let bias = rand_vec(dim, 930 + rows as u64);
        let go = rand_vec(rows * seq, 940 + rows as u64);
        let (xt, wt) = (upload(&x, &[rows, seq]), upload(&w, &[dim, 3]));

        let out = zeros(&[rows, seq]);
        g.engine
            .conv1d(&g.ctx, &xt, &wt, &upload(&bias, &[dim]), &out);
        let gx = zeros(&[rows, seq]);
        let gw = zeros(&[dim, 3]);
        let gb = zeros(&[dim]);
        g.engine
            .conv1d_backward(&g.ctx, &xt, &wt, &upload(&go, &[rows, seq]), &gx, &gw, &gb);

        // Rows past the input keep the zeros of their gradients.
        let mut want = vec![0.0f32; rows * seq];
        let mut want_gx = vec![0.0f32; rows * seq];
        let mut want_gw = vec![0.0f32; dim * 3];
        let mut want_gb = vec![0.0f32; dim];
        for d in 0..rows {
            let mut b_acc = 0.0f64;
            let mut w_acc = [0.0f64; 3];
            for s in 0..seq {
                let gv = go[d * seq + s] as f64;
                b_acc += gv;
                let mut acc = bias[d];
                let mut x_acc = 0.0f64;
                for kk in 0..3 {
                    let i = s as isize + kk as isize - 1;
                    if i >= 0 && (i as usize) < seq {
                        acc += w[d * 3 + kk] * x[d * seq + i as usize];
                        w_acc[kk] += gv * x[d * seq + i as usize] as f64;
                    }
                    let j = s as isize + 1 - kk as isize;
                    if j >= 0 && (j as usize) < seq {
                        x_acc += go[d * seq + j as usize] as f64 * w[d * 3 + kk] as f64;
                    }
                }
                want[d * seq + s] = acc;
                want_gx[d * seq + s] = x_acc as f32;
            }
            for kk in 0..3 {
                want_gw[d * 3 + kk] = w_acc[kk] as f32;
            }
            want_gb[d] = b_acc as f32;
        }
        let name = |part: &str| format!("conv1d {part}, {rows} rows");
        assert_close(&name("out"), &read(&out), &want, 1e-5, 1e-5);
        assert_close(&name("gx"), &read(&gx), &want_gx, 1e-4, 1e-4);
        assert_close(&name("gw"), &read(&gw), &want_gw, 1e-4, 1e-4);
        assert_close(&name("gb"), &read(&gb), &want_gb, 1e-4, 1e-4);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn optimizers_match_cpu() {
    let (_lock, g) = gpu();
    let n = ELEMWISE_LEN;
    let w = rand_vec(n, 38);
    let grad = rand_vec(n, 39);

    let tw = upload(&w, &[n]);
    g.engine.sgd_update(&g.ctx, &tw, &upload(&grad, &[n]), 0.1);
    let want: Vec<f32> = w.iter().zip(&grad).map(|(w, g)| w - 0.1 * g).collect();
    assert_close("sgd", &read(&tw), &want, 1e-6, 1e-6);

    let m0 = rand_vec(n, 40);
    let v0: Vec<f32> = rand_vec(n, 41).iter().map(|v| v.abs()).collect();
    let p = AdamParams {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        t: 3.0,
        _pad: [0.0; 2],
    };
    let (tw, tm, tv) = (upload(&w, &[n]), upload(&m0, &[n]), upload(&v0, &[n]));
    g.engine
        .adamw_update(&g.ctx, &tw, &upload(&grad, &[n]), &tm, &tv, &p);
    let (mut ww, mut wm, mut wv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let m = p.beta1 * m0[i] + (1.0 - p.beta1) * grad[i];
        let v = p.beta2 * v0[i] + (1.0 - p.beta2) * grad[i] * grad[i];
        let mh = m / (1.0 - p.beta1.powf(p.t));
        let vh = v / (1.0 - p.beta2.powf(p.t));
        ww[i] = w[i] - p.lr * (mh / (vh.sqrt() + p.eps) + p.weight_decay * w[i]);
        wm[i] = m;
        wv[i] = v;
    }
    assert_close("adamw m", &read(&tm), &wm, 1e-6, 1e-5);
    assert_close("adamw v", &read(&tv), &wv, 1e-6, 1e-5);
    assert_close("adamw w", &read(&tw), &ww, 1e-5, 1e-4);

    // Large step count t where bias correction approaches 1.0 in f64.
    let p_late = AdamParams { t: 10_000.0, ..p };
    let (tw2, tm2, tv2) = (upload(&w, &[n]), upload(&m0, &[n]), upload(&v0, &[n]));
    g.engine
        .adamw_update(&g.ctx, &tw2, &upload(&grad, &[n]), &tm2, &tv2, &p_late);
    let ib1 = (1.0 / (1.0 - f64::from(p_late.beta1).powf(f64::from(p_late.t)))) as f32;
    let ib2 = (1.0 / (1.0 - f64::from(p_late.beta2).powf(f64::from(p_late.t)))) as f32;
    let mut ww2 = vec![0.0; n];
    for i in 0..n {
        let m = p_late.beta1 * m0[i] + (1.0 - p_late.beta1) * grad[i];
        let v = p_late.beta2 * v0[i] + (1.0 - p_late.beta2) * grad[i] * grad[i];
        let mh = m * ib1;
        let vh = v * ib2;
        ww2[i] = w[i] - p_late.lr * (mh / (vh.sqrt() + p_late.eps) + p_late.weight_decay * w[i]);
    }
    assert_close("adamw late w", &read(&tw2), &ww2, 1e-5, 1e-4);
}

/// A range whose end does not fit the kernel's 32-bit index is an error, and
/// nothing is dispatched: the weights, the moments and the gradient stay as
/// they were.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
#[cfg(target_pointer_width = "64")]
fn adamw_update_range_refuses_an_end_past_u32() {
    let (_lock, g) = gpu();
    let n = 8;
    let w = rand_vec(n, 44);
    let (tw, tm, tv) = (
        upload(&w, &[n]),
        upload(&vec![0.0; n], &[n]),
        upload(&vec![0.0; n], &[n]),
    );
    let p = AdamParams {
        lr: 1e-2,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        t: 1.0,
        _pad: [0.0; 2],
    };
    let grad = upload(&rand_vec(n, 45), &[n]);
    let end = u32::MAX as usize + 1;
    let err = g
        .engine
        .adamw_update_range(&g.ctx, &tw, &grad, &tm, &tv, &p, 0..end)
        .unwrap_err();
    assert_eq!(
        err,
        "the end of the element range, 4294967296, does not fit the 32-bit index of the AdamW kernel"
    );
    assert_eq!(read(&tw), w, "the weights changed");
    assert_eq!(read(&tm), vec![0.0; n], "the first moment changed");
    // A range inside the buffer still updates only its own elements.
    g.engine
        .adamw_update_range(&g.ctx, &tw, &grad, &tm, &tv, &p, 2..5)
        .unwrap();
    let after = read(&tw);
    assert_eq!(&after[..2], &w[..2]);
    assert_eq!(&after[5..], &w[5..]);
    assert_ne!(&after[2..5], &w[2..5]);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn gradient_utilities_match_cpu() {
    let (_lock, g) = gpu();
    let n = ELEMWISE_LEN;
    let a = rand_vec(n, 42);
    let b = rand_vec(n, 43);

    let ta = upload(&a, &[n]);
    g.engine.gradient_accumulate(&g.ctx, &ta, &upload(&b, &[n]));
    let sum: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    assert_close("grad_accumulate", &read(&ta), &sum, 1e-6, 1e-6);

    g.engine.gradient_scale(&g.ctx, &ta, 0.5);
    let half: Vec<f32> = sum.iter().map(|v| v * 0.5).collect();
    assert_close("grad_scale", &read(&ta), &half, 1e-6, 1e-6);

    g.engine.clip_grad_by_norm(&g.ctx, &ta, 0.25);
    let q: Vec<f32> = half.iter().map(|v| v * 0.25).collect();
    assert_close("clip_grad", &read(&ta), &q, 1e-6, 1e-6);

    let dst = zeros(&[2 * n]);
    g.engine.copy_tensor(&g.ctx, &upload(&a, &[n]), &dst, n * 4);
    let mut want = vec![0.0; n];
    want.extend_from_slice(&a);
    assert_close("copy_tensor", &read(&dst), &want, 0.0, 0.0);

    let slice_dst = zeros(&[n]);
    let src_t = upload(&a, &[n]);
    g.engine
        .copy_tensor_slice(&g.ctx, &src_t, 5 * 4, &slice_dst, 2 * 4, 12 * 4);
    g.engine
        .copy_tensor_slice(&g.ctx, &src_t, 0, &slice_dst, 0, 0);
    let mut want_slice = vec![0.0; n];
    want_slice[2..14].copy_from_slice(&a[5..17]);
    assert_close(
        "copy_tensor_slice",
        &read(&slice_dst),
        &want_slice,
        0.0,
        0.0,
    );
}

/// CPU copy of the WGSL `hash3` used for attention dropout.
fn hash3(x: u32, y: u32, z: u32) -> f32 {
    let lcg = |v: u32| v.wrapping_mul(1664525).wrapping_add(1013904223);
    let (mut a, mut b, mut c) = (lcg(x), lcg(y), lcg(z));
    a = a.wrapping_add(b.wrapping_mul(c));
    b = b.wrapping_add(c.wrapping_mul(a));
    c = c.wrapping_add(a.wrapping_mul(b));
    a ^= a >> 16;
    b ^= b >> 16;
    c ^= c >> 16;
    a.wrapping_add(b).wrapping_add(c) as f32 * 2.328_306_4e-10
}

/// CPU copy of the WGSL `fmix32` (Murmur3 finalizer).
fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// CPU copy of the WGSL `dropout_scale` keep decision.
fn dropout_keep(prob: f32, seed: u64, bh: u32, q: u32, k: u32) -> bool {
    let key = fmix32(seed as u32 ^ fmix32((seed >> 32) as u32 ^ 0x9e37_79b9));
    hash3(bh ^ key, q, k) >= prob
}

/// The `[seq_q, seq_k]` keep mask the forward kernel draws for `seed`,
/// read back through the output: zero scores give uniform weights, and
/// one-hot values (`head_dim == seq_k`) put weight j of row i in out[i, j].
fn dropout_mask(prob: f32, seed: u64, sq: usize, sk: usize) -> Vec<bool> {
    let (_lock, g) = gpu();
    let q = vec![0.0f32; sq * sk];
    let k = vec![0.0f32; sk * sk];
    let v: Vec<f32> = (0..sk * sk)
        .map(|i| if i / sk == i % sk { 1.0 } else { 0.0 })
        .collect();
    let out = zeros(&[1, sq, 1, sk]);
    g.engine.flash_attention_v2(
        &g.ctx,
        &upload(&q, &[1, sq, 1, sk]),
        &upload(&k, &[1, sk, 1, sk]),
        &upload(&v, &[1, sk, 1, sk]),
        &out,
        false,
        prob,
        seed,
        None,
    );
    read(&out).iter().map(|&x| x > 0.0).collect()
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_dropout_masks_of_nearby_seeds_are_unrelated() {
    let _lock = gpu_lock::lock();
    // Masks used to hash (bh, q, k + seed): seed + 1 gave the mask of seed
    // shifted by one key, and seeds equal in their low 32 bits gave the same
    // mask. At p = 0.5 two unrelated masks agree at about half the positions.
    let (prob, sq, sk) = (0.5f32, 64, 32);
    let seed = 1000u64;
    let a = dropout_mask(prob, seed, sq, sk);
    for (idx, &kept) in a.iter().enumerate() {
        let want = dropout_keep(prob, seed, 0, (idx / sk) as u32, (idx % sk) as u32);
        assert_eq!(kept, want, "mask differs from the CPU reference at {idx}");
    }
    let kept = a.iter().filter(|&&x| x).count() as f32 / a.len() as f32;
    assert!((kept - 0.5).abs() < 0.1, "kept fraction {kept}");

    let agree = |pairs: &mut dyn Iterator<Item = (bool, bool)>| {
        let (mut same, mut n) = (0usize, 0usize);
        for (x, y) in pairs {
            same += (x == y) as usize;
            n += 1;
        }
        same as f32 / n as f32
    };
    let b = dropout_mask(prob, seed + 1, sq, sk);
    let shifted = agree(
        &mut (0..sq)
            .flat_map(|i| (1..sk).map(move |j| (i, j)))
            .map(|(i, j)| (a[i * sk + j], b[i * sk + j - 1])),
    );
    assert!(
        (shifted - 0.5).abs() < 0.1,
        "mask(seed + 1) is a shifted copy of mask(seed): agreement {shifted}"
    );
    let same_pos = agree(&mut a.iter().copied().zip(b.iter().copied()));
    assert!(
        (same_pos - 0.5).abs() < 0.1,
        "seed + 1 agreement {same_pos}"
    );
    let high = dropout_mask(prob, seed + (1 << 32), sq, sk);
    let high_agree = agree(&mut a.iter().copied().zip(high.iter().copied()));
    assert!(
        (high_agree - 0.5).abs() < 0.1,
        "high seed bits ignored: agreement {high_agree}"
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_mask_and_dropout_forward_backward_match_cpu() {
    let (_lock, g) = gpu();
    let (b, sq, sk, h, hkv, d) = (2, 21, 21, 4, 2, 32);
    // Both seed halves non-zero, so the kernels must read all 64 bits.
    let (prob, seed) = (0.2f32, 0x9E37_79B9_0000_004Du64);
    let q = rand_vec(b * sq * h * d, 44);
    let k = rand_vec(b * sk * hkv * d, 45);
    let v = rand_vec(b * sk * hkv * d, 46);
    let dout = rand_vec(b * sq * h * d, 47);
    // [batch, 1, 1, seq_k] padding mask, broadcast over heads and queries.
    let mask: Vec<f32> = (0..b * sk)
        .map(|i| {
            if i / sk == 1 && i % sk >= 17 {
                -1e9
            } else {
                0.0
            }
        })
        .collect();
    let mask_full: Vec<f32> = (0..b * h * sq * sk)
        .map(|i| mask[(i / (h * sq * sk)) * sk + i % sk])
        .collect();

    let (_, probs) = cpu_attention(
        &q,
        &k,
        &v,
        Some(&mask_full),
        (b, sq, sk, h, hkv, d),
        causal_rule(true),
    );
    let scale = 1.0 / (d as f32).sqrt();
    let keep = |bh: usize, i: usize, j: usize| {
        if dropout_keep(prob, seed, bh as u32, i as u32, j as u32) {
            1.0 / (1.0 - prob)
        } else {
            0.0
        }
    };
    let mut out = vec![0.0f32; q.len()];
    let (mut dq, mut dk, mut dv) = (
        vec![0.0f32; q.len()],
        vec![0.0; k.len()],
        vec![0.0; v.len()],
    );
    let mut row = 0;
    for bi in 0..b {
        for hi in 0..h {
            let kh = hi / (h / hkv);
            for i in 0..sq {
                let p = &probs[row];
                row += 1;
                let qo = ((bi * sq + i) * h + hi) * d;
                let kvo = |j: usize| ((bi * sk + j) * hkv + kh) * d;
                for (j, pj) in p.iter().enumerate() {
                    let m = keep(bi * h + hi, i, j);
                    for x in 0..d {
                        out[qo + x] += pj * m * v[kvo(j) + x];
                    }
                }
                let delta: f32 = (0..d).map(|x| dout[qo + x] * out[qo + x]).sum();
                for (j, pj) in p.iter().enumerate() {
                    let m = keep(bi * h + hi, i, j);
                    let dov: f32 = (0..d).map(|x| dout[qo + x] * v[kvo(j) + x]).sum();
                    let ds = pj * (m * dov - delta) * scale;
                    for x in 0..d {
                        dv[kvo(j) + x] += pj * m * dout[qo + x];
                        dq[qo + x] += ds * k[kvo(j) + x];
                        dk[kvo(j) + x] += ds * q[qo + x];
                    }
                }
            }
        }
    }

    let (tq, tk, tv) = (
        upload(&q, &[b, sq, h, d]),
        upload(&k, &[b, sk, hkv, d]),
        upload(&v, &[b, sk, hkv, d]),
    );
    let tmask = upload(&mask, &[b, 1, 1, sk]);
    let tout = zeros(&[b, sq, h, d]);
    g.engine
        .flash_attention_v2(&g.ctx, &tq, &tk, &tv, &tout, true, prob, seed, Some(&tmask));
    assert_close("dropout fwd", &read(&tout), &out, 1e-5, 1e-3);

    let (gq, gk, gv) = (
        zeros(&[b, sq, h, d]),
        zeros(&[b, sk, hkv, d]),
        zeros(&[b, sk, hkv, d]),
    );
    let opts = AttentionOptions {
        causal: true,
        dropout_prob: prob,
        seed,
        ..AttentionOptions::default()
    };
    g.engine.flash_attention_v2_backward_with(
        &g.ctx,
        &tq,
        &tk,
        &tv,
        &tout,
        &upload(&dout, &[b, sq, h, d]),
        &gq,
        &gk,
        &gv,
        &opts,
        Some(&tmask),
    );
    assert_close("dropout dq", &read(&gq), &dq, 1e-4, 1e-3);
    assert_close("dropout dk", &read(&gk), &dk, 1e-4, 1e-3);
    assert_close("dropout dv", &read(&gv), &dv, 1e-4, 1e-3);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn flash_attention_v2_offset_and_window_match_cpu() {
    let (_lock, g) = gpu();
    // (seq_q, seq_k, causal, causal_offset, window)
    let cases = [
        (1, 40, true, 39, 0),   // decode one token against a filled cache
        (5, 64, true, 20, 0),   // chunk at positions 20..25 of a 64-slot cache
        (50, 50, true, 0, 8),   // causal sliding window
        (37, 37, false, 0, 5),  // two-sided window
        (70, 90, true, 10, 33), // offset + window, several key tiles
    ];
    let (b, h, hkv, d) = (1, 4, 2, 32);
    for (sq, sk, causal, offset, window) in cases {
        let dims = (b, sq, sk, h, hkv, d);
        let q = rand_vec(b * sq * h * d, 48);
        let k = rand_vec(b * sk * hkv * d, 49);
        let v = rand_vec(b * sk * hkv * d, 50);
        let dout = rand_vec(b * sq * h * d, 51);
        let visible = |i: usize, j: usize| {
            let qa = i + offset as usize;
            (!causal || j <= qa) && (window == 0 || qa.abs_diff(j) < window as usize)
        };
        let (want, probs) = cpu_attention(&q, &k, &v, None, dims, visible);
        let (want_dq, want_dk, want_dv) = cpu_attention_backward(&q, &k, &v, &dout, &probs, dims);

        let opts = AttentionOptions {
            causal,
            causal_offset: offset,
            window,
            ..AttentionOptions::default()
        };
        let (tq, tk, tv) = (
            upload(&q, &[b, sq, h, d]),
            upload(&k, &[b, sk, hkv, d]),
            upload(&v, &[b, sk, hkv, d]),
        );
        let out = zeros(&[b, sq, h, d]);
        g.engine
            .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, None);
        let name = format!("q{sq} k{sk} causal={causal} offset={offset} window={window}");
        assert_close(&format!("fwd {name}"), &read(&out), &want, 1e-5, 1e-3);

        let (gq, gk, gv) = (
            zeros(&[b, sq, h, d]),
            zeros(&[b, sk, hkv, d]),
            zeros(&[b, sk, hkv, d]),
        );
        g.engine.flash_attention_v2_backward_with(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &upload(&dout, &[b, sq, h, d]),
            &gq,
            &gk,
            &gv,
            &opts,
            None,
        );
        assert_close(&format!("dq {name}"), &read(&gq), &want_dq, 1e-4, 1e-3);
        assert_close(&format!("dk {name}"), &read(&gk), &want_dk, 1e-4, 1e-3);
        assert_close(&format!("dv {name}"), &read(&gv), &want_dv, 1e-4, 1e-3);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn large_dispatches_use_a_2d_grid() {
    let (_lock, g) = gpu();
    // More than 65535 workgroups of 64 threads.
    let n = 65535 * 64 * 2 + 3;
    let a = rand_vec(n, 52);
    let b = rand_vec(n, 53);
    let out = zeros(&[n]);
    g.engine
        .add(&g.ctx, &upload(&a, &[n]), &upload(&b, &[n]), &out);
    let got = read(&out);
    for i in [0, n / 2, n - 1] {
        assert_eq!(got[i], a[i] + b[i], "add[{i}]");
    }
    g.engine.silu(&g.ctx, &upload(&a, &[n]), &out);
    let got = read(&out);
    for i in [0, n / 3, n - 1] {
        assert!((got[i] - a[i] * sigmoid(a[i])).abs() < 1e-6, "silu[{i}]");
    }

    // More than 65535 rows for the row-wise kernels.
    let (rows, len) = (70_000, 3);
    let x = rand_vec(rows * len, 54);
    let out = zeros(&[rows, len]);
    g.engine.softmax(&g.ctx, &upload(&x, &[rows, len]), &out);
    assert_close(
        "softmax 70k rows",
        &read(&out),
        &cpu_softmax_rows(&x, len),
        1e-6,
        1e-4,
    );
    let w = vec![1.0f32; len];
    g.engine
        .rms_norm(&g.ctx, &upload(&x, &[rows, len]), &upload(&w, &[len]), &out);
    assert_close(
        "rms_norm 70k rows",
        &read(&out),
        &cpu_rms_norm(&x, &w, len, 1e-5),
        1e-5,
        1e-4,
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn self_check_passes_and_an_adapter_is_selected() {
    let (_lock, g) = gpu();
    for r in pollster::block_on(ferrotensor_backend::adapters::self_check(&g.ctx)).unwrap() {
        assert!(
            r.passed(),
            "{}: max error {} > {}",
            r.name,
            r.max_abs_err,
            r.tolerance
        );
    }
    let adapters = ferrotensor_backend::adapters::list_adapters();
    assert!(!adapters.is_empty());
    assert_eq!(
        adapters.iter().filter(|a| a.selected).count(),
        1,
        "{adapters:#?}"
    );
}

// ---------------------------------------------------------------------------
// Batched submission
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn write_data_runs_after_recorded_reads() {
    let (_lock, g) = gpu();
    let a = upload(&[1.0, 2.0, 3.0], &[3]);
    let b = zeros(&[3]);
    // The copy is only recorded; the write must not overtake it.
    g.engine.copy_tensor(&g.ctx, &a, &b, 0);
    a.write_data(&g.ctx, bytemuck::cast_slice(&[9.0f32, 9.0, 9.0]));
    assert_eq!(read(&b), vec![1.0, 2.0, 3.0]);
    assert_eq!(read(&a), vec![9.0, 9.0, 9.0]);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn long_op_chains_keep_their_order() {
    // More ops than one submission holds, each depending on the last.
    let (_lock, g) = gpu();
    let one = upload(&[1.0; 64], &[64]);
    let mut x = zeros(&[64]);
    for _ in 0..1000 {
        let y = UnifiedTensor::empty(&g.ctx, &[64]);
        g.engine.add(&g.ctx, &x, &one, &y);
        x = y;
    }
    assert_eq!(read(&x), vec![1000.0; 64]);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q4_upload_rejects_non_matrix_shapes() {
    let (_lock, g) = gpu();
    let err =
        UnifiedTensor::from_f32_as_q4(&g.ctx, &[0.0; 8], &[2, 2, 2], Q4Group::DEFAULT).unwrap_err();
    assert_eq!(err, q4::Q4Error::NotMatrix { rank: 3 });
}

// ---------------------------------------------------------------------------
// Decoding one token
// ---------------------------------------------------------------------------

/// `(k, n)` of one-row products: K off the 16 threads that split it, N of
/// 1, odd N, and N as wide as a vocabulary.
const MATVEC_SHAPES: &[(usize, usize)] = &[
    (1, 1),
    (7, 1),
    (5, 7),
    (33, 129),
    (576, 576),
    (1000, 3),
    (64, 49_152),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matvec_matches_cpu_for_every_storage_kind() {
    // One-row products run the matrix-vector kernels. Each storage kind is
    // compared with the host product on the weights as the kernel sees
    // them: rounded to f16, or through the 4-bit round trip.
    let (_lock, g) = gpu();
    for (seed, &(k, n)) in MATVEC_SHAPES.iter().enumerate() {
        let x = rand_vec(k, 2000 + seed as u64);
        let w: Vec<f32> = rand_vec(k * n, 2100 + seed as u64)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let xt = upload(&x, &[1, k]);
        let check = |kind: &str, w_stored: &UnifiedTensor, w_seen: &[f32]| {
            let y = zeros(&[1, n]);
            match w_stored.dtype {
                DType::FP32 => g.engine.matmul(&g.ctx, &xt, w_stored, &y),
                DType::FP16 => g.engine.matmul_f16b(&g.ctx, &xt, w_stored, &y),
                DType::Q4 => g.engine.matmul_q4b(&g.ctx, &xt, w_stored, &y),
                DType::Q8 => g.engine.matmul_q8b(&g.ctx, &xt, w_stored, &y),
            }
            assert_close(
                &format!("matvec {kind} 1x{k}x{n}"),
                &read(&y),
                &cpu_matmul(&x, w_seen, 1, k, n),
                1e-4,
                1e-4,
            );
        };
        check("f32", &upload(&w, &[k, n]), &w);
        let w_h = UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n]);
        check("f16", &w_h, &f16_round(&w));
        for size in Q4Group::SIZES {
            let group = Q4Group::new(size).unwrap();
            let w_q = UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[k, n], group).unwrap();
            check(&format!("q4 G={size}"), &w_q, &q4_round(&w, k, n, group));
        }
    }
}

/// `(name, k, n)` of the one-row products the decode matvec is tested on: the
/// SmolLM2 projections, then shapes that stress its tiling. A thread loads
/// 4 rows of 8 columns and a workgroup covers 16 columns, so K off a
/// multiple of 4 reaches the tail of the K loop, and N of 8 times an odd
/// number leaves the last workgroup one block of columns short. The last two
/// shapes have N off a multiple of 8, which the router keeps on the
/// previous kernel.
const DECODE_SHAPES: &[(&str, usize, usize)] = &[
    ("135M q/o", 576, 576),
    ("135M k/v", 576, 192),
    ("135M gate/up", 576, 1536),
    ("135M down", 1536, 576),
    ("1.7B q/k/v/o", 2048, 2048),
    ("1.7B gate/up", 2048, 8192),
    ("1.7B down", 8192, 2048),
    ("1.7B lm_head", 2048, 49152),
    ("K 130", 130, 136),
    ("K 131", 131, 264),
    ("K 1001, N 200", 1001, 200),
    ("N 152", 640, 152),
    ("N 8", 192, 8),
    ("K 577, N 97", 577, 97),
    ("K 130, N 131", 130, 131),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_matches_f64_at_smollm2_shapes() {
    // One row against a [K, N] weight runs the decode matvec when the router
    // takes the shape. Each shape runs as the router sends it, on the
    // previous kernel, and on both variants of the decode matvec (the
    // subgroup one only where the device has fixed-size subgroups), with
    // f16 and f32 weights, and with the plain store and with
    // `0.5 * product + 0.25 * out`. The store starts from an `out` of NaN,
    // so a read of `out` with beta = 0 fails. The reference is f64 on the
    // f16-rounded weight. The tolerance of 1e-3 + 1e-4 * |want| is far above
    // the f32 summation noise (about 1e-5 at K = 8192, where an output has
    // a magnitude near 5) and far below the 0.03 or so that one wrong product
    // moves an output by.
    let (_lock, g) = gpu();
    let mut forced = vec![MatmulPath::DecodeMatvec { subgroup: false }];
    if g.engine.decode_matvec_subgroup_size().is_some() {
        forced.push(MatmulPath::DecodeMatvec { subgroup: true });
    }
    // A kernel binds a whole buffer, so a weight, input or output larger than
    // the device's storage binding limit cannot run on it (software Vulkan
    // allows 128 MiB, the 2048 x 49152 f16 weight is 192 MiB). Such a shape
    // is skipped there, with a message, and runs where the limit allows.
    let limit = g.ctx.device.limits().max_storage_buffer_binding_size;
    let fits = |name: &str, kind: &str, bytes: usize| {
        let ok = bytes as u64 <= limit;
        if !ok {
            eprintln!(
                "skipping {name} {kind}: a buffer of {bytes} bytes is over this device's \
                 max_storage_buffer_binding_size of {limit}"
            );
        }
        ok
    };
    for (seed, &(name, k, n)) in DECODE_SHAPES.iter().enumerate() {
        let seed = seed as u64;
        let io_bytes = 4 * k.max(n);
        let f16_fits = fits(name, "f16", (2 * k * n).max(io_bytes));
        let f32_fits = k * n <= 4_000_000 && fits(name, "f32", (4 * k * n).max(io_bytes));
        if !f16_fits && !f32_fits {
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 8000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let mut weights = Vec::new();
        if f16_fits {
            weights.push((
                "f16",
                UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n]),
                f16_round(&w),
            ));
        }
        if f32_fits {
            weights.push(("f32", upload(&w, &[k, n]), w.clone()));
        }
        let x = rand_vec(k, 8100 + seed);
        let x_up = upload(&x, &[1, k]);
        let before = rand_vec(n, 8200 + seed);
        let blend = Epilogue {
            alpha: 0.5,
            beta: 0.25,
        };
        let mut paths = vec![MatmulPath::Auto, MatmulPath::Previous];
        if n.is_multiple_of(8) {
            paths.extend(&forced);
        }
        for (dtype, b, b_ref) in &weights {
            let product = f64_matmul(&x, b_ref, (1, k, n), false);
            for (label, ep, init) in [
                ("store", Epilogue::STORE, vec![f32::NAN; n]),
                ("blend", blend, before.clone()),
            ] {
                let want: Vec<f32> = product
                    .iter()
                    .zip(&init)
                    .map(|(&p, &o)| {
                        // With beta = 0 the NaN in `out` must not reach the result.
                        let kept = if ep == Epilogue::STORE {
                            0.0
                        } else {
                            ep.beta * o
                        };
                        ep.alpha * p + kept
                    })
                    .collect();
                for &path in &paths {
                    let out = upload(&init, &[1, n]);
                    let launch = g
                        .engine
                        .matmul_with_path_into(&g.ctx, false, [&x_up, b, &out], path, ep)
                        .unwrap();
                    assert_eq!(launch, None, "{name} {dtype} {path:?}: no small-M launch");
                    assert_close(
                        &format!("{name} {dtype} {label} 1x{k}x{n} {path:?}"),
                        &read(&out),
                        &want,
                        1e-3,
                        1e-4,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let path = MatmulPath::DecodeMatvec { subgroup: false };
    let w = rand_vec(256 * 256, 8300);
    let b = upload(&w, &[256, 256]);
    let out = zeros(&[2, 256]);
    // Two rows, a transposed weight, a column count off 8 and a 4-bit weight.
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &upload(&w[..512], &[2, 256]), &b, &out, path)
        .is_err());
    let out = zeros(&[1, 256]);
    let x = upload(&w[..256], &[1, 256]);
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, true, &x, &b, &out, path)
        .is_err());
    let odd = upload(&w[..256 * 255], &[256, 255]);
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &odd, &zeros(&[1, 255]), path)
        .is_err());
    let q4 = UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[256, 256], Q4Group::DEFAULT).unwrap();
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &q4, &out, path)
        .is_err());
    // The subgroup variant only runs where the device has fixed-size subgroups.
    let subgroup = MatmulPath::DecodeMatvec { subgroup: true };
    let result = g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &b, &out, subgroup);
    assert_eq!(
        result.is_ok(),
        g.engine.decode_matvec_subgroup_size().is_some()
    );
}

/// `(name, k, n)` of the one-row products the wide decode matvec is tested
/// on: the projections of Llama-3.2-1B (hidden 2048, intermediate 8192),
/// SmolLM2-1.7B (the same), Qwen2.5-0.5B (hidden 896, intermediate 4864) and
/// SmolLM2-135M, the vocabulary projections at a small K (a 128,256 or
/// 151,936 column weight at a real K is over 500 MB), then shapes at the
/// edges of the tiles. N = 2024 leaves the last workgroup of a 32 column
/// tile one block of 8 columns, and N = 4040 does so for a 32 and a 64
/// column tile. K of 130, 131, 577 and 1001 is off a multiple of every step
/// (16 to 256 rows). The last four have N too small for a wide tile (N = 8
/// is below the decode router's floor too), so `Auto` runs the previous
/// kernel on them and only the forced tiles run the wide one.
const WIDE_SHAPES: &[(&str, usize, usize)] = &[
    ("Llama-1B q/o", 2048, 2048),
    ("Llama-1B k/v", 2048, 512),
    ("Llama-1B gate/up", 2048, 8192),
    ("Llama-1B down", 8192, 2048),
    ("Llama-1B head, K 256", 256, 128_256),
    ("Qwen 0.5B q/o", 896, 896),
    ("Qwen 0.5B k/v", 896, 128),
    ("Qwen 0.5B gate/up", 896, 4864),
    ("Qwen 0.5B down", 4864, 896),
    ("Qwen 0.5B head, K 128", 128, 151_936),
    ("135M head", 576, 49_152),
    ("N 2024, K 130", 130, 2024),
    ("N 2024, K 1001", 1001, 2024),
    ("N 4040, K 131", 131, 4040),
    ("N 4040, K 577", 577, 4040),
    ("N 8, K 192", 192, 8),
    ("N 136, K 130", 130, 136),
    ("N 200, K 1001", 1001, 200),
    ("N 152, K 640", 640, 152),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_wide_matches_f64_at_model_shapes() {
    // Each shape runs on `Auto` (the previous kernels unless
    // `FERROTENSOR_DECODE_MATVEC=wide` is set), on the previous decode matvec,
    // and on forced wide tiles (16, 32 and 64 columns with 1, 4 and 8 rows
    // per thread), with f16 and f32 weights, with the plain store from an
    // `out` of NaN and with `0.5 * product + 0.25 * out`. The reference is
    // f64 on the f16-rounded weight, with the tolerance of the single-pass
    // test (see decode_matvec_matches_f64_at_smollm2_shapes). Shapes whose
    // buffers pass `max_storage_buffer_binding_size` are skipped with a
    // message, as there.
    let (_lock, g) = gpu();
    let tiles: [(u32, u32); 7] = [
        (16, 4),
        (16, 8),
        (32, 4),
        (32, 8),
        (64, 1),
        (64, 4),
        (64, 8),
    ];
    let limit = g.ctx.device.limits().max_storage_buffer_binding_size;
    let fits = |name: &str, kind: &str, bytes: usize| {
        let ok = bytes as u64 <= limit;
        if !ok {
            eprintln!(
                "skipping {name} {kind}: a buffer of {bytes} bytes is over this device's \
                 max_storage_buffer_binding_size of {limit}"
            );
        }
        ok
    };
    for (seed, &(name, k, n)) in WIDE_SHAPES.iter().enumerate() {
        let seed = seed as u64;
        let io_bytes = 4 * k.max(n);
        let f16_fits = fits(name, "f16", (2 * k * n).max(io_bytes));
        let f32_fits = k * n <= 4_000_000 && fits(name, "f32", (4 * k * n).max(io_bytes));
        if !f16_fits && !f32_fits {
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 11_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let mut weights = Vec::new();
        if f16_fits {
            weights.push((
                "f16",
                UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n]),
                f16_round(&w),
            ));
        }
        if f32_fits {
            weights.push(("f32", upload(&w, &[k, n]), w.clone()));
        }
        let x = rand_vec(k, 11_100 + seed);
        let x_up = upload(&x, &[1, k]);
        let before = rand_vec(n, 11_200 + seed);
        let blend = Epilogue {
            alpha: 0.5,
            beta: 0.25,
        };
        let mut paths = vec![MatmulPath::Auto];
        if n.is_multiple_of(8) {
            paths.push(MatmulPath::DecodeMatvec { subgroup: false });
            for (cols, rows) in tiles {
                paths.push(MatmulPath::DecodeMatvecWide { cols, rows });
            }
        }
        for (dtype, b, b_ref) in &weights {
            let product = f64_matmul(&x, b_ref, (1, k, n), false);
            for (label, ep, init) in [
                ("store", Epilogue::STORE, vec![f32::NAN; n]),
                ("blend", blend, before.clone()),
            ] {
                let want: Vec<f32> = product
                    .iter()
                    .zip(&init)
                    .map(|(&p, &o)| {
                        // With beta = 0 the NaN in `out` must not reach the result.
                        let kept = if ep == Epilogue::STORE {
                            0.0
                        } else {
                            ep.beta * o
                        };
                        ep.alpha * p + kept
                    })
                    .collect();
                for &path in &paths {
                    let out = upload(&init, &[1, n]);
                    let launch = g
                        .engine
                        .matmul_with_path_into(&g.ctx, false, [&x_up, b, &out], path, ep)
                        .unwrap();
                    assert_eq!(launch, None, "{name} {dtype} {path:?}: no small-M launch");
                    assert_close(
                        &format!("{name} {dtype} {label} 1x{k}x{n} {path:?}"),
                        &read(&out),
                        &want,
                        1e-3,
                        1e-4,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_wide_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let wide = |cols, rows| MatmulPath::DecodeMatvecWide { cols, rows };
    let path = wide(32, 8);
    let w = rand_vec(256 * 256, 11_300);
    let b = upload(&w, &[256, 256]);
    let out = zeros(&[1, 256]);
    let x = upload(&w[..256], &[1, 256]);
    // The call itself works.
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &b, &out, path)
        .is_ok());
    // A tile the shader is not built for: 8, 24 or 128 columns, 0 or 9 rows.
    for (cols, rows) in [(8, 4), (24, 4), (128, 4), (32, 0), (32, 9)] {
        assert!(
            g.engine
                .matmul_with_path(&g.ctx, false, &x, &b, &out, wide(cols, rows))
                .is_err(),
            "{cols} x {rows}"
        );
    }
    // Two rows, a transposed weight, a column count off 8 and a 4-bit weight.
    assert!(g
        .engine
        .matmul_with_path(
            &g.ctx,
            false,
            &upload(&w[..512], &[2, 256]),
            &b,
            &zeros(&[2, 256]),
            path
        )
        .is_err());
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, true, &x, &b, &out, path)
        .is_err());
    let odd = upload(&w[..256 * 255], &[256, 255]);
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &odd, &zeros(&[1, 255]), path)
        .is_err());
    let q4 = UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[256, 256], Q4Group::DEFAULT).unwrap();
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &q4, &out, path)
        .is_err());
}

/// `(name, k, n)` of the one-row products of the `[N, K]` decode matvec that
/// the shapes of [`WIDE_SHAPES`] with K a multiple of 8 do not cover: N off a
/// multiple of 4 (the last workgroup has fewer columns), and K of 1, 17, 33,
/// 65, 257 and 513 blocks of 8. A whole step of the kernel is 256 blocks, so
/// the small counts have only the loop after the whole steps, 257 and 513 have
/// whole steps and one block after them.
const NK_EXTRA_SHAPES: &[(&str, usize, usize)] = &[
    ("K 8, N 5", 8, 5),
    ("K 136, N 3", 136, 3),
    ("K 264, N 7", 264, 7),
    ("K 2056, N 13", 2056, 13),
    ("K 520, N 1", 520, 1),
    ("K 4104, N 6", 4104, 6),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_nk_matches_f64_on_transposed_weights() {
    // The weight is stored [N, K] and the product runs on the forced `[N, K]`
    // path, with f16 and f32 weights, from an `out` of NaN and as a blend.
    // The reference is f64 on the f16-rounded weight. Shapes over
    // `max_storage_buffer_binding_size` are skipped with a message.
    let (_lock, g) = gpu();
    let limit = g.ctx.device.limits().max_storage_buffer_binding_size;
    let shapes = WIDE_SHAPES
        .iter()
        .chain(NK_EXTRA_SHAPES)
        .filter(|&&(_, k, _)| k.is_multiple_of(8));
    for (seed, &(name, k, n)) in shapes.enumerate() {
        let seed = seed as u64;
        let io_bytes = 4 * k.max(n);
        let f16_fits = ((2 * k * n).max(io_bytes) as u64) <= limit;
        let f32_fits = k * n <= 4_000_000 && ((4 * k * n).max(io_bytes) as u64) <= limit;
        if !f16_fits && !f32_fits {
            eprintln!("skipping {name}: over this device's max_storage_buffer_binding_size");
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 12_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        // wt[j * k + i] = w[i * n + j]: column j of the product is row j of wt.
        let mut wt = vec![0.0f32; k * n];
        for i in 0..k {
            for j in 0..n {
                wt[j * k + i] = w[i * n + j];
            }
        }
        let mut weights = Vec::new();
        if f16_fits {
            weights.push((
                "f16",
                UnifiedTensor::from_f32_as_f16(&g.ctx, &wt, &[n, k]),
                f16_round(&wt),
            ));
        }
        if f32_fits {
            weights.push(("f32", upload(&wt, &[n, k]), wt.clone()));
        }
        let x = rand_vec(k, 12_100 + seed);
        let x_up = upload(&x, &[1, k]);
        let before = rand_vec(n, 12_200 + seed);
        let blend = Epilogue {
            alpha: 0.5,
            beta: 0.25,
        };
        for (dtype, b, b_ref) in &weights {
            let product = f64_matmul(&x, b_ref, (1, k, n), true);
            for (label, ep, init) in [
                ("store", Epilogue::STORE, vec![f32::NAN; n]),
                ("blend", blend, before.clone()),
            ] {
                let want: Vec<f32> = product
                    .iter()
                    .zip(&init)
                    .map(|(&p, &o)| {
                        // With beta = 0 the NaN in `out` must not reach the result.
                        let kept = if ep == Epilogue::STORE {
                            0.0
                        } else {
                            ep.beta * o
                        };
                        ep.alpha * p + kept
                    })
                    .collect();
                let out = upload(&init, &[1, n]);
                let launch = g
                    .engine
                    .matmul_with_path_into(
                        &g.ctx,
                        true,
                        [&x_up, b, &out],
                        MatmulPath::DecodeMatvecNk,
                        ep,
                    )
                    .unwrap();
                assert_eq!(launch, None, "{name} {dtype}: no small-M launch");
                assert_close(
                    &format!("{name} {dtype} {label} 1x{k}x{n} [N, K]"),
                    &read(&out),
                    &want,
                    1e-3,
                    1e-4,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_nk_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let path = MatmulPath::DecodeMatvecNk;
    let w = rand_vec(256 * 256, 12_300);
    let b = upload(&w, &[256, 256]);
    let out = zeros(&[1, 256]);
    let x = upload(&w[..256], &[1, 256]);
    // The call itself works on a transposed weight.
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, true, &x, &b, &out, path)
        .is_ok());
    // A plain [K, N] weight, and two rows.
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &b, &out, path)
        .is_err());
    assert!(g
        .engine
        .matmul_with_path(
            &g.ctx,
            true,
            &upload(&w[..512], &[2, 256]),
            &b,
            &zeros(&[2, 256]),
            path
        )
        .is_err());
    // K off a multiple of 8 (130 values of K per column), and a 4-bit weight.
    let odd = upload(&w[..256 * 130], &[256, 130]);
    assert!(g
        .engine
        .matmul_with_path(
            &g.ctx,
            true,
            &upload(&w[..130], &[1, 130]),
            &odd,
            &out,
            path
        )
        .is_err());
    let q4 = UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[256, 256], Q4Group::DEFAULT).unwrap();
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, true, &x, &q4, &out, path)
        .is_err());
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn one_row_bt_products_match_f64_through_the_router() {
    // The head of a tied model reads the embedding table `[vocab, hidden]` as
    // `b^T`: one row against it is the default route of `matmul_bt` (no forced
    // path). Shapes: SmolLM2-135M's head, a smaller one, and a K that is not a
    // multiple of 8, which the router leaves to the general kernels. The
    // reference is f64 on the f16-rounded table.
    let (_lock, g) = gpu();
    // (8192, 4) and (2048, 32) are the stream gates of a Qwen4
    // hyper-connection and a narrow projection of a DeltaNet layer, which the
    // router sends to the `[N, K]` kernel for f16 weights.
    for (seed, &(k, n)) in [
        (576usize, 49_152usize),
        (960, 4_096),
        (130, 1_000),
        (8_192, 4),
        (2_048, 32),
    ]
    .iter()
    .enumerate()
    {
        let seed = seed as u64;
        let table: Vec<f32> = rand_vec(n * k, 13_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let x = rand_vec(k, 13_100 + seed);
        let x_up = upload(&x, &[1, k]);
        let f16_table = UnifiedTensor::from_f32_as_f16(&g.ctx, &table, &[n, k]);
        let out = zeros(&[1, n]);
        g.engine.matmul_bt_f16b(&g.ctx, &x_up, &f16_table, &out);
        assert_close(
            &format!("f16 1x{k}x{n} matmul_bt_f16b"),
            &read(&out),
            &f64_matmul(&x, &f16_round(&table), (1, k, n), true),
            1e-3,
            1e-4,
        );
        let f32_table = upload(&table, &[n, k]);
        let out = zeros(&[1, n]);
        g.engine.matmul_bt(&g.ctx, &x_up, &f32_table, &out);
        assert_close(
            &format!("f32 1x{k}x{n} matmul_bt"),
            &read(&out),
            &f64_matmul(&x, &table, (1, k, n), true),
            1e-3,
            1e-4,
        );
    }
}

/// `(name, k, n)` of the one-row products the split decode matvec is tested
/// on: the narrow projections of the five model families the router splits
/// on a discrete GPU, then shapes with K off a multiple of the 16-row step
/// (130, 131, 1001) and N of 8 times an odd number.
const DECODE_SPLIT_SHAPES: &[(&str, usize, usize)] = &[
    ("135M q/o", 576, 576),
    ("135M k/v", 576, 192),
    ("135M gate/up", 576, 1536),
    ("135M down", 1536, 576),
    ("360M q/o", 960, 960),
    ("360M k/v", 960, 320),
    ("360M down", 2560, 960),
    ("1.7B q/o", 2048, 2048),
    ("1.7B down", 8192, 2048),
    ("Qwen2.5-0.5B q/o", 896, 896),
    ("Qwen2.5-0.5B k/v", 896, 128),
    ("Qwen2.5-0.5B down", 4864, 896),
    ("Llama-3.2-1B k/v", 2048, 512),
    ("K 130", 130, 136),
    ("K 131", 131, 264),
    ("K 1001, N 200", 1001, 200),
    ("N 8", 192, 8),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_split_matches_f64_at_narrow_shapes() {
    // The split kernel is forced with 1, 2, 5 and 64 ranges of K (1 is one
    // range and a reduction, 64 is the most the kernel takes; ranges are
    // whole 16-row steps, so a small K gives fewer). Each shape
    // runs on both variants (the subgroup one only where the device has
    // fixed-size subgroups), with f16 and f32 weights, with the plain store
    // from an `out` of NaN and with `0.5 * product + 0.25 * out`. The
    // reference is f64 on the f16-rounded weight, with the tolerance of the
    // single-pass test. The router's own choice (`Auto`) runs too, which is
    // the split kernel on a device with a fill target above the grid.
    let (_lock, g) = gpu();
    let mut variants = vec![false];
    if g.engine.decode_matvec_subgroup_size().is_some() {
        variants.push(true);
    }
    let limit = g.ctx.device.limits().max_storage_buffer_binding_size;
    let fits = |name: &str, kind: &str, bytes: usize| {
        let ok = bytes as u64 <= limit;
        if !ok {
            eprintln!(
                "skipping {name} {kind}: a buffer of {bytes} bytes is over this device's \
                 max_storage_buffer_binding_size of {limit}"
            );
        }
        ok
    };
    for (seed, &(name, k, n)) in DECODE_SPLIT_SHAPES.iter().enumerate() {
        let seed = seed as u64;
        let io_bytes = 4 * k.max(n);
        let f16_fits = fits(name, "f16", (2 * k * n).max(io_bytes));
        let f32_fits = k * n <= 4_000_000 && fits(name, "f32", (4 * k * n).max(io_bytes));
        if !f16_fits && !f32_fits {
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 9000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let mut weights = Vec::new();
        if f16_fits {
            weights.push((
                "f16",
                UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n]),
                f16_round(&w),
            ));
        }
        if f32_fits {
            weights.push(("f32", upload(&w, &[k, n]), w.clone()));
        }
        let x = rand_vec(k, 9100 + seed);
        let x_up = upload(&x, &[1, k]);
        let before = rand_vec(n, 9200 + seed);
        let blend = Epilogue {
            alpha: 0.5,
            beta: 0.25,
        };
        let mut paths = vec![MatmulPath::Auto];
        for &subgroup in &variants {
            for splits in [1, 2, 5, 64] {
                paths.push(MatmulPath::DecodeMatvecSplit { subgroup, splits });
            }
        }
        for (dtype, b, b_ref) in &weights {
            let product = f64_matmul(&x, b_ref, (1, k, n), false);
            for (label, ep, init) in [
                ("store", Epilogue::STORE, vec![f32::NAN; n]),
                ("blend", blend, before.clone()),
            ] {
                let want: Vec<f32> = product
                    .iter()
                    .zip(&init)
                    .map(|(&p, &o)| {
                        // With beta = 0 the NaN in `out` must not reach the result.
                        let kept = if ep == Epilogue::STORE {
                            0.0
                        } else {
                            ep.beta * o
                        };
                        ep.alpha * p + kept
                    })
                    .collect();
                for &path in &paths {
                    let out = upload(&init, &[1, n]);
                    let launch = g
                        .engine
                        .matmul_with_path_into(&g.ctx, false, [&x_up, b, &out], path, ep)
                        .unwrap();
                    assert_eq!(launch, None, "{name} {dtype} {path:?}: no small-M launch");
                    assert_close(
                        &format!("{name} {dtype} {label} 1x{k}x{n} {path:?}"),
                        &read(&out),
                        &want,
                        1e-3,
                        1e-4,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_matvec_split_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let split = |splits| MatmulPath::DecodeMatvecSplit {
        subgroup: false,
        splits,
    };
    let w = rand_vec(256 * 256, 9300);
    let b = upload(&w, &[256, 256]);
    let x = upload(&w[..256], &[1, 256]);
    let out = zeros(&[1, 256]);
    // No range, more than the kernel takes, two rows, a transposed weight, a
    // column count off 8 and a 4-bit weight.
    for splits in [0, 65] {
        assert!(g
            .engine
            .matmul_with_path(&g.ctx, false, &x, &b, &out, split(splits))
            .is_err());
    }
    assert!(g
        .engine
        .matmul_with_path(
            &g.ctx,
            false,
            &upload(&w[..512], &[2, 256]),
            &b,
            &zeros(&[2, 256]),
            split(2)
        )
        .is_err());
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, true, &x, &b, &out, split(2))
        .is_err());
    let odd = upload(&w[..256 * 255], &[256, 255]);
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &odd, &zeros(&[1, 255]), split(2))
        .is_err());
    let q4 = UnifiedTensor::from_f32_as_q4(&g.ctx, &w, &[256, 256], Q4Group::DEFAULT).unwrap();
    assert!(g
        .engine
        .matmul_with_path(&g.ctx, false, &x, &q4, &out, split(2))
        .is_err());
    // The subgroup variant only runs where the device has fixed-size subgroups.
    let result = g.engine.matmul_with_path(
        &g.ctx,
        false,
        &x,
        &b,
        &out,
        MatmulPath::DecodeMatvecSplit {
            subgroup: true,
            splits: 2,
        },
    );
    assert_eq!(
        result.is_ok(),
        g.engine.decode_matvec_subgroup_size().is_some()
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn one_query_attention_matches_the_many_query_kernel() {
    // One query runs the decode kernel. The same query as the second row of
    // a two-query call, one position earlier, runs the kernel that gives
    // each thread a query; both are also compared with the host. Cases:
    // (batch, cache slots, position, heads, kv heads, head_dim), with
    // caches longer than one 128-key tile, GQA and a head size off 4.
    let (_lock, g) = gpu();
    let cases = [
        (1, 8, 3, 1, 1, 16),
        (2, 37, 36, 4, 2, 64),
        (1, 300, 299, 2, 1, 64),
        (1, 300, 140, 9, 3, 64),
        (1, 130, 129, 2, 2, 128),
        (1, 20, 19, 2, 2, 6),
    ];
    for (i, &(b, sk, pos, h, hkv, d)) in cases.iter().enumerate() {
        let seed = 3000 + 10 * i as u64;
        let q = rand_vec(b * h * d, seed);
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        let (tk, tv) = (upload(&k, &[b, sk, hkv, d]), upload(&v, &[b, sk, hkv, d]));
        let opts = |offset: usize| AttentionOptions {
            causal: true,
            causal_offset: offset as u32,
            ..AttentionOptions::default()
        };
        let one = zeros(&[b, 1, h, d]);
        let tq = upload(&q, &[b, 1, h, d]);
        g.engine
            .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &one, &opts(pos), None);
        let got = read(&one);

        let filler = rand_vec(b * h * d, seed + 3);
        let mut two_q = Vec::new();
        for row in 0..b {
            two_q.extend_from_slice(&filler[row * h * d..(row + 1) * h * d]);
            two_q.extend_from_slice(&q[row * h * d..(row + 1) * h * d]);
        }
        let two = zeros(&[b, 2, h, d]);
        let tq2 = upload(&two_q, &[b, 2, h, d]);
        g.engine
            .flash_attention_v2_with(&g.ctx, &tq2, &tk, &tv, &two, &opts(pos - 1), None);
        let second: Vec<f32> = read(&two)
            .chunks(h * d)
            .skip(1)
            .step_by(2)
            .flatten()
            .copied()
            .collect();

        let name = format!("b{b} cache {sk} pos {pos} h{h}/{hkv} d{d}");
        assert_close(
            &format!("decode vs two-query kernel, {name}"),
            &got,
            &second,
            1e-5,
            1e-3,
        );
        let dims = (b, 1, sk, h, hkv, d);
        let (want, _) = cpu_attention(&q, &k, &v, None, dims, |_, j| j <= pos);
        assert_close(&format!("decode vs host, {name}"), &got, &want, 1e-5, 1e-3);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn one_query_attention_keeps_the_window_and_the_mask() {
    let (_lock, g) = gpu();
    let (b, sk, h, hkv, d, pos, window) = (2, 200, 2, 1, 32, 150, 60);
    let q = rand_vec(b * h * d, 3100);
    let k = rand_vec(b * sk * hkv * d, 3101);
    let v = rand_vec(b * sk * hkv * d, 3102);
    // [batch, heads, 1, keys]: batch 1 hides every 7th key, the rest a bias.
    let mut mask = vec![0.0f32; b * h * sk];
    for (i, m) in mask.iter_mut().enumerate() {
        let (batch, j) = (i / (h * sk), i % sk);
        *m = if batch == 1 && j % 7 == 0 {
            -1e9
        } else {
            0.1 * (j % 3) as f32
        };
    }
    for causal in [true, false] {
        let opts = AttentionOptions {
            causal,
            causal_offset: pos as u32,
            window: window as u32,
            ..AttentionOptions::default()
        };
        let out = zeros(&[b, 1, h, d]);
        g.engine.flash_attention_v2_with(
            &g.ctx,
            &upload(&q, &[b, 1, h, d]),
            &upload(&k, &[b, sk, hkv, d]),
            &upload(&v, &[b, sk, hkv, d]),
            &out,
            &opts,
            Some(&upload(&mask, &[b, h, 1, sk])),
        );
        let visible = |_: usize, j: usize| (!causal || j <= pos) && pos.abs_diff(j) < window;
        let dims = (b, 1, sk, h, hkv, d);
        let (want, _) = cpu_attention(&q, &k, &v, Some(&mask), dims, visible);
        assert_close(
            &format!("decode causal={causal}"),
            &read(&out),
            &want,
            1e-5,
            1e-3,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn argmax_rows_matches_the_host_argmax_including_ties() {
    // The host rule (`ferrotensor_loader::argmax`): the largest value in
    // `f32::total_cmp` order, the last index of equal maxima.
    let (_lock, g) = gpu();
    let host_argmax = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32)
    };
    let mut tied = rand_vec(259, 41);
    tied[17] = 2.0;
    tied[200] = 2.0;
    let mut with_nan = rand_vec(300, 42);
    with_nan[123] = f32::NAN;
    let rows = [
        (vec![-3.0], Some(0)),
        (tied, Some(200)),
        (vec![-0.0, 0.0, -0.0, -1.0], Some(1)),
        (with_nan, Some(123)),
        (vec![0.5; 513], Some(512)),
        (rand_vec(49_152, 43), None),
    ];
    for (row, expected) in &rows {
        let out = zeros(&[1]);
        g.engine
            .argmax_rows(&g.ctx, &upload(row, &[1, row.len()]), &out);
        let got = read(&out)[0].to_bits();
        assert_eq!(got, host_argmax(&row[..]), "row of {}", row.len());
        if let Some(expected) = expected {
            assert_eq!(got, *expected, "row of {}", row.len());
        }
    }

    let (n_rows, len) = (5, 1000);
    let x = rand_vec(n_rows * len, 44);
    let out = zeros(&[n_rows]);
    g.engine
        .argmax_rows(&g.ctx, &upload(&x, &[n_rows, len]), &out);
    let got: Vec<u32> = read(&out).iter().map(|v| v.to_bits()).collect();
    let want: Vec<u32> = x.chunks(len).map(host_argmax).collect();
    assert_eq!(got, want);
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// `alpha * op(a) @ op(b) + beta * init` on the CPU in f64, with `b` stored
/// `[N, K]` when `transposed_b`.
fn cpu_epilogue(
    a: &[f32],
    b: &[f32],
    init: &[f32],
    (m, k, n): (usize, usize, usize),
    transposed_b: bool,
    ep: Epilogue,
) -> Vec<f32> {
    (0..m * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            let dot: f64 = (0..k)
                .map(|p| {
                    let bv = if transposed_b {
                        b[c * k + p]
                    } else {
                        b[p * n + c]
                    };
                    f64::from(a[r * k + p]) * f64::from(bv)
                })
                .sum();
            let mut v = f64::from(ep.alpha) * dot;
            if ep.beta != 0.0 {
                v += f64::from(ep.beta) * f64::from(init[i]);
            }
            v as f32
        })
        .collect()
}

fn check_matmul_epilogue_on_every_path(f16_weights: bool) {
    let (_lock, g) = gpu();
    // One shape per kernel: one row (the matrix-vector kernel for a@b, the
    // thin kernel for a@bT), a thin a, a thin b (64x64 tiles with an f16 b),
    // the router's skinny kernel for a thin f32 b, 64x64 tiles, and the
    // small-M kernel with one slice of K and with three.
    let small_m = |split| MatmulPath::SmallM {
        tile: None,
        split: Some(split),
    };
    let cases = [
        ("one row", (1, 96, 80), MatmulPath::Previous),
        ("thin a", (8, 96, 200), MatmulPath::Previous),
        ("thin b", (200, 40, 8), MatmulPath::Previous),
        ("skinny", (200, 576, 8), MatmulPath::Auto),
        ("tiles", (100, 72, 130), MatmulPath::Previous),
        ("small-M, 1 slice", (64, 512, 256), small_m(1)),
        ("small-M, 3 slices", (64, 512, 256), small_m(3)),
    ];
    let epilogues = [
        Epilogue::STORE,
        Epilogue::scaled(0.375),
        Epilogue::ACCUMULATE,
        Epilogue {
            alpha: -2.0,
            beta: 0.25,
        },
    ];
    let dtype = if f16_weights { "f16" } else { "f32" };
    for (seed, (name, (m, k, n), path)) in cases.into_iter().enumerate() {
        let seed = 9000 + 10 * seed as u64;
        let a = rand_vec(m * k, seed);
        // Multiples of 1/64 in [-1, 1] are exact in f16, so the f16 weight
        // holds the same values as the f32 one.
        let b: Vec<f32> = rand_vec(k * n, seed + 1)
            .iter()
            .map(|v| (v * 64.0).round() / 64.0)
            .collect();
        let init = rand_vec(m * n, seed + 2);
        let a_up = upload(&a, &[m, k]);
        for transposed_b in [false, true] {
            let (b_stored, shape) = if transposed_b {
                (transpose(&b, k, n), [n, k])
            } else {
                (b.clone(), [k, n])
            };
            let b_up = if f16_weights {
                UnifiedTensor::from_f32_as_f16(&g.ctx, &b_stored, &shape)
            } else {
                upload(&b_stored, &shape)
            };
            let run = |ep: Epilogue, out: &UnifiedTensor| {
                g.engine
                    .matmul_with_path_into(&g.ctx, transposed_b, [&a_up, &b_up, out], path, ep)
                    .unwrap();
            };
            let product = zeros(&[m, n]);
            run(Epilogue::STORE, &product);
            let product = read(&product);
            for ep in epilogues {
                let label = format!("{name} {dtype} transposed_b {transposed_b} {ep:?}");
                // An out of NaN shows that beta = 0 never reads it.
                let start = if ep.beta == 0.0 {
                    vec![f32::NAN; m * n]
                } else {
                    init.clone()
                };
                let out = upload(&start, &[m, n]);
                run(ep, &out);
                let got = read(&out);
                let want = cpu_epilogue(&a, &b_stored, &init, (m, k, n), transposed_b, ep);
                assert_close(&label, &got, &want, 1e-4, 1e-4);
                // The product is rounded before the epilogue, so scaling
                // or adding the stored product gives the same bits.
                let from_product: Vec<f32> = product
                    .iter()
                    .zip(&init)
                    .map(|(p, i)| {
                        let v = ep.alpha * p;
                        if ep.beta == 0.0 {
                            v
                        } else {
                            v + ep.beta * i
                        }
                    })
                    .collect();
                assert_eq!(bits(&got), bits(&from_product), "{label}");
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_epilogue_matches_cpu_on_every_path_f32() {
    check_matmul_epilogue_on_every_path(false);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_epilogue_matches_cpu_on_every_path_f16() {
    check_matmul_epilogue_on_every_path(true);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn transposed_a_matmul_accumulates_into_out() {
    // The weight-gradient product a^T @ b added into an earlier gradient,
    // as a second micro-batch adds its own: the thin kernel for a LoRA-rank
    // output and 64x64 tiles for a wide one.
    let (_lock, g) = gpu();
    for (seed, (m, k, n)) in [(8, 200, 96), (72, 50, 90)].into_iter().enumerate() {
        let seed = 9100 + 10 * seed as u64;
        let a = rand_vec(k * m, seed);
        let b = rand_vec(k * n, seed + 1);
        let init = rand_vec(m * n, seed + 2);
        let (a_up, b_up) = (upload(&a, &[k, m]), upload(&b, &[k, n]));
        let out = upload(&init, &[m, n]);
        g.engine
            .matmul_at_into(&g.ctx, &a_up, &b_up, &out, Epilogue::ACCUMULATE);
        let got = read(&out);
        let want = cpu_epilogue(
            &transpose(&a, k, m),
            &b,
            &init,
            (m, k, n),
            false,
            Epilogue::ACCUMULATE,
        );
        assert_close(&format!("aT@b {m}x{k}x{n}"), &got, &want, 1e-4, 1e-4);
        // The same bits as a separate product and add.
        let product = zeros(&[m, n]);
        g.engine.matmul_at(&g.ctx, &a_up, &b_up, &product);
        let sum = zeros(&[m, n]);
        g.engine
            .add(&g.ctx, &upload(&init, &[m, n]), &product, &sum);
        assert_eq!(bits(&got), bits(&read(&sum)), "aT@b {m}x{k}x{n}");
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn transposed_a_matmul_matches_f64_at_lora_gradient_shapes() {
    // The LoRA gradient products a^T @ b through `matmul_at_into`, as the
    // autograd runs them, so this checks the kernel the router picks on this
    // machine: [8, 576] and [576, 8] outputs at the K of a 229 and a 917
    // token batch, odd K, and sizes off the 8-row and 32 or 64-column tiles.
    // `a` is stored [K, M] and `b` [K, N], so both strides of the kernels
    // are used. The reference is f64 on the same values; f32 summation noise
    // is far below the tolerance, a wrong stride or a skipped epilogue is far
    // above it.
    let (_lock, g) = gpu();
    let shapes = [
        (8, 229, 576),
        (8, 917, 576),
        (576, 229, 8),
        (576, 917, 8),
        (8, 231, 576),
        (576, 1, 8),
        (7, 917, 577),
        (577, 229, 7),
        (63, 229, 65),
    ];
    let epilogues = [
        Epilogue::STORE,
        Epilogue::scaled(0.375),
        Epilogue::ACCUMULATE,
        Epilogue {
            alpha: -0.5,
            beta: 0.25,
        },
    ];
    for (seed, (m, k, n)) in shapes.into_iter().enumerate() {
        let seed = 9200 + 10 * seed as u64;
        let a = rand_vec(k * m, seed);
        // Multiples of 1/64 in [-1, 1] are exact in f16, so the f16 copy of
        // `b` holds the same values as the f32 one.
        let b: Vec<f32> = rand_vec(k * n, seed + 1)
            .iter()
            .map(|v| (v * 64.0).round() / 64.0)
            .collect();
        let init = rand_vec(m * n, seed + 2);
        let a_up = upload(&a, &[k, m]);
        let product = f64_matmul(&transpose(&a, k, m), &b, (m, k, n), false);
        // Fixed per K: the sum of K products of a unit and a 1/64 grid value
        // has an f32 error of about 1e-6 at K 917.
        let (atol, rtol) = if k <= 256 { (1e-4, 1e-4) } else { (2e-4, 2e-4) };
        // The first element, the last, and the first one past a 64-wide tile.
        let past_tile = if n > 64 { 64 } else { 64 * n };
        let probes = [0, past_tile, m * n - 1];
        let weights = [
            ("f32", upload(&b, &[k, n])),
            ("f16", UnifiedTensor::from_f32_as_f16(&g.ctx, &b, &[k, n])),
        ];
        for (dtype, b_up) in &weights {
            for ep in epilogues {
                let label = format!("aT@b {dtype} {m}x{k}x{n} {ep:?}");
                // An out of NaN shows that beta = 0 never reads it.
                let start = if ep.beta == 0.0 {
                    vec![f32::NAN; m * n]
                } else {
                    init.clone()
                };
                let out = upload(&start, &[m, n]);
                g.engine.matmul_at_into(&g.ctx, &a_up, b_up, &out, ep);
                let got = read(&out);
                let want: Vec<f32> = product
                    .iter()
                    .zip(&init)
                    .map(|(&p, &i)| {
                        let mut v = f64::from(ep.alpha) * f64::from(p);
                        if ep.beta != 0.0 {
                            v += f64::from(ep.beta) * f64::from(i);
                        }
                        v as f32
                    })
                    .collect();
                assert_close(&label, &got, &want, atol, rtol);
                for i in probes {
                    let tol = atol + rtol * want[i].abs();
                    assert!(
                        (got[i] - want[i]).abs() <= tol,
                        "{label}: element {i} is {} but should be {}",
                        got[i],
                        want[i]
                    );
                }
            }
        }
    }
}

/// `pack_columns` against the same matrices laid side by side on the host, bit
/// for bit: the backward pass of fused projections reads the packed matrix in
/// place of the sources, so one wrong element is a wrong gradient.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn pack_columns_puts_the_sources_side_by_side_bit_for_bit() {
    let (_lock, g) = gpu();
    // One to four sources, widths that are not multiples of 4, one row, one
    // column, and the widths of SmolLM2-1.7B's q, k and v with LoRA rank 8
    // on each.
    let cases: [(usize, &[usize]); 7] = [
        (1, &[3, 5]),
        (7, &[4, 1, 9]),
        (5, &[6]),
        (33, &[64, 64, 64, 24]),
        (3, &[2048, 2048, 2048, 24]),
        (9, &[1]),
        (65, &[1, 7, 1]),
    ];
    for (case, &(rows, widths)) in cases.iter().enumerate() {
        let data: Vec<Vec<f32>> = (0..widths.len())
            .map(|s| rand_vec(rows * widths[s], 60 + 4 * case as u64 + s as u64))
            .collect();
        let sources: Vec<UnifiedTensor> = data
            .iter()
            .zip(widths)
            .map(|(d, &w)| upload(d, &[rows, w]))
            .collect();
        let refs: Vec<&UnifiedTensor> = sources.iter().collect();
        let width = widths.iter().sum();
        let out = UnifiedTensor::empty(&g.ctx, &[rows, width]);
        g.engine.pack_columns(&g.ctx, &refs, &out).unwrap();
        let mut want = Vec::with_capacity(rows * width);
        for r in 0..rows {
            for (d, &w) in data.iter().zip(widths) {
                want.extend_from_slice(&d[r * w..(r + 1) * w]);
            }
        }
        assert_eq!(
            bits(&read(&out)),
            bits(&want),
            "rows {rows}, widths {widths:?}"
        );
    }
    let a = upload(&rand_vec(8, 80), &[2, 4]);
    let b = upload(&rand_vec(9, 81), &[3, 3]);
    let out = UnifiedTensor::empty(&g.ctx, &[2, 8]);
    let none: [&UnifiedTensor; 0] = [];
    assert!(
        g.engine.pack_columns(&g.ctx, &none, &out).is_err(),
        "no source"
    );
    assert!(
        g.engine.pack_columns(&g.ctx, &[&a; 5], &out).is_err(),
        "five sources"
    );
    assert!(
        g.engine.pack_columns(&g.ctx, &[&a], &out).is_err(),
        "width not the sum"
    );
    let out7 = UnifiedTensor::empty(&g.ctx, &[2, 7]);
    assert!(
        g.engine.pack_columns(&g.ctx, &[&a, &b], &out7).is_err(),
        "rows differ"
    );
    let half = UnifiedTensor::from_f32_as_f16(&g.ctx, &[0.5; 8], &[2, 4]);
    assert!(
        g.engine.pack_columns(&g.ctx, &[&a, &half], &out).is_err(),
        "an f16 source"
    );
    assert!(
        g.engine.pack_columns(&g.ctx, &[&a], &a).is_err(),
        "out is the source"
    );
    let limits = g.ctx.device.limits();
    let most = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size) as usize
        / 4;
    assert!(ComputeEngine::pack_columns_fits(&g.ctx, 1, most));
    assert!(!ComputeEngine::pack_columns_fits(&g.ctx, 1, most + 1));
    assert!(!ComputeEngine::pack_columns_fits(&g.ctx, usize::MAX, 2));
    g.engine.pack_columns(&g.ctx, &[&a, &a], &out).unwrap();
    let ra = read(&a);
    let mut want = Vec::with_capacity(16);
    for row in [&ra[..4], &ra[4..]] {
        want.extend_from_slice(row);
        want.extend_from_slice(row);
    }
    assert_eq!(bits(&read(&out)), bits(&want), "one source twice");
}

/// The GPU embedding lookup and its gradient against the host: rows copied
/// exactly, zeros for ids outside the table, and each table row's gradient
/// summed in position order, so both match bit for bit. 300 x 70 spans many
/// workgroups, and 70 does not divide 64.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn embedding_gather_and_scatter_match_the_host_bit_for_bit() {
    let (_lock, g) = gpu();
    let (vocab, hidden) = (300usize, 70usize);
    let table = rand_vec(vocab * hidden, 51);
    // Repeated ids, so rows sum several positions, and ids past the table.
    let ids: Vec<u32> = (0..192u32).map(|p| (p * 37 + p / 5) % 330).collect();
    let n = ids.len();
    let id_buf = UnifiedTensor::from_bytes(&g.ctx, bytemuck::cast_slice(&ids), &[n]);
    let out = UnifiedTensor::empty(&g.ctx, &[n, hidden]);
    g.engine
        .embedding_gather(&g.ctx, &upload(&table, &[vocab, hidden]), &id_buf, &out);
    let mut want = Vec::with_capacity(n * hidden);
    for &id in &ids {
        let start = id as usize * hidden;
        match table.get(start..start + hidden) {
            Some(row) => want.extend_from_slice(row),
            None => want.extend(std::iter::repeat_n(0.0, hidden)),
        }
    }
    assert!(ids.iter().any(|&id| id as usize >= vocab));
    assert_eq!(bits(&read(&out)), bits(&want), "gather");

    let grad = rand_vec(n * hidden, 52);
    let mut want = vec![0.0f32; vocab * hidden];
    for (&id, row_grad) in ids.iter().zip(grad.chunks_exact(hidden)) {
        let start = id as usize * hidden;
        if let Some(row) = want.get_mut(start..start + hidden) {
            for (sum, g) in row.iter_mut().zip(row_grad) {
                *sum += g;
            }
        }
    }
    let (index, slots) = ComputeEngine::embedding_scatter_index(&ids, vocab);
    let index_buf = UnifiedTensor::from_bytes(&g.ctx, bytemuck::cast_slice(&index), &[index.len()]);
    let table_grad = UnifiedTensor::empty(&g.ctx, &[vocab, hidden]);
    g.engine.embedding_scatter(
        &g.ctx,
        &upload(&grad, &[n, hidden]),
        &index_buf,
        slots,
        &table_grad,
    );
    assert_eq!(bits(&read(&table_grad)), bits(&want), "scatter");
}

/// The lookup from an f16 table against the host: each row is the exact
/// widening of the stored f16 values, an id past the table gives zeros, and
/// an f32 table goes through the same entry. 71 is odd, so rows start in
/// either half of a word.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn embedding_gather_table_reads_f16_rows_exactly_and_zeros_past_the_table() {
    let (_lock, g) = gpu();
    let (vocab, hidden) = (300usize, 71usize);
    let table = rand_vec(vocab * hidden, 61);
    // In-range ids in a scrambled order, then two past the table, which must
    // gather zero rows.
    let mut ids: Vec<u32> = (0..128u32).map(|p| (p * 41 + p / 3) % 300).collect();
    ids.extend([300, 329]);
    let n = ids.len();
    assert!(ids.iter().any(|&id| id as usize >= vocab));
    let id_buf = UnifiedTensor::from_bytes(&g.ctx, bytemuck::cast_slice(&ids), &[n]);
    let half_table = UnifiedTensor::from_f32_as_f16(&g.ctx, &table, &[vocab, hidden]);
    let stored = pollster::block_on(half_table.to_vec_widened(&g.ctx)).unwrap();
    let want = |values: &[f32]| {
        let mut rows = Vec::with_capacity(n * hidden);
        for &id in &ids {
            let start = id as usize * hidden;
            match values.get(start..start + hidden) {
                Some(row) => rows.extend_from_slice(row),
                None => rows.extend(std::iter::repeat_n(0.0, hidden)),
            }
        }
        rows
    };
    assert!(g.engine.embedding_gather_ready(&g.ctx, DType::FP16));
    assert!(g.engine.embedding_gather_ready(&g.ctx, DType::FP32));
    assert!(g.engine.embedding_gather_ready(&g.ctx, DType::Q4));
    assert!(!g.engine.embedding_gather_ready(&g.ctx, DType::Q8));
    let out = UnifiedTensor::empty(&g.ctx, &[n, hidden]);
    g.engine
        .embedding_gather_table(&g.ctx, &half_table, &id_buf, &out)
        .unwrap();
    assert_eq!(bits(&read(&out)), bits(&want(&stored)), "f16 table");

    let out = UnifiedTensor::empty(&g.ctx, &[n, hidden]);
    g.engine
        .embedding_gather_table(&g.ctx, &upload(&table, &[vocab, hidden]), &id_buf, &out)
        .unwrap();
    assert_eq!(bits(&read(&out)), bits(&want(&table)), "f32 table");

    let q4_group = ferrotensor_backend::q4::Q4Group::DEFAULT;
    let q4_words = ferrotensor_backend::q4::quantize_rows(&table, vocab, hidden, q4_group).unwrap();
    let q4_table =
        UnifiedTensor::from_q4_words(&g.ctx, &q4_words, [hidden, vocab], q4_group).unwrap();
    let q4_deq = ferrotensor_backend::q4::dequantize(&q4_words, hidden, vocab, q4_group);
    let mut q4_rows_major = vec![0.0f32; vocab * hidden];
    for id in 0..vocab {
        for c in 0..hidden {
            q4_rows_major[id * hidden + c] = q4_deq[c * vocab + id];
        }
    }
    let out = UnifiedTensor::empty(&g.ctx, &[n, hidden]);
    g.engine
        .embedding_gather_table(&g.ctx, &q4_table, &id_buf, &out)
        .unwrap();
    let got_q4 = read(&out);
    let want_q4 = want(&q4_rows_major);
    for (a, b) in got_q4.iter().zip(&want_q4) {
        assert!((a - b).abs() <= 1e-6, "q4 table: {a} vs {b}");
    }

    let bad_out = UnifiedTensor::zeros_f16(&g.ctx, &[n, hidden]);
    assert!(g
        .engine
        .embedding_gather_table(&g.ctx, &half_table, &id_buf, &bad_out)
        .is_err());
}

/// A started readback holds the values the tensor had when it started, even
/// when later recorded work changes the tensor before `finish`, and counts
/// as one readback.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn start_readback_returns_the_values_from_before_later_work() {
    let (_lock, g) = gpu();
    let n = 1024;
    let a = upload(&vec![1.0; n], &[n]);
    let b = upload(&vec![2.0; n], &[n]);
    let c = UnifiedTensor::empty(&g.ctx, &[n]);
    let before = g.ctx.gpu_counters();
    g.engine.add(&g.ctx, &a, &b, &c);
    let pending = c.start_readback(&g.ctx);
    g.engine.gradient_scale(&g.ctx, &c, 10.0);
    let first = pending.finish(&g.ctx).unwrap();
    assert_eq!(first, vec![3.0; n]);
    assert_eq!(read(&c), vec![30.0; n]);
    let counted = g.ctx.gpu_counters().since(&before);
    assert_eq!(counted.readbacks, 2, "the started one and `read`");
    assert_eq!(counted.readback_bytes, 2 * 4 * n as u64);
}

/// The scatter index of ids [2, 0, 2, 9, 0, 2] in a 4-row table: row 2 is
/// slot 0 (positions 0, 2, 5), row 0 slot 1 (positions 1, 4), rows 1 and 3
/// and the id 9 have no slot.
#[test]
fn embedding_scatter_index_groups_positions_by_row() {
    let _lock = gpu_lock::lock();
    let (index, slots) = ComputeEngine::embedding_scatter_index(&[2, 0, 2, 9, 0, 2], 4);
    let none = u32::MAX;
    assert_eq!(slots, 2);
    assert_eq!(index, [1, none, 0, none, 0, 3, 5, 0, 2, 5, 1, 4]);
}

// ---------------------------------------------------------------------------
// Split-sequence decode attention
// ---------------------------------------------------------------------------

/// One-query attention in f64, the reference for the split decode kernels.
/// `q` is `[batch, heads, head_dim]`, `k` and `v` are
/// `[batch, cache, kv_heads, head_dim]`, and `visible(j)` says whether the
/// query sees key `j`.
fn decode_reference(
    (q, k, v): (&[f32], &[f32], &[f32]),
    (b, sk, h, hkv, d): (usize, usize, usize, usize, usize),
    visible: impl Fn(usize) -> bool,
) -> Vec<f32> {
    let scale = 1.0 / (d as f64).sqrt();
    let keys: Vec<usize> = (0..sk).filter(|&j| visible(j)).collect();
    let mut out = vec![0.0f32; b * h * d];
    for bi in 0..b {
        for hi in 0..h {
            let kh = hi / (h / hkv);
            let qo = (bi * h + hi) * d;
            let row = |j: usize| ((bi * sk + j) * hkv + kh) * d;
            let scores: Vec<f64> = keys
                .iter()
                .map(|&j| {
                    let dot: f64 = (0..d)
                        .map(|x| f64::from(q[qo + x]) * f64::from(k[row(j) + x]))
                        .sum();
                    dot * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for x in 0..d {
                let acc: f64 = keys
                    .iter()
                    .zip(&weights)
                    .map(|(&j, w)| w * f64::from(v[row(j) + x]))
                    .sum();
                out[qo + x] = (acc / total) as f32;
            }
        }
    }
    out
}

/// A decode call: a cache of `cache` slots of which the query at `pos` sees
/// the keys its `causal` and `window` rules allow.
#[derive(Clone, Copy, Debug)]
struct Decode {
    batch: usize,
    cache: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    pos: usize,
    causal: bool,
    window: usize,
}

impl Decode {
    /// The call that sees keys `0..=n - 1` of a cache with 50 more slots,
    /// which hold values the kernel must not read.
    fn causal(n: usize, (heads, kv_heads): (usize, usize), head_dim: usize) -> Self {
        Self {
            batch: 1,
            cache: n + 50,
            heads,
            kv_heads,
            head_dim,
            pos: n - 1,
            causal: true,
            window: 0,
        }
    }

    fn windowed(self, window: usize) -> Self {
        Self { window, ..self }
    }
}

/// Runs `c` and returns the kernel's output and the f64 reference. With a
/// `chunk` it calls the split kernels at that chunk size and checks that they
/// ran; without, it goes through the router.
fn run_decode(c: Decode, chunk: Option<u32>, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let (_lock, g) = gpu();
    let Decode {
        batch: b,
        cache: sk,
        heads: h,
        kv_heads: hkv,
        head_dim: d,
        pos,
        causal,
        window,
    } = c;
    // Scaled up so the softmax is peaked and a wrong weight shows.
    let q: Vec<f32> = rand_vec(b * h * d, seed).iter().map(|x| 4.0 * x).collect();
    let k = rand_vec(b * sk * hkv * d, seed + 1);
    let v = rand_vec(b * sk * hkv * d, seed + 2);
    let (tq, tk, tv) = (
        upload(&q, &[b, 1, h, d]),
        upload(&k, &[b, sk, hkv, d]),
        upload(&v, &[b, sk, hkv, d]),
    );
    let out = zeros(&[b, 1, h, d]);
    let opts = AttentionOptions {
        causal,
        causal_offset: pos as u32,
        window: window as u32,
        ..AttentionOptions::default()
    };
    match chunk {
        Some(chunk) => assert!(
            g.engine
                .flash_attention_decode_split(
                    &g.ctx,
                    [&tq, &tk, &tv, &out],
                    &opts,
                    (chunk, u32::MAX, 1)
                )
                .unwrap(),
            "the split kernels refused {c:?} at chunk {chunk}"
        ),
        None => g
            .engine
            .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, None),
    }
    let want = decode_reference((&q, &k, &v), (b, sk, h, hkv, d), |j| {
        (!causal || j <= pos) && (window == 0 || pos.abs_diff(j) < window)
    });
    (read(&out), want)
}

// The kernel sums in f32 in another order than the f64 reference, and the GPU's
// `exp` is a few ulps off. The outputs are averages of values in [-1, 1) with
// weights that sum to 1, so they are at most 1 and the error is about 1e-6;
// a wrong key range, weight or head shifts them by 1e-3 or more (one key of
// 4,096 moves its own weight by 2.4e-4 of a unit value).
const SPLIT_ATOL: f32 = 1e-5;
const SPLIT_RTOL: f32 = 1e-3;

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_matches_f64_at_the_model_shapes() {
    let _lock = gpu_lock::lock();
    // GQA ratios 1, 3, 7, 4 and 16: a 4/4 head layout, SmolLM2-135M (9/3),
    // Qwen2.5-0.5B (14/2), Llama-3.2-1B (32/8) and Muse Glimmer 1.5 (32/2,
    // whose 16 heads take two workgroups); head sizes 64 and 128;
    // key counts around the chunk sizes and the long prompts of the A10G run.
    for (i, n) in [1, 127, 128, 129, 255, 256, 257, 1557, 4096]
        .into_iter()
        .enumerate()
    {
        for (j, heads) in [(4, 4), (9, 3), (14, 2), (32, 8), (32, 2)]
            .into_iter()
            .enumerate()
        {
            for head_dim in [64, 128] {
                let c = Decode::causal(n, heads, head_dim);
                let seed = 9000 + (100 * i + 10 * j + head_dim / 64) as u64;
                let (got, want) = run_decode(c, None, seed);
                assert_close(&format!("{c:?}"), &got, &want, SPLIT_ATOL, SPLIT_RTOL);
                // The router falls back to the earlier kernel when the split
                // kernels cannot run, so the same call at a forced chunk size
                // proves the split kernels ran. 16 and 32 keys give many
                // chunks, 128 the fewest.
                let chunk = [32, 128, 16][(i + j) % 3];
                let (got, want) = run_decode(c, Some(chunk), seed);
                assert_close(
                    &format!("chunk {chunk} {c:?}"),
                    &got,
                    &want,
                    SPLIT_ATOL,
                    SPLIT_RTOL,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_keeps_the_window() {
    let _lock = gpu_lock::lock();
    // The window cuts the key range from below (and, without causality, from
    // above): a one-key window, one inside a chunk, and ones that span chunks.
    for (i, n) in [129, 257, 1557].into_iter().enumerate() {
        for window in [1, 100, 256] {
            for (heads, head_dim) in [((9, 3), 64), ((4, 4), 128), ((32, 2), 128)] {
                let c = Decode::causal(n, heads, head_dim).windowed(window);
                let seed = 9500 + (10 * i + window % 7) as u64;
                let (got, want) = run_decode(c, None, seed);
                assert_close(&format!("{c:?}"), &got, &want, SPLIT_ATOL, SPLIT_RTOL);
                // The same call through the split kernels at chunk sizes that
                // cut the window mid-chunk.
                for chunk in [16, 48, 128] {
                    let (got, want) = run_decode(c, Some(chunk), seed);
                    assert_close(
                        &format!("chunk {chunk} {c:?}"),
                        &got,
                        &want,
                        SPLIT_ATOL,
                        SPLIT_RTOL,
                    );
                }
            }
        }
    }
    // A window wider than the position, and the two non-causal forms.
    let base = Decode {
        batch: 1,
        cache: 300,
        heads: 9,
        kv_heads: 3,
        head_dim: 64,
        pos: 140,
        causal: true,
        window: 200,
    };
    let cases = [
        base,
        Decode {
            causal: false,
            window: 60,
            ..base
        },
        Decode {
            causal: false,
            window: 0,
            ..base
        },
    ];
    for (i, c) in cases.into_iter().enumerate() {
        for chunk in [None, Some(32), Some(100)] {
            let (got, want) = run_decode(c, chunk, 9600 + i as u64);
            assert_close(
                &format!("{chunk:?} {c:?}"),
                &got,
                &want,
                SPLIT_ATOL,
                SPLIT_RTOL,
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_is_exact_at_every_chunk_boundary() {
    let _lock = gpu_lock::lock();
    // Chunk sizes of 16 (one pass of keys), 48 (not a power of two) and 128
    // (the most), with key counts one either side of each boundary; one case
    // has a batch of 2.
    let layouts = [
        (1, (9, 3), 64),
        (1, (4, 4), 128),
        (1, (8, 1), 64),
        (2, (14, 2), 64),
        // Parts of 8 heads, with a batch of 2, and of 3 heads.
        (2, (32, 2), 128),
        (1, (9, 1), 64),
    ];
    for chunk in [16u32, 48, 128] {
        for (i, n) in [1, 15, 16, 17, 47, 48, 49, 127, 128, 129, 300]
            .into_iter()
            .enumerate()
        {
            for (j, (batch, heads, head_dim)) in layouts.into_iter().enumerate() {
                let c = Decode {
                    batch,
                    ..Decode::causal(n, heads, head_dim)
                };
                let seed = 9700 + (100 * i + 10 * j) as u64 + u64::from(chunk);
                let (got, want) = run_decode(c, Some(chunk), seed);
                assert_close(
                    &format!("chunk {chunk} {c:?}"),
                    &got,
                    &want,
                    SPLIT_ATOL,
                    SPLIT_RTOL,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_refuses_what_it_cannot_run_and_the_router_falls_back() {
    let (_lock, g) = gpu();
    // A head size off 4 and a chunk over 128 are outside the kernels; the call
    // records nothing and says so.
    let refused = [
        (Decode::causal(40, (2, 2), 6), 64),
        (Decode::causal(40, (2, 2), 64), 129),
    ];
    for (c, chunk) in refused {
        let d = c.head_dim;
        let tq = upload(&rand_vec(c.heads * d, 9800), &[1, 1, c.heads, d]);
        let tk = upload(
            &rand_vec(c.cache * c.kv_heads * d, 9801),
            &[1, c.cache, c.kv_heads, d],
        );
        let out = zeros(&[1, 1, c.heads, d]);
        let opts = AttentionOptions {
            causal: true,
            causal_offset: c.pos as u32,
            ..AttentionOptions::default()
        };
        assert!(
            !g.engine
                .flash_attention_decode_split(
                    &g.ctx,
                    [&tq, &tk, &tk, &out],
                    &opts,
                    (chunk, u32::MAX, 1)
                )
                .unwrap(),
            "{c:?} chunk {chunk} should be refused"
        );
        // The router sends the same shapes (but the chunk) to the one-query
        // kernel it had before.
        if chunk <= 128 {
            let (got, want) = run_decode(c, None, 9810);
            assert_close(&format!("{c:?}"), &got, &want, SPLIT_ATOL, SPLIT_RTOL);
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_entry_point_rejects_bad_inputs() {
    let (_lock, g) = gpu();
    let (h, hkv, d, n) = (4, 2, 64, 40);
    let q = upload(&rand_vec(h * d, 9900), &[1, 1, h, d]);
    let k = upload(&rand_vec(n * hkv * d, 9901), &[1, n, hkv, d]);
    let out = zeros(&[1, 1, h, d]);
    let opts = AttentionOptions::default();
    let call = |v: &UnifiedTensor, out: &UnifiedTensor, opts: &AttentionOptions| {
        g.engine
            .flash_attention_decode_split(&g.ctx, [&q, &k, v, out], opts, (32, u32::MAX, 1))
    };
    assert_eq!(call(&k, &out, &opts), Ok(true));
    // A value tensor and an output of the wrong shape, and dropout.
    let short_v = upload(&rand_vec((n - 1) * hkv * d, 9902), &[1, n - 1, hkv, d]);
    assert!(call(&short_v, &out, &opts).is_err());
    let wide_out = zeros(&[1, 1, h + 1, d]);
    assert!(call(&k, &wide_out, &opts).is_err());
    let dropout = AttentionOptions {
        dropout_prob: 0.1,
        ..opts
    };
    assert!(call(&k, &out, &dropout).is_err());
    // Two rows without causality, and two of which the second is past the cache.
    let q2 = upload(&rand_vec(2 * h * d, 9903), &[1, 2, h, d]);
    let out2 = zeros(&[1, 2, h, d]);
    let two = |causal: bool, pos: usize| {
        let opts = AttentionOptions {
            causal,
            causal_offset: pos as u32,
            ..opts
        };
        g.engine.flash_attention_decode_split(
            &g.ctx,
            [&q2, &k, &k, &out2],
            &opts,
            (32, u32::MAX, 1),
        )
    };
    assert_eq!(two(true, n - 2), Ok(true));
    assert_eq!(two(true, n - 1), Ok(false));
    assert_eq!(two(false, 0), Ok(false));
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_reads_a_block_of_rows_like_one_row_at_a_time() {
    let (_lock, g) = gpu();
    // Muse Glimmer 1.5's heads and SmolLM2-135M's, blocks of 2 to 31 rows, and
    // windows that are never full, full from the first row, and that fill inside
    // the block (at row 12 of positions 88 to 104); 88 + 16 rows also cross a
    // chunk boundary at 96 keys.
    let cases = [
        (1, 16, (32, 2), 128, 88, 0),
        (1, 16, (32, 2), 128, 88, 100),
        (1, 16, (32, 2), 128, 88, 20),
        (1, 2, (32, 2), 128, 2300, 2048),
        (2, 5, (9, 3), 64, 0, 0),
        (2, 31, (9, 3), 64, 110, 120),
        // A prompt from position 0, whose first rows see one chunk of keys.
        (1, 150, (32, 2), 128, 0, 0),
        (1, 150, (32, 2), 128, 0, 130),
        // Heads of 64, so that eight of them for four rows fit 32 KB, over a
        // window that fills inside a workgroup's rows and one that is full, and
        // one that is narrower than the rows of a workgroup.
        (1, 18, (16, 2), 64, 120, 130),
        (1, 16, (16, 2), 64, 300, 257),
        (1, 11, (16, 2), 64, 40, 3),
        (2, 8, (9, 3), 64, 200, 128),
    ];
    let mut shared = 0;
    for (i, (b, rows, (h, hkv), d, pos, window)) in cases.into_iter().enumerate() {
        let seed = 13_000 + 10 * i as u64;
        let sk = pos + rows + 7;
        let q: Vec<f32> = rand_vec(b * rows * h * d, seed)
            .iter()
            .map(|x| 4.0 * x)
            .collect();
        let k = rand_vec(b * sk * hkv * d, seed + 1);
        let v = rand_vec(b * sk * hkv * d, seed + 2);
        // The reference, one row of the block at a time.
        let reference = |k: &[f32], v: &[f32]| -> Vec<f32> {
            let mut want = vec![0.0; b * rows * h * d];
            for r in 0..rows {
                let row = |b: usize| ((b * rows + r) * h * d, (b * rows + r + 1) * h * d);
                let qr: Vec<f32> = (0..b)
                    .flat_map(|b| q[row(b).0..row(b).1].to_vec())
                    .collect();
                let at = pos + r;
                let got = decode_reference((&qr, k, v), (b, sk, h, hkv, d), |j| {
                    j <= at && (window == 0 || at - j < window)
                });
                for (b, part) in got.chunks(h * d).enumerate() {
                    want[row(b).0..row(b).1].copy_from_slice(part);
                }
            }
            want
        };
        let shape = [b, sk, hkv, d];
        let tq = upload(&q, &[b, rows, h, d]);
        let opts = AttentionOptions {
            causal: true,
            causal_offset: pos as u32,
            window: window as u32,
            ..AttentionOptions::default()
        };
        for half in [false, true] {
            let (tk, tv, want) = if half {
                (
                    UnifiedTensor::from_f32_as_f16(&g.ctx, &k, &shape),
                    UnifiedTensor::from_f32_as_f16(&g.ctx, &v, &shape),
                    reference(&round_f16(&k), &round_f16(&v)),
                )
            } else {
                (upload(&k, &shape), upload(&v, &shape), reference(&k, &v))
            };
            // The router's choice, and chunks of 32 and 128 keys with all rows
            // in one pass or 7 of them, which splits a batch of 5 or 31 rows,
            // and with 1 to 8 rows a workgroup.
            let all = u32::MAX;
            let forced = [
                (32, 7, 1),
                (128, 7, 1),
                (128, all, 1),
                (128, all, 2),
                (32, 7, 4),
                (128, all, 4),
                (128, all, 8),
            ];
            for forced in std::iter::once(None).chain(forced.map(Some)) {
                let out = zeros(&[b, rows, h, d]);
                match forced {
                    Some((chunk, pass, share)) => {
                        let ran = g
                            .engine
                            .flash_attention_decode_split(
                                &g.ctx,
                                [&tq, &tk, &tv, &out],
                                &opts,
                                (chunk, pass, share),
                            )
                            .unwrap();
                        // Rows of two batches, more than 32 vectors, or more memory
                        // than the device has.
                        assert!(ran || share > 1, "case {i}: {forced:?} is refused");
                        shared += usize::from(ran && share > 1);
                        if !ran {
                            continue;
                        }
                    }
                    None => g
                        .engine
                        .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, None),
                }
                let name = format!("case {i}, f16 cache {half}, chunk, pass, share {forced:?}");
                assert_close(&name, &read(&out), &want, SPLIT_ATOL, SPLIT_RTOL);
            }
        }
    }
    eprintln!("{shared} runs gave a workgroup several rows");
    assert!(shared >= 30, "only {shared}");
}

// ---------------------------------------------------------------------------
// f16 key-value cache
// ---------------------------------------------------------------------------

/// `x` rounded to f16 and back: the values an f16 cache holds.
fn round_f16(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect()
}

// A cache entry differs from its f32 value by at most 2^-11 of its size
// (4.9e-4; keys and values here are below 1). With the queries scaled by 4, a
// key row of 128 entries moves a score by about 3.7e-4 for random data (the
// root of the sum of squares, 4.9e-4 / sqrt(3) per entry, times 1 / sqrt(128)),
// and the output, an average of values below 1, by less than that. 3e-3 is
// eight times the score shift and still far below what a wrong key range,
// weight or head does (1e-2 or more). The tight bound against f16-rounded
// references does the exact checking.
const F16_LOOSE_ATOL: f32 = 3e-3;

/// Runs `c` over an f16 cache and returns the kernel's output, the f64
/// reference over the f16-rounded keys and values (what the kernel reads)
/// and the f64 reference over the unrounded ones. With a `chunk` it calls the
/// split kernels at that chunk size and checks that they ran.
fn run_decode_f16(c: Decode, chunk: Option<u32>, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (_lock, g) = gpu();
    let Decode {
        batch: b,
        cache: sk,
        heads: h,
        kv_heads: hkv,
        head_dim: d,
        pos,
        causal,
        window,
    } = c;
    let q: Vec<f32> = rand_vec(b * h * d, seed).iter().map(|x| 4.0 * x).collect();
    let k = rand_vec(b * sk * hkv * d, seed + 1);
    let v = rand_vec(b * sk * hkv * d, seed + 2);
    let tq = upload(&q, &[b, 1, h, d]);
    let tk = UnifiedTensor::from_f32_as_f16(&g.ctx, &k, &[b, sk, hkv, d]);
    let tv = UnifiedTensor::from_f32_as_f16(&g.ctx, &v, &[b, sk, hkv, d]);
    assert_eq!((tk.dtype, tv.dtype), (DType::FP16, DType::FP16));
    let out = zeros(&[b, 1, h, d]);
    let opts = AttentionOptions {
        causal,
        causal_offset: pos as u32,
        window: window as u32,
        ..AttentionOptions::default()
    };
    match chunk {
        Some(chunk) => assert!(
            g.engine
                .flash_attention_decode_split(
                    &g.ctx,
                    [&tq, &tk, &tv, &out],
                    &opts,
                    (chunk, u32::MAX, 1)
                )
                .unwrap(),
            "the split kernels refused {c:?} over an f16 cache at chunk {chunk}"
        ),
        None => g
            .engine
            .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, None),
    }
    let dims = (b, sk, h, hkv, d);
    let visible = |j: usize| (!causal || j <= pos) && (window == 0 || pos.abs_diff(j) < window);
    let rounded = decode_reference((&q, &round_f16(&k), &round_f16(&v)), dims, visible);
    let exact = decode_reference((&q, &k, &v), dims, visible);
    (read(&out), rounded, exact)
}

/// Checks `c` over an f16 cache against both references.
#[track_caller]
fn check_decode_f16(c: Decode, chunk: Option<u32>, seed: u64) {
    let (got, rounded, exact) = run_decode_f16(c, chunk, seed);
    let name = format!("f16 cache, chunk {chunk:?}, {c:?}");
    assert_close(
        &format!("{name}, f16-rounded reference"),
        &got,
        &rounded,
        SPLIT_ATOL,
        SPLIT_RTOL,
    );
    assert_close(
        &format!("{name}, unrounded reference"),
        &got,
        &exact,
        F16_LOOSE_ATOL,
        0.0,
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_over_an_f16_cache_matches_f64_at_the_model_shapes() {
    let _lock = gpu_lock::lock();
    // GQA ratios 1, 3, 7 and 4 as in the f32 test, head sizes 64 and 128, key
    // counts around the chunk sizes and the long prompts of the A10G run.
    for (i, n) in [1, 127, 128, 129, 255, 256, 257, 1557, 4096]
        .into_iter()
        .enumerate()
    {
        for (j, heads) in [(4, 4), (9, 3), (14, 2), (32, 8)].into_iter().enumerate() {
            for head_dim in [64, 128] {
                let c = Decode::causal(n, heads, head_dim);
                let seed = 11000 + (100 * i + 10 * j + head_dim / 64) as u64;
                check_decode_f16(c, None, seed);
                // The forced chunk size proves the split kernels ran.
                check_decode_f16(c, Some([32, 128, 16][(i + j) % 3]), seed);
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_over_an_f16_cache_keeps_the_window() {
    let _lock = gpu_lock::lock();
    for (i, n) in [129, 257, 1557].into_iter().enumerate() {
        for window in [1, 100, 256] {
            for (heads, head_dim) in [((9, 3), 64), ((4, 4), 128)] {
                let c = Decode::causal(n, heads, head_dim).windowed(window);
                let seed = 11500 + (10 * i + window % 7) as u64;
                check_decode_f16(c, None, seed);
                for chunk in [16, 48, 128] {
                    check_decode_f16(c, Some(chunk), seed);
                }
            }
        }
    }
    // A window wider than the position, and the two non-causal forms.
    let base = Decode {
        batch: 1,
        cache: 300,
        heads: 9,
        kv_heads: 3,
        head_dim: 64,
        pos: 140,
        causal: true,
        window: 200,
    };
    let cases = [
        base,
        Decode {
            causal: false,
            window: 60,
            ..base
        },
        Decode {
            causal: false,
            window: 0,
            ..base
        },
    ];
    for (i, c) in cases.into_iter().enumerate() {
        for chunk in [None, Some(32), Some(100)] {
            check_decode_f16(c, chunk, 11600 + i as u64);
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_over_an_f16_cache_is_exact_at_every_chunk_boundary() {
    let _lock = gpu_lock::lock();
    // Chunk sizes 16, 48 and 128 with key counts one either side of each
    // boundary. The layouts cover GQA ratios 3, 1, 8, 7 and 16 (with a batch of
    // 2, so the batch stride of the f16 cache is checked) and 9.
    let layouts = [
        (1, (9, 3), 64),
        (1, (4, 4), 128),
        (1, (8, 1), 64),
        (2, (14, 2), 64),
        // Parts of 8 heads, with a batch of 2, and of 3 heads.
        (2, (32, 2), 128),
        (1, (9, 1), 64),
    ];
    for chunk in [16u32, 48, 128] {
        for (i, n) in [1, 15, 16, 17, 47, 48, 49, 127, 128, 129, 300]
            .into_iter()
            .enumerate()
        {
            for (j, (batch, heads, head_dim)) in layouts.into_iter().enumerate() {
                let c = Decode {
                    batch,
                    ..Decode::causal(n, heads, head_dim)
                };
                let seed = 11700 + (100 * i + 10 * j) as u64 + u64::from(chunk);
                check_decode_f16(c, Some(chunk), seed);
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn split_decode_attention_refuses_an_f16_cache_it_cannot_read() {
    let (_lock, g) = gpu();
    // A head size off 4 and a chunk over 128 are outside the kernels. The call
    // records nothing and says so, and the router widens the cache and runs
    // the earlier kernel instead.
    let refused = [
        (Decode::causal(40, (2, 2), 6), 64),
        (Decode::causal(40, (2, 2), 64), 129),
    ];
    for (c, chunk) in refused {
        let d = c.head_dim;
        let n = c.cache * c.kv_heads * d;
        let q = rand_vec(c.heads * d, 11800);
        let (k, v) = (rand_vec(n, 11801), rand_vec(n, 11802));
        let shape = [1, c.cache, c.kv_heads, d];
        let (tq, tk, tv) = (
            upload(&q, &[1, 1, c.heads, d]),
            UnifiedTensor::from_f32_as_f16(&g.ctx, &k, &shape),
            UnifiedTensor::from_f32_as_f16(&g.ctx, &v, &shape),
        );
        let out = zeros(&[1, 1, c.heads, d]);
        let opts = AttentionOptions {
            causal: true,
            causal_offset: c.pos as u32,
            ..AttentionOptions::default()
        };
        assert_eq!(
            g.engine.flash_attention_decode_split(
                &g.ctx,
                [&tq, &tk, &tv, &out],
                &opts,
                (chunk, u32::MAX, 1)
            ),
            Ok(false),
            "{c:?} chunk {chunk} should be refused"
        );
        if chunk <= 128 {
            g.engine
                .flash_attention_v2_with(&g.ctx, &tq, &tk, &tv, &out, &opts, None);
            let want = decode_reference(
                (&q, &round_f16(&k), &round_f16(&v)),
                (1, c.cache, c.heads, c.kv_heads, d),
                |j| j <= c.pos,
            );
            assert_close(
                &format!("widened {c:?}"),
                &read(&out),
                &want,
                SPLIT_ATOL,
                SPLIT_RTOL,
            );
        }
    }
    // Keys in f16 and values in f32 are not a cache the kernels read.
    let c = Decode::causal(40, (4, 2), 64);
    let n = c.cache * c.kv_heads * c.head_dim;
    let shape = [1, c.cache, c.kv_heads, c.head_dim];
    let tq = upload(
        &rand_vec(c.heads * c.head_dim, 11810),
        &[1, 1, c.heads, c.head_dim],
    );
    let tk = UnifiedTensor::from_f32_as_f16(&g.ctx, &rand_vec(n, 11811), &shape);
    let tv = upload(&rand_vec(n, 11812), &shape);
    let out = zeros(&[1, 1, c.heads, c.head_dim]);
    let opts = AttentionOptions {
        causal: true,
        causal_offset: c.pos as u32,
        ..AttentionOptions::default()
    };
    assert_eq!(
        g.engine.flash_attention_decode_split(
            &g.ctx,
            [&tq, &tk, &tv, &out],
            &opts,
            (32, u32::MAX, 1)
        ),
        Ok(false)
    );
}

/// One attention call over an f16 cache that the split kernel does not take:
/// `sq` queries from position `pos` (more queries than it is sent, a mask, a
/// missing causality or a shape the kernel refuses).
#[derive(Clone, Copy, Debug)]
struct Widened {
    sq: usize,
    cache: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    pos: usize,
    causal: bool,
    window: usize,
    masked: bool,
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn attention_over_an_f16_cache_widens_what_the_split_kernel_does_not_take() {
    let (_lock, g) = gpu();
    let base = Widened {
        sq: 40,
        cache: 70,
        heads: 9,
        kv_heads: 3,
        head_dim: 64,
        pos: 20,
        causal: true,
        window: 0,
        masked: false,
    };
    // Many queries at an offset into the cache, at position 0 (only the first
    // sq rows are widened, the rest of the cache is not read), with a window,
    // without causality, with a padding mask, one query with a mask, and a
    // head size the kernels handle in 8 query heads per KV head or fewer.
    let cases = [
        base,
        Widened { pos: 0, ..base },
        Widened { window: 8, ..base },
        Widened {
            causal: false,
            ..base
        },
        Widened {
            masked: true,
            ..base
        },
        Widened {
            sq: 1,
            pos: 30,
            masked: true,
            ..base
        },
        Widened {
            heads: 4,
            kv_heads: 2,
            head_dim: 128,
            ..base
        },
    ];
    for (i, c) in cases.into_iter().enumerate() {
        let Widened {
            sq,
            cache: sk,
            heads: h,
            kv_heads: hkv,
            head_dim: d,
            pos,
            causal,
            window,
            masked,
        } = c;
        let seed = 12000 + 10 * i as u64;
        let q = rand_vec(sq * h * d, seed);
        let k = rand_vec(sk * hkv * d, seed + 1);
        let v = rand_vec(sk * hkv * d, seed + 2);
        // A padding mask over the keys: keys 3, 10, 17, ... are hidden.
        let mask: Vec<f32> = (0..sk)
            .map(|j| if j % 7 == 3 { -1e9 } else { 0.0 })
            .collect();
        let tmask = upload(&mask, &[1, 1, 1, sk]);
        let (tq, tk, tv) = (
            upload(&q, &[1, sq, h, d]),
            UnifiedTensor::from_f32_as_f16(&g.ctx, &k, &[1, sk, hkv, d]),
            UnifiedTensor::from_f32_as_f16(&g.ctx, &v, &[1, sk, hkv, d]),
        );
        let out = zeros(&[1, sq, h, d]);
        let opts = AttentionOptions {
            causal,
            causal_offset: pos as u32,
            window: window as u32,
            ..AttentionOptions::default()
        };
        g.engine.flash_attention_v2_with(
            &g.ctx,
            &tq,
            &tk,
            &tv,
            &out,
            &opts,
            masked.then_some(&tmask),
        );
        let mask_full: Vec<f32> = (0..h * sq * sk).map(|idx| mask[idx % sk]).collect();
        let (want, _) = cpu_attention(
            &q,
            &round_f16(&k),
            &round_f16(&v),
            masked.then_some(mask_full.as_slice()),
            (1, sq, sk, h, hkv, d),
            |qi, j| (!causal || j <= qi + pos) && (window == 0 || (qi + pos).abs_diff(j) < window),
        );
        // The many-query kernels sum in f32 against an f32 reference over the
        // same values, so the bound of the f32 tests holds.
        assert_close(
            &format!("{c:?}"),
            &read(&out),
            &want,
            SPLIT_ATOL,
            SPLIT_RTOL,
        );
    }
}

// The f16 bits are those of half::f16::from_f32 (round to nearest even), so
// the comparison is exact, with one rule on top: a finite value that rounds
// past 65504 is stored as +-65504 where from_f32 gives an infinity. The values
// hold ties between two f16 numbers (1 + 2^-11 goes to 1, 1 + 3 * 2^-11 goes
// up to 1 + 2^-9), f16 subnormals and the largest ones, values that round up
// to 65504 and ones that overflow in both signs, f32::MAX, an infinity, both
// signs of zero, and random values of both signs.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn kv_store_f16_writes_the_host_rounding_bits_at_an_offset() {
    let (_lock, g) = gpu();
    let mut values = vec![
        1.0 + 2.0f32.powi(-11),
        1.0 + 3.0 * 2.0f32.powi(-11),
        1.0 - 2.0f32.powi(-12),
        2.0f32.powi(-24),
        2.0f32.powi(-25),
        1.5 * 2.0f32.powi(-24),
        2.0f32.powi(-14),
        1e-8,
        65504.0,
        65519.0,
        65520.0,
        7e4,
        -65520.0,
        -7e4,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        -1.0 - 2.0f32.powi(-11),
        -3.1e-6,
    ];
    values.extend(rand_vec(2048 - values.len(), 12500).iter().map(|x| 3.0 * x));
    let n = values.len();
    let src = upload(&values, &[n]);
    // A cache of 4,096 values; the rows land at value 1,024 (word 512).
    let dst = UnifiedTensor::from_f32_as_f16(&g.ctx, &[-2.0; 4096], &[4096]);
    g.engine.kv_store_f16(&g.ctx, &src, &dst, 1024).unwrap();
    let got = pollster::block_on(dst.to_vec_widened(&g.ctx)).unwrap();
    let rounded: Vec<f32> = values
        .iter()
        .map(|&v| {
            let h = half::f16::from_f32(v);
            if h.is_infinite() && v.is_finite() {
                65504.0f32.copysign(v)
            } else {
                h.to_f32()
            }
        })
        .collect();
    assert_eq!(bits(&got[..1024]), bits(&[-2.0; 1024]), "before");
    assert_eq!(bits(&got[1024..1024 + n]), bits(&rounded), "stored rows");
    assert_eq!(
        bits(&got[1024 + n..]),
        bits(&vec![-2.0; 4096 - 1024 - n]),
        "after"
    );
    // Bad calls change nothing and say why.
    let odd = upload(&[1.0, 2.0, 3.0], &[3]);
    assert!(g.engine.kv_store_f16(&g.ctx, &odd, &dst, 0).is_err());
    assert!(g.engine.kv_store_f16(&g.ctx, &src, &dst, 3).is_err());
    assert!(g.engine.kv_store_f16(&g.ctx, &src, &dst, 4096).is_err());
    assert!(g.engine.kv_store_f16(&g.ctx, &src, &src, 0).is_err());
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn an_f16_cache_holds_half_the_bytes() {
    let (_lock, g) = gpu();
    for shape in [[1, 4096, 512], [1, 7, 256], [1, 1, 64]] {
        let values = shape.iter().product::<usize>() as u64;
        let live = g.ctx.memory().live_bytes();
        let wide = UnifiedTensor::zeros(&g.ctx, &shape);
        let after_wide = g.ctx.memory().live_bytes();
        let half = UnifiedTensor::zeros_f16(&g.ctx, &shape);
        let after_half = g.ctx.memory().live_bytes();
        assert_eq!(half.dtype, DType::FP16);
        assert_eq!(half.shape, wide.shape);
        assert_eq!(wide.size_in_bytes(), 4 * values);
        assert_eq!(half.size_in_bytes(), 2 * values);
        // The tracked bytes of the two buffers differ by the same half.
        assert_eq!(after_wide - live, 4 * values, "{shape:?}");
        assert_eq!(after_half - after_wide, 2 * values, "{shape:?}");
        // And a new f16 cache reads back as zeros.
        let back = pollster::block_on(half.to_vec_widened(&g.ctx)).unwrap();
        assert_eq!(back, vec![0.0; values as usize]);
    }
}

// ---------------------------------------------------------------------------
// 8-bit base weights
// ---------------------------------------------------------------------------

/// The 8-bit weight and the f32 values it decodes to, the reference of
/// every Q8 test: the host round trip, which the unit tests of `q8.rs`
/// check against an f64 quantiser.
fn q8_weight(w: &[f32], k: usize, n: usize) -> (UnifiedTensor, Vec<f32>) {
    let (_lock, g) = gpu();
    let seen = q8::dequantize(&q8::quantize(w, k, n).unwrap(), k, n);
    (
        UnifiedTensor::from_f32_as_q8(&g.ctx, w, &[k, n]).unwrap(),
        seen,
    )
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_weights_take_eight_and_a_half_bits_each() {
    // 1 byte per weight plus one f16 scale per 32 weights, counted by the
    // memory tracker under the current category, apart from f16 and 4-bit.
    let (_lock, g) = gpu();
    assert!(g.engine.q8_available(&g.ctx), "this device cannot run Q8");
    let (k, n) = (2048, 2048);
    let w = rand_vec(k * n, 810);
    let before = *g
        .ctx
        .memory()
        .current()
        .category(MemoryCategory::BaseWeights);
    let w_q = {
        let _tag = g.ctx.memory().scope(MemoryCategory::BaseWeights);
        UnifiedTensor::from_f32_as_q8(&g.ctx, &w, &[k, n]).unwrap()
    };
    let bytes = (k * n + 2 * (k * n / 32)) as u64;
    assert_eq!(bytes, 4_456_448);
    assert_eq!(w_q.dtype, DType::Q8);
    assert_eq!(w_q.shape, vec![k, n]);
    assert_eq!(w_q.size_in_bytes(), bytes);
    assert_eq!(w_q.size_in_bytes(), 4 * q8::packed_words(k, n) as u64);
    assert_eq!(w_q.memory_category(), MemoryCategory::BaseWeights);
    let after = *g
        .ctx
        .memory()
        .current()
        .category(MemoryCategory::BaseWeights);
    assert_eq!(after.allocated_bytes - before.allocated_bytes, bytes);
    assert_eq!(after.q8_bytes - before.q8_bytes, bytes);
    assert_eq!(after.q4_bytes, before.q4_bytes);
    assert_eq!(after.f16_bytes, before.f16_bytes);
    drop(w_q);
    let freed = *g
        .ctx
        .memory()
        .current()
        .category(MemoryCategory::BaseWeights);
    assert_eq!(freed.q8_bytes, before.q8_bytes);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_upload_rejects_non_finite_weights_and_other_ranks() {
    let (_lock, g) = gpu();
    let live = g.ctx.memory().live_bytes();
    let err =
        UnifiedTensor::from_f32_as_q8(&g.ctx, &[0.0, f32::NAN, 1.0, 2.0], &[2, 2]).unwrap_err();
    assert!(
        matches!(err, q8::Q8Error::NonFinite { row: 0, col: 1, .. }),
        "{err:?}"
    );
    let err = UnifiedTensor::from_f32_as_q8(&g.ctx, &[0.0; 8], &[2, 2, 2]).unwrap_err();
    assert!(matches!(err, q8::Q8Error::NotMatrix { rank: 3 }), "{err:?}");
    assert_eq!(g.ctx.memory().live_bytes(), live, "nothing was uploaded");
}

/// Shapes of a linear layer as (name, K, N): the SmolLM2 projections of
/// `SMOLLM2_PROJECTIONS` and the Llama-3.2-1B ones (hidden 2048, 8 KV heads
/// of 64, MLP 8192; its 128256-row `lm_head` is left out, which would hold
/// a gigabyte of f32 on the host), then odd sizes: K not a multiple of 32
/// or of 4, and N not a multiple of 32.
const Q8_SHAPES: &[(&str, usize, usize)] = &[
    ("smollm2 135M q/o", 576, 576),
    ("smollm2 135M k/v", 576, 192),
    ("smollm2 135M gate/up", 576, 1536),
    ("smollm2 135M down", 1536, 576),
    ("smollm2 135M lm_head", 576, 49152),
    ("smollm2 360M q/o", 960, 960),
    ("smollm2 360M k/v", 960, 320),
    ("smollm2 360M down", 2560, 960),
    ("smollm2 1.7B q/o", 2048, 2048),
    ("smollm2 1.7B gate/up", 2048, 8192),
    ("smollm2 1.7B down", 8192, 2048),
    ("llama 1B q/o", 2048, 2048),
    ("llama 1B k/v", 2048, 512),
    ("llama 1B gate/up", 2048, 8192),
    ("llama 1B down", 8192, 2048),
    ("odd 100x70", 100, 70),
    ("odd 33x5", 33, 5),
    ("odd 7x3", 7, 3),
    ("odd 4x1", 4, 1),
    ("odd 300x299", 300, 299),
    ("odd 1030x131", 1030, 131),
];

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_decode_matches_f64_of_the_decoded_weights() {
    // One row against every shape, on every path a Q8 weight has: the
    // router, the tile kernel, the single-pass matvec and the matvec split
    // over 1, 2, 5 and 64 ranges of K. The matvec paths need a K that is a
    // multiple of 4 and refuse the others; those shapes run the router and
    // the tile kernel only. The reference is f64 on the decoded weight, so
    // only the f32 summation differs (about 1e-5 at K = 8192). The
    // tolerance is 2e-4 + 1e-4 * |want|: a wrong scale or a wrong index
    // moves whole blocks by far more, and one wrong code by about
    // |x| * 8e-4, which is the least it can see.
    // Epilogue::STORE must not read a NaN in `out`; the blend reads it.
    let (_lock, g) = gpu();
    let limit = g.ctx.device.limits().max_storage_buffer_binding_size;
    let blend = Epilogue {
        alpha: 0.5,
        beta: 0.25,
    };
    for (seed, &(name, k, n)) in Q8_SHAPES.iter().enumerate() {
        let seed = seed as u64;
        if 4 * q8::packed_words(k, n) as u64 > limit {
            eprintln!("skipping {name}: over this device's max_storage_buffer_binding_size");
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 11_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let (b, seen) = q8_weight(&w, k, n);
        let x = rand_vec(k, 11_100 + seed);
        let x_up = upload(&x, &[1, k]);
        let before = rand_vec(n, 11_200 + seed);
        let mut paths = vec![MatmulPath::Auto, MatmulPath::Previous];
        if k % 4 == 0 {
            paths.push(MatmulPath::DecodeMatvec { subgroup: false });
            for splits in [1, 2, 5, 64] {
                paths.push(MatmulPath::DecodeMatvecSplit {
                    subgroup: false,
                    splits,
                });
            }
        }
        let product = f64_matmul(&x, &seen, (1, k, n), false);
        for (label, ep, init) in [
            ("store", Epilogue::STORE, vec![f32::NAN; n]),
            ("blend", blend, before.clone()),
        ] {
            let want: Vec<f32> = product
                .iter()
                .zip(&init)
                .map(|(&p, &o)| {
                    let kept = if ep == Epilogue::STORE {
                        0.0
                    } else {
                        ep.beta * o
                    };
                    ep.alpha * p + kept
                })
                .collect();
            for &path in &paths {
                let out = upload(&init, &[1, n]);
                let launch = g
                    .engine
                    .matmul_with_path_into(&g.ctx, false, [&x_up, &b, &out], path, ep)
                    .unwrap();
                assert_eq!(launch, None, "{name} {path:?}: no small-M launch");
                assert_close(
                    &format!("{name} {label} 1x{k}x{n} {path:?}"),
                    &read(&out),
                    &want,
                    2e-4,
                    1e-4,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_tile_kernel_matches_f64_for_many_rows() {
    // Prefill and every product of more than one row run the tile kernel,
    // the router's pick and the forced one alike; rows around the 64-row
    // tile edge, with K and N off the 32 and 64 grids.
    let (_lock, g) = gpu();
    for (seed, &(k, n)) in [(576, 576), (960, 320), (100, 70), (33, 5), (2048, 2048)]
        .iter()
        .enumerate()
    {
        let seed = seed as u64;
        let w: Vec<f32> = rand_vec(k * n, 12_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let (b, seen) = q8_weight(&w, k, n);
        for m in [2, 8, 16, 63, 64, 65, 130] {
            let a = rand_vec(m * k, 12_100 + 200 * seed + m as u64);
            let a_up = upload(&a, &[m, k]);
            let want = f64_matmul(&a, &seen, (m, k, n), false);
            let coop_q8 = g.engine.coop_quant_active() && k >= 16 && n >= 16;
            for path in [MatmulPath::Auto, MatmulPath::Previous] {
                let out = zeros(&[m, n]);
                g.engine
                    .matmul_with_path(&g.ctx, false, &a_up, &b, &out, path)
                    .unwrap();
                let (atol, rtol) = if coop_q8 && matches!(path, MatmulPath::Auto) {
                    (3e-3, 3e-3)
                } else {
                    (2e-4, 1e-4)
                };
                assert_close(
                    &format!("q8 {m}x{k}x{n} {path:?}"),
                    &read(&out),
                    &want,
                    atol,
                    rtol,
                );
            }
            // The public wrapper takes the same route as Auto.
            let out = zeros(&[m, n]);
            g.engine.matmul_q8b(&g.ctx, &a_up, &b, &out);
            let (atol, rtol) = if coop_q8 { (3e-3, 3e-3) } else { (2e-4, 1e-4) };
            assert_close(
                &format!("matmul_q8b {m}x{k}x{n}"),
                &read(&out),
                &want,
                atol,
                rtol,
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_input_gradient_matches_f64_of_the_decoded_weights() {
    // dX = dY . W^T for a frozen 8-bit W[K, N]: the tile kernel reads the
    // weight transposed, with the reduction over N. The reference is f64 on
    // the decoded weight, so only the f32 summation differs; the tolerance
    // is that of the forward test above. Every shape of Q8_SHAPES runs, the
    // SmolLM2 and Llama-3.2-1B projections and the odd ones, with rows
    // around the 64-row tile edge; a shape whose packed weight is over this
    // device's binding limit is skipped. STORE must not read a NaN in `out`,
    // and the blend reads it.
    let (_lock, g) = gpu();
    let limit = g.ctx.device.limits().max_storage_buffer_binding_size;
    let blend = Epilogue {
        alpha: 0.5,
        beta: 0.25,
    };
    for (seed, &(name, k, n)) in Q8_SHAPES.iter().enumerate() {
        let seed = seed as u64;
        if 4 * q8::packed_words(k, n) as u64 > limit {
            eprintln!("skipping {name}: over this device's max_storage_buffer_binding_size");
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 15_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let (b, seen) = q8_weight(&w, k, n);
        // The big shapes get fewer row counts: the f64 reference is slow,
        // and the small shapes already cross the tile edge.
        let rows: &[usize] = if k * n > 4_000_000 {
            &[1, 33]
        } else {
            &[1, 2, 16, 63, 64, 65, 130]
        };
        for &m in rows {
            let dy = rand_vec(m * n, 15_100 + 200 * seed + m as u64);
            let dy_up = upload(&dy, &[m, n]);
            // a is [M, N], the reduction runs over N, out is [M, K].
            let product = f64_matmul(&dy, &seen, (m, n, k), true);
            let coop_q8 = g.engine.coop_quant_active() && m >= 2 && k >= 16 && n >= 16;
            // Cooperative Q8 stages f16 operands; rounding over N terms scales with sqrt(N).
            let coop_tol = (1e-4 * (n as f32).sqrt()).max(5e-3);
            for path in [MatmulPath::Auto, MatmulPath::Previous] {
                let out = upload(&vec![f32::NAN; m * k], &[m, k]);
                let launch = g
                    .engine
                    .matmul_with_path(&g.ctx, true, &dy_up, &b, &out, path)
                    .unwrap();
                if path == MatmulPath::Previous {
                    assert_eq!(launch, None, "{name}: the tile kernel is no small-M launch");
                }
                let (atol, rtol) = if coop_q8 && matches!(path, MatmulPath::Auto) {
                    (coop_tol, 5e-3)
                } else {
                    (2e-4, 1e-4)
                };
                assert_close(
                    &format!("q8 dX {name} {m}x{n}x{k} {path:?}"),
                    &read(&out),
                    &product,
                    atol,
                    rtol,
                );
            }
            // The public wrapper takes the same route as Auto.
            let out = upload(&vec![f32::NAN; m * k], &[m, k]);
            g.engine.matmul_bt_q8b(&g.ctx, &dy_up, &b, &out);
            let (atol, rtol) = if coop_q8 {
                (coop_tol, 5e-3)
            } else {
                (2e-4, 1e-4)
            };
            assert_close(
                &format!("matmul_bt_q8b {name} {m}x{n}x{k}"),
                &read(&out),
                &product,
                atol,
                rtol,
            );
            // The accumulate and blend epilogues: the autograd graph
            // accumulates the gradients of a tensor used twice this way.
            let before = rand_vec(m * k, 15_300 + 200 * seed + m as u64);
            for (label, ep) in [("accumulate", Epilogue::ACCUMULATE), ("blend", blend)] {
                let want: Vec<f32> = product
                    .iter()
                    .zip(&before)
                    .map(|(&p, &o)| ep.alpha * p + ep.beta * o)
                    .collect();
                let out = upload(&before, &[m, k]);
                g.engine.matmul_bt_into(&g.ctx, &dy_up, &b, &out, ep);
                assert_close(
                    &format!("matmul_bt_into {label} {name} {m}x{n}x{k}"),
                    &read(&out),
                    &want,
                    atol,
                    rtol,
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_small_m_matches_f64_of_the_decoded_weights() {
    // The small-M split-K kernel reads the 8-bit weight in both layouts:
    // x @ W (the kernel's [N, K] layout) and dY @ W^T (its [K, N] layout).
    // The shapes put K and N off the grids of 32 (blocks that end short),
    // of 64 (the column tile) and of the K steps of the tiles below; the
    // rows are 1, 2, 17, 49 and 64. The reference is f64 on the decoded
    // weight, so only the f32 summation differs. `out` starts as NaN, which
    // STORE must not read, with the heuristic split, none, and 3 slices.
    let (_lock, g) = gpu();
    let tiles = [
        None,
        Some(SmallMTile {
            tm: 2,
            tn: 4,
            tx: 16,
            ty: 8,
            bk: 16,
        }),
        Some(SmallMTile {
            tm: 4,
            tn: 8,
            tx: 8,
            ty: 4,
            bk: 8,
        }),
    ];
    let blend = Epilogue {
        alpha: 0.5,
        beta: 0.25,
    };
    for (seed, &(k, n)) in [
        (300, 299),
        (1030, 131),
        (100, 70),
        (33, 5),
        (576, 576),
        (2048, 512),
    ]
    .iter()
    .enumerate()
    {
        let seed = seed as u64;
        let w: Vec<f32> = rand_vec(k * n, 18_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let (b, seen) = q8_weight(&w, k, n);
        for m in [1, 2, 17, 49, 64] {
            let a = rand_vec(m * k, 18_100 + 200 * seed + m as u64);
            let dy = rand_vec(m * n, 18_150 + 200 * seed + m as u64);
            let (a_up, dy_up) = (upload(&a, &[m, k]), upload(&dy, &[m, n]));
            let forward = f64_matmul(&a, &seen, (m, k, n), false);
            let input_gradient = f64_matmul(&dy, &seen, (m, n, k), true);
            for tile in tiles {
                for split in [None, Some(1), Some(3)] {
                    let path = MatmulPath::SmallM { tile, split };
                    let out = upload(&vec![f32::NAN; m * n], &[m, n]);
                    let launch = g
                        .engine
                        .matmul_with_path(&g.ctx, false, &a_up, &b, &out, path)
                        .unwrap()
                        .unwrap();
                    if split == Some(1) {
                        assert_eq!(launch.split, 1);
                    }
                    assert_close(
                        &format!("q8 small-M x @ W {m}x{k}x{n} {path:?}"),
                        &read(&out),
                        &forward,
                        2e-4,
                        1e-4,
                    );
                    let out = upload(&vec![f32::NAN; m * k], &[m, k]);
                    g.engine
                        .matmul_with_path(&g.ctx, true, &dy_up, &b, &out, path)
                        .unwrap()
                        .unwrap();
                    assert_close(
                        &format!("q8 small-M dY @ W^T {m}x{n}x{k} {path:?}"),
                        &read(&out),
                        &input_gradient,
                        2e-4,
                        1e-4,
                    );
                }
            }
            // The blend epilogue, on a split that needs the reduction pass.
            let path = MatmulPath::SmallM {
                tile: None,
                split: Some(3),
            };
            let before = rand_vec(m * n, 18_300 + 200 * seed + m as u64);
            let want: Vec<f32> = forward
                .iter()
                .zip(&before)
                .map(|(&p, &o)| blend.alpha * p + blend.beta * o)
                .collect();
            let out = upload(&before, &[m, n]);
            g.engine
                .matmul_with_path_into(&g.ctx, false, [&a_up, &b, &out], path, blend)
                .unwrap();
            assert_close(
                &format!("q8 small-M blend {m}x{k}x{n}"),
                &read(&out),
                &want,
                2e-4,
                1e-4,
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_router_takes_the_small_m_kernel_for_up_to_256_rows_of_wide_weights() {
    let (_lock, g) = gpu();
    let (k, n) = (512, 384);
    let w = rand_vec(k * n, 18_900);
    let (b, _) = q8_weight(&w, k, n);
    // One row of x @ W runs the decode matvec; everything else up to 256
    // rows runs the small-M kernel.
    for m in [1, 2, 15, 16, 49, 256, 257] {
        let a = upload(&rand_vec(m * k, 18_901), &[m, k]);
        let out = zeros(&[m, n]);
        let launch = g
            .engine
            .matmul_with_path(&g.ctx, false, &a, &b, &out, MatmulPath::Auto)
            .unwrap();
        assert_eq!(
            launch.is_some(),
            (2..=256).contains(&m),
            "x @ W at {m} rows"
        );
        let dy = upload(&rand_vec(m * n, 18_902), &[m, n]);
        let out = zeros(&[m, k]);
        let launch = g
            .engine
            .matmul_with_path(&g.ctx, true, &dy, &b, &out, MatmulPath::Auto)
            .unwrap();
        assert_eq!(launch.is_some(), m <= 256, "dY @ W^T at {m} rows");
        if let Some(launch) = launch {
            assert!(launch.tile.bk <= 16, "{:?}", launch.tile);
        }
    }
    // A narrow weight keeps the tile kernel at any row count.
    let (k, n) = (512, 128);
    let (narrow, _) = q8_weight(&rand_vec(k * n, 18_903), k, n);
    let a = upload(&rand_vec(64 * k, 18_904), &[64, k]);
    let out = zeros(&[64, n]);
    let launch = g
        .engine
        .matmul_with_path(&g.ctx, false, &a, &narrow, &out, MatmulPath::Auto)
        .unwrap();
    assert_eq!(launch, None);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_matvec_is_deterministic_and_the_paths_agree_with_each_other() {
    // The slices and the splits are added in a fixed order, so two runs give
    // the same bits; the single pass and the tile kernel add in another
    // order and agree to f32 noise.
    let (_lock, g) = gpu();
    let (k, n) = (2048, 2048);
    let w: Vec<f32> = rand_vec(k * n, 13_000).iter().map(|v| v * 0.1).collect();
    let (b, _) = q8_weight(&w, k, n);
    let x_up = upload(&rand_vec(k, 13_001), &[1, k]);
    for path in [
        MatmulPath::Auto,
        MatmulPath::DecodeMatvec { subgroup: false },
        MatmulPath::DecodeMatvecSplit {
            subgroup: false,
            splits: 5,
        },
        MatmulPath::Previous,
    ] {
        let run = || {
            let out = zeros(&[1, n]);
            g.engine
                .matmul_with_path(&g.ctx, false, &x_up, &b, &out, path)
                .unwrap();
            read(&out)
        };
        let first = run();
        let again = run();
        assert!(
            first
                .iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{path:?} is not deterministic"
        );
    }
    let read_path = |path| {
        let out = zeros(&[1, n]);
        g.engine
            .matmul_with_path(&g.ctx, false, &x_up, &b, &out, path)
            .unwrap();
        read(&out)
    };
    assert_close(
        "single pass vs tile",
        &read_path(MatmulPath::DecodeMatvec { subgroup: false }),
        &read_path(MatmulPath::Previous),
        2e-4,
        1e-4,
    );
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn q8_matmul_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let (k, n) = (64, 40);
    let w = rand_vec(k * n, 14_000);
    let (b, _) = q8_weight(&w, k, n);
    let x1 = upload(&rand_vec(k, 14_001), &[1, k]);
    let x2 = upload(&rand_vec(2 * k, 14_002), &[2, k]);
    let out1 = zeros(&[1, n]);
    let out2 = zeros(&[2, n]);
    // A transposed product reduces over N and writes K columns.
    let xt = upload(&rand_vec(n, 14_005), &[1, n]);
    let out_t = zeros(&[1, k]);
    let run = |transposed_b, a: &UnifiedTensor, out: &UnifiedTensor, path| {
        g.engine
            .matmul_with_path(&g.ctx, transposed_b, a, &b, out, path)
    };
    let split = |splits| MatmulPath::DecodeMatvecSplit {
        subgroup: false,
        splits,
    };
    assert!(run(false, &x1, &out1, MatmulPath::Auto).is_ok());
    // The tile kernel reads the weight transposed for the input gradient.
    assert!(run(true, &xt, &out_t, MatmulPath::Auto).is_ok());
    assert!(run(true, &xt, &out_t, MatmulPath::Previous).is_ok());
    let refusals = [
        (
            "transposed b with the matvec",
            run(
                true,
                &xt,
                &out_t,
                MatmulPath::DecodeMatvec { subgroup: false },
            ),
        ),
        (
            "transposed b with the split matvec",
            run(true, &xt, &out_t, split(2)),
        ),
        (
            "transposed b with the wrong inner size",
            run(true, &x1, &out1, MatmulPath::Auto),
        ),
        (
            "matvec on two rows",
            run(
                false,
                &x2,
                &out2,
                MatmulPath::DecodeMatvec { subgroup: false },
            ),
        ),
        (
            "subgroup matvec",
            run(
                false,
                &x1,
                &out1,
                MatmulPath::DecodeMatvec { subgroup: true },
            ),
        ),
        ("zero splits", run(false, &x1, &out1, split(0))),
        ("65 splits", run(false, &x1, &out1, split(65))),
    ];
    for (what, result) in refusals {
        assert!(result.is_err(), "{what} must be refused");
    }
    // K = 7 is not a multiple of 4: the matvec refuses it, the router runs
    // the tile kernel.
    let w7 = rand_vec(7 * n, 14_003);
    let (b7, seen7) = q8_weight(&w7, 7, n);
    let x7 = rand_vec(7, 14_004);
    let x7_up = upload(&x7, &[1, 7]);
    let out = zeros(&[1, n]);
    assert!(g
        .engine
        .matmul_with_path(
            &g.ctx,
            false,
            &x7_up,
            &b7,
            &out,
            MatmulPath::DecodeMatvec { subgroup: false }
        )
        .is_err());
    g.engine
        .matmul_with_path(&g.ctx, false, &x7_up, &b7, &out, MatmulPath::Auto)
        .unwrap();
    assert_close(
        "k = 7 through the router",
        &read(&out),
        &f64_matmul(&x7, &seen7, (1, 7, n), false),
        1e-4,
        1e-4,
    );
}

// ---------------------------------------------------------------------------
// Multi-row matvec: 2 to 16 rows against an f32, f16 or 8-bit weight
// ---------------------------------------------------------------------------

/// Row counts of the products: two rows, an odd count inside a bucket, the
/// bucket bounds below the floor, and 16, which the small-M kernel takes too.
const MULTIROW_ROWS: &[usize] = &[2, 7, 8, 15, 16];

/// One shape under test: (name, K, N, row counts, too large for the f32 and
/// 8-bit runs).
type MultirowShape = (&'static str, usize, usize, &'static [usize], bool);

/// The projections of Llama-3.2-1B, SmolLM2 (135M, 360M) and Qwen2.5-0.5B as
/// [K, N], then shapes with a K that has a tail after the last whole step of
/// every tile and an N that leaves the last workgroup short.
const MULTIROW_SHAPES: &[MultirowShape] = &[
    ("Llama-3.2-1B q/o", 2048, 2048, MULTIROW_ROWS, false),
    ("Llama-3.2-1B k/v", 2048, 512, MULTIROW_ROWS, false),
    ("Llama-3.2-1B gate/up", 2048, 8192, MULTIROW_ROWS, false),
    ("Llama-3.2-1B down", 8192, 2048, MULTIROW_ROWS, false),
    ("Llama-3.2-1B lm_head", 2048, 128_256, &[2], true),
    ("SmolLM2-135M q/o", 576, 576, MULTIROW_ROWS, false),
    ("SmolLM2-135M k/v", 576, 192, MULTIROW_ROWS, false),
    ("SmolLM2-135M gate/up", 576, 1536, MULTIROW_ROWS, false),
    ("SmolLM2-135M down", 1536, 576, MULTIROW_ROWS, false),
    ("SmolLM2-135M lm_head", 576, 49_152, &[2, 15], true),
    ("SmolLM2-360M q/o", 960, 960, MULTIROW_ROWS, false),
    ("SmolLM2-360M k/v", 960, 320, MULTIROW_ROWS, false),
    ("SmolLM2-360M gate/up", 960, 2560, MULTIROW_ROWS, false),
    ("SmolLM2-360M down", 2560, 960, MULTIROW_ROWS, false),
    ("Qwen2.5-0.5B q/o", 896, 896, MULTIROW_ROWS, false),
    ("Qwen2.5-0.5B k/v", 896, 128, MULTIROW_ROWS, false),
    ("Qwen2.5-0.5B gate/up", 896, 4864, MULTIROW_ROWS, false),
    ("Qwen2.5-0.5B down", 4864, 896, MULTIROW_ROWS, false),
    ("K 132, N 136", 132, 136, MULTIROW_ROWS, false),
    ("K 140, N 200", 140, 200, MULTIROW_ROWS, false),
    ("K 1004, N 136", 1004, 136, MULTIROW_ROWS, false),
    ("K 2052, N 264", 2052, 264, MULTIROW_ROWS, false),
];

/// Shapes for the 8-bit weight only, which takes any N: a K that is not a
/// multiple of 32 (the last block is padded) and an N that is not a
/// multiple of 8.
const MULTIROW_Q8_ONLY_SHAPES: &[MultirowShape] = &[
    ("K 36, N 33", 36, 33, MULTIROW_ROWS, false),
    ("K 100, N 97", 100, 97, MULTIROW_ROWS, false),
    ("K 1028, N 131", 1028, 131, MULTIROW_ROWS, false),
    ("K 4, N 5", 4, 5, MULTIROW_ROWS, false),
];

/// Tiles of the f32 and f16 kernel: columns of a workgroup, rows a thread
/// loads per step.
const MULTIROW_TILES: [(u32, u32); 6] = [(16, 4), (16, 8), (32, 4), (32, 8), (64, 4), (64, 8)];

/// Whether a buffer of `bytes` bytes fits the device's storage binding, with
/// a message when it does not.
fn multirow_fits_binding(name: &str, kind: &str, bytes: usize) -> bool {
    let limit = gpu().1.ctx.device.limits().max_storage_buffer_binding_size;
    let ok = bytes as u64 <= limit;
    if !ok {
        eprintln!(
            "skipping {name} {kind}: a buffer of {bytes} bytes is over this device's \
             max_storage_buffer_binding_size of {limit}"
        );
    }
    ok
}

/// Runs `a[M, K] @ b` on every path in `paths` with the plain store over an
/// `out` of NaN, and with a blend over random values, and compares with the
/// f64 `product`.
fn multirow_check_paths(
    label: &str,
    (m, k, n): (usize, usize, usize),
    (a, b): (&UnifiedTensor, &UnifiedTensor),
    product: &[f32],
    paths: &[MatmulPath],
    (atol, rtol): (f32, f32),
) {
    let (_lock, g) = gpu();
    let blend = Epilogue {
        alpha: 0.5,
        beta: 0.25,
    };
    let before = rand_vec(m * n, 9_000 + (m * 31 + n) as u64);
    for (name, ep, init) in [
        ("store", Epilogue::STORE, vec![f32::NAN; m * n]),
        ("blend", blend, before),
    ] {
        let want: Vec<f32> = product
            .iter()
            .zip(&init)
            .map(|(&p, &o)| {
                // With beta = 0 the NaN in `out` must not reach the result.
                let kept = if ep == Epilogue::STORE {
                    0.0
                } else {
                    ep.beta * o
                };
                ep.alpha * p + kept
            })
            .collect();
        for &path in paths {
            let out = upload(&init, &[m, n]);
            let launch = g
                .engine
                .matmul_with_path_into(&g.ctx, false, [a, b, &out], path, ep)
                .unwrap();
            // The small-M kernel reports a launch; the multi-row kernel does not.
            if matches!(path, MatmulPath::MultiRow { .. }) {
                assert_eq!(launch, None, "{label} {path:?}: no small-M launch");
            }
            assert_close(
                &format!("{label} {name} {m}x{k}x{n} {path:?}"),
                &read(&out),
                &want,
                atol,
                rtol,
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn multirow_matches_f64_for_f16_and_f32_weights() {
    // Every shape at every row count, as the router sends it, on the
    // previous kernel, and on the multi-row kernel with the router's tile
    // and with each of the 6 tiles (2 of them on the large shapes); with f16
    // and f32 weights; with the plain store (over NaN) and a blend. The
    // reference is f64 on the f16-rounded weight. The tolerance of
    // 1e-3 + 1e-4 * |want| is far above the f32 summation noise (about 1e-5
    // at K = 8192, where an output has a magnitude near 5) and far below the
    // 0.03 or so that one wrong product moves an output by.
    let (_lock, g) = gpu();
    for (seed, &(name, k, n, rows, big)) in MULTIROW_SHAPES.iter().enumerate() {
        let seed = seed as u64;
        let max_m = rows.iter().copied().max().unwrap_or(1);
        let io = 4 * (max_m * k).max(max_m * n);
        let f16_fits = multirow_fits_binding(name, "f16", (2 * k * n).max(io));
        let f32_fits =
            !big && k * n <= 4_200_000 && multirow_fits_binding(name, "f32", (4 * k * n).max(io));
        if !f16_fits && !f32_fits {
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 21_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let mut weights = Vec::new();
        if f16_fits {
            weights.push((
                "f16",
                UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n]),
                f16_round(&w),
            ));
        }
        if f32_fits {
            weights.push(("f32", upload(&w, &[k, n]), w.clone()));
        }
        let mut paths = vec![
            MatmulPath::Auto,
            MatmulPath::Previous,
            MatmulPath::MultiRow {
                cols: None,
                rows: None,
            },
        ];
        let tiles: &[(u32, u32)] = if k * n <= 1_600_000 {
            &MULTIROW_TILES
        } else {
            &[(16, 8), (64, 4)]
        };
        for &(cols, tile_rows) in tiles {
            paths.push(MatmulPath::MultiRow {
                cols: Some(cols),
                rows: Some(tile_rows),
            });
        }
        for &m in rows {
            let x = rand_vec(m * k, 21_100 + 16 * seed + m as u64);
            for (dtype, b, b_ref) in &weights {
                let x = if *dtype == "f16" {
                    maybe_f16(x.clone())
                } else {
                    x.clone()
                };
                let x_up = upload(&x, &[m, k]);
                let product = f64_matmul(&x, b_ref, (m, k, n), false);
                multirow_check_paths(
                    &format!("{name} {dtype}"),
                    (m, k, n),
                    (&x_up, b),
                    &product,
                    &paths,
                    (1e-3, 1e-4),
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn multirow_matches_f64_for_8_bit_weights() {
    // As the f16 test, with an 8-bit weight: the router, the tile kernel and
    // the multi-row kernel. The reference is f64 on the decoded weight, so
    // only the f32 summation differs. The tolerance is 2e-4 + 1e-4 * |want|,
    // as for the single-row Q8 test: a wrong scale or index moves whole
    // blocks by far more.
    let shapes = MULTIROW_SHAPES
        .iter()
        .filter(|s| !s.4 && s.1.is_multiple_of(4))
        .chain(MULTIROW_Q8_ONLY_SHAPES);
    for (seed, &(name, k, n, rows, _)) in shapes.enumerate() {
        let seed = seed as u64;
        if !multirow_fits_binding(name, "8-bit", 4 * q8::packed_words(k, n)) {
            continue;
        }
        let w: Vec<f32> = rand_vec(k * n, 23_000 + seed)
            .iter()
            .map(|v| v * 0.1)
            .collect();
        let (b, seen) = q8_weight(&w, k, n);
        let paths = [
            MatmulPath::Auto,
            MatmulPath::Previous,
            MatmulPath::MultiRow {
                cols: None,
                rows: None,
            },
        ];
        for &m in rows {
            let x = rand_vec(m * k, 23_100 + 16 * seed + m as u64);
            let x_up = upload(&x, &[m, k]);
            let product = f64_matmul(&x, &seen, (m, k, n), false);
            multirow_check_paths(
                &format!("{name} 8-bit"),
                (m, k, n),
                (&x_up, &b),
                &product,
                &paths,
                (2e-4, 1e-4),
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn multirow_is_deterministic() {
    // The slices of a column are added in a fixed order, so two runs of a
    // product give the same bits, for each kind of weight.
    let (_lock, g) = gpu();
    let (m, k, n) = (7, 576, 1536);
    let w: Vec<f32> = rand_vec(k * n, 25_000).iter().map(|v| v * 0.1).collect();
    let x_up = upload(&rand_vec(m * k, 25_100), &[m, k]);
    let weights = [
        ("f16", UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n])),
        ("f32", upload(&w, &[k, n])),
        ("8-bit", q8_weight(&w, k, n).0),
    ];
    let forced = MatmulPath::MultiRow {
        cols: None,
        rows: None,
    };
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
    for (dtype, b) in &weights {
        let mut runs = Vec::new();
        for _ in 0..2 {
            let out = upload(&vec![f32::NAN; m * n], &[m, n]);
            g.engine
                .matmul_with_path_into(&g.ctx, false, [&x_up, b, &out], forced, Epilogue::STORE)
                .unwrap();
            runs.push(bits(&read(&out)));
        }
        assert_eq!(runs[0], runs[1], "{dtype}: two runs differ");
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn multirow_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let (k, n) = (576, 576);
    let w = rand_vec(k * n, 27_000);
    let weights = [
        ("f16", UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n])),
        ("f32", upload(&w, &[k, n])),
        ("8-bit", q8_weight(&w, k, n).0),
    ];
    let multi = |cols, rows| MatmulPath::MultiRow { cols, rows };
    let run = |transposed_b: bool, m: usize, b: &UnifiedTensor, path: MatmulPath| {
        let x_up = upload(&rand_vec(m * k, 27_100), &[m, k]);
        let out = zeros(&[m, n]);
        g.engine.matmul_with_path_into(
            &g.ctx,
            transposed_b,
            [&x_up, b, &out],
            path,
            Epilogue::STORE,
        )
    };
    for (dtype, b) in &weights {
        // One row has the decode matvecs, 17 and more the small-M kernel.
        for m in [1, 17] {
            let result = run(false, m, b, multi(None, None));
            assert!(result.is_err(), "{dtype} m {m}: ran outside 2 to 16 rows");
            let e = result.unwrap_err();
            assert!(e.contains("2 to 16 rows"), "{dtype} m {m}: {e}");
        }
        // A transposed weight is the tile kernel's.
        assert!(run(true, 8, b, multi(None, None)).is_err(), "{dtype}");
        // A tile this kernel does not have.
        for (cols, rows) in [(Some(128), None), (Some(32), Some(3)), (None, Some(16))] {
            assert!(
                run(false, 8, b, multi(cols, rows)).is_err(),
                "{dtype} {cols:?} {rows:?}"
            );
        }
    }
    // The 8-bit kernel has one tile: a value is refused, not ignored.
    let result = run(false, 8, &weights[2].1, multi(Some(32), None));
    assert!(result.is_err(), "8-bit: a tile was accepted");
    let e = result.unwrap_err();
    assert!(e.contains("one tile"), "{e}");
    // A K that is not a multiple of 4, an N that is not a multiple of 8.
    for (k, n) in [(30usize, 24usize), (32, 21)] {
        let w = rand_vec(k * n, 27_200);
        let b = UnifiedTensor::from_f32_as_f16(&g.ctx, &w, &[k, n]);
        let x_up = upload(&rand_vec(8 * k, 27_300), &[8, k]);
        let out = zeros(&[8, n]);
        let result = g.engine.matmul_with_path_into(
            &g.ctx,
            false,
            [&x_up, &b, &out],
            multi(None, None),
            Epilogue::STORE,
        );
        assert!(result.is_err(), "f16 K {k} N {n}");
    }
}

// ---------------------------------------------------------------------------
// Gates and norms of linear attention (Qwen3-Next and Qwen4 Gated DeltaNet)
// ---------------------------------------------------------------------------

/// Checks `got` against the f64 `want` by relative error and returns the
/// largest one. The plan's bound is 1e-6 in f32. The GPU `exp` computes
/// `exp2(x * log2 e)`, so the rounding of its argument `x` becomes a relative
/// error of about `|x|` times 6e-8 in the result, and the exp gate adds the
/// roundings of its own exp, softplus and product on top. For a result `w`
/// the argument is about `ln w`, so the bound is 2e-7 + 6e-7 `|ln w|`: below
/// 1e-6 for `|ln w|` up to 1.3 (a decay of 0.27 or more), growing in the tails,
/// where the value is tiny. Metal stays under half of this bound; software
/// Vulkan (lavapipe) reached 2e-6 at `|ln w|` = 5.8, so the slope leaves it a
/// factor of 2. Panics on a zero `want`, so no absolute error hides behind it.
#[track_caller]
fn max_rel_err(name: &str, got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut worst = 0.0f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{name}: index {i}: got {g}, want {w}");
        assert!(w != 0.0, "{name}: index {i}: the reference is 0");
        let rel = (f64::from(g) - w).abs() / w.abs();
        let allowed = 2e-7 + 6e-7 * w.abs().ln().abs();
        assert!(
            rel <= allowed,
            "{name}: index {i}: got {g:e}, want {w:e}, rel {rel:e} > {allowed:e}"
        );
        worst = worst.max(rel);
    }
    worst
}

fn f64_sigmoid(x: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(x)).exp())
}

/// `ln(1 + e^x)` in f64 without cancellation.
fn f64_softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// The plan's relative error bound for these ops in f32.
const GATE_REL_TOL: f64 = 1e-6;

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn sigmoid_matches_f64_reference() {
    let (_lock, g) = gpu();
    // Worked values: sigmoid(0) is exactly one half, and the tails.
    let edge = [
        -80.0f32, -30.0, -17.0, -1e-3, 0.0, 1e-3, 1.0, 17.0, 30.0, 80.0,
    ];
    let t = upload(&edge, &[edge.len()]);
    let out = zeros(&[edge.len()]);
    g.engine.sigmoid(&g.ctx, &t, &out);
    let got = read(&out);
    assert_eq!(got[4], 0.5);
    let want: Vec<f64> = edge.iter().map(|&v| f64_sigmoid(v)).collect();
    let err = max_rel_err("sigmoid edge", &got, &want);
    eprintln!("sigmoid edge max rel err {err:e}");

    // 2048 hidden units for 7 tokens, and a count that is not a multiple of 64.
    for &n in &[7 * 2048, 1000] {
        let x: Vec<f32> = rand_vec(n, 71).iter().map(|v| v * 20.0).collect();
        let out = zeros(&[n]);
        g.engine.sigmoid(&g.ctx, &upload(&x, &[n]), &out);
        let want: Vec<f64> = x.iter().map(|&v| f64_sigmoid(v)).collect();
        let err = max_rel_err("sigmoid", &read(&out), &want);
        eprintln!("sigmoid n={n} max rel err {err:e}");
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn softplus_matches_f64_reference() {
    let (_lock, g) = gpu();
    // softplus(0) = ln 2; for large x it is x; for very negative x it is e^x,
    // where a plain ln(1 + e^x) in f32 returns 0.
    let edge = [
        -80.0f32, -40.0, -20.0, -17.0, -16.0, -8.0, -1e-3, 0.0, 1e-3, 1.0, 17.0, 88.0, 1000.0,
    ];
    let t = upload(&edge, &[edge.len()]);
    let out = zeros(&[edge.len()]);
    g.engine.softplus(&g.ctx, &t, &out);
    let got = read(&out);
    assert!(
        (got[7] - std::f32::consts::LN_2).abs() <= 1e-7,
        "{}",
        got[7]
    );
    let want: Vec<f64> = edge.iter().map(|&v| f64_softplus(f64::from(v))).collect();
    let err = max_rel_err("softplus edge", &got, &want);
    eprintln!("softplus edge max rel err {err:e}");

    for &n in &[7 * 2048, 1000] {
        let x: Vec<f32> = rand_vec(n, 72).iter().map(|v| v * 20.0).collect();
        let out = zeros(&[n]);
        g.engine.softplus(&g.ctx, &upload(&x, &[n]), &out);
        let want: Vec<f64> = x.iter().map(|&v| f64_softplus(f64::from(v))).collect();
        let err = max_rel_err("softplus", &read(&out), &want);
        eprintln!("softplus n={n} max rel err {err:e}");
    }
}

/// `x / sqrt(sum(x^2) + eps)` per row in f64.
fn f64_l2_norm(x: &[f32], len: usize, eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(len) {
        let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = 1.0 / (ss + eps).sqrt();
        out.extend(row.iter().map(|&v| f64::from(v) * inv));
    }
    out
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn l2_norm_matches_f64_reference() {
    let (_lock, g) = gpu();
    // Worked row: (3, 4) has norm 5, so with a tiny eps the result is (0.6, 0.8).
    let t = upload(&[3.0, 4.0, 0.0, 0.0], &[2, 2]);
    let out = zeros(&[2, 2]);
    g.engine.l2_norm(&g.ctx, &t, &out, 0.0);
    let got = read(&out);
    assert!(
        (got[0] - 0.6).abs() <= 1e-7 && (got[1] - 0.8).abs() <= 1e-7,
        "{got:?}"
    );
    assert!(
        got[2].is_nan(),
        "a zero row with eps 0 divides by zero: {got:?}"
    );
    // With the reference's eps a zero row stays zero.
    g.engine.l2_norm(&g.ctx, &t, &out, 1e-6);
    assert_eq!(&read(&out)[2..], &[0.0, 0.0]);

    // 128 is the key head size of Qwen3-Next, 256 the head size of Qwen4, 97
    // an odd size, and 2048 more than the 256 threads of a row.
    for &(rows, len, scale) in &[
        (16 * 7, 128, 1.0f32),
        (32, 256, 1.0),
        (5, 97, 1.0),
        (3, 2048, 1.0),
        // The sum of squares is near eps, so eps decides the result.
        (8, 128, 1e-3),
        (8, 128, 50.0),
    ] {
        let x: Vec<f32> = rand_vec(rows * len, (rows * 31 + len) as u64)
            .iter()
            .map(|v| v * scale)
            .collect();
        let out = zeros(&[rows, len]);
        g.engine
            .l2_norm(&g.ctx, &upload(&x, &[rows, len]), &out, 1e-6);
        let want = f64_l2_norm(&x, len, 1e-6);
        let got = read(&out);
        // Elements near 0 have no relative accuracy to ask for: compare them
        // to the largest element of the row.
        let mut worst = 0.0f64;
        for (r, (gr, wr)) in got.chunks(len).zip(want.chunks(len)).enumerate() {
            let top = wr.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for (i, (&gv, &wv)) in gr.iter().zip(wr).enumerate() {
                assert!(gv.is_finite(), "l2 {rows}x{len} row {r} index {i}: {gv}");
                worst = worst.max((f64::from(gv) - wv).abs() / top);
            }
        }
        eprintln!("l2_norm {rows}x{len} scale {scale}: max err / row max {worst:e}");
        assert!(
            worst <= GATE_REL_TOL,
            "l2_norm {rows}x{len} scale {scale}: {worst:e}"
        );
        // Where the reference is not tiny, the plain relative error holds too.
        let (mut worst_rel, mut checked) = (0.0f64, 0usize);
        for (&gv, &wv) in got.iter().zip(&want) {
            if wv.abs() > 1e-3 {
                worst_rel = worst_rel.max((f64::from(gv) - wv).abs() / wv.abs());
                checked += 1;
            }
        }
        assert!(
            worst_rel <= GATE_REL_TOL,
            "l2_norm {rows}x{len}: {worst_rel:e} over {checked}"
        );
    }
}

/// `exp(-exp(a_log[h]) * softplus(a + dt_bias[h]))` in f64.
fn f64_exp_gate(a: &[f32], a_log: &[f32], dt_bias: &[f32]) -> Vec<f64> {
    let heads = a_log.len();
    a.iter()
        .enumerate()
        .map(|(i, &v)| {
            let h = i % heads;
            let step = f64_softplus(f64::from(v) + f64::from(dt_bias[h]));
            (-f64::from(a_log[h]).exp() * step).exp()
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn exp_gate_matches_f64_reference() {
    let (_lock, g) = gpu();
    // Worked values: with a_log = 0 and a + dt_bias = 0 the gate is exp(-ln 2) = 0.5.
    let t = upload(&[0.0, 0.0], &[1, 2]);
    let zero = upload(&[0.0, 0.0], &[2]);
    let out = zeros(&[1, 2]);
    g.engine.exp_gate(&g.ctx, &t, &zero, &zero, &out).unwrap();
    let got = read(&out);
    assert!(got.iter().all(|v| (v - 0.5).abs() <= 1e-7), "{got:?}");
    // A very large step makes the decay 0: the gate closes.
    let big = upload(&[200.0, -200.0], &[1, 2]);
    g.engine.exp_gate(&g.ctx, &big, &zero, &zero, &out).unwrap();
    let got = read(&out);
    assert_eq!(got[0], 0.0);
    assert!((got[1] - 1.0).abs() <= 1e-7, "{got:?}");

    // 32 value heads. A_log is the log of a value in [1, 16] and dt_bias the
    // inverse softplus of a step in [0.001, 0.1], as the reference
    // initialises them; `a` is the projection output.
    for &(tokens, heads, a_scale) in &[
        (1usize, 32usize, 1.0f32),
        (7, 32, 1.0),
        (64, 32, 4.0),
        (5, 48, 1.0),
    ] {
        let a: Vec<f32> = rand_vec(tokens * heads, (tokens * 7 + heads) as u64)
            .iter()
            .map(|v| v * a_scale)
            .collect();
        let a_log: Vec<f32> = rand_vec(heads, 91)
            .iter()
            .map(|v| (1.0 + 7.5 * (v + 1.0)).ln())
            .collect();
        let dt_bias: Vec<f32> = rand_vec(heads, 92)
            .iter()
            .map(|v| {
                let dt = 0.001 + 0.0495 * (v + 1.0);
                (dt.exp() - 1.0).ln()
            })
            .collect();
        let out = zeros(&[tokens, heads]);
        g.engine
            .exp_gate(
                &g.ctx,
                &upload(&a, &[tokens, heads]),
                &upload(&a_log, &[heads]),
                &upload(&dt_bias, &[heads]),
                &out,
            )
            .unwrap();
        let want = f64_exp_gate(&a, &a_log, &dt_bias);
        let err = max_rel_err("exp_gate", &read(&out), &want);
        eprintln!("exp_gate {tokens}x{heads} a scale {a_scale}: max rel err {err:e}");
    }

    // A parameter that is not one value per head is refused before any dispatch.
    let a = upload(&[0.0; 6], &[2, 3]);
    let short = upload(&[0.0; 2], &[2]);
    let ok = upload(&[0.0; 3], &[3]);
    let out = zeros(&[2, 3]);
    let err = g
        .engine
        .exp_gate(&g.ctx, &a, &short, &ok, &out)
        .unwrap_err();
    assert_eq!(
        err,
        ferrotensor_backend::ExpGateError {
            heads: 3,
            a_log_len: 2,
            dt_bias_len: 3
        }
    );
    assert!(g.engine.exp_gate(&g.ctx, &a, &ok, &short, &out).is_err());
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn decode_split_propagates_nan_in_keys() {
    let (_lock, g) = gpu();
    let d = 64usize;
    let scale = 1.0 / (d as f64).sqrt();
    // Cover both the 1-chunk path (sk=40, chunk=64) and multi-chunk path (sk=160, chunk=32).
    for &(h, hkv) in &[(4usize, 4usize), (9, 3), (32, 2), (16, 1)] {
        let group = h / hkv;
        let bad_kv = hkv / 2;
        for &(sk, chunk) in &[(40usize, 64u32), (160, 32)] {
            let q = rand_vec(h * d, (h * 31 + sk) as u64);
            let mut k = rand_vec(sk * hkv * d, (h * 37 + sk) as u64);
            let v = rand_vec(sk * hkv * d, (h * 41 + sk) as u64);
            // Put NaN in a visible key position for ONE KV head only.
            let bad_pos = sk / 2;
            k[(bad_pos * hkv + bad_kv) * d] = f32::NAN;
            let tq = upload(&q, &[1, 1, h, d]);
            let opts = AttentionOptions {
                causal: true,
                causal_offset: (sk - 1) as u32,
                ..AttentionOptions::default()
            };
            for half in [false, true] {
                let quant = |x: f32| -> f64 {
                    if half {
                        f64::from(half::f16::from_f32(x).to_f32())
                    } else {
                        f64::from(x)
                    }
                };
                let (tk, tv) = if half {
                    (
                        UnifiedTensor::from_f32_as_f16(&g.ctx, &k, &[1, sk, hkv, d]),
                        UnifiedTensor::from_f32_as_f16(&g.ctx, &v, &[1, sk, hkv, d]),
                    )
                } else {
                    (upload(&k, &[1, sk, hkv, d]), upload(&v, &[1, sk, hkv, d]))
                };
                let out = zeros(&[1, 1, h, d]);
                let ran = g
                    .engine
                    .flash_attention_decode_split(
                        &g.ctx,
                        [&tq, &tk, &tv, &out],
                        &opts,
                        (chunk, u32::MAX, 1),
                    )
                    .unwrap();
                assert!(
                    ran,
                    "decode_split refused {h}/{hkv} sk={sk} chunk={chunk} f16={half}"
                );
                let got = read(&out);
                for qh in 0..h {
                    let kv = qh / group;
                    let head_got = &got[qh * d..(qh + 1) * d];
                    if kv == bad_kv {
                        assert!(
                            head_got.iter().all(|x| x.is_nan()),
                            "decode_split hid NaN key on affected head {qh} ({h}/{hkv} sk={sk} chunk={chunk} f16={half})"
                        );
                    } else {
                        let mut scores = Vec::with_capacity(sk);
                        let mut max_s = f64::NEG_INFINITY;
                        for pos in 0..sk {
                            let mut dot = 0.0f64;
                            for i in 0..d {
                                dot +=
                                    f64::from(q[qh * d + i]) * quant(k[(pos * hkv + kv) * d + i]);
                            }
                            let s = dot * scale;
                            max_s = max_s.max(s);
                            scores.push(s);
                        }
                        let mut sum_w = 0.0f64;
                        let mut acc = vec![0.0f64; d];
                        for (pos, &s) in scores.iter().enumerate() {
                            let w = (s - max_s).exp();
                            sum_w += w;
                            for (i, a) in acc.iter_mut().enumerate() {
                                *a += w * quant(v[(pos * hkv + kv) * d + i]);
                            }
                        }
                        for (i, &gv) in head_got.iter().enumerate() {
                            let want = acc[i] / sum_w;
                            assert!(
                                gv.is_finite(),
                                "clean head {qh} dim {i} became non-finite ({h}/{hkv} sk={sk} chunk={chunk} f16={half})"
                            );
                            let err = (f64::from(gv) - want).abs();
                            assert!(
                                err <= 1e-4 + 1e-4 * want.abs(),
                                "clean head {qh} dim {i} mismatch: got {gv}, want {want} ({h}/{hkv} sk={sk} chunk={chunk} f16={half})"
                            );
                        }
                    }
                }
            }
        }
    }

    // Forced pass exceeding 65,535 workgroups and overflowing `heads * share` return Ok(false).
    let q_wide = zeros(&[70_000, 1, 1, 4]);
    let k_wide = zeros(&[70_000, 1, 1, 4]);
    let v_wide = zeros(&[70_000, 1, 1, 4]);
    let out_wide = zeros(&[70_000, 1, 1, 4]);
    let ran_wide = g
        .engine
        .flash_attention_decode_split(
            &g.ctx,
            [&q_wide, &k_wide, &v_wide, &out_wide],
            &AttentionOptions::default(),
            (128, u32::MAX, 1),
        )
        .unwrap();
    assert!(
        !ran_wide,
        "forced pass > 65,535 workgroups must return Ok(false)"
    );

    let q_ov = zeros(&[1, 1, 2, 4]);
    let k_ov = zeros(&[1, 4, 1, 4]);
    let v_ov = zeros(&[1, 4, 1, 4]);
    let out_ov = zeros(&[1, 1, 2, 4]);
    let ran_ov = g
        .engine
        .flash_attention_decode_split(
            &g.ctx,
            [&q_ov, &k_ov, &v_ov, &out_ov],
            &AttentionOptions::default(),
            (128, 128, u32::MAX),
        )
        .unwrap();
    assert!(!ran_ov, "overflowing heads * share must return Ok(false)");
}
