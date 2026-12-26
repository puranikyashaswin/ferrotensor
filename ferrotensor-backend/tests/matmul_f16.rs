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

#![allow(clippy::unwrap_used, clippy::panic, clippy::needless_range_loop)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{
    AttentionOptions, ComputeEngine, DType, Epilogue, LoraGrad, LoraProj, MatmulPath, RopeFreqs,
    UnifiedTensor, WgpuContext,
};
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

/// `(m, k, n)` of the small-M cases: one row, sizes that are multiples of
/// neither 4 nor a tile, and more rows than one row block holds.
const SMALL_M_SHAPES: [(usize, usize, usize); 3] = [(1, 5, 3), (17, 259, 261), (200, 300, 257)];

/// `(m, k, n)` of the multi-row cases, K a multiple of 4 and N of 8 as that
/// kernel needs: a row count for every bound it is built for, and shapes the
/// router gives it when FERROTENSOR_MULTIROW is `on`.
const MULTIROW_SHAPES: [(usize, usize, usize); 5] = [
    (2, 4, 8),
    (3, 132, 136),
    (7, 260, 136),
    (10, 512, 200),
    (16, 140, 40),
];

/// An epilogue that reads the output.
const MIXED: Epilogue = Epilogue {
    alpha: 0.5,
    beta: -1.25,
};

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
        let mut wrong = Vec::new();
        for shape in SHAPES {
            for layout in [Layout::Plain, Layout::TransposedB, Layout::TransposedA] {
                for dtypes in MIXES {
                    for ep in [Epilogue::STORE, MIXED] {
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

/// The small-M kernel on every storage mix, forced with K whole and split,
/// and as the router picks it where it takes the shape.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_small_m_matmuls_match_the_host_reference() {
    let _lock = gpu_lock::lock();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        // The router leaves the small-M kernel out on Metal.
        let routed = ctx.adapter.get_info().backend != wgpu::Backend::Metal;
        let mut wrong = Vec::new();
        for (m, k, n) in SMALL_M_SHAPES {
            for layout in [Layout::Plain, Layout::TransposedB] {
                let transposed_b = layout == Layout::TransposedB;
                let b_shape = if transposed_b { [n, k] } else { [k, n] };
                for [da, db, dout] in MIXES {
                    let (a, a_read) = operand(&ctx, &values(m * k, 1), &[m, k], da);
                    let (b, b_read) = operand(&ctx, &values(k * n, 2), &b_shape, db);
                    for ep in [Epilogue::STORE, MIXED] {
                        let (_, old) = operand(&ctx, &values(m * n, 3), &[m, n], dout);
                        let want = reference([&a_read, &b_read, &old], (m, k, n), layout, ep);
                        let mut paths = vec![(Some(1), None), (Some(3), None)];
                        if routed && k >= 256 {
                            paths.push((None, Some(MatmulPath::Auto)));
                        }
                        for (split, auto) in paths {
                            let path = auto.unwrap_or(MatmulPath::SmallM { tile: None, split });
                            let case = format!(
                                "{m} x {k} x {n} {layout:?} a {da:?} b {db:?} out {dout:?} {ep:?} {path:?}"
                            );
                            let (out, _) = operand(&ctx, &values(m * n, 3), &[m, n], dout);
                            let launch = engine
                                .matmul_with_path_into(&ctx, transposed_b, [&a, &b, &out], path, ep)
                                .unwrap()
                                .unwrap_or_else(|| panic!("{case}: another kernel ran"));
                            // K of 5 is one slice whatever is asked for.
                            if let Some(split) = split {
                                assert_eq!(launch.split, if k < 64 { 1 } else { split }, "{case}");
                            }
                            let got = read(&ctx, &out);
                            if let Some((i, got, want)) =
                                first_wrong(&got, &want, dout == DType::FP16)
                            {
                                wrong.push(format!(
                                    "{case}: element {i} is {got}, the reference {want}"
                                ));
                            }
                        }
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

/// The multi-row matvec on every storage mix, forced with each tile width
/// and both row steps, and as the router picks it.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_multirow_matmuls_match_the_host_reference() {
    let _lock = gpu_lock::lock();
    let paths = [(16, 4), (32, 8), (64, 8)]
        .map(|(cols, rows)| MatmulPath::MultiRow {
            cols: Some(cols),
            rows: Some(rows),
        })
        .into_iter()
        .chain([MatmulPath::Auto])
        .collect::<Vec<_>>();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        let mut wrong = Vec::new();
        for (m, k, n) in MULTIROW_SHAPES {
            for [da, db, dout] in MIXES {
                let (a, a_read) = operand(&ctx, &values(m * k, 1), &[m, k], da);
                let (b, b_read) = operand(&ctx, &values(k * n, 2), &[k, n], db);
                for ep in [Epilogue::STORE, MIXED] {
                    let (_, old) = operand(&ctx, &values(m * n, 3), &[m, n], dout);
                    let want = reference([&a_read, &b_read, &old], (m, k, n), Layout::Plain, ep);
                    for &path in &paths {
                        let case = format!(
                            "{m} x {k} x {n} a {da:?} b {db:?} out {dout:?} {ep:?} {path:?}"
                        );
                        let (out, _) = operand(&ctx, &values(m * n, 3), &[m, n], dout);
                        engine
                            .matmul_with_path_into(&ctx, false, [&a, &b, &out], path, ep)
                            .unwrap();
                        let got = read(&ctx, &out);
                        if let Some((i, got, want)) = first_wrong(&got, &want, dout == DType::FP16)
                        {
                            wrong.push(format!(
                                "{case}: element {i} is {got}, the reference {want}"
                            ));
                        }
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

/// The rotation of `x`, a tensor of `shape`, from position `pos`, `dir` -1
/// for the inverse, in f64. The kernel takes its sine and cosine in f32,
/// within 2^-11 each (WGSL), and its angle within 1e-5 at these positions,
/// so each element may miss its reference by 1e-3 of the pair it rotates.
fn rotated(x: &[f64], shape: &[usize], pos: usize, freqs: &[f64], dir: f64) -> Vec<(f64, f64)> {
    let head_dim = shape[shape.len() - 1];
    let half = head_dim / 2;
    let total: usize = shape.iter().product();
    // Two dimensions are [sequence, head]; more are [batch, sequence, ...].
    let (seq, tokens) = if shape.len() == 2 {
        (shape[0], shape[0])
    } else {
        (shape[1], shape[0] * shape[1])
    };
    let heads = total / (tokens * head_dim);
    let mut want = vec![(0.0, 0.0); total];
    for row in 0..total / head_dim {
        let at = (pos + (row / heads) % seq) as f64;
        for (d, &freq) in freqs.iter().enumerate() {
            let (i, j) = (row * head_dim + d, row * head_dim + half + d);
            let (sin, cos) = (dir * at * freq).sin_cos();
            let err = 1e-3 * (x[i].abs() + x[j].abs());
            want[i] = (x[i] * cos - x[j] * sin, err);
            want[j] = (x[i] * sin + x[j] * cos, err);
        }
    }
    want
}

/// RoPE in place and out of place, forward and inverse, with the angles from
/// theta and from a table, on two, three and four dimensions.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_rope_matches_the_host_reference() {
    let _lock = gpu_lock::lock();
    let shapes: [&[usize]; 3] = [&[3, 8], &[2, 5, 2, 4], &[1, 4, 3, 10]];
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        let mut wrong = Vec::new();
        for shape in shapes {
            let head_dim = shape[shape.len() - 1];
            let total = shape.iter().product();
            let powers: Vec<f64> = (0..head_dim / 2)
                .map(|i| 1e4f64.powf(-2.0 * i as f64 / head_dim as f64))
                .collect();
            let given: Vec<f32> = (0..head_dim / 2).map(|i| 0.7 / (i + 1) as f32).collect();
            let table = RopeFreqs::new(&ctx, &given, head_dim).unwrap();
            let given: Vec<f64> = given.iter().map(|&f| f64::from(f)).collect();
            for (freqs, table) in [(&powers, None), (&given, Some(&table))] {
                for (pos, dir) in [(0, 1.0), (7, 1.0), (7, -1.0)] {
                    let data = values(total, 4);
                    let (input, read_in) = operand(&ctx, &data, shape, DType::FP16);
                    let want = rotated(&read_in, shape, pos, freqs, dir);
                    let rope = (1e4, table);
                    let out = UnifiedTensor::zeros_f16(&ctx, shape);
                    let (same, _) = operand(&ctx, &data, shape, DType::FP16);
                    if dir > 0.0 {
                        engine.rope_freqs_to(&ctx, (&input, &out), head_dim, pos, rope);
                        engine.rope_freqs(&ctx, &same, head_dim, pos, rope);
                    } else {
                        engine.rope_freqs_inverse_to(&ctx, (&input, &out), head_dim, pos, rope);
                        engine.rope_freqs_inverse(&ctx, &same, head_dim, pos, rope);
                    }
                    for (form, got) in [("out of place", &out), ("in place", &same)] {
                        if let Some((i, got, want)) = first_wrong(&read(&ctx, got), &want, true) {
                            wrong.push(format!(
                                "{shape:?} pos {pos} dir {dir} table {} {form}: element {i} is {got}, the reference {want}",
                                table.is_some()
                            ));
                        }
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
/// stays finite, in tiles, the thin kernel, the matvec and the small-M kernel
/// with its reduction.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn an_f16_product_past_the_largest_half_is_stored_as_infinity() {
    let _lock = gpu_lock::lock();
    // Every row of a is (2047, 1) and zeros; column j of b starts with one of
    // these pairs, so every element of that column is 2047 * p + q.
    let columns: [(f32, f32, u16); 7] = [
        (32.0, 0.0, 0x7bff),   // 65504, the largest half
        (32.0, 1.0, 0x7c00),   // 65505
        (-32.0, -1.0, 0xfc00), // -65505
        (-32.0, 0.0, 0xfbff),  // -65504
        (64.0, 0.0, 0x7c00),   // 131008
        (-64.0, 0.0, 0xfc00),  // -131008
        (1.0, 0.0, 0x67ff),    // 2047
    ];
    let (k, n) = (128, 70);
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
                let mut a = vec![0.0; m * k];
                for row in a.chunks_mut(k) {
                    row[0] = 2047.0;
                    row[1] = 1.0;
                }
                let mut b = vec![0.0; k * n];
                for j in 0..n {
                    b[j] = columns[j % columns.len()].0;
                    b[n + j] = columns[j % columns.len()].1;
                }
                let (a, _) = operand(&ctx, &a, &[m, k], da);
                let (b, _) = operand(&ctx, &b, &[k, n], db);
                // As the router picks, then the small-M kernel with one
                // slice and with two, whose reduction stores.
                for split in [None, Some(1), Some(2)] {
                    let path = split.map_or(MatmulPath::Auto, |s| MatmulPath::SmallM {
                        tile: None,
                        split: Some(s),
                    });
                    let out = UnifiedTensor::zeros_f16(&ctx, &[m, n]);
                    engine
                        .matmul_with_path(&ctx, false, &a, &b, &out, path)
                        .unwrap();
                    assert_eq!(
                        halves(&ctx, &out),
                        want.repeat(m),
                        "m {m} a {da:?} b {db:?} {path:?} immediates {}",
                        engine.uses_immediates()
                    );
                }
            }
        }
    }
}

/// Causal attention of `seq_q` queries over `seq_k` keys, the first query at
/// position `offset`.
#[derive(Debug, Clone, Copy)]
struct Attention {
    batch: usize,
    heads: usize,
    kv_heads: usize,
    seq_q: usize,
    seq_k: usize,
    d: usize,
    offset: usize,
}

/// Grouped queries over more rows than a tile of the kernels, a batch with a
/// head per key head, one token, an odd head dimension, and one query against a
/// cache.
const ATTENTION: [Attention; 5] = [
    Attention {
        batch: 1,
        heads: 2,
        kv_heads: 1,
        seq_q: 20,
        seq_k: 20,
        d: 12,
        offset: 0,
    },
    Attention {
        batch: 2,
        heads: 4,
        kv_heads: 4,
        seq_q: 5,
        seq_k: 5,
        d: 8,
        offset: 0,
    },
    Attention {
        batch: 1,
        heads: 2,
        kv_heads: 2,
        seq_q: 1,
        seq_k: 1,
        d: 8,
        offset: 0,
    },
    Attention {
        batch: 1,
        heads: 3,
        kv_heads: 1,
        seq_q: 9,
        seq_k: 9,
        d: 7,
        offset: 0,
    },
    Attention {
        batch: 1,
        heads: 2,
        kv_heads: 1,
        seq_q: 1,
        seq_k: 10,
        d: 7,
        offset: 9,
    },
];

impl Attention {
    fn q_shape(self) -> [usize; 4] {
        [self.batch, self.seq_q, self.heads, self.d]
    }

    fn k_shape(self) -> [usize; 4] {
        [self.batch, self.seq_k, self.kv_heads, self.d]
    }

    /// Where row (batch, query, head) of `q` begins.
    fn q_at(self, b: usize, i: usize, h: usize) -> usize {
        ((b * self.seq_q + i) * self.heads + h) * self.d
    }

    /// Where the row of `k` that head `h` reads at key `j` begins.
    fn k_at(self, b: usize, j: usize, h: usize) -> usize {
        ((b * self.seq_k + j) * self.kv_heads + h / (self.heads / self.kv_heads)) * self.d
    }

    /// The scale of the scores, as the engine computes it in f32.
    fn scale(self) -> f64 {
        f64::from(1.0f32 / (self.d as f32).sqrt())
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn absdot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x * y).abs()).sum()
}

/// The weights of query row (batch, query, head) over every key, and the share
/// of one by which the f32 of a kernel may miss it.
// A score is off by at most d + 2 units of f32 on the sum of its terms (the
// scaled query and d products), which the weight takes as it is, once from the
// score and once from the log-sum-exp. The online softmax takes one exp per
// weight and one per tile of eight keys that raises the running maximum, each
// within 3 + 2 |x| units (the Vulkan precision of exp), and sums the weights.
fn weights(att: Attention, q: &[f64], k: &[f64], [b, i, h]: [usize; 3]) -> (Vec<f64>, f64) {
    let query = &q[att.q_at(b, i, h)..][..att.d];
    let mut scores = vec![f64::NEG_INFINITY; att.seq_k];
    let mut moved = 0.0f64;
    for (j, score) in scores.iter_mut().enumerate() {
        if j <= i + att.offset {
            let key = &k[att.k_at(b, j, h)..][..att.d];
            *score = att.scale() * dot(query, key);
            moved = moved.max((att.d + 2) as f64 * U32 * att.scale() * absdot(query, key));
        }
    }
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let seen = scores.iter().copied().filter(|s| s.is_finite());
    let spread = top - seen.fold(top, f64::min);
    let exps: Vec<f64> = scores.iter().map(|&s| (s - top).exp()).collect();
    let total: f64 = exps.iter().sum();
    let one_exp = (3.0 + 2.0 * spread) * 2.0 * U32;
    let share =
        2.0 * moved + (2 + att.seq_k.div_ceil(8)) as f64 * one_exp + (att.seq_k + 8) as f64 * U32;
    (exps.iter().map(|e| e / total).collect(), share)
}

/// What attention writes for `q` over `k` and `v`, each element with its bound.
fn attention_reference(att: Attention, q: &[f64], k: &[f64], v: &[f64]) -> Vec<(f64, f64)> {
    let mut want = vec![(0.0, 0.0); q.len()];
    for b in 0..att.batch {
        for i in 0..att.seq_q {
            for h in 0..att.heads {
                let (p, share) = weights(att, q, k, [b, i, h]);
                for (j, &weight) in p.iter().enumerate() {
                    let row = &v[att.k_at(b, j, h)..][..att.d];
                    let out = &mut want[att.q_at(b, i, h)..][..att.d];
                    for (o, &value) in out.iter_mut().zip(row) {
                        o.0 += weight * value;
                        // The weight, and the sum that normalises it.
                        o.1 += 2.0 * share * weight * value.abs();
                    }
                }
            }
        }
    }
    want
}

/// dQ, dK and dV as flash_attention_v2_backward.wgsl defines them, for the
/// output `o` and its gradient `g`, each element with its bound.
fn gradient_reference(att: Attention, [q, k, v, o, g]: [&[f64]; 5]) -> [Vec<(f64, f64)>; 3] {
    let scale = att.scale();
    let mut dq = vec![(0.0, 0.0); q.len()];
    let mut dk = vec![(0.0, 0.0); k.len()];
    let mut dv = vec![(0.0, 0.0); v.len()];
    for b in 0..att.batch {
        for i in 0..att.seq_q {
            for h in 0..att.heads {
                let (p, share) = weights(att, q, k, [b, i, h]);
                let qa = att.q_at(b, i, h);
                let (query, grad) = (&q[qa..][..att.d], &g[qa..][..att.d]);
                let written = &o[qa..][..att.d];
                let delta = dot(grad, written);
                // No sum of the backward pass has more terms than this.
                let terms = att.d + att.seq_k + att.seq_q * (att.heads / att.kv_heads) + 8;
                let off = 2.0 * share + terms as f64 * U32;
                for (j, &weight) in p.iter().enumerate() {
                    let ka = att.k_at(b, j, h);
                    let (key, value) = (&k[ka..][..att.d], &v[ka..][..att.d]);
                    let ds = weight * (dot(grad, value) - delta);
                    let size = weight * (absdot(grad, value) + absdot(grad, written));
                    for c in 0..att.d {
                        dq[qa + c].0 += scale * ds * key[c];
                        dq[qa + c].1 += scale * size * key[c].abs() * off;
                        dk[ka + c].0 += scale * ds * query[c];
                        dk[ka + c].1 += scale * size * query[c].abs() * off;
                        dv[ka + c].0 += weight * grad[c];
                        dv[ka + c].1 += weight * grad[c].abs() * off;
                    }
                }
            }
        }
    }
    [dq, dk, dv]
}

/// A tensor of zeros of `shape`, stored in `dtype`.
fn blank(ctx: &WgpuContext, shape: [usize; 4], dtype: DType) -> UnifiedTensor {
    if dtype == DType::FP16 {
        UnifiedTensor::zeros_f16(ctx, &shape)
    } else {
        UnifiedTensor::zeros(ctx, &shape)
    }
}

/// Runs attention forward and backward for one case, the tensors read stored in
/// `input` and the ones written in `output`, and returns what is wrong.
fn check_attention(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    att: Attention,
    [input, output]: [DType; 2],
) -> Vec<String> {
    let (q_shape, k_shape) = (att.q_shape(), att.k_shape());
    let (q_len, k_len) = (q_shape.iter().product(), k_shape.iter().product());
    let (q, q_read) = operand(ctx, &values(q_len, 1), &q_shape, input);
    let (k, k_read) = operand(ctx, &values(k_len, 2), &k_shape, input);
    let (v, v_read) = operand(ctx, &values(k_len, 3), &k_shape, input);
    let (o, o_read) = operand(ctx, &values(q_len, 4), &q_shape, input);
    let (g, g_read) = operand(ctx, &values(q_len, 5), &q_shape, input);
    let opts = AttentionOptions {
        causal: true,
        causal_offset: att.offset as u32,
        ..AttentionOptions::default()
    };
    let mut wrong = Vec::new();
    let mut check = |what: &str, tensor: &UnifiedTensor, want: &[(f64, f64)]| {
        if let Some((i, got, want)) = first_wrong(&read(ctx, tensor), want, output == DType::FP16) {
            wrong.push(format!(
                "{att:?} {input:?} to {output:?}, {what}: element {i} is {got}, the reference {want}"
            ));
        }
    };

    let want = attention_reference(att, &q_read, &k_read, &v_read);
    let out = blank(ctx, q_shape, output);
    engine.flash_attention_v2_with(ctx, &q, &k, &v, &out, &opts, None);
    check("out", &out, &want);
    // With statistics one query takes the kernel of many.
    let stats = UnifiedTensor::zeros(ctx, &[2 * att.batch * att.heads * att.seq_q]);
    let out = blank(ctx, q_shape, output);
    engine.flash_attention_v2_with_stats(ctx, &q, &k, &v, &out, &stats, &opts, None);
    check("out with statistics", &out, &want);

    let want = gradient_reference(att, [&q_read, &k_read, &v_read, &o_read, &g_read]);
    for saved in [false, true] {
        let [dq, dk, dv] = [q_shape, k_shape, k_shape].map(|shape| blank(ctx, shape, output));
        if saved {
            engine.flash_attention_v2_backward_with_stats(
                ctx, &q, &k, &v, &o, &g, &dq, &dk, &dv, &stats, &opts, None,
            );
        } else {
            engine.flash_attention_v2_backward_with(
                ctx, &q, &k, &v, &o, &g, &dq, &dk, &dv, &opts, None,
            );
        }
        for ((name, tensor), want) in [("dq", &dq), ("dk", &dk), ("dv", &dv)]
            .into_iter()
            .zip(&want)
        {
            check(&format!("{name}, saved statistics {saved}"), tensor, want);
        }
    }
    wrong
}

/// Attention on f16 activations, forward and backward, against the reference on
/// the values the kernels read.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_attention_matches_the_host_reference() {
    let _lock = gpu_lock::lock();
    let mut wrong = Vec::new();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        for att in ATTENTION {
            for mix in [
                [DType::FP16, DType::FP16],
                [DType::FP16, DType::FP32],
                [DType::FP32, DType::FP16],
            ] {
                wrong.extend(check_attention(&ctx, &engine, att, mix));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// With f16 activations, RoPE inside attention is the rotation into f16 copies
/// and attention on those, in both passes.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_attention_with_rope_rotates_into_copies() {
    let _lock = gpu_lock::lock();
    let (ctx, engine) = engines().swap_remove(0);
    if !has_f16(&ctx) {
        return;
    }
    let att = ATTENTION[1];
    let (q_shape, k_shape) = (att.q_shape(), att.k_shape());
    let (q_len, k_len) = (q_shape.iter().product(), k_shape.iter().product());
    let (q, _) = operand(&ctx, &values(q_len, 1), &q_shape, DType::FP16);
    let (k, _) = operand(&ctx, &values(k_len, 2), &k_shape, DType::FP16);
    let (v, _) = operand(&ctx, &values(k_len, 3), &k_shape, DType::FP16);
    let (g, _) = operand(&ctx, &values(q_len, 4), &q_shape, DType::FP16);
    let (theta, pos) = (1e4, 3);
    let rope = (theta, pos as u32, None);
    let opts = AttentionOptions {
        causal: true,
        ..AttentionOptions::default()
    };
    let half = |shape| blank(&ctx, shape, DType::FP16);
    let stats = || UnifiedTensor::zeros(&ctx, &[2 * att.batch * att.heads * att.seq_q]);
    let (fused, manual) = (stats(), stats());
    let out = half(q_shape);
    engine.flash_attention_v2_rope_with_stats(&ctx, &q, &k, &v, &out, Some(&fused), &opts, rope);
    let (q_rot, k_rot) = (half(q_shape), half(k_shape));
    engine.rope_theta_to(&ctx, (&q, &q_rot), att.d, pos, theta);
    engine.rope_theta_to(&ctx, (&k, &k_rot), att.d, pos, theta);
    let by_hand = half(q_shape);
    engine.flash_attention_v2_with_stats(&ctx, &q_rot, &k_rot, &v, &by_hand, &manual, &opts, None);
    assert_eq!(halves(&ctx, &out), halves(&ctx, &by_hand));

    let [dq, dk, dv] = [q_shape, k_shape, k_shape].map(half);
    engine.flash_attention_v2_rope_backward_with_stats(
        &ctx,
        &q,
        &k,
        &v,
        &out,
        &g,
        [&dq, &dk, &dv],
        &fused,
        &opts,
        rope,
    );
    let [rot_q, rot_k, plain_v] = [q_shape, k_shape, k_shape].map(half);
    engine.flash_attention_v2_backward_with_stats(
        &ctx, &q_rot, &k_rot, &v, &by_hand, &g, &rot_q, &rot_k, &plain_v, &manual, &opts, None,
    );
    let (by_hand_q, by_hand_k) = (half(q_shape), half(k_shape));
    engine.rope_theta_inverse_to(&ctx, (&rot_q, &by_hand_q), att.d, pos, theta);
    engine.rope_theta_inverse_to(&ctx, (&rot_k, &by_hand_k), att.d, pos, theta);
    for (fused, manual) in [(&dq, &by_hand_q), (&dk, &by_hand_k), (&dv, &plain_v)] {
        assert_eq!(halves(&ctx, fused), halves(&ctx, manual));
    }
}

/// The rank of the grouped LoRA cases.
const RANK: usize = 4;

/// The row length of `U` and `dU`: two ranks and one column left alone.
const LD: usize = 2 * RANK + 1;

/// `(rows, columns of x, columns of the two projections)` of the grouped LoRA
/// cases: one row, and more rows than a tile of the gradient kernel with a
/// projection wider than a workgroup.
const LORA: [(usize, usize, [usize; 2]); 2] = [(1, 3, [1, 5]), (70, 13, [5, 67])];

/// The scales of the two projections.
const SCALES: [f32; 2] = [0.5, -1.5];

/// `sum` and the sum of the sizes of the terms of `a[i] * b[i]`.
fn products(terms: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    terms.fold((0.0, 0.0), |(sum, size), (a, b)| {
        (sum + a * b, size + (a * b).abs())
    })
}

/// Runs `lora_ub_grouped` and `lora_du_grouped` with `u` or `dY` in `input`
/// and the written matrix in `output`, and returns what is wrong.
fn check_lora_products(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    (m, n): (usize, [usize; 2]),
    [input, output]: [DType; 2],
) -> Vec<String> {
    let mut wrong = Vec::new();
    let b: [(UnifiedTensor, Vec<f64>); 2] = [0, 1].map(|g| {
        operand(
            ctx,
            &values(RANK * n[g], 10 + g as u64),
            &[RANK, n[g]],
            DType::FP32,
        )
    });
    let mut check = |what: &str, tensor: &UnifiedTensor, want: &[(f64, f64)]| {
        if let Some((i, got, want)) = first_wrong(&read(ctx, tensor), want, output == DType::FP16) {
            wrong.push(format!(
                "{m} rows, {n:?} columns, {input:?} to {output:?}, {what}: \
                 element {i} is {got}, the reference {want}"
            ));
        }
    };

    // Y_g += s_g * U_g @ B_g.
    let (u, u_read) = operand(ctx, &values(m * LD, 12), &[m, LD], input);
    let y: [(UnifiedTensor, Vec<f64>); 2] =
        [0, 1].map(|g| operand(ctx, &values(m * n[g], 13 + g as u64), &[m, n[g]], output));
    let projs = [0, 1].map(|g| LoraProj {
        b: &b[g].0,
        act: &y[g].0,
        scale: SCALES[g],
    });
    engine.lora_ub_grouped(ctx, &u, &projs).unwrap();
    for g in 0..2 {
        let scale = f64::from(SCALES[g]);
        let mut want = Vec::with_capacity(m * n[g]);
        for i in 0..m {
            for c in 0..n[g] {
                let (sum, size) = products(
                    (0..RANK).map(|j| (u_read[i * LD + g * RANK + j], b[g].1[j * n[g] + c])),
                );
                let old = y[g].1[i * n[g] + c];
                let err = (RANK + 4) as f64 * U32 * (old.abs() + scale.abs() * size);
                want.push((old + scale * sum, err));
            }
        }
        check(&format!("Y{g}"), &y[g].0, &want);
    }

    if !engine.lora_group_reduces(RANK) {
        return wrong;
    }
    // dU_g = s_g * dY_g @ B_g^T, the last column of dU left alone.
    let dy: [(UnifiedTensor, Vec<f64>); 2] =
        [0, 1].map(|g| operand(ctx, &values(m * n[g], 15 + g as u64), &[m, n[g]], input));
    let (du, du_read) = operand(ctx, &values(m * LD, 17), &[m, LD], output);
    let projs = [0, 1].map(|g| LoraProj {
        b: &b[g].0,
        act: &dy[g].0,
        scale: SCALES[g],
    });
    engine.lora_du_grouped(ctx, &du, &projs).unwrap();
    let mut want: Vec<(f64, f64)> = du_read.iter().map(|&v| (v, 0.0)).collect();
    for g in 0..2 {
        let scale = f64::from(SCALES[g]);
        for i in 0..m {
            for j in 0..RANK {
                let (sum, size) =
                    products((0..n[g]).map(|c| (dy[g].1[i * n[g] + c], b[g].1[j * n[g] + c])));
                let err = (n[g] + 4) as f64 * U32 * scale.abs() * size;
                want[i * LD + g * RANK + j] = (scale * sum, err);
            }
        }
    }
    check("dU", &du, &want);
    wrong
}

/// Runs `lora_grads_grouped` with its activations in f16 and returns what is
/// wrong.
fn check_lora_grads(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    (m, k, n): (usize, usize, [usize; 2]),
) -> Vec<String> {
    const BETA: f32 = 0.5;
    let half = |len: usize, seed: u64, shape: &[usize]| {
        operand(ctx, &values(len, seed), shape, DType::FP16)
    };
    let full = |len: usize, seed: u64, shape: &[usize]| {
        operand(ctx, &values(len, seed), shape, DType::FP32)
    };
    let (x, x_read) = half(m * k, 20, &[m, k]);
    let (u, u_read) = half(m * LD, 21, &[m, LD]);
    let (du, du_read) = half(m * LD, 22, &[m, LD]);
    let dy = [0, 1].map(|g| half(m * n[g], 23 + g as u64, &[m, n[g]]));
    let ga = [0, 1].map(|g| full(k * RANK, 25 + g as u64, &[k, RANK]));
    let gb = [0, 1].map(|g| full(RANK * n[g], 27 + g as u64, &[RANK, n[g]]));
    let projs = [0, 1].map(|g| LoraGrad {
        dy: &dy[g].0,
        grad_a: &ga[g].0,
        grad_b: &gb[g].0,
        scale: SCALES[g],
    });
    engine
        .lora_grads_grouped(ctx, [&x, &u, &du], &projs, BETA)
        .unwrap();
    let beta = f64::from(BETA);
    let mut wrong = Vec::new();
    let mut check = |what: String, tensor: &UnifiedTensor, want: &[(f64, f64)]| {
        if let Some((i, got, want)) = first_wrong(&read(ctx, tensor), want, false) {
            wrong.push(format!(
                "{m} rows, {what}: element {i} is {got}, the reference {want}"
            ));
        }
    };
    for g in 0..2 {
        let scale = f64::from(SCALES[g]);
        let terms = (m + 16) as f64 * U32;
        let mut want = Vec::with_capacity(k * RANK);
        for c in 0..k {
            for j in 0..RANK {
                let (sum, size) =
                    products((0..m).map(|i| (x_read[i * k + c], du_read[i * LD + g * RANK + j])));
                let old = beta * ga[g].1[c * RANK + j];
                want.push((old + sum, terms * (old.abs() + size)));
            }
        }
        check(format!("grad_A{g}"), &ga[g].0, &want);
        let mut want = Vec::with_capacity(RANK * n[g]);
        for j in 0..RANK {
            for c in 0..n[g] {
                let (sum, size) = products(
                    (0..m).map(|i| (u_read[i * LD + g * RANK + j], dy[g].1[i * n[g] + c])),
                );
                let old = beta * gb[g].1[j * n[g] + c];
                want.push((old + scale * sum, terms * (old.abs() + scale.abs() * size)));
            }
        }
        check(format!("grad_B{g}"), &gb[g].0, &want);
    }
    wrong
}

/// The grouped LoRA kernels on f16 activations against the reference.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_lora_group_matches_the_host_reference() {
    let _lock = gpu_lock::lock();
    let mut wrong = Vec::new();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        for (m, k, n) in LORA {
            for mix in [
                [DType::FP16, DType::FP16],
                [DType::FP16, DType::FP32],
                [DType::FP32, DType::FP16],
            ] {
                wrong.extend(check_lora_products(&ctx, &engine, (m, n), mix));
            }
            if engine.lora_group_reduces(RANK) {
                wrong.extend(check_lora_grads(&ctx, &engine, (m, k, n)));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
