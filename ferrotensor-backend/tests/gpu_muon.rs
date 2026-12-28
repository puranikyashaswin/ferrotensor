//! Muon's kernels on a real device, against the same arithmetic in f64 on the
//! host.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_muon -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used)]

use ferrotensor_backend::{
    ComputeEngine, Epilogue, MuonKernels, UnifiedTensor, WgpuContext, SUM_SQUARES_CHUNK,
};

/// Rows and columns of the matrices: smaller than a tile, a multiple of it,
/// past it on either side or on both, wide and tall.
const SHAPES: [(usize, usize); 10] = [
    (1, 1),
    (5, 3),
    (3, 5),
    (64, 64),
    (65, 130),
    (130, 65),
    (144, 384),
    (384, 144),
    (200, 70),
    (7, 262),
];

fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * 0.2
        })
        .collect()
}

fn read(ctx: &WgpuContext, tensor: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(tensor.to_vec(ctx)).unwrap()
}

/// `a[m, k] @ b[k, n]` in f64.
fn product(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for l in 0..k {
            for j in 0..n {
                out[i * n + j] += a[i * k + l] * b[l * n + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|at| a[(at % rows) * cols + at / rows])
        .collect()
}

fn wide_values(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

/// Every element of `got` is finite and within `rel` of the largest magnitude
/// of `want`.
fn assert_near(got: &[f32], want: &[f64], rel: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(0.0f64, |top, v| top.max(v.abs()));
    for (at, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{what}: element {at} is {g}");
        let difference = (f64::from(g) - w).abs();
        assert!(
            difference <= rel * scale,
            "{what}: element {at} is {g}, want {w} (largest magnitude {scale})"
        );
    }
}

fn assert_symmetric(got: &[f32], side: usize, what: &str) {
    for i in 0..side {
        for j in 0..i {
            let (below, above) = (got[i * side + j], got[j * side + i]);
            assert_eq!(below.to_bits(), above.to_bits(), "{what}: ({i}, {j})");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_newton_schulz_products_match_the_f64_products() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    for (case, &(rows, cols)) in SHAPES.iter().enumerate() {
        let what = format!("{rows} x {cols}");
        let side = rows.min(cols);
        let x = values(rows * cols, 1 + case as u64);
        let x_wide = wide_values(&x);
        let x_t = transpose(&x_wide, rows, cols);
        let x_gpu = UnifiedTensor::new(&ctx, &x, &[rows, cols]);

        // The Gram matrix on the shorter side.
        let gram = UnifiedTensor::empty(&ctx, &[side, side]);
        kernels.gram(&engine, &ctx, &x_gpu, &gram).unwrap();
        let got_gram = read(&ctx, &gram);
        let want_gram = if rows <= cols {
            product(&x_wide, &x_t, rows, cols, rows)
        } else {
            product(&x_t, &x_wide, cols, rows, cols)
        };
        assert_near(&got_gram, &want_gram, 2e-6, &format!("gram of {what}"));
        assert_symmetric(&got_gram, side, &format!("gram of {what}"));

        // alpha * g @ g + beta * g.
        let ep = Epilogue {
            alpha: 0.7,
            beta: -1.3,
        };
        let square = UnifiedTensor::empty(&ctx, &[side, side]);
        kernels
            .square(&engine, &ctx, &gram, &square, ep, 0.0)
            .unwrap();
        let got_square = read(&ctx, &square);
        let g = wide_values(&got_gram);
        let want_square: Vec<f64> = product(&g, &g, side, side, side)
            .iter()
            .zip(&g)
            .map(|(p, s)| f64::from(ep.alpha) * p + f64::from(ep.beta) * s)
            .collect();
        assert_near(
            &got_square,
            &want_square,
            2e-6,
            &format!("square of {what}"),
        );
        assert_symmetric(&got_square, side, &format!("square of {what}"));

        // The same with 2.5 added on the diagonal, then the product of the
        // two, which are polynomials of one matrix and so commute.
        let shifted = UnifiedTensor::empty(&ctx, &[side, side]);
        kernels
            .square(&engine, &ctx, &gram, &shifted, ep, 2.5)
            .unwrap();
        let got_shifted = read(&ctx, &shifted);
        let want_shifted: Vec<f64> = want_square
            .iter()
            .enumerate()
            .map(|(at, &v)| if at % (side + 1) == 0 { v + 2.5 } else { v })
            .collect();
        assert_near(
            &got_shifted,
            &want_shifted,
            2e-6,
            &format!("shifted square of {what}"),
        );
        let both = UnifiedTensor::empty(&ctx, &[side, side]);
        kernels
            .apply_commuting(&engine, &ctx, &shifted, &square, &both, ep)
            .unwrap();
        let (p, x) = (wide_values(&got_shifted), wide_values(&got_square));
        let want_both: Vec<f64> = product(&p, &x, side, side, side)
            .iter()
            .zip(&x)
            .map(|(p, s)| f64::from(ep.alpha) * p + f64::from(ep.beta) * s)
            .collect();
        let got_both = read(&ctx, &both);
        assert_near(
            &got_both,
            &want_both,
            5e-6,
            &format!("commuting product of {what}"),
        );
        // Inside a tile on the diagonal the two halves add different terms, so
        // they agree to rounding and not bit for bit.
        let turned = transpose(&wide_values(&got_both), side, side);
        assert_near(
            &got_both,
            &turned,
            5e-6,
            &format!("symmetry of the commuting product of {what}"),
        );

        // alpha * (p @ x or x @ p) + beta * x.
        let ep = Epilogue {
            alpha: 1.0,
            beta: 3.4445,
        };
        let out = UnifiedTensor::empty(&ctx, &[rows, cols]);
        kernels
            .apply(&engine, &ctx, &square, &x_gpu, &out, ep)
            .unwrap();
        let p = wide_values(&got_square);
        let p_x = if rows <= cols {
            product(&p, &x_wide, rows, rows, cols)
        } else {
            product(&x_wide, &p, rows, cols, cols)
        };
        let want: Vec<f64> = p_x
            .iter()
            .zip(&x_wide)
            .map(|(p, s)| f64::from(ep.alpha) * p + f64::from(ep.beta) * s)
            .collect();
        assert_near(&read(&ctx, &out), &want, 2e-6, &format!("apply of {what}"));
    }
}

/// The bits of each element of `tensor`.
fn bits(ctx: &WgpuContext, tensor: &UnifiedTensor) -> Vec<u32> {
    read(ctx, tensor).iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "needs a GPU"]
fn a_stack_of_matrices_multiplies_as_each_does_alone() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let ep = Epilogue {
        alpha: 0.7,
        beta: -1.3,
    };
    const COUNT: usize = 3;
    // One tile, several on the shorter side, wide and tall.
    for (case, (rows, cols)) in [(5, 3), (130, 200), (200, 70), (65, 130)]
        .into_iter()
        .enumerate()
    {
        let side = rows.min(cols);
        let elements = rows * cols;
        let all = values(COUNT * elements, 20 + case as u64);
        // The Gram matrices, their polynomials and the new iterates of `x`,
        // for one matrix or for a stack.
        let run = |x: &UnifiedTensor, lead: &[usize]| {
            let shape = |a: usize, b: usize| [lead, &[a, b]].concat();
            let gram = UnifiedTensor::empty(&ctx, &shape(side, side));
            kernels.gram(&engine, &ctx, x, &gram).unwrap();
            let square = UnifiedTensor::empty(&ctx, &shape(side, side));
            kernels
                .square(&engine, &ctx, &gram, &square, ep, 2.5)
                .unwrap();
            let out = UnifiedTensor::empty(&ctx, &shape(rows, cols));
            kernels.apply(&engine, &ctx, &square, x, &out, ep).unwrap();
            let both = UnifiedTensor::empty(&ctx, &shape(side, side));
            kernels
                .apply_commuting(&engine, &ctx, &square, &gram, &both, ep)
                .unwrap();
            [&gram, &square, &out, &both].map(|t| bits(&ctx, t))
        };
        let stack = UnifiedTensor::new(&ctx, &all, &[COUNT, rows, cols]);
        let together = run(&stack, &[COUNT]);
        for (slot, one) in all.chunks(elements).enumerate() {
            let alone = run(&UnifiedTensor::new(&ctx, one, &[rows, cols]), &[]);
            for ((name, all), one) in ["gram", "square", "apply", "commuting"]
                .iter()
                .zip(&together)
                .zip(&alone)
            {
                let part = &all[slot * one.len()..][..one.len()];
                assert!(
                    part == one.as_slice(),
                    "{name} of matrix {slot} of the stack, {rows} x {cols}"
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn normalize_into_and_update_touch_their_slot_only() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    // More than one workgroup, and not a multiple of its size.
    let shape = [37, 29];
    let count = 37 * 29;
    let x = values(count, 9);
    let before = values(3 * count, 10);
    let x_gpu = UnifiedTensor::new(&ctx, &x, &shape);
    let stack = UnifiedTensor::new(&ctx, &before, &[3, 37, 29]);
    let eps = 1e-7f32;
    kernels
        .normalize_into(&engine, &ctx, &x_gpu, &stack, count, eps)
        .unwrap();
    let after = read(&ctx, &stack);
    let norm = x
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let want: Vec<f64> = x
        .iter()
        .map(|&v| f64::from(v) / (norm + f64::from(eps)))
        .collect();
    assert_near(&after[count..2 * count], &want, 1e-6, "the second slot");
    for slot in [0, 2] {
        let range = slot * count..(slot + 1) * count;
        assert_eq!(after[range.clone()], before[range], "slot {slot}");
    }

    // alpha * update + beta * weight, the update from the third slot.
    let ep = Epilogue {
        alpha: -0.5,
        beta: 0.9,
    };
    let w = values(count, 11);
    let weight = UnifiedTensor::new(&ctx, &w, &shape);
    kernels
        .update(&engine, &ctx, &weight, &stack, 2 * count, ep)
        .unwrap();
    let want: Vec<f64> = w
        .iter()
        .zip(&before[2 * count..])
        .map(|(&w, &u)| f64::from(ep.alpha) * f64::from(u) + f64::from(ep.beta) * f64::from(w))
        .collect();
    assert_near(&read(&ctx, &weight), &want, 1e-6, "the updated weight");

    assert!(kernels
        .normalize_into(&engine, &ctx, &x_gpu, &stack, 2 * count + 1, eps)
        .is_err());
    assert!(kernels
        .update(&engine, &ctx, &weight, &stack, 2 * count + 1, ep)
        .is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn the_momentum_pass_matches_the_two_formulas() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let mu = 0.9f32;
    // Fewer elements than a workgroup has lanes; several lanes' turns in one
    // chunk; three chunks, the last of them short.
    let shapes: [[usize; 2]; 3] = [[1, 7], [37, 29], [97, 89]];
    for (shape, nesterov) in shapes.into_iter().flat_map(|s| [(s, true), (s, false)]) {
        let count = shape[0] * shape[1];
        let chunks = count.div_ceil(SUM_SQUARES_CHUNK);
        let before = values(count, 7);
        let g = values(count, 8);
        let buffer = UnifiedTensor::new(&ctx, &before, &shape);
        let grad = UnifiedTensor::new(&ctx, &g, &shape);
        // Two places before the sums and one after them.
        let held = values(chunks + 3, 14);
        let partials = UnifiedTensor::new(&ctx, &held, &[chunks + 3]);
        kernels
            .momentum(&engine, &ctx, &buffer, &grad, mu, nesterov, &partials, 2)
            .unwrap();
        let want_buffer: Vec<f64> = before
            .iter()
            .zip(&g)
            .map(|(&b, &g)| f64::from(mu) * f64::from(b) + f64::from(g))
            .collect();
        let want_update: Vec<f64> = want_buffer
            .iter()
            .zip(&g)
            .map(|(&b, &g)| {
                if nesterov {
                    f64::from(g) + f64::from(mu) * b
                } else {
                    b
                }
            })
            .collect();
        let what = format!("{shape:?} nesterov {nesterov}");
        assert_near(&read(&ctx, &buffer), &want_buffer, 1e-6, &what);
        let update = read(&ctx, &grad);
        assert_near(&update, &want_update, 1e-6, &what);

        // The sums of the squares of what the kernel stored: a lane adds at
        // most 16 of them, then come eight levels of a tree, so fewer than 30
        // roundings of 2^-24 each.
        let sums = read(&ctx, &partials);
        assert_eq!(sums[..2], held[..2], "{what}: before the sums");
        assert_eq!(sums[2 + chunks], held[2 + chunks], "{what}: after them");
        for (chunk, part) in update.chunks(SUM_SQUARES_CHUNK).enumerate() {
            let want = part
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>();
            let got = f64::from(sums[2 + chunk]);
            let error = (got - want).abs() / want;
            assert!(
                error <= 30.0 / 16_777_216.0,
                "{what}: chunk {chunk} sums to {got}, want {want}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_product_of_the_wrong_shape_is_refused() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let x = UnifiedTensor::new(&ctx, &values(12, 3), &[3, 4]);
    let small = UnifiedTensor::empty(&ctx, &[3, 3]);
    let large = UnifiedTensor::empty(&ctx, &[4, 4]);
    let out = UnifiedTensor::empty(&ctx, &[3, 4]);
    assert!(kernels.gram(&engine, &ctx, &x, &large).is_err());
    // A stack of two needs two results.
    let two = UnifiedTensor::empty(&ctx, &[2, 3, 4]);
    let one = UnifiedTensor::empty(&ctx, &[1, 3, 3]);
    assert!(kernels.gram(&engine, &ctx, &two, &one).is_err());
    assert!(kernels
        .square(&engine, &ctx, &x, &small, Epilogue::STORE, 0.0)
        .is_err());
    assert!(kernels
        .apply_commuting(&engine, &ctx, &small, &large, &small, Epilogue::STORE)
        .is_err());
    assert!(kernels
        .apply(&engine, &ctx, &large, &x, &out, Epilogue::STORE)
        .is_err());
    assert!(kernels
        .apply(&engine, &ctx, &small, &x, &small, Epilogue::STORE)
        .is_err());
    let sum = UnifiedTensor::empty(&ctx, &[1]);
    let momentum = |grad: &UnifiedTensor, first: usize| {
        kernels.momentum(&engine, &ctx, &x, grad, 0.9, true, &sum, first)
    };
    assert!(momentum(&out, 0).is_ok());
    assert!(momentum(&small, 0).is_err());
    // No room for the sum.
    assert!(momentum(&out, 1).is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn scale_into_takes_the_inverse_norm_it_is_told() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    // More than one workgroup, and not a multiple of its size.
    let shape = [37, 29];
    let count = 37 * 29;
    let x = values(count, 12);
    let before = values(3 * count, 13);
    let x_gpu = UnifiedTensor::new(&ctx, &x, &shape);
    let stack = UnifiedTensor::new(&ctx, &before, &[3, 37, 29]);
    // Powers of two, so the products are exact in f32.
    let inverses = UnifiedTensor::new(&ctx, &[2.0, 0.25, 0.5], &[3]);
    kernels
        .scale_into(&engine, &ctx, &x_gpu, &inverses, 2, &stack, count)
        .unwrap();
    let after = read(&ctx, &stack);
    let want: Vec<f32> = x.iter().map(|&v| v * 0.5).collect();
    assert_eq!(after[count..2 * count], want[..], "the second slot");
    for slot in [0, 2] {
        let range = slot * count..(slot + 1) * count;
        assert_eq!(after[range.clone()], before[range], "slot {slot}");
    }

    // A norm that the tensor does not hold, and a slot past the stack.
    assert!(kernels
        .scale_into(&engine, &ctx, &x_gpu, &inverses, 3, &stack, 0)
        .is_err());
    assert!(kernels
        .scale_into(&engine, &ctx, &x_gpu, &inverses, 0, &stack, 2 * count + 1)
        .is_err());
}

fn positive_partials(count: usize, seed: u64) -> Vec<f32> {
    values(count, seed)
        .into_iter()
        .map(|v| v * v + 0.001)
        .collect()
}

/// Relative bound for the kernel's strided lane sum followed by its eight-level
/// tree, then sqrt, add eps and reciprocal, all rounded to f32.
fn inverse_tolerance(chunks: usize) -> f64 {
    let u = 1.0f64 / 16_777_216.0; // 2^-24
    let depth = chunks.div_ceil(256).saturating_sub(1) + 8;
    let d = depth as f64;
    let gamma = d * u / (1.0 - d * u);
    (1.0 + gamma) * (1.0 + u).powi(3) - 1.0
}

/// Relative bound for muon_inverse_norm's serial sum over `chunks` partials.
fn serial_tolerance(chunks: usize) -> f64 {
    let u = 1.0f64 / 16_777_216.0;
    let depth = chunks.saturating_sub(1);
    let d = depth as f64;
    let gamma = d * u / (1.0 - d * u);
    (1.0 + gamma) * (1.0 + u).powi(3) - 1.0
}

fn assert_inverse_norms(
    got: &[f32],
    partials: &[f32],
    chunks: usize,
    matrices: usize,
    eps: f32,
    what: &str,
) {
    assert!(
        got.len() >= matrices,
        "{what}: {} results for {matrices}",
        got.len()
    );
    assert_eq!(partials.len(), matrices * chunks, "{what}: partial count");
    let tolerance = inverse_tolerance(chunks);
    for matrix in 0..matrices {
        let row = &partials[matrix * chunks..(matrix + 1) * chunks];
        let sum = row.iter().map(|&p| f64::from(p)).sum::<f64>();
        let want = 1.0 / (sum.sqrt() + f64::from(eps));
        let got_value = f64::from(got[matrix]);
        assert!(
            got_value.is_finite(),
            "{what}: matrix {matrix} is {got_value}"
        );
        let error = (got_value - want).abs() / want;
        assert!(
            error <= tolerance,
            "{what}: matrix {matrix} is {got_value}, want {want}, relative error {error}, tolerance {tolerance}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_matches_f64_for_partial_counts() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let eps = 1e-3f32;
    for (case, &chunks) in [1usize, 255, 256, 257, 4096].iter().enumerate() {
        let partials = positive_partials(chunks, 100 + case as u64);
        let p = UnifiedTensor::new(&ctx, &partials, &[chunks]);
        let inverse = UnifiedTensor::empty(&ctx, &[1]);
        kernels
            .finish_norms(&engine, &ctx, &p, &inverse, chunks, 1, eps)
            .unwrap();
        let got = read(&ctx, &inverse);
        assert_inverse_norms(
            &got,
            &partials,
            chunks,
            1,
            eps,
            &format!("{chunks} partials"),
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_matches_f64_for_three_different_matrices() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let chunks = 257usize;
    let eps = 1e-4f32;
    let mut partials = Vec::with_capacity(3 * chunks);
    for case in 0..3u64 {
        partials.extend(positive_partials(chunks, 20 + case));
    }
    let p = UnifiedTensor::new(&ctx, &partials, &[3, chunks]);
    let inverse = UnifiedTensor::empty(&ctx, &[3]);
    kernels
        .finish_norms(&engine, &ctx, &p, &inverse, chunks, 3, eps)
        .unwrap();
    let got = read(&ctx, &inverse);
    assert_inverse_norms(&got, &partials, chunks, 3, eps, "three matrices");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_writes_only_the_requested_batch_slots() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let chunks = 256usize;
    let matrices = 2usize;
    let eps = 1e-3f32;
    let mut partials = positive_partials(chunks, 31);
    partials.extend(positive_partials(chunks, 32));
    let p = UnifiedTensor::new(&ctx, &partials, &[matrices, chunks]);
    let sentinel = [11.0f32, -5.5, 0.125, 42.0, 3.0];
    let inverse = UnifiedTensor::new(&ctx, &sentinel, &[sentinel.len()]);
    kernels
        .finish_norms(&engine, &ctx, &p, &inverse, chunks, matrices, eps)
        .unwrap();
    let got = read(&ctx, &inverse);
    assert_inverse_norms(&got, &partials, chunks, matrices, eps, "partial batch");
    assert_eq!(&got[matrices..], &sentinel[matrices..], "tail changed");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_all_zero_matrix_uses_eps() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let chunks = 257usize;
    let partials = vec![0.0f32; chunks];
    let eps = 0.3f32;
    let p = UnifiedTensor::new(&ctx, &partials, &[chunks]);
    let inverse = UnifiedTensor::empty(&ctx, &[1]);
    kernels
        .finish_norms(&engine, &ctx, &p, &inverse, chunks, 1, eps)
        .unwrap();
    let got = read(&ctx, &inverse);
    assert_inverse_norms(&got, &partials, chunks, 1, eps, "all-zero matrix");
    assert!(got[0] > 0.0, "all-zero inverse is {}", got[0]);
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_handles_partials_of_very_different_magnitude() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let chunks = 257usize;
    let eps = 1e-4f32;
    let mut partials = vec![0.25f32; chunks];
    partials[0] = 1.0e12;
    partials[1] = 1.0e-12;
    partials[2] = 1.0e6;
    partials[3] = 1.0e-6;
    partials[256] = 1.0e-12;
    let p = UnifiedTensor::new(&ctx, &partials, &[chunks]);
    let inverse = UnifiedTensor::empty(&ctx, &[1]);
    kernels
        .finish_norms(&engine, &ctx, &p, &inverse, chunks, 1, eps)
        .unwrap();
    let got = read(&ctx, &inverse);
    assert_inverse_norms(&got, &partials, chunks, 1, eps, "mixed magnitudes");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_agrees_with_the_serial_path_on_same_partials() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let chunks = 3usize;
    let chunk = ferrotensor_backend::SUM_SQUARES_CHUNK;
    let length = chunks * chunk;
    let mut x = vec![0.0f32; length];
    x[0] = 1.0; // makes normalized[0] exactly the serial inverse.
    x[1..].copy_from_slice(&values(length - 1, 77));
    let eps = 1e-3f32;
    let x_gpu = UnifiedTensor::new(&ctx, &x, &[length]);
    let sums = UnifiedTensor::empty(&ctx, &[chunks]);
    let written = engine.sum_squares_partial(&ctx, &x_gpu, &sums, 0);
    assert_eq!(written, chunks, "chunk count");
    let partials = read(&ctx, &sums);
    let inverse = UnifiedTensor::empty(&ctx, &[1]);
    kernels
        .finish_norms(&engine, &ctx, &sums, &inverse, chunks, 1, eps)
        .unwrap();
    let got = read(&ctx, &inverse);
    assert_inverse_norms(&got, &partials, chunks, 1, eps, "tree against f64");

    let normalized = UnifiedTensor::empty(&ctx, &[length]);
    kernels
        .normalize_into(&engine, &ctx, &x_gpu, &normalized, 0, eps)
        .unwrap();
    let scaled = read(&ctx, &normalized);
    let serial = scaled[0];
    assert!(
        f64::from(serial).is_finite() && serial > 0.0,
        "serial inverse is {serial}"
    );
    let tree_tol = inverse_tolerance(chunks);
    let serial_tol = serial_tolerance(chunks);
    let combined = (tree_tol + serial_tol) / (1.0 - serial_tol);
    let error = (f64::from(got[0]) - f64::from(serial)).abs() / f64::from(serial).abs();
    assert!(
        error <= combined,
        "tree {} vs serial {serial}, relative error {error}, tolerance {combined}",
        got[0]
    );
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_spills_batches_past_the_workgroup_grid_limit() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let matrices = 65_536usize;
    let chunks = 1usize;
    let eps = 1e-3f32;
    let partials: Vec<f32> = (0..matrices)
        .map(|m| ((((m * 37 + 11) % 1000) as f32) + 1.0) * 1.0e-6)
        .collect();
    let p = UnifiedTensor::new(&ctx, &partials, &[matrices]);
    let inverse = UnifiedTensor::empty(&ctx, &[matrices]);
    kernels
        .finish_norms(&engine, &ctx, &p, &inverse, chunks, matrices, eps)
        .unwrap();
    let got = read(&ctx, &inverse);
    assert_inverse_norms(&got, &partials, chunks, matrices, eps, "65,536 matrices");
}

fn assert_err_unchanged(
    result: Result<(), String>,
    ctx: &WgpuContext,
    inverse: &UnifiedTensor,
    before: &[f32],
    what: &str,
) {
    assert!(result.is_err(), "{what}: expected Err, got {result:?}");
    assert_eq!(
        read(ctx, inverse).as_slice(),
        before,
        "{what}: inverse was written"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_refuses_non_f32_partials() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let partials = UnifiedTensor::from_f32_as_f16(&ctx, &[1.0, 2.0], &[2]);
    let inverse = UnifiedTensor::new(&ctx, &[7.0f32, -2.0], &[2]);
    let before = read(&ctx, &inverse);
    let result = kernels.finish_norms(&engine, &ctx, &partials, &inverse, 2, 1, 1e-3);
    assert_err_unchanged(result, &ctx, &inverse, &before, "non-f32 partials");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_refuses_non_f32_inverse() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let partials = UnifiedTensor::new(&ctx, &[1.0f32], &[1]);
    let inverse = UnifiedTensor::from_f32_as_f16(&ctx, &[7.0], &[1]);
    let before = read(&ctx, &inverse);
    let result = kernels.finish_norms(&engine, &ctx, &partials, &inverse, 1, 1, 1e-3);
    assert_err_unchanged(result, &ctx, &inverse, &before, "non-f32 inverse");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_refuses_zero_chunks_with_matrices() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let partials = UnifiedTensor::new(&ctx, &[1.0f32], &[1]);
    let inverse = UnifiedTensor::new(&ctx, &[7.0f32], &[1]);
    let before = read(&ctx, &inverse);
    let result = kernels.finish_norms(&engine, &ctx, &partials, &inverse, 0, 1, 1e-3);
    assert_err_unchanged(result, &ctx, &inverse, &before, "zero chunks");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_refuses_overflowing_range() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let partials = UnifiedTensor::new(&ctx, &[1.0f32], &[1]);
    let inverse = UnifiedTensor::new(&ctx, &[7.0f32, -2.0], &[2]);
    let before = read(&ctx, &inverse);
    let result = kernels.finish_norms(&engine, &ctx, &partials, &inverse, usize::MAX, 2, 1e-3);
    assert_err_unchanged(result, &ctx, &inverse, &before, "range overflow");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_refuses_range_past_partials() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let partials = UnifiedTensor::new(&ctx, &[1.0f32, 2.0, 3.0], &[3]);
    let inverse = UnifiedTensor::new(&ctx, &[7.0f32, -2.0], &[2]);
    let before = read(&ctx, &inverse);
    let result = kernels.finish_norms(&engine, &ctx, &partials, &inverse, 2, 2, 1e-3);
    assert_err_unchanged(result, &ctx, &inverse, &before, "past partials");
}

#[cfg(target_pointer_width = "64")]
#[test]
#[ignore = "needs a GPU"]
fn finish_norms_refuses_range_past_u32() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let chunks = u32::MAX as usize + 1;
    let partials = UnifiedTensor::new(&ctx, &[1.0f32], &[chunks]);
    let inverse = UnifiedTensor::new(&ctx, &[7.0f32], &[1]);
    let before = read(&ctx, &inverse);
    let result = kernels.finish_norms(&engine, &ctx, &partials, &inverse, chunks, 1, 1e-3);
    assert_err_unchanged(result, &ctx, &inverse, &before, "past u32");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_refuses_batch_past_inverse() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let partials = UnifiedTensor::new(&ctx, &[1.0f32, 2.0, 3.0], &[3]);
    let inverse = UnifiedTensor::new(&ctx, &[7.0f32, -2.0], &[2]);
    let before = read(&ctx, &inverse);
    let result = kernels.finish_norms(&engine, &ctx, &partials, &inverse, 1, 3, 1e-3);
    assert_err_unchanged(result, &ctx, &inverse, &before, "past inverse");
}

#[test]
#[ignore = "needs a GPU"]
fn finish_norms_with_no_matrices_dispatches_nothing() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let kernels = MuonKernels::new(&engine, &ctx).unwrap();
    let partials = UnifiedTensor::new(&ctx, &[1.0f32, 2.0], &[2]);
    let inverse = UnifiedTensor::new(&ctx, &[17.25f32; 3], &[3]);
    let before = bits(&ctx, &inverse);
    for chunks in [0usize, 2] {
        assert!(kernels
            .finish_norms(&engine, &ctx, &partials, &inverse, chunks, 0, 0.5)
            .is_ok());
        assert_eq!(bits(&ctx, &inverse), before);
    }
}
