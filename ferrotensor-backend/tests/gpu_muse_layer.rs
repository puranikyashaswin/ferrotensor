//! The fused kernels of a Muse Glimmer layer against f64 references written from
//! the formulas of the released model code: the split of the joined query, key,
//! value and gate row, the gate, and the norms around a residual sum. Run with:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_muse_layer -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "support/mod.rs"]
mod support;

use ferrotensor_backend::{ComputeEngine, MuseHeads, MuseRows, UnifiedTensor, WgpuContext};
use support::max_abs_diff_f64;

fn assert_max_abs_diff_le(label: &str, got: &[f32], want: &[f64], tol: f64) {
    let diff = max_abs_diff_f64(got, want);
    assert!(
        diff.is_finite() && diff <= tol,
        "{label}: max abs diff {diff:.3e} exceeds {tol:.3e}"
    );
}

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

impl Gpu {
    fn new() -> Self {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        assert!(engine.muse_layer_ready(&ctx), "{}", ctx.adapter_info());
        Self { ctx, engine }
    }

    fn upload(&self, data: &[f32], shape: &[usize]) -> UnifiedTensor {
        UnifiedTensor::new(&self.ctx, data, shape)
    }

    fn read(&self, t: &UnifiedTensor) -> Vec<f32> {
        pollster::block_on(t.to_vec(&self.ctx)).unwrap()
    }
}

/// Deterministic values in [-1, 1) from `seed`.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// `x / sqrt(mean(x^2) + eps)`.
fn rms_normed(x: &[f64], eps: f64) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

/// `x` rotated by RoPE at position `pos`, the pairs being `(i, i + d / 2)`.
fn rotated(x: &[f64], pos: usize, theta: f64) -> Vec<f64> {
    let (d, half) = (x.len(), x.len() / 2);
    let mut out = vec![0.0; d];
    for i in 0..half {
        let angle = pos as f64 * theta.powf(-2.0 * i as f64 / d as f64);
        let (sin, cos) = angle.sin_cos();
        out[i] = x[i] * cos - x[half + i] * sin;
        out[half + i] = x[i] * sin + x[half + i] * cos;
    }
    out
}

fn to_f64(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn the_joined_row_splits_into_normed_and_rotated_heads_and_fills_the_cache() {
    let g = Gpu::new();
    // Muse Glimmer 1.5's own shape for one token and for a few, a small layer
    // whose heads are shorter than the workgroup, and heads longer than it.
    for (case, &(head_dim, q_heads, kv_heads, rows)) in [
        (128, 32, 2, 1),
        (128, 32, 2, 5),
        (32, 8, 2, 3),
        (4, 1, 1, 70),
        (200, 3, 1, 2),
    ]
    .iter()
    .enumerate()
    {
        let shape = MuseRows {
            head_dim,
            q_heads,
            kv_heads,
            rows,
        };
        let joined = values(rows * shape.width(), 10 + case as u64);
        let joined_t = g.upload(&joined, &[1, rows, shape.width()]);
        for theta in [Some(500_000.0f32), None] {
            let heads = MuseHeads {
                pos: 9,
                cache_row: 2,
                theta,
                q_scale: 3.87,
                k_scale: 1.0,
                eps: 1e-5,
            };
            let kv_width = shape.kv_width();
            let cache_shape = [1, rows + 5, kv_width];
            let before = values((rows + 5) * kv_width, 77);
            let (key, value) = (
                g.upload(&before, &cache_shape),
                g.upload(&before, &cache_shape),
            );
            let q = UnifiedTensor::zeros(&g.ctx, &[1, rows, shape.q_width()]);
            g.engine
                .muse_qkv_split(&g.ctx, &joined_t, (&shape, &heads), &q, (&key, &value))
                .unwrap();

            let head = |row: usize, first: usize, scale: f32| {
                let at = row * shape.width() + first;
                let mut h = rms_normed(&to_f64(&joined[at..at + head_dim]), 1e-5f32.into());
                h.iter_mut().for_each(|v| *v *= f64::from(scale));
                match theta {
                    Some(theta) => rotated(&h, heads.pos + row, f64::from(theta)),
                    None => h,
                }
            };
            let mut want_q = Vec::new();
            let (mut want_k, mut want_v) = (to_f64(&before), to_f64(&before));
            for row in 0..rows {
                for h in 0..q_heads {
                    want_q.extend(head(row, h * head_dim, heads.q_scale));
                }
                let k_first = shape.q_width();
                let to = (heads.cache_row + row) * kv_width;
                for h in 0..kv_heads {
                    let k = head(row, k_first + h * head_dim, heads.k_scale);
                    want_k[to + h * head_dim..to + (h + 1) * head_dim].copy_from_slice(&k);
                }
                let v_first = row * shape.width() + k_first + kv_width;
                want_v[to..to + kv_width]
                    .copy_from_slice(&to_f64(&joined[v_first..v_first + kv_width]));
            }
            let got_q = g.read(&q);
            let got_k = g.read(&key);
            let got_v = g.read(&value);
            let (dq, dk) = (
                max_abs_diff_f64(&got_q, &want_q),
                max_abs_diff_f64(&got_k, &want_k),
            );
            eprintln!("{shape:?} theta {theta:?}: q within {dq:.2e}, keys within {dk:.2e}");
            // The angle's own f32 rounding, at most a few 1e-6 at these
            // positions, times values of up to 3.87 * sqrt(head_dim).
            assert_max_abs_diff_le(&format!("{shape:?} {theta:?} q"), &got_q, &want_q, 1e-4);
            assert_max_abs_diff_le(&format!("{shape:?} {theta:?} k"), &got_k, &want_k, 3e-5);
            assert_max_abs_diff_le(
                &format!("{shape:?} {theta:?} v (exact copy)"),
                &got_v,
                &want_v,
                0.0,
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn the_gate_scales_the_attention_output_by_a_sigmoid() {
    let g = Gpu::new();
    for (case, &(head_dim, q_heads, kv_heads, rows)) in [
        (128, 32, 2, 1),
        (128, 32, 2, 3),
        (32, 8, 2, 5),
        (4, 1, 1, 9),
    ]
    .iter()
    .enumerate()
    {
        let shape = MuseRows {
            head_dim,
            q_heads,
            kv_heads,
            rows,
        };
        // Gates up to 50 in size, where the sigmoid saturates.
        let mut joined = values(rows * shape.width(), 30 + case as u64);
        joined.iter_mut().for_each(|v| *v *= 50.0);
        let n = shape.q_width();
        let attended = values(rows * n, 40 + case as u64);
        let out = UnifiedTensor::zeros(&g.ctx, &[1, rows, n]);
        g.engine
            .muse_gate(
                &g.ctx,
                &g.upload(&attended, &[1, rows, n]),
                (&g.upload(&joined, &[1, rows, shape.width()]), &shape),
                &out,
            )
            .unwrap();
        let first = n + 2 * shape.kv_width();
        let want: Vec<f64> = (0..rows * n)
            .map(|i| {
                let gate = f64::from(joined[(i / n) * shape.width() + first + i % n]);
                f64::from(attended[i]) / (1.0 + (-gate).exp())
            })
            .collect();
        let got = g.read(&out);
        let diff = max_abs_diff_f64(&got, &want);
        eprintln!("{shape:?}: gated output within {diff:.2e}");
        assert_max_abs_diff_le(&format!("{shape:?} gate"), &got, &want, 1e-6);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn the_sandwich_is_a_norm_a_sum_and_a_norm() {
    let g = Gpu::new();
    // Muse Glimmer 1.5's width for one token and for a few; widths below one
    // vec4 a thread, just past it, and not a whole number of steps.
    for (case, &(n, rows)) in [
        (6656, 1),
        (6656, 3),
        (4, 5),
        (1024, 2),
        (1028, 2),
        (2052, 1),
    ]
    .iter()
    .enumerate()
    {
        let seed = 100 + 10 * case as u64;
        let (a, x) = (values(rows * n, seed), values(rows * n, seed + 1));
        // The weights are near 1, as Muse's `1 + w` are.
        let near_one =
            |seed: u64| -> Vec<f32> { values(n, seed).iter().map(|v| 1.0 + 0.3 * v).collect() };
        let (post, pre) = (near_one(seed + 2), near_one(seed + 3));
        let shape = [1, rows, n];
        let (sum, normed) = (
            UnifiedTensor::zeros(&g.ctx, &shape),
            UnifiedTensor::zeros(&g.ctx, &shape),
        );
        g.engine
            .muse_sandwich(
                &g.ctx,
                [&g.upload(&a, &shape), &g.upload(&x, &shape), &sum, &normed],
                (&g.upload(&post, &[n]), 1e-8),
                (&g.upload(&pre, &[n]), 1e-5),
                (rows, n),
            )
            .unwrap();
        let (mut want_sum, mut want_normed) = (Vec::new(), Vec::new());
        for row in 0..rows {
            let of = |v: &[f32]| to_f64(&v[row * n..(row + 1) * n]);
            let h: Vec<f64> = rms_normed(&of(&a), 1e-8f32.into())
                .iter()
                .zip(of(&x))
                .zip(&post)
                .map(|((a, x), w)| x + a * f64::from(*w))
                .collect();
            let out = rms_normed(&h, 1e-5f32.into());
            want_normed.extend(out.iter().zip(&pre).map(|(v, w)| v * f64::from(*w)));
            want_sum.extend(h);
        }
        let got_sum = g.read(&sum);
        let got_normed = g.read(&normed);
        let (ds, dn) = (
            max_abs_diff_f64(&got_sum, &want_sum),
            max_abs_diff_f64(&got_normed, &want_normed),
        );
        eprintln!("{rows} rows of {n}: sum within {ds:.2e}, normed within {dn:.2e}");
        assert_max_abs_diff_le(&format!("{rows}x{n} sum"), &got_sum, &want_sum, 2e-6);
        assert_max_abs_diff_le(
            &format!("{rows}x{n} normed"),
            &got_normed,
            &want_normed,
            2e-6,
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn wrong_sizes_are_refused_before_anything_runs() {
    let g = Gpu::new();
    let rows = MuseRows {
        head_dim: 32,
        q_heads: 4,
        kv_heads: 2,
        rows: 2,
    };
    let heads = MuseHeads {
        pos: 0,
        cache_row: 0,
        theta: Some(10_000.0),
        q_scale: 1.0,
        k_scale: 1.0,
        eps: 1e-5,
    };
    let t = |n: usize| UnifiedTensor::zeros(&g.ctx, &[n]);
    let (joined, q) = (t(2 * rows.width()), t(2 * rows.q_width()));
    let (key, value) = (t(3 * rows.kv_width()), t(3 * rows.kv_width()));
    let split = |joined, rows, heads, q, cache| {
        g.engine
            .muse_qkv_split(&g.ctx, joined, (rows, heads), q, cache)
    };
    assert!(split(&joined, &rows, &heads, &q, (&key, &value)).is_ok());
    // A short row, a short query output, and a third row past the cache's end.
    assert!(split(&q, &rows, &heads, &q, (&key, &value)).is_err());
    assert!(split(&joined, &rows, &heads, &key, (&key, &value)).is_err());
    let late = MuseHeads {
        cache_row: 2,
        ..heads
    };
    assert!(split(&joined, &rows, &late, &q, (&key, &value)).is_err());
    // An f16 cache, and heads that are not whole vec4s.
    let half = UnifiedTensor::empty_fp16(&g.ctx, &[3 * rows.kv_width()]);
    assert!(split(&joined, &rows, &heads, &q, (&half, &half)).is_err());
    let odd = MuseRows {
        head_dim: 30,
        ..rows
    };
    let q_odd = t(2 * odd.q_width());
    let odd_err = split(&t(2 * odd.width()), &odd, &heads, &q_odd, (&key, &value))
        .expect_err("heads that are not whole vec4s must be refused");
    assert!(
        odd_err.contains("not a layer"),
        "expected layer shape error for head_dim=30, got: {odd_err}"
    );
    let out = t(2 * rows.q_width());
    assert!(g
        .engine
        .muse_gate(&g.ctx, &key, (&joined, &rows), &out)
        .is_err());
    // Rows of 6 values are not whole vec4s.
    let six = t(6);
    let [a, x, sum, normed] = [&six, &six, &six, &six];
    assert!(g
        .engine
        .muse_sandwich(
            &g.ctx,
            [a, x, sum, normed],
            (&six, 1e-5),
            (&six, 1e-5),
            (1, 6)
        )
        .is_err());
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn muse_layer_kernels_propagate_nan_and_infinities() {
    let g = Gpu::new();
    let shape = MuseRows {
        head_dim: 16,
        q_heads: 2,
        kv_heads: 1,
        rows: 2,
    };
    let mut joined = vec![1.0f32; shape.rows * shape.width()];
    // Row 0 query head 0 has NaN; row 1 query head 0 has +inf; gate col 0 has NaN,
    // gate col 1 has +inf, gate col 2 has -inf.
    joined[0] = f32::NAN;
    joined[shape.width()] = f32::INFINITY;
    let gate_off = shape.q_width() + 2 * shape.kv_width();
    joined[gate_off] = f32::NAN;
    joined[gate_off + 1] = f32::INFINITY;
    joined[gate_off + 2] = f32::NEG_INFINITY;
    let joined_t = g.upload(&joined, &[1, shape.rows, shape.width()]);
    let q = UnifiedTensor::zeros(&g.ctx, &[1, shape.rows, shape.q_width()]);
    let key = UnifiedTensor::zeros(&g.ctx, &[1, shape.rows, shape.kv_width()]);
    let value = UnifiedTensor::zeros(&g.ctx, &[1, shape.rows, shape.kv_width()]);
    let heads = MuseHeads {
        pos: 0,
        cache_row: 0,
        theta: None,
        q_scale: 1.0,
        k_scale: 1.0,
        eps: 1e-5,
    };
    g.engine
        .muse_qkv_split(&g.ctx, &joined_t, (&shape, &heads), &q, (&key, &value))
        .unwrap();
    let got_q = g.read(&q);
    assert!(got_q[0].is_nan(), "muse_qkv_split NaN must propagate");
    assert!(
        got_q[shape.q_width()].is_nan(),
        "muse_qkv_split +inf RMSNorm yields NaN (inf / inf)"
    );
    // Clean query head 1 on row 0 stays finite.
    assert!(got_q[shape.head_dim].is_finite());

    let attended = vec![2.0f32; shape.rows * shape.q_width()];
    let gated = UnifiedTensor::zeros(&g.ctx, &[1, shape.rows, shape.q_width()]);
    g.engine
        .muse_gate(
            &g.ctx,
            &g.upload(&attended, &[1, shape.rows, shape.q_width()]),
            (&joined_t, &shape),
            &gated,
        )
        .unwrap();
    let got_g = g.read(&gated);
    assert!(got_g[0].is_nan(), "muse_gate NaN gate must propagate");
    assert!((got_g[1] - 2.0).abs() < 1e-6, "muse_gate +inf gate -> 1.0");
    assert_eq!(got_g[2], 0.0, "muse_gate -inf gate -> 0.0");

    let n = 16usize;
    let mut a = vec![1.0f32; 2 * n];
    a[0] = f32::NAN;
    a[n] = f32::INFINITY;
    let x = vec![1.0f32; 2 * n];
    let ones = vec![1.0f32; n];
    let (sum, normed) = (
        UnifiedTensor::zeros(&g.ctx, &[1, 2, n]),
        UnifiedTensor::zeros(&g.ctx, &[1, 2, n]),
    );
    g.engine
        .muse_sandwich(
            &g.ctx,
            [
                &g.upload(&a, &[1, 2, n]),
                &g.upload(&x, &[1, 2, n]),
                &sum,
                &normed,
            ],
            (&g.upload(&ones, &[n]), 1e-5),
            (&g.upload(&ones, &[n]), 1e-5),
            (2, n),
        )
        .unwrap();
    let got_sum = g.read(&sum);
    let got_norm = g.read(&normed);
    assert!(got_sum[0].is_nan() && got_norm[0].is_nan());
    assert!(got_sum[n].is_nan() && got_norm[n].is_nan());
}
