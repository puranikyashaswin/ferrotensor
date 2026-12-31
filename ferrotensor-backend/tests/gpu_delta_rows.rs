//! The kernels of a Gated DeltaNet layer for the rows of many sequences (delta_rows.wgsl)
//! against an f64 reference that runs each sequence from its start. Run it with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_delta_rows -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;
#[path = "support/mod.rs"]
mod support;

use ferrotensor_backend::{
    ComputeEngine, DeltaDims, GateAct, StateRows, StateSpan, UnifiedTensor, WgpuContext,
};

fn assert_max_abs_diff_le(label: &str, got: &[f32], want: &[f64], tol: f64) {
    let diff = support::max_abs_diff_f64(got, want);
    assert!(
        diff.is_finite() && diff <= tol,
        "{label}: max abs diff {diff:.3e} exceeds {tol:.3e}"
    );
}

struct Rng(u64);

impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        let mut unit = || {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        (0..n).map(|_| unit() * scale).collect()
    }
}

/// The constants of a layer.
struct Layer {
    dims: DeltaDims,
    taps: usize,
    /// `[taps, channels]`.
    weight: Vec<f32>,
    /// `[2, value heads]`: `exp(A_log)`, then `dt_bias`.
    heads: Vec<f32>,
    /// `[value_dim]`.
    norm: Vec<f32>,
}

const EPS: f32 = 1e-6;

/// What the projections of a sequence give, a row a token.
struct Inputs {
    rows: usize,
    qkv: Vec<f32>,
    ba: Vec<f32>,
    z: Vec<f32>,
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// The outputs of the layer for a whole sequence.
fn reference(l: &Layer, s: &Inputs) -> Vec<f64> {
    let DeltaDims {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
    } = l.dims;
    let channels = l.dims.channels();
    let input = |t: isize, c: usize| {
        if t < 0 {
            0.0
        } else {
            f64::from(s.qkv[t as usize * channels + c])
        }
    };
    let unit = |v: Vec<f64>| {
        let length = (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
        v.into_iter().map(|x| x / length).collect::<Vec<f64>>()
    };
    let mut state = vec![0.0f64; value_heads * key_dim * value_dim];
    let mut out = Vec::with_capacity(s.rows * value_heads * value_dim);
    for t in 0..s.rows {
        let conv: Vec<f64> = (0..channels)
            .map(|c| {
                let sum: f64 = (0..l.taps)
                    .map(|k| {
                        let at = t as isize + k as isize + 1 - l.taps as isize;
                        f64::from(l.weight[k * channels + c]) * input(at, c)
                    })
                    .sum();
                silu(sum)
            })
            .collect();
        for h in 0..value_heads {
            let key_head = h / (value_heads / key_heads);
            let head = |first: usize| {
                let at = (first + key_head) * key_dim;
                unit(conv[at..at + key_dim].to_vec())
            };
            let (q, k) = (head(0), head(key_heads));
            let v = &conv[2 * key_heads * key_dim + h * value_dim..][..value_dim];
            let b = f64::from(s.ba[2 * t * value_heads + h]);
            let a = f64::from(s.ba[(2 * t + 1) * value_heads + h]);
            let rate = f64::from(l.heads[h]);
            let decay = (-rate * (a + f64::from(l.heads[value_heads + h])).exp().ln_1p()).exp();
            let beta = 1.0 / (1.0 + (-b).exp());
            let mine = &mut state[h * key_dim * value_dim..][..key_dim * value_dim];
            mine.iter_mut().for_each(|x| *x *= decay);
            let mut core = vec![0.0; value_dim];
            for j in 0..value_dim {
                let seen: f64 = (0..key_dim).map(|i| mine[i * value_dim + j] * k[i]).sum();
                let step = beta * (v[j] - seen);
                for i in 0..key_dim {
                    mine[i * value_dim + j] += k[i] * step;
                    core[j] += mine[i * value_dim + j] * q[i];
                }
                core[j] /= (key_dim as f64).sqrt();
            }
            let mean = core.iter().map(|x| x * x).sum::<f64>() / value_dim as f64;
            for j in 0..value_dim {
                let z = f64::from(s.z[(t * value_heads + h) * value_dim + j]);
                let normed = core[j] / (mean + f64::from(EPS)).sqrt();
                out.push(f64::from(l.norm[j]) * normed * silu(z));
            }
        }
    }
    out
}

/// Rows `from..to` of every sequence, one sequence after the other.
fn joined(parts: &[(&[f32], usize, usize)], width: usize) -> Vec<f32> {
    let part = |&(all, from, to): &(&[f32], usize, usize)| all[from * width..to * width].to_vec();
    parts.iter().flat_map(part).collect()
}

#[test]
#[ignore = "needs a GPU"]
fn sequences_of_a_step_give_what_each_gives_alone() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    // Qwen3.5's heads with two values heads to a key head, and small odd sizes.
    for (key_heads, value_heads, key_dim, value_dim, taps) in
        [(2, 4, 128, 128, 4), (1, 3, 8, 12, 3)]
    {
        let dims = DeltaDims {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
        };
        let (channels, width) = (dims.channels(), value_heads * value_dim);
        let mut rng = Rng(value_dim as u64);
        let layer = Layer {
            dims,
            taps,
            weight: rng.vec(taps * channels, 0.8),
            heads: {
                let rates = rng
                    .vec(value_heads, 1.0)
                    .into_iter()
                    .map(|x| x.abs() + 0.01);
                rates.chain(rng.vec(value_heads, 2.0)).collect()
            },
            norm: rng.vec(value_dim, 1.0),
        };
        let sequences: Vec<Inputs> = [37, 5, 21]
            .into_iter()
            .map(|rows| Inputs {
                rows,
                qkv: rng.vec(rows * channels, 2.0),
                ba: rng.vec(rows * 2 * value_heads, 3.0),
                z: rng.vec(rows * width, 2.0),
            })
            .collect();
        let want: Vec<Vec<f64>> = sequences.iter().map(|s| reference(&layer, s)).collect();
        let [weight, heads, norm] = [&layer.weight, &layer.heads, &layer.norm]
            .map(|v| UnifiedTensor::new(&ctx, v, &[v.len()]));
        // Each sequence goes back and forth between two places of its own. What lies there
        // at the start does not count, and the seventh place is nobody's.
        let mut places = [[4u32, 1], [0, 5], [2, 6]];
        let full = |each: usize| {
            let stale = vec![7.0f32; 7 * each];
            UnifiedTensor::new(&ctx, &stale, &[7, each])
        };
        let (past, state) = (full((taps - 1) * channels), full(width * key_dim));
        // The rows of each sequence in each step.
        let steps = [[9, 1, 0], [1, 2, 20], [1, 1, 1], [26, 1, 0]];
        let mut at = [0usize; 3];
        for step in steps {
            let of: Vec<usize> = (0..3).filter(|&s| step[s] > 0).collect();
            let spans: Vec<StateSpan> = of
                .iter()
                .map(|&s| StateSpan {
                    rows: step[s],
                    from: (at[s] > 0).then_some(places[s][0]),
                    to: places[s][1],
                    prev_tokens: [None; 2],
                })
                .collect();
            let rows = StateRows::new(&ctx, &spans).unwrap();
            let n = rows.len();
            let tensor = |pick: &dyn Fn(&Inputs) -> &[f32], each: usize| {
                let parts: Vec<_> = of
                    .iter()
                    .map(|&s| (pick(&sequences[s]), at[s], at[s] + step[s]))
                    .collect();
                UnifiedTensor::new(&ctx, &joined(&parts, each), &[n, each])
            };
            let x = tensor(&|s| &s.qkv, channels);
            let ba = tensor(&|s| &s.ba, 2 * value_heads);
            let z = tensor(&|s| &s.z, width);
            let (qkv, core, out) = (
                UnifiedTensor::empty(&ctx, &[n, channels]),
                UnifiedTensor::empty(&ctx, &[n, width]),
                UnifiedTensor::empty(&ctx, &[n, width]),
            );
            let shape = (dims, taps);
            // The second time gives the same, since the first left the states before it.
            for _ in 0..2 {
                engine
                    .delta_conv(&ctx, &rows, shape, (&x, &weight), &past, &qkv)
                    .unwrap();
                engine
                    .delta_rule(&ctx, &rows, shape, (&qkv, &ba, &heads), &state, &core)
                    .unwrap();
                engine
                    .delta_norm(
                        &ctx,
                        &rows,
                        shape,
                        (&core, &z),
                        (&norm, EPS, GateAct::Silu),
                        &out,
                    )
                    .unwrap();
            }
            let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
            let mut row = 0;
            for &s in &of {
                for t in at[s]..at[s] + step[s] {
                    let want = &want[s][t * width..(t + 1) * width];
                    assert_max_abs_diff_le(
                        &format!("delta_rows sequence {s} row {t}"),
                        &got[row * width..(row + 1) * width],
                        want,
                        3e-5,
                    );
                    row += 1;
                }
                at[s] += step[s];
                places[s].reverse();
            }
        }
        assert_eq!(at, [37, 5, 21]);
        let left = pollster::block_on(state.to_vec(&ctx)).unwrap();
        let each = width * key_dim;
        assert!(left[3 * each..4 * each].iter().all(|&x| x == 7.0));
        let left = pollster::block_on(past.to_vec(&ctx)).unwrap();
        let each = (taps - 1) * channels;
        assert!(left[3 * each..4 * each].iter().all(|&x| x == 7.0));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_sequence_without_rows_between_two_keeps_its_state() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let dims = DeltaDims {
        key_heads: 1,
        value_heads: 3,
        key_dim: 8,
        value_dim: 12,
    };
    let (taps, n) = (3, dims.value_heads);
    let (channels, width) = (dims.channels(), n * dims.value_dim);
    let (conv, matrix) = ((taps - 1) * channels, width * dims.key_dim);
    let mut rng = Rng(7);
    let weight = UnifiedTensor::new(&ctx, &rng.vec(taps * channels, 0.8), &[taps, channels]);
    let rates: Vec<f32> = rng.vec(2 * n, 1.0).into_iter().map(f32::abs).collect();
    let heads = UnifiedTensor::new(&ctx, &rates, &[2, n]);
    let span = |rows, from, to| StateSpan {
        rows,
        from,
        to,
        prev_tokens: [None; 2],
    };
    let start = [span(2, None, 0), span(3, None, 2), span(4, None, 4)];
    let next = [
        span(2, Some(0), 1),
        span(0, Some(2), 3),
        span(3, Some(4), 5),
    ];
    let inputs = [9, 5].map(|rows| {
        let x = rng.vec(rows * channels, 2.0);
        let ba = rng.vec(rows * 2 * n, 3.0);
        (
            UnifiedTensor::new(&ctx, &x, &[rows, channels]),
            UnifiedTensor::new(&ctx, &ba, &[rows, 2 * n]),
        )
    });
    let bits = |t: &UnifiedTensor| -> Vec<u32> {
        let values = pollster::block_on(t.to_vec(&ctx)).unwrap();
        values.into_iter().map(f32::to_bits).collect()
    };
    // After each of the two steps: both states, then what the kernels gave.
    let run = |second: &[StateSpan]| {
        let full = |each: usize| UnifiedTensor::new(&ctx, &vec![7.0f32; 6 * each], &[6, each]);
        let (past, state) = (full(conv), full(matrix));
        [(&start[..], &inputs[0]), (second, &inputs[1])].map(|(spans, (x, ba))| {
            let rows = StateRows::new(&ctx, spans).unwrap();
            let qkv = UnifiedTensor::empty(&ctx, &[rows.len(), channels]);
            let core = UnifiedTensor::empty(&ctx, &[rows.len(), width]);
            engine
                .delta_conv(&ctx, &rows, (dims, taps), (x, &weight), &past, &qkv)
                .unwrap();
            engine
                .delta_rule(&ctx, &rows, (dims, taps), (&qkv, ba, &heads), &state, &core)
                .unwrap();
            [bits(&past), bits(&state), bits(&qkv), bits(&core)]
        })
    };
    let [before, with] = run(&next);
    let [_, without] = run(&[next[0], next[2]]);
    // The second sequence's state moves from place 2 to place 3 and nothing else differs.
    for (i, each) in [conv, matrix].into_iter().enumerate() {
        let kept = &before[i][2 * each..3 * each];
        assert!(kept.iter().any(|&x| x != 7.0f32.to_bits()));
        let mut want = without[i].clone();
        want[3 * each..4 * each].copy_from_slice(kept);
        assert!(with[i] == want, "state {i} differs");
    }
    assert!(with[2..] == without[2..], "the other sequences differ");
}

#[test]
#[ignore = "needs a GPU"]
fn a_place_belongs_to_one_sequence() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let span = |place| StateSpan {
        rows: 1,
        from: None,
        to: place,
        prev_tokens: [None; 2],
    };
    let after = |from: u32, to: u32| StateSpan {
        from: Some(from),
        ..span(to)
    };
    assert!(StateRows::new(&ctx, &[span(1), span(1)]).is_err());
    assert!(StateRows::new(&ctx, &[after(0, 1), after(1, 2)]).is_err());
    assert!(StateRows::new(&ctx, &[]).is_err());
    assert_eq!(StateRows::new(&ctx, &[span(1), span(0)]).unwrap().len(), 2);
    let two = StateRows::new(&ctx, &[after(0, 1), after(3, 2)]);
    assert_eq!(two.unwrap().len(), 2);
}

#[test]
#[ignore = "needs a GPU"]
fn sigmoid_gate_norm_and_dilated_ple_conv_rows_match_reference() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mut rng = Rng(99);
    let dims = DeltaDims {
        key_heads: 2,
        value_heads: 4,
        key_dim: 16,
        value_dim: 16,
    };
    let rows = 5;
    let width = dims.value_heads * dims.value_dim;
    let x_vec = rng.vec(rows * width, 2.0);
    let z_vec = rng.vec(rows * width, 2.5);
    let w_vec = rng.vec(dims.value_dim, 1.0);
    let state_rows = StateRows::new(
        &ctx,
        &[StateSpan {
            rows,
            from: None,
            to: 0,
            prev_tokens: [Some(1); 2],
        }],
    )
    .unwrap();
    let x = UnifiedTensor::new(&ctx, &x_vec, &[rows, width]);
    let z = UnifiedTensor::new(&ctx, &z_vec, &[rows, width]);
    let w = UnifiedTensor::new(&ctx, &w_vec, &[dims.value_dim]);
    let out = UnifiedTensor::empty(&ctx, &[rows, width]);
    engine
        .delta_norm(
            &ctx,
            &state_rows,
            (dims, 4),
            (&x, &z),
            (&w, EPS, GateAct::Sigmoid),
            &out,
        )
        .unwrap();
    let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
    for r in 0..rows {
        for h in 0..dims.value_heads {
            let off = (r * dims.value_heads + h) * dims.value_dim;
            let mean: f64 = x_vec[off..off + dims.value_dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / dims.value_dim as f64;
            let inv = 1.0 / (mean + f64::from(EPS)).sqrt();
            for j in 0..dims.value_dim {
                let sig = 1.0 / (1.0 + (-f64::from(z_vec[off + j])).exp());
                let want = f64::from(w_vec[j]) * f64::from(x_vec[off + j]) * inv * sig;
                assert!((f64::from(got[off + j]) - want).abs() < 2e-5);
            }
        }
    }

    // Dilated causal convolution (taps = 4, dilation = 3) over 3 interleaved sequences.
    let (taps, dilation, channels) = (4usize, 3usize, 512usize);
    let span_len = (taps - 1) * dilation;
    let conv_w = rng.vec(taps * channels, 0.7);
    let seq_lens = [19usize, 7, 14];
    let seq_inputs: Vec<Vec<f32>> = seq_lens
        .iter()
        .map(|&n| rng.vec(n * channels, 1.5))
        .collect();
    let want: Vec<Vec<f64>> = seq_inputs
        .iter()
        .zip(&seq_lens)
        .map(|(inp, &n)| {
            let mut ref_out = vec![0.0f64; n * channels];
            for t in 0..n {
                for c in 0..channels {
                    let mut acc = 0.0f64;
                    for k in 0..taps {
                        let lag = (taps - 1 - k) * dilation;
                        let val = if t >= lag {
                            f64::from(inp[(t - lag) * channels + c])
                        } else {
                            0.0
                        };
                        acc += f64::from(conv_w[k * channels + c]) * val;
                    }
                    ref_out[t * channels + c] = silu(acc);
                }
            }
            ref_out
        })
        .collect();
    let weight = UnifiedTensor::new(&ctx, &conv_w, &[taps, channels]);
    let state = UnifiedTensor::new(
        &ctx,
        &vec![9.0f32; 6 * span_len * channels],
        &[6, span_len, channels],
    );
    let mut places = [[0u32, 1], [2, 3], [4, 5]];
    let mut at = [0usize; 3];
    for step in [[5usize, 2, 0], [1, 5, 8], [13, 0, 6]] {
        let active: Vec<usize> = (0..3).filter(|&s| step[s] > 0).collect();
        let spans: Vec<StateSpan> = active
            .iter()
            .map(|&s| StateSpan {
                rows: step[s],
                from: (at[s] > 0).then_some(places[s][0]),
                to: places[s][1],
                prev_tokens: [Some(1); 2],
            })
            .collect();
        let srows = StateRows::new(&ctx, &spans).unwrap();
        let total_rows = srows.len();
        let parts: Vec<_> = active
            .iter()
            .map(|&s| (seq_inputs[s].as_slice(), at[s], at[s] + step[s]))
            .collect();
        let x_step = UnifiedTensor::new(&ctx, &joined(&parts, channels), &[total_rows, channels]);
        let out_step = UnifiedTensor::empty(&ctx, &[total_rows, channels]);
        for _ in 0..2 {
            engine
                .ple_conv_rows(
                    &ctx,
                    &srows,
                    (taps, dilation, channels),
                    (&x_step, &weight),
                    &state,
                    &out_step,
                )
                .unwrap();
        }
        let got = pollster::block_on(out_step.to_vec(&ctx)).unwrap();
        let mut row = 0;
        for &s in &active {
            for t in at[s]..at[s] + step[s] {
                assert_max_abs_diff_le(
                    &format!("ple_conv_rows seq {s} t {t}"),
                    &got[row * channels..(row + 1) * channels],
                    &want[s][t * channels..(t + 1) * channels],
                    2e-5,
                );
                row += 1;
            }
            at[s] += step[s];
            places[s].reverse();
        }
    }
    assert_eq!(at, seq_lens);
}

#[test]
#[ignore = "needs a GPU"]
fn delta_rows_and_embedding_half_reject_bad_state_dtype_overflow_and_dispatch_limits() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);

    let dims = DeltaDims {
        key_heads: 1,
        value_heads: 1,
        key_dim: 4,
        value_dim: 4,
    };
    let taps = 4usize;
    let channels = dims.channels();
    let rows1 = StateRows::new(
        &ctx,
        &[StateSpan {
            rows: 1,
            from: None,
            to: 0,
            prev_tokens: [None; 2],
        }],
    )
    .unwrap();

    // FP16 state tensor must be rejected by delta_conv, ple_conv_rows, and delta_rule.
    let x_conv = UnifiedTensor::zeros(&ctx, &[1, channels]);
    let w_conv = UnifiedTensor::zeros(&ctx, &[taps, channels]);
    let out_conv = UnifiedTensor::zeros(&ctx, &[1, channels]);
    let f16_conv_state = UnifiedTensor::zeros_f16(&ctx, &[1, taps - 1, channels]);
    assert!(engine
        .delta_conv(
            &ctx,
            &rows1,
            (dims, taps),
            (&x_conv, &w_conv),
            &f16_conv_state,
            &out_conv,
        )
        .is_err());
    assert!(engine
        .ple_conv_rows(
            &ctx,
            &rows1,
            (taps, 1, channels),
            (&x_conv, &w_conv),
            &f16_conv_state,
            &out_conv,
        )
        .is_err());

    let ba = UnifiedTensor::zeros(&ctx, &[1, 2 * dims.value_heads]);
    let heads = UnifiedTensor::zeros(&ctx, &[2, dims.value_heads]);
    let out_rule = UnifiedTensor::zeros(&ctx, &[1, dims.value_heads * dims.value_dim]);
    let f16_rec_state =
        UnifiedTensor::zeros_f16(&ctx, &[1, dims.value_heads, dims.value_dim, dims.key_dim]);
    assert!(engine
        .delta_rule(
            &ctx,
            &rows1,
            (dims, taps),
            (&x_conv, &ba, &heads),
            &f16_rec_state,
            &out_rule,
        )
        .is_err());

    // StateRows::new must reject spans whose sum exceeds u32::MAX.
    assert!(StateRows::new(
        &ctx,
        &[
            StateSpan {
                rows: u32::MAX as usize,
                from: None,
                to: 0,
                prev_tokens: [None; 2],
            },
            StateSpan {
                rows: 1,
                from: None,
                to: 1,
                prev_tokens: [None; 2],
            },
        ],
    )
    .is_err());

    // delta_norm with > 65,535 rows must return Err instead of panicking in wgpu.
    let too_many = ctx.device.limits().max_compute_workgroups_per_dimension as usize + 1;
    let big_rows = StateRows::new(
        &ctx,
        &[StateSpan {
            rows: too_many,
            from: None,
            to: 0,
            prev_tokens: [None; 2],
        }],
    )
    .unwrap();
    let x_big = UnifiedTensor::zeros(&ctx, &[too_many, dims.value_heads * dims.value_dim]);
    let z_big = UnifiedTensor::zeros(&ctx, &[too_many, dims.value_heads * dims.value_dim]);
    let w_norm = UnifiedTensor::zeros(&ctx, &[dims.value_dim]);
    let out_big = UnifiedTensor::zeros(&ctx, &[too_many, dims.value_heads * dims.value_dim]);
    assert!(engine
        .delta_norm(
            &ctx,
            &big_rows,
            (dims, taps),
            (&x_big, &z_big),
            (&w_norm, EPS, GateAct::Silu),
            &out_big,
        )
        .is_err());

    // embedding_gather_table must reject undersized ids and non-u32 (f16) ids.
    let table_f16 = UnifiedTensor::from_f32_as_f16(&ctx, &[1.0; 16 * 8], &[16, 8]);
    let one_id = UnifiedTensor::from_u32(&ctx, &[0u32], &[1]);
    let two_rows_out = UnifiedTensor::zeros(&ctx, &[2, 8]);
    assert!(engine
        .embedding_gather_table(&ctx, &table_f16, &one_id, &two_rows_out)
        .is_err());
    let bad_f16_ids = UnifiedTensor::zeros_f16(&ctx, &[2]);
    assert!(engine
        .embedding_gather_table(&ctx, &table_f16, &bad_f16_ids, &two_rows_out)
        .is_err());

    // embedding_gather_table must reject non-2-D f32 tables (1-D and 3-D).
    let f32_1d = UnifiedTensor::zeros(&ctx, &[64]);
    let f32_3d = UnifiedTensor::zeros(&ctx, &[1, 8, 8]);
    let ok_ids = UnifiedTensor::from_u32(&ctx, &[0u32, 1u32], &[2]);
    assert!(engine
        .embedding_gather_table(&ctx, &f32_1d, &ok_ids, &two_rows_out)
        .is_err());
    assert!(engine
        .embedding_gather_table(&ctx, &f32_3d, &ok_ids, &two_rows_out)
        .is_err());

    // MAX_KEY boundary: key_dim = 252 (16,192 B <= 16,384 B) succeeds, while
    // key_dim = 256 (16,448 B > 16,384 B) is rejected even when every tensor
    // has the exact shape for that geometry (so the test fails without the cap).
    let ok_max_key = DeltaDims {
        key_heads: 1,
        value_heads: 1,
        key_dim: 252,
        value_dim: 4,
    };
    let ok_ch = ok_max_key.channels();
    let x_ok_key = UnifiedTensor::zeros(&ctx, &[1, ok_ch]);
    let w_ok_key = UnifiedTensor::zeros(&ctx, &[taps, ok_ch]);
    let state_ok_key = UnifiedTensor::zeros(&ctx, &[1, taps - 1, ok_ch]);
    let out_ok_key = UnifiedTensor::zeros(&ctx, &[1, ok_ch]);
    assert!(engine
        .delta_conv(
            &ctx,
            &rows1,
            (ok_max_key, taps),
            (&x_ok_key, &w_ok_key),
            &state_ok_key,
            &out_ok_key,
        )
        .is_ok());

    let too_wide_key = DeltaDims {
        key_heads: 1,
        value_heads: 1,
        key_dim: 256,
        value_dim: 4,
    };
    let wide_ch = too_wide_key.channels();
    let x_wide = UnifiedTensor::zeros(&ctx, &[1, wide_ch]);
    let w_wide = UnifiedTensor::zeros(&ctx, &[taps, wide_ch]);
    let state_wide = UnifiedTensor::zeros(&ctx, &[1, taps - 1, wide_ch]);
    let out_wide = UnifiedTensor::zeros(&ctx, &[1, wide_ch]);
    assert!(engine
        .delta_conv(
            &ctx,
            &rows1,
            (too_wide_key, taps),
            (&x_wide, &w_wide),
            &state_wide,
            &out_wide,
        )
        .is_err());

    // Choose head counts whose unchecked wrapping channel count
    // `2 * key_heads * key_dim + value_heads * value_dim` wraps mod 2^BITS to
    // exactly 16 (with value_heads = 2 * key_heads so DeltaShape::of accepts it),
    // and pass valid 16-channel tensors so only checked_channels catches it.
    let half_hi = (1usize << (usize::BITS - 4)) + 1;
    let overflow_dims = DeltaDims {
        key_heads: half_hi,
        value_heads: 2 * half_hi,
        key_dim: 4,
        value_dim: 4,
    };
    assert_eq!(
        overflow_dims
            .key_heads
            .wrapping_mul(overflow_dims.key_dim)
            .wrapping_mul(2)
            .wrapping_add(
                overflow_dims
                    .value_heads
                    .wrapping_mul(overflow_dims.value_dim)
            ),
        16
    );
    let x_16 = UnifiedTensor::zeros(&ctx, &[1, 16]);
    let w_16 = UnifiedTensor::zeros(&ctx, &[taps, 16]);
    let state_16 = UnifiedTensor::zeros(&ctx, &[1, taps - 1, 16]);
    let out_16 = UnifiedTensor::zeros(&ctx, &[1, 16]);
    assert!(engine
        .delta_conv(
            &ctx,
            &rows1,
            (overflow_dims, taps),
            (&x_16, &w_16),
            &state_16,
            &out_16,
        )
        .is_err());

    // Storage bindings above max_storage_buffer_binding_size return Err instead of panicking in wgpu.
    let limits = ctx.device.limits();
    let max_bind = limits.max_storage_buffer_binding_size;
    if limits.max_buffer_size > max_bind && max_bind <= 256 << 20 {
        let over_elems = (max_bind as usize / 4) + 1024;
        // 33 sequences x 2 places x 32 heads x 128 x 128 = 132 MiB > 128 MiB binding limit.
        let big_state = UnifiedTensor::empty(&ctx, &[over_elems]);
        assert!(engine
            .delta_rule(
                &ctx,
                &rows1,
                (dims, taps),
                (&x_conv, &ba, &heads),
                &big_state,
                &out_rule,
            )
            .is_err());
        assert!(engine
            .ple_conv_rows(
                &ctx,
                &rows1,
                (taps, 1, channels),
                (&x_conv, &w_conv),
                &big_state,
                &out_conv,
            )
            .is_err());
        let over_table = UnifiedTensor::empty(&ctx, &[over_elems / 8, 8]);
        assert!(engine
            .embedding_gather_table(&ctx, &over_table, &ok_ids, &two_rows_out)
            .is_err());
    } else {
        eprintln!(
            "skipped: storage binding limit test requires max_buffer_size ({}) > max_storage_buffer_binding_size ({max_bind}) <= 256 MiB",
            limits.max_buffer_size
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn delta_norm_sigmoid_gate_propagates_nan() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);

    let dims = DeltaDims {
        key_heads: 1,
        value_heads: 2,
        key_dim: 8,
        value_dim: 8,
    };
    let rows = StateRows::new(
        &ctx,
        &[StateSpan {
            rows: 2,
            from: None,
            to: 0,
            prev_tokens: [None; 2],
        }],
    )
    .unwrap();
    let mut rng = Rng(12345);
    let n = 2 * dims.value_heads * dims.value_dim;
    let x_vec = rng.vec(n, 1.0);
    let mut z_vec = rng.vec(n, 1.0);
    let w_vec: Vec<f32> = rng
        .vec(dims.value_dim, 0.5)
        .into_iter()
        .map(|v| v + 1.0)
        .collect();
    // Place NaN in one gate lane of head 1 on row 0 and head 0 on row 1.
    let bad_a = dims.value_dim + 3;
    let bad_b = dims.value_heads * dims.value_dim + 5;
    z_vec[bad_a] = f32::NAN;
    z_vec[bad_b] = f32::NAN;

    let x = UnifiedTensor::new(&ctx, &x_vec, &[2, dims.value_heads, dims.value_dim]);
    let z = UnifiedTensor::new(&ctx, &z_vec, &[2, dims.value_heads, dims.value_dim]);
    let w = UnifiedTensor::new(&ctx, &w_vec, &[dims.value_dim]);
    let out = UnifiedTensor::zeros(&ctx, &[2, dims.value_heads, dims.value_dim]);
    engine
        .delta_norm(
            &ctx,
            &rows,
            (dims, 4),
            (&x, &z),
            (&w, EPS, GateAct::Sigmoid),
            &out,
        )
        .unwrap();
    let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
    assert!(
        got[bad_a].is_nan(),
        "delta_norm sigmoid swallowed NaN at {bad_a}: got {}",
        got[bad_a]
    );
    assert!(
        got[bad_b].is_nan(),
        "delta_norm sigmoid swallowed NaN at {bad_b}: got {}",
        got[bad_b]
    );
    for (idx, &v) in got.iter().enumerate() {
        if idx != bad_a && idx != bad_b {
            assert!(v.is_finite(), "clean lane {idx} became non-finite: {v}");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn delta_rows_refuse_aliased_read_and_write_buffers() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);

    let dims = DeltaDims {
        key_heads: 1,
        value_heads: 1,
        key_dim: 4,
        value_dim: 4,
    };
    let taps = 4usize;
    let channels = dims.channels();

    // 1. delta_norm: out aliasing x, z, or weight must return Err, while x == z
    //    (both read-only) remains allowed.
    let rows1 = StateRows::new(
        &ctx,
        &[StateSpan {
            rows: 1,
            from: None,
            to: 0,
            prev_tokens: [None; 2],
        }],
    )
    .unwrap();
    let x_norm = UnifiedTensor::zeros(&ctx, &[1, 1, 4]);
    let x_norm_flat = x_norm.reshaped(&[4]);
    let z_norm = UnifiedTensor::zeros(&ctx, &[1, 1, 4]);
    let w_norm = UnifiedTensor::zeros(&ctx, &[4]);
    let out_norm = UnifiedTensor::zeros(&ctx, &[1, 1, 4]);
    for (label, out) in [
        ("x", &x_norm),
        ("x_flat", &x_norm_flat),
        ("z", &z_norm),
        ("weight", &w_norm),
    ] {
        let err = engine
            .delta_norm(
                &ctx,
                &rows1,
                (dims, taps),
                (&x_norm, &z_norm),
                (&w_norm, EPS, GateAct::Silu),
                out,
            )
            .unwrap_err();
        assert!(
            err.contains("alias"),
            "delta_norm {label} alias returned unexpected error: {err}"
        );
    }
    assert!(engine
        .delta_norm(
            &ctx,
            &rows1,
            (dims, taps),
            (&x_norm, &x_norm),
            (&w_norm, EPS, GateAct::Silu),
            &out_norm,
        )
        .is_ok());

    // 2. ple_conv_rows / delta_conv: out or state aliasing any other bound
    //    buffer (x, weight, or each other) must return Err.
    let rows_taps = StateRows::new(
        &ctx,
        &[StateSpan {
            rows: taps,
            from: None,
            to: 0,
            prev_tokens: [None; 2],
        }],
    )
    .unwrap();
    let x_conv = UnifiedTensor::zeros(&ctx, &[taps, channels]);
    let w_conv = UnifiedTensor::zeros(&ctx, &[taps, channels]);
    let state_conv = UnifiedTensor::zeros(&ctx, &[1, taps - 1, channels]);
    for (label, res) in [
        (
            "ple out==x",
            engine.ple_conv_rows(
                &ctx,
                &rows_taps,
                (taps, 1, channels),
                (&x_conv, &w_conv),
                &state_conv,
                &x_conv,
            ),
        ),
        (
            "delta_conv out==x",
            engine.delta_conv(
                &ctx,
                &rows_taps,
                (dims, taps),
                (&x_conv, &w_conv),
                &state_conv,
                &x_conv,
            ),
        ),
        (
            "ple out==weight",
            engine.ple_conv_rows(
                &ctx,
                &rows_taps,
                (taps, 1, channels),
                (&x_conv, &w_conv),
                &state_conv,
                &w_conv,
            ),
        ),
    ] {
        let err = res.unwrap_err();
        assert!(
            err.contains("alias"),
            "{label} returned unexpected error: {err}"
        );
    }
    let rows_span = StateRows::new(
        &ctx,
        &[StateSpan {
            rows: taps - 1,
            from: None,
            to: 0,
            prev_tokens: [None; 2],
        }],
    )
    .unwrap();
    let x_span = UnifiedTensor::zeros(&ctx, &[taps - 1, channels]);
    let out_span = UnifiedTensor::zeros(&ctx, &[taps - 1, channels]);
    for (label, state, out) in [
        ("ple state==x", &x_span, &out_span),
        ("ple out==state", &state_conv, &state_conv),
    ] {
        let err = engine
            .ple_conv_rows(
                &ctx,
                &rows_span,
                (taps, 1, channels),
                (&x_span, &w_conv),
                state,
                out,
            )
            .unwrap_err();
        assert!(
            err.contains("alias"),
            "{label} returned unexpected error: {err}"
        );
    }

    // 3. delta_rule: out aliasing state (same size when rows == places * key_dim)
    //    must return Err before the compute pass.
    let rows_kd = StateRows::new(
        &ctx,
        &[StateSpan {
            rows: dims.key_dim,
            from: None,
            to: 0,
            prev_tokens: [None; 2],
        }],
    )
    .unwrap();
    let qkv = UnifiedTensor::zeros(&ctx, &[dims.key_dim, channels]);
    let ba = UnifiedTensor::zeros(&ctx, &[dims.key_dim, 2 * dims.value_heads]);
    let heads = UnifiedTensor::zeros(&ctx, &[2, dims.value_heads]);
    let rec_state =
        UnifiedTensor::zeros(&ctx, &[1, dims.value_heads, dims.value_dim, dims.key_dim]);
    let err = engine
        .delta_rule(
            &ctx,
            &rows_kd,
            (dims, taps),
            (&qkv, &ba, &heads),
            &rec_state,
            &rec_state,
        )
        .unwrap_err();
    assert!(
        err.contains("alias"),
        "delta_rule out==state returned unexpected error: {err}"
    );
}

/// Heads that forget a few millionths or ten-thousandths of their state with a token, as the
/// released Qwen3.5 and Qwen4 have some: what the decay is off by adds up over the text.
#[test]
#[ignore = "needs a GPU"]
fn a_head_that_forgets_slowly_stays_right_over_a_long_text() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let dims = DeltaDims {
        key_heads: 3,
        value_heads: 3,
        key_dim: 8,
        value_dim: 12,
    };
    let (channels, width, rows) = (dims.channels(), 3 * 12, 2000);
    let mut rng = Rng(5);
    let layer = Layer {
        dims,
        taps: 2,
        // The convolution hands its input on.
        weight: [vec![0.0; channels], vec![1.0; channels]].concat(),
        // e^a is 1.5, 1.4 and 100.5 steps of f32 above 1, so that 1 + e^a is off by half a
        // step, up, down and up, with every token.
        heads: vec![16.0, 16.0, 16.0, -15.536, -15.605, -11.332],
        norm: vec![1.0; 12],
    };
    let mut ba = rng.vec(rows * 6, 0.3);
    // Every token writes little, so that the old values count.
    for row in ba.chunks_mut(6) {
        row[..3].iter_mut().for_each(|b| *b -= 6.0);
        row[3..].fill(0.0);
    }
    let s = Inputs {
        rows,
        qkv: rng.vec(rows * channels, 2.0),
        ba,
        z: vec![30.0; rows * width],
    };
    let want = reference(&layer, &s);
    let tensor = |v: &[f32], shape: &[usize]| UnifiedTensor::new(&ctx, v, shape);
    let span = StateSpan {
        rows,
        from: None,
        to: 0,
        prev_tokens: [None; 2],
    };
    let step = StateRows::new(&ctx, &[span]).unwrap();
    let shape = (dims, 2);
    let (past, state) = (
        UnifiedTensor::zeros(&ctx, &[1, channels]),
        UnifiedTensor::zeros(&ctx, &[1, width * 8]),
    );
    let (qkv, core, out) = (
        UnifiedTensor::empty(&ctx, &[rows, channels]),
        UnifiedTensor::empty(&ctx, &[rows, width]),
        UnifiedTensor::empty(&ctx, &[rows, width]),
    );
    let x = tensor(&s.qkv, &[rows, channels]);
    let weight = tensor(&layer.weight, &[2, channels]);
    let heads = tensor(&layer.heads, &[2, 3]);
    let (ba, z) = (tensor(&s.ba, &[rows, 6]), tensor(&s.z, &[rows, width]));
    engine
        .delta_conv(&ctx, &step, shape, (&x, &weight), &past, &qkv)
        .unwrap();
    engine
        .delta_rule(&ctx, &step, shape, (&qkv, &ba, &heads), &state, &core)
        .unwrap();
    let norm = (&tensor(&layer.norm, &[12]), EPS, GateAct::Silu);
    engine
        .delta_norm(&ctx, &step, shape, (&core, &z), norm, &out)
        .unwrap();
    let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
    for h in 0..3 {
        // The last 100 tokens, which read what the first ones wrote.
        let head = |t: usize| (t * 3 + h) * 12..(t * 3 + h + 1) * 12;
        let (mut off, mut all) = (0.0, 0.0);
        for i in (rows - 100..rows).flat_map(head) {
            off += (f64::from(got[i]) - want[i]).powi(2);
            all += want[i].powi(2);
        }
        let rel = (off / all).sqrt();
        eprintln!("head {h}: off by {rel:.1e}");
        assert!(rel < 2e-5, "head {h} is off by {rel:.1e}");
    }
}
