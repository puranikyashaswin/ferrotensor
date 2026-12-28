//! The kernels of a Gated DeltaNet layer for the rows of many sequences (delta_rows.wgsl)
//! against an f64 reference that runs each sequence from its start. Run it with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_delta_rows -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{
    ComputeEngine, DeltaDims, StateRows, StateSpan, UnifiedTensor, WgpuContext,
};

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
                    .delta_norm(&ctx, &rows, shape, (&core, &z), (&norm, EPS), &out)
                    .unwrap();
            }
            let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
            let mut row = 0;
            for &s in &of {
                for t in at[s]..at[s] + step[s] {
                    let want = &want[s][t * width..(t + 1) * width];
                    for (a, b) in got[row * width..(row + 1) * width].iter().zip(want) {
                        let far = (f64::from(*a) - b).abs();
                        assert!(far < 3e-5, "sequence {s} row {t}: {a} for {b}");
                    }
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
    }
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
