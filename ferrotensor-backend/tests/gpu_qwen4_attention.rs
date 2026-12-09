//! Qwen4 full attention (head size up to 256, partial RoPE, sigmoid output
//! gate, per-head q and k norm, grouped KV heads, f16 cache) against an f64
//! CPU reference. Run it with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_qwen4_attention -- --ignored --test-threads=1
//! ```
//!
//! `FERROTENSOR_QWEN4_TINY_FIXTURE` may name the directory of the tiny Qwen4
//! checkpoint in the layout of the real one (`model.safetensors` with the text
//! tensors under `model.language_model.`); the fixture test then runs
//! the attention weights of its layer 3, and is skipped without it.

#![allow(clippy::unwrap_used, clippy::panic, clippy::too_many_arguments)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;
#[path = "common/st.rs"]
mod st;

use ferrotensor_backend::{
    qwen4_rope_table, ComputeEngine, Qwen4AttnArgs, Qwen4AttnPath, Qwen4AttnShape, UnifiedTensor,
    WgpuContext,
};
use gpu_lock::GpuLock;
use std::sync::OnceLock;

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

fn gpu() -> (GpuLock, &'static Gpu) {
    let lock = gpu_lock::lock();
    static GPU: OnceLock<Gpu> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        Gpu { ctx, engine }
    });
    (lock, gpu)
}

/// A small deterministic generator of values in [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

const THETA: f64 = 10_000_000.0;
const EPS: f32 = 1e-6;

/// The inputs of one sequence of `n` tokens.
struct Inputs {
    qg: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

fn random_inputs(shape: Qwen4AttnShape, n: usize, seed: u64) -> Inputs {
    let mut rng = Rng(seed);
    let (h, kv, d) = (shape.heads, shape.kv_heads, shape.head_dim);
    Inputs {
        qg: rng.vec(n * h * 2 * d, 2.0),
        k: rng.vec(n * kv * d, 2.0),
        v: rng.vec(n * kv * d, 1.0),
        q_norm: rng.vec(d, 0.5),
        k_norm: rng.vec(d, 0.5),
    }
}

fn round_f16(x: f64) -> f64 {
    f64::from(half::f16::from_f64(x).to_f32())
}

/// `x` normed by `rsqrt(mean(x^2) + eps) * (1 + w)`, then rotated on its first
/// `rot` values (rotate_half) by the angles of `pos`, all in f64.
fn norm_rope(x: &[f32], w: &[f32], pos: usize, rot: usize) -> Vec<f64> {
    let d = x.len();
    let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv = 1.0 / (ss / d as f64 + f64::from(EPS)).sqrt();
    let y: Vec<f64> = x
        .iter()
        .zip(w)
        .map(|(&v, &w)| f64::from(v) * inv * (1.0 + f64::from(w)))
        .collect();
    let half = rot / 2;
    let mut out = y.clone();
    for i in 0..half {
        let angle = pos as f64 * THETA.powf(-((2 * i) as f64) / rot as f64);
        let (c, s) = (angle.cos(), angle.sin());
        out[i] = y[i] * c - y[i + half] * s;
        out[i + half] = y[i + half] * c + y[i] * s;
    }
    out
}

/// The attention output of the token rows `rows`, for a sequence of `n`
/// tokens: the key and value caches are f16, as on the device.
fn reference(shape: Qwen4AttnShape, inp: &Inputs, n: usize, rows: &[usize]) -> Vec<Vec<f64>> {
    let Qwen4AttnShape {
        heads,
        kv_heads,
        head_dim: d,
        rot_dim,
    } = shape;
    let group = heads / kv_heads;
    let mut keys = vec![vec![0.0; kv_heads * d]; n];
    let mut vals = vec![vec![0.0; kv_heads * d]; n];
    for t in 0..n {
        for g in 0..kv_heads {
            let at = (t * kv_heads + g) * d;
            let k = norm_rope(&inp.k[at..at + d], &inp.k_norm, t, rot_dim);
            for i in 0..d {
                keys[t][g * d + i] = round_f16(k[i]);
                vals[t][g * d + i] = round_f16(f64::from(inp.v[at + i]));
            }
        }
    }
    let scale = (d as f64).powf(-0.5);
    rows.iter()
        .map(|&t| {
            let mut out = vec![0.0; heads * d];
            for h in 0..heads {
                let g = h / group;
                let base = (t * heads + h) * 2 * d;
                let q = norm_rope(&inp.qg[base..base + d], &inp.q_norm, t, rot_dim);
                let gate = &inp.qg[base + d..base + 2 * d];
                let scores: Vec<f64> = (0..=t)
                    .map(|s| scale * (0..d).map(|i| q[i] * keys[s][g * d + i]).sum::<f64>())
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&s| (s - max).exp()).collect();
                let total: f64 = exps.iter().sum();
                for i in 0..d {
                    let a: f64 = (0..=t).map(|s| exps[s] * vals[s][g * d + i]).sum::<f64>() / total;
                    let sig = 1.0 / (1.0 + (-f64::from(gate[i])).exp());
                    out[h * d + i] = a * sig;
                }
            }
            out
        })
        .collect()
}

/// The device side: caches that persist across calls.
struct Layer {
    shape: Qwen4AttnShape,
    k_cache: UnifiedTensor,
    v_cache: UnifiedTensor,
    q_norm: UnifiedTensor,
    k_norm: UnifiedTensor,
}

impl Layer {
    fn new(g: &Gpu, shape: Qwen4AttnShape, inp: &Inputs, capacity: usize) -> Self {
        let cache = [capacity, shape.kv_heads, shape.head_dim];
        Self {
            shape,
            k_cache: UnifiedTensor::zeros_f16(&g.ctx, &cache),
            v_cache: UnifiedTensor::zeros_f16(&g.ctx, &cache),
            q_norm: UnifiedTensor::new(&g.ctx, &inp.q_norm, &[shape.head_dim]),
            k_norm: UnifiedTensor::new(&g.ctx, &inp.k_norm, &[shape.head_dim]),
        }
    }

    /// Runs tokens `first .. first + n` of `inp` and returns the output rows.
    fn run(
        &self,
        g: &Gpu,
        inp: &Inputs,
        first: usize,
        n: usize,
        path: Qwen4AttnPath,
    ) -> Result<Vec<f32>, String> {
        let Qwen4AttnShape {
            heads,
            kv_heads,
            head_dim: d,
            rot_dim,
        } = self.shape;
        let ctx = &g.ctx;
        let qg = UnifiedTensor::new(
            ctx,
            &inp.qg[first * heads * 2 * d..(first + n) * heads * 2 * d],
            &[n, heads * 2 * d],
        );
        let k = UnifiedTensor::new(
            ctx,
            &inp.k[first * kv_heads * d..(first + n) * kv_heads * d],
            &[n, kv_heads * d],
        );
        let v = UnifiedTensor::new(
            ctx,
            &inp.v[first * kv_heads * d..(first + n) * kv_heads * d],
            &[n, kv_heads * d],
        );
        let rope = UnifiedTensor::new(
            ctx,
            &qwen4_rope_table(THETA, rot_dim, first, n),
            &[n, rot_dim],
        );
        let out = UnifiedTensor::empty(ctx, &[n, heads * d]);
        g.engine.qwen4_attention_with(
            ctx,
            self.shape,
            &Qwen4AttnArgs {
                qg: &qg,
                k: &k,
                v: &v,
                q_norm: &self.q_norm,
                k_norm: &self.k_norm,
                rope: &rope,
                k_cache: &self.k_cache,
                v_cache: &self.v_cache,
                pos0: first,
                out: &out,
                eps: EPS,
            },
            path,
        )?;
        Ok(pollster::block_on(out.to_vec(ctx)).unwrap())
    }
}

fn max_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0, f64::max)
}

/// Largest error of `rows` of a full-sequence output against the reference.
fn check_rows(
    shape: Qwen4AttnShape,
    inp: &Inputs,
    n: usize,
    got: &[f32],
    first: usize,
    rows: &[usize],
) -> f64 {
    let width = shape.heads * shape.head_dim;
    let want = reference(shape, inp, n, rows);
    rows.iter()
        .zip(&want)
        .map(|(&t, w)| max_err(&got[(t - first) * width..(t - first + 1) * width], w))
        .fold(0.0, f64::max)
}

const QWEN4: Qwen4AttnShape = Qwen4AttnShape {
    heads: 16,
    kv_heads: 2,
    head_dim: 256,
    rot_dim: 64,
};

/// The bound on |out - reference|: outputs are weighted means of f16 values
/// of size 1 times a sigmoid, and the device sums in f32.
const TOL: f64 = 2e-4;

#[test]
#[ignore = "needs a GPU"]
fn prefill_matches_the_f64_reference_at_16_by_2_by_256() {
    let (_lock, g) = gpu();
    let n = 24;
    let inp = random_inputs(QWEN4, n, 1);
    let layer = Layer::new(g, QWEN4, &inp, n);
    let got = layer.run(g, &inp, 0, n, Qwen4AttnPath::Plain).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let err = check_rows(QWEN4, &inp, n, &got, 0, &rows);
    eprintln!("prefill 16x2x256, {n} tokens: max error {err:.3e}");
    assert!(err < TOL, "max error {err}");
}

#[test]
#[ignore = "needs a GPU"]
fn one_token_decode_equals_prefill_and_the_reference() {
    let (_lock, g) = gpu();
    let n = 10;
    let inp = random_inputs(QWEN4, n, 2);
    let width = QWEN4.heads * QWEN4.head_dim;
    let prefill = Layer::new(g, QWEN4, &inp, n)
        .run(g, &inp, 0, n, Qwen4AttnPath::Plain)
        .unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let want = reference(QWEN4, &inp, n, &rows);
    for path in [
        Qwen4AttnPath::Split,
        Qwen4AttnPath::Auto,
        Qwen4AttnPath::Plain,
    ] {
        let layer = Layer::new(g, QWEN4, &inp, n);
        let (mut vs_prefill, mut vs_ref) = (0.0f64, 0.0f64);
        for t in 0..n {
            let row = layer.run(g, &inp, t, 1, path).unwrap();
            vs_prefill = vs_prefill.max(max_err(
                &row,
                &prefill[t * width..(t + 1) * width]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
            ));
            vs_ref = vs_ref.max(max_err(&row, &want[t]));
        }
        eprintln!(
            "decode {path:?}, {n} tokens one by one: vs prefill {vs_prefill:.3e}, vs reference {vs_ref:.3e}"
        );
        assert!(vs_ref < TOL, "{path:?}: error vs reference {vs_ref}");
        assert!(vs_prefill < TOL, "{path:?}: error vs prefill {vs_prefill}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn decode_after_a_prefill_reads_the_cache_it_left() {
    let (_lock, g) = gpu();
    let (n, split) = (6, 5);
    let inp = random_inputs(QWEN4, n, 3);
    let layer = Layer::new(g, QWEN4, &inp, n);
    let pre = layer.run(g, &inp, 0, split, Qwen4AttnPath::Auto).unwrap();
    let post = layer.run(g, &inp, split, 1, Qwen4AttnPath::Auto).unwrap();
    let err = check_rows(QWEN4, &inp, n, &pre, 0, &(0..split).collect::<Vec<_>>()).max(check_rows(
        QWEN4,
        &inp,
        n,
        &post,
        split,
        &[split],
    ));
    eprintln!("prefill {split} then decode 1: max error {err:.3e}");
    assert!(err < TOL, "max error {err}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_cache_of_three_chunks_runs_the_partial_reduce() {
    let (_lock, g) = gpu();
    // 300 keys: three chunks of 128 in the split decode kernel.
    let n = 300;
    let inp = random_inputs(QWEN4, n, 4);
    let layer = Layer::new(g, QWEN4, &inp, n);
    let first = n - 1;
    let pre = layer.run(g, &inp, 0, first, Qwen4AttnPath::Plain).unwrap();
    let post = layer.run(g, &inp, first, 1, Qwen4AttnPath::Split).unwrap();
    let e_pre = check_rows(QWEN4, &inp, n, &pre, 0, &[0, 127, 128, 150, first - 1]);
    let e_post = check_rows(QWEN4, &inp, n, &post, first, &[first]);
    // The same last token through the plain path from a fresh cache.
    let plain = Layer::new(g, QWEN4, &inp, n)
        .run(g, &inp, 0, n, Qwen4AttnPath::Plain)
        .unwrap();
    let e_plain = check_rows(QWEN4, &inp, n, &plain, 0, &[first]);
    eprintln!("300 keys: prefill rows {e_pre:.3e}, split decode {e_post:.3e}, plain {e_plain:.3e}");
    assert!(e_pre < TOL && e_post < TOL && e_plain < TOL);
}

#[test]
#[ignore = "needs a GPU"]
fn other_shapes_run_the_same_rule() {
    let (_lock, g) = gpu();
    let shapes = [
        // No grouping, a head size of 64 and half of it rotated.
        Qwen4AttnShape {
            heads: 4,
            kv_heads: 4,
            head_dim: 64,
            rot_dim: 32,
        },
        // A head size of 128 rotated whole, four query heads per KV head.
        Qwen4AttnShape {
            heads: 8,
            kv_heads: 2,
            head_dim: 128,
            rot_dim: 128,
        },
        // Eight per KV head and a head size that is no power of two.
        Qwen4AttnShape {
            heads: 8,
            kv_heads: 1,
            head_dim: 12,
            rot_dim: 4,
        },
    ];
    for (i, shape) in shapes.into_iter().enumerate() {
        let n = 9;
        let inp = random_inputs(shape, n, 10 + i as u64);
        let rows: Vec<usize> = (0..n).collect();
        let got = Layer::new(g, shape, &inp, n)
            .run(g, &inp, 0, n, Qwen4AttnPath::Plain)
            .unwrap();
        let e_plain = check_rows(shape, &inp, n, &got, 0, &rows);
        let layer = Layer::new(g, shape, &inp, n);
        let mut e_dec = 0.0f64;
        for t in 0..n {
            let row = layer.run(g, &inp, t, 1, Qwen4AttnPath::Split).unwrap();
            e_dec = e_dec.max(check_rows(shape, &inp, n, &row, t, &[t]));
        }
        eprintln!("{shape:?}: plain {e_plain:.3e}, decode {e_dec:.3e}");
        assert!(e_plain < TOL && e_dec < TOL, "{shape:?}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_long_prefill_runs_in_blocks_of_query_rows() {
    let (_lock, g) = gpu();
    // Two heads of 8: the scores of 2,100 rows fit one buffer, but a block is
    // at most 2,048 rows, so the call runs two blocks.
    let shape = Qwen4AttnShape {
        heads: 2,
        kv_heads: 1,
        head_dim: 8,
        rot_dim: 4,
    };
    let n = 2100;
    let inp = random_inputs(shape, n, 20);
    let got = Layer::new(g, shape, &inp, n)
        .run(g, &inp, 0, n, Qwen4AttnPath::Plain)
        .unwrap();
    let err = check_rows(
        shape,
        &inp,
        n,
        &got,
        0,
        &[0, 1, 2046, 2047, 2048, 2049, 2099],
    );
    eprintln!("2,100 tokens in two blocks: max error {err:.3e}");
    assert!(err < TOL, "max error {err}");
}

#[test]
#[ignore = "needs a GPU"]
fn the_call_refuses_what_it_cannot_run() {
    let (_lock, g) = gpu();
    let inp = random_inputs(QWEN4, 2, 30);
    let layer = Layer::new(g, QWEN4, &inp, 2);
    // The split decode kernel takes one token.
    assert!(layer.run(g, &inp, 0, 2, Qwen4AttnPath::Split).is_err());
    // A head size above 256.
    let big = Qwen4AttnShape {
        head_dim: 260,
        ..QWEN4
    };
    let inp = random_inputs(big, 1, 31);
    assert!(Layer::new(g, big, &inp, 1)
        .run(g, &inp, 0, 1, Qwen4AttnPath::Auto)
        .is_err());
    // A cache too short for the call.
    let inp = random_inputs(QWEN4, 4, 32);
    assert!(Layer::new(g, QWEN4, &inp, 2)
        .run(g, &inp, 0, 4, Qwen4AttnPath::Auto)
        .is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn the_tiny_fixture_layer_matches_the_reference() {
    let Some(dir) = std::env::var_os("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_QWEN4_TINY_FIXTURE is not set");
        return;
    };
    let st = st::Safetensors::open(&std::path::Path::new(&dir).join("model.safetensors"));
    let shape = Qwen4AttnShape {
        heads: 1,
        kv_heads: 1,
        head_dim: 256,
        rot_dim: 64,
    };
    let hidden = st.shape("model.language_model.layers.3.self_attn.q_proj.weight")[1];
    let proj = |name: &str, x: &[f32]| -> Vec<f32> {
        let w = st.f64s(&format!(
            "model.language_model.layers.3.self_attn.{name}.weight"
        ));
        let rows = w.len() / hidden;
        (0..rows)
            .map(|r| {
                (0..hidden)
                    .map(|c| w[r * hidden + c] * f64::from(x[c]))
                    .sum::<f64>() as f32
            })
            .collect()
    };
    let n = 12;
    let x = Rng(40).vec(n * hidden, 1.0);
    let (mut qg, mut k, mut v) = (vec![], vec![], vec![]);
    for t in 0..n {
        let row = &x[t * hidden..(t + 1) * hidden];
        qg.extend(proj("q_proj", row));
        k.extend(proj("k_proj", row));
        v.extend(proj("v_proj", row));
    }
    let to_f32 = |name: &str| -> Vec<f32> {
        st.f64s(&format!(
            "model.language_model.layers.3.self_attn.{name}.weight"
        ))
        .into_iter()
        .map(|v| v as f32)
        .collect()
    };
    let inp = Inputs {
        qg,
        k,
        v,
        q_norm: to_f32("q_norm"),
        k_norm: to_f32("k_norm"),
    };
    let (_lock, g) = gpu();
    let layer = Layer::new(g, shape, &inp, n);
    let prefill = layer.run(g, &inp, 0, n, Qwen4AttnPath::Plain).unwrap();
    let rows: Vec<usize> = (0..n).collect();
    let e_pre = check_rows(shape, &inp, n, &prefill, 0, &rows);
    let layer = Layer::new(g, shape, &inp, n);
    let mut e_dec = 0.0f64;
    for t in 0..n {
        let row = layer.run(g, &inp, t, 1, Qwen4AttnPath::Split).unwrap();
        e_dec = e_dec.max(check_rows(shape, &inp, n, &row, t, &[t]));
    }
    eprintln!("tiny fixture layer 3: prefill {e_pre:.3e}, decode {e_dec:.3e}");
    assert!(e_pre < TOL && e_dec < TOL);
}
