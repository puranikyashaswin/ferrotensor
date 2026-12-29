//! Gated DeltaNet, hyper-connections and the n-gram layer of Qwen4 against f64
//! CPU references written from the transformers 5.26.0 modeling file, and
//! against a tiny Qwen4 checkpoint run by transformers.
//!
//! The GPU tests are `#[ignore]`d; run them with
//! `cargo test -p ferrotensor-graph --test qwen4_layers -- --ignored --nocapture`.
//! The tiny-checkpoint test also needs `FERROTENSOR_QWEN4_TINY_FIXTURE` to name a directory
//! with `config.json`, `model.safetensors` and one `.npy` file per array of the
//! reference (`tokens`, `hidden_<run>_<n>`, `ngram_rows_<run>_layer1`).

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use ferrotensor_graph::qwen4::{
    ByteSlice, GatedDeltaNet, GatedDeltaNetConfig, GatedDeltaNetWeights, HyperConnection,
    NgramConfig, NgramHasher, NgramPle, NgramPleWeights, NgramRows, ShardedBf16Rows, VecRows,
};
use std::sync::Arc;

// ---------------------------------------------------------------- helpers

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

fn gpu() -> Gpu {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    Gpu { ctx, engine }
}

fn read(gpu: &Gpu, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(&gpu.ctx)).expect("readback")
}

fn row(gpu: &Gpu, data: &[f32]) -> UnifiedTensor {
    UnifiedTensor::new(&gpu.ctx, data, &[1, data.len()])
}

/// A deterministic stream of values in `[-scale, scale]`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((self.0 >> 40) as f32) / (1u64 << 24) as f32;
        (unit * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next(scale)).collect()
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn softplus(x: f64) -> f64 {
    if x > 30.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// `w[out, in] @ x`.
fn matvec(w: &[f32], x: &[f64], out: usize) -> Vec<f64> {
    let inp = x.len();
    (0..out)
        .map(|o| (0..inp).map(|i| f64::from(w[o * inp + i]) * x[i]).sum())
        .collect()
}

/// `Qwen4MoeTextRMSNorm` with a group size: `x * rsqrt(mean(x^2) + eps) * (1 + w)`.
fn group_norm(x: &[f64], w: &[f32], size: usize, eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for (g, chunk) in x.chunks(size).enumerate() {
        let ms = chunk.iter().map(|v| v * v).sum::<f64>() / size as f64;
        let inv = 1.0 / (ms + eps).sqrt();
        for (i, v) in chunk.iter().enumerate() {
            out.push(v * inv * (1.0 + f64::from(w[g * size + i])));
        }
    }
    out
}

/// The largest absolute difference, and the largest absolute value of `want`.
fn max_err(got: &[f32], want: &[f64]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "length");
    let mut err = 0.0f64;
    let mut scale = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output {g}");
        err = err.max((f64::from(*g) - w).abs());
        scale = scale.max(w.abs());
    }
    (err, scale)
}

/// A causal depthwise convolution with SiLU, one token at a time:
/// `out[c] = silu(sum_k w[c][k] * x[t - (taps - 1 - k) * dilation])`.
struct RefConv {
    taps: usize,
    dilation: usize,
    history: Vec<Vec<f64>>,
}

impl RefConv {
    fn new(taps: usize, dilation: usize) -> Self {
        Self {
            taps,
            dilation,
            history: Vec::new(),
        }
    }

    fn step(&mut self, w: &[f32], x: &[f64]) -> Vec<f64> {
        self.history.push(x.to_vec());
        let now = self.history.len() - 1;
        (0..x.len())
            .map(|c| {
                let mut sum = 0.0;
                for k in 0..self.taps {
                    let back = (self.taps - 1 - k) * self.dilation;
                    if back <= now {
                        sum += f64::from(w[c * self.taps + k]) * self.history[now - back][c];
                    }
                }
                silu(sum)
            })
            .collect()
    }
}

// ----------------------------------------------------------- Gated DeltaNet

struct GdnData {
    cfg: GatedDeltaNetConfig,
    qkv: Vec<f32>,
    z: Vec<f32>,
    b: Vec<f32>,
    a: Vec<f32>,
    conv: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
    out: Vec<f32>,
}

impl GdnData {
    fn random(cfg: GatedDeltaNetConfig, rng: &mut Lcg) -> Self {
        let channels = 2 * cfg.key_heads * cfg.key_dim + cfg.value_heads * cfg.value_dim;
        let value_total = cfg.value_heads * cfg.value_dim;
        let s = 1.0 / (cfg.hidden as f32).sqrt();
        Self {
            cfg,
            qkv: rng.vec(channels * cfg.hidden, s),
            z: rng.vec(value_total * cfg.hidden, s),
            b: rng.vec(cfg.value_heads * cfg.hidden, s),
            a: rng.vec(cfg.value_heads * cfg.hidden, s),
            conv: rng.vec(channels * cfg.conv_taps, 0.6),
            a_log: rng.vec(cfg.value_heads, 1.0),
            dt_bias: rng.vec(cfg.value_heads, 1.0),
            norm: rng
                .vec(cfg.value_dim, 1.0)
                .iter()
                .map(|v| 1.0 + v)
                .collect(),
            out: rng.vec(cfg.hidden * value_total, 1.0 / (value_total as f32).sqrt()),
        }
    }

    fn weights(&self) -> GatedDeltaNetWeights<'_> {
        GatedDeltaNetWeights {
            in_proj_qkv: &self.qkv,
            in_proj_z: &self.z,
            in_proj_b: &self.b,
            in_proj_a: &self.a,
            conv1d: &self.conv,
            a_log: &self.a_log,
            dt_bias: &self.dt_bias,
            norm: &self.norm,
            out_proj: &self.out,
        }
    }
}

/// `torch_recurrent_gated_delta_rule` and the layer around it, in f64.
struct RefGdn<'a> {
    d: &'a GdnData,
    conv: RefConv,
    /// `[value_heads][key_dim][value_dim]`.
    state: Vec<Vec<Vec<f64>>>,
}

impl<'a> RefGdn<'a> {
    fn new(d: &'a GdnData) -> Self {
        let c = d.cfg;
        Self {
            d,
            conv: RefConv::new(c.conv_taps, 1),
            state: vec![vec![vec![0.0; c.value_dim]; c.key_dim]; c.value_heads],
        }
    }

    fn step(&mut self, x: &[f64]) -> Vec<f64> {
        let d = self.d;
        let c = d.cfg;
        let channels = 2 * c.key_heads * c.key_dim + c.value_heads * c.value_dim;
        let mixed = matvec(&d.qkv, x, channels);
        let z = matvec(&d.z, x, c.value_heads * c.value_dim);
        let b = matvec(&d.b, x, c.value_heads);
        let a = matvec(&d.a, x, c.value_heads);
        let conv = self.conv.step(&d.conv, &mixed);
        let key_total = c.key_heads * c.key_dim;
        let l2 = |v: &[f64]| -> Vec<f64> {
            let n = (v.iter().map(|t| t * t).sum::<f64>() + 1e-6).sqrt();
            v.iter().map(|t| t / n).collect()
        };
        let ratio = c.value_heads / c.key_heads;
        let mut core = vec![0.0; c.value_heads * c.value_dim];
        for h in 0..c.value_heads {
            let kh = h / ratio;
            let q = l2(&conv[kh * c.key_dim..(kh + 1) * c.key_dim]);
            let k = l2(&conv[key_total + kh * c.key_dim..key_total + (kh + 1) * c.key_dim]);
            let v = &conv[2 * key_total + h * c.value_dim..2 * key_total + (h + 1) * c.value_dim];
            let g = -f64::from(d.a_log[h]).exp() * softplus(a[h] + f64::from(d.dt_bias[h]));
            let decay = g.exp();
            let beta = sigmoid(b[h]);
            let s = &mut self.state[h];
            for row in s.iter_mut() {
                for e in row.iter_mut() {
                    *e *= decay;
                }
            }
            for j in 0..c.value_dim {
                let kv: f64 = (0..c.key_dim).map(|i| s[i][j] * k[i]).sum();
                let delta = (v[j] - kv) * beta;
                for i in 0..c.key_dim {
                    s[i][j] += k[i] * delta;
                }
            }
            let scale = 1.0 / (c.key_dim as f64).sqrt();
            for j in 0..c.value_dim {
                core[h * c.value_dim + j] = (0..c.key_dim).map(|i| s[i][j] * q[i] * scale).sum();
            }
        }
        // RMSNormGated with a sigmoid gate: w * norm(x) * sigmoid(z).
        let mut gated = vec![0.0; core.len()];
        for h in 0..c.value_heads {
            let chunk = &core[h * c.value_dim..(h + 1) * c.value_dim];
            let ms = chunk.iter().map(|v| v * v).sum::<f64>() / c.value_dim as f64;
            let inv = 1.0 / (ms + f64::from(c.eps)).sqrt();
            for j in 0..c.value_dim {
                gated[h * c.value_dim + j] =
                    f64::from(d.norm[j]) * chunk[j] * inv * sigmoid(z[h * c.value_dim + j]);
            }
        }
        matvec(&d.out, &gated, c.hidden)
    }
}

fn run_gdn_case(cfg: GatedDeltaNetConfig, tokens: usize, seed: u64) -> f64 {
    let g = gpu();
    let mut rng = Lcg(seed);
    let data = GdnData::random(cfg, &mut rng);
    let layer = GatedDeltaNet::new(&g.ctx, cfg, data.weights(), false).expect("layer");
    let mut reference = RefGdn::new(&data);
    let mut worst = 0.0f64;
    for t in 0..tokens {
        let x = rng.vec(cfg.hidden, 1.5);
        let got = layer.step(&g.ctx, &g.engine, &row(&g, &x)).expect("step");
        let want = reference.step(&f64s(&x));
        let (err, scale) = max_err(&read(&g, &got), &want);
        assert!(
            err <= 2e-4 * scale.max(1.0),
            "token {t}: max error {err:e} against output scale {scale:e}"
        );
        worst = worst.max(err / scale.max(1e-12));
    }
    // A reset must give the first token's output again.
    layer.reset(&g.ctx);
    let mut fresh = RefGdn::new(&data);
    let x = rng.vec(cfg.hidden, 1.5);
    let got = layer.step(&g.ctx, &g.engine, &row(&g, &x)).expect("step");
    let (err, scale) = max_err(&read(&g, &got), &fresh.step(&f64s(&x)));
    assert!(err <= 2e-4 * scale.max(1.0), "after reset: {err:e}");
    worst
}

#[test]
#[ignore = "needs a GPU"]
fn gated_delta_net_matches_the_f64_recurrence_over_16_tokens() {
    let small = GatedDeltaNetConfig {
        hidden: 12,
        key_heads: 2,
        value_heads: 4,
        key_dim: 8,
        value_dim: 6,
        conv_taps: 4,
        eps: 1e-6,
    };
    let worst = run_gdn_case(small, 16, 7);
    eprintln!("gated delta net, small: worst relative error over 16 tokens {worst:e}");
    // Head widths of 128 take several passes over the state in the kernel.
    let wide = GatedDeltaNetConfig {
        hidden: 64,
        key_heads: 2,
        value_heads: 4,
        key_dim: 128,
        value_dim: 128,
        conv_taps: 4,
        eps: 1e-6,
    };
    let worst = run_gdn_case(wide, 16, 11);
    eprintln!("gated delta net, 128-wide heads: worst relative error over 16 tokens {worst:e}");
}

/// The sizes of Qwen4-35B-A3B with f16 weights, which an Apple GPU runs through
/// the fused kernel and other devices through the separate ones.
#[test]
#[ignore = "needs a GPU"]
fn gated_delta_net_at_the_35b_sizes_matches_f64_alone_and_in_chunks() {
    let cfg = GatedDeltaNetConfig {
        hidden: 2048,
        key_heads: 16,
        value_heads: 32,
        key_dim: 128,
        value_dim: 128,
        conv_taps: 4,
        eps: 1e-6,
    };
    let g = gpu();
    let mut rng = Lcg(13);
    let mut data = GdnData::random(cfg, &mut rng);
    for w in [
        &mut data.qkv,
        &mut data.z,
        &mut data.b,
        &mut data.a,
        &mut data.out,
    ] {
        for v in w.iter_mut() {
            *v = half::f16::from_f32(*v).to_f32();
        }
    }
    let layer = GatedDeltaNet::new(&g.ctx, cfg, data.weights(), true).expect("layer");
    let mut reference = RefGdn::new(&data);
    // Steps past one fold of the list, then a short call, chunks that need the
    // updates in the matrices, and steps between them. The f16 product for
    // several rows sums in f16, and its error stays in the state, so the limit
    // is wider from the first such call on; the separate kernels need it too.
    let mut worst = [0.0f64; 2];
    let calls = [1; 12].into_iter().chain([3, 1, 12, 1, 1, 9, 1]);
    for (call, rows) in calls.enumerate() {
        let x = rng.vec(rows * cfg.hidden, 1.5);
        let input = UnifiedTensor::new(&g.ctx, &x, &[rows, cfg.hidden]);
        let got = layer.step(&g.ctx, &g.engine, &input).expect("step");
        let got = read(&g, &got);
        for (x, got) in x.chunks(cfg.hidden).zip(got.chunks(cfg.hidden)) {
            let (err, scale) = max_err(got, &reference.step(&f64s(x)));
            let worst = &mut worst[usize::from(call >= 12)];
            *worst = worst.max(err / scale);
        }
    }
    let [steps, chunks] = worst;
    eprintln!("gated delta net at the 35B sizes: steps {steps:e}, with chunks {chunks:e}");
    assert!(steps < 1e-5 && chunks < 2e-3, "{steps:e} {chunks:e}");
}

// -------------------------------------------------------- hyper-connections

struct HcData {
    hidden: usize,
    streams: usize,
    lowrank: usize,
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
}

impl HcData {
    fn random(hidden: usize, streams: usize, lowrank: usize, rng: &mut Lcg) -> Self {
        let total = hidden * streams;
        let s = 1.0 / (total as f32).sqrt();
        Self {
            hidden,
            streams,
            lowrank,
            norm: rng.vec(total, 0.5),
            down: rng.vec(lowrank * total, 3.0 * s),
            up: rng.vec(total * lowrank, 1.0),
            inject: rng.vec(streams * total, 3.0 * s),
        }
    }

    /// `(mixed, injection weights)` as `Qwen4MoeTextGatedResidual` computes them.
    fn reference(&self, x: &[f64], combine: bool) -> (Vec<f64>, Vec<f64>) {
        let n = self.streams as f64;
        let normed = group_norm(x, &self.norm, self.hidden, 1e-6);
        let low: Vec<f64> = matvec(&self.down, &normed, self.lowrank)
            .iter()
            .map(|v| silu(v / n))
            .collect();
        let up: Vec<f64> = matvec(&self.up, &low, self.hidden * self.streams)
            .iter()
            .map(|v| sigmoid(*v))
            .collect();
        let mixed = (0..self.hidden)
            .map(|i| {
                (0..self.streams)
                    .map(|g| up[g * self.hidden + i] * normed[g * self.hidden + i])
                    .sum::<f64>()
                    / n
            })
            .collect();
        let inj = if combine {
            matvec(&self.inject, &normed, self.streams)
                .iter()
                .map(|v| 2.0 * sigmoid(v / n))
                .collect()
        } else {
            Vec::new()
        };
        (mixed, inj)
    }
}

#[test]
#[ignore = "needs a GPU"]
fn hyper_connection_at_4_bits_matches_the_f64_reference_of_the_decoded_weights() {
    use ferrotensor_backend::q4::{dequantize, quantize_rows, Q4Group};
    let g = gpu();
    let mut rng = Lcg(5);
    // down is [16, 96] (group 32) and up is [96, 16] (group 16), as the
    // runtime picks the largest group that divides a row.
    let mut d = HcData::random(24, 4, 16, &mut rng);
    let total = d.hidden * d.streams;
    let (down_in, up_in) = (d.down.clone(), d.up.clone());
    let layer = HyperConnection::new(
        &g.ctx,
        (d.hidden, d.streams, d.lowrank),
        1e-6,
        &d.norm,
        &down_in,
        &up_in,
        Some(&d.inject),
        (false, true),
    )
    .expect("hyper-connection");
    // The host decode of the same 4-bit values: dequantize gives [in, out].
    let decode = |w: &[f32], out: usize, inp: usize, group: usize| -> Vec<f32> {
        let group = Q4Group::new(group).expect("group");
        let words = quantize_rows(w, out, inp, group).expect("quantize");
        let t = dequantize(&words, inp, out, group);
        (0..out * inp)
            .map(|i| t[(i % inp) * out + i / inp])
            .collect()
    };
    d.down = decode(&down_in, d.lowrank, total, 32);
    d.up = decode(&up_in, total, d.lowrank, 16);
    let x = rng.vec(total, 2.0);
    let mixed = layer.mix(&g.ctx, &g.engine, &row(&g, &x)).expect("mix");
    let (want, _) = d.reference(&f64s(&x), true);
    let (err, scale) = max_err(&read(&g, &mixed.block_input), &want);
    assert!(
        err <= 1e-4 * scale.max(1.0),
        "4-bit mix error {err:e} of {scale:e}"
    );
}

/// The sizes of Qwen4-35B-A3B at 4 bits with an f16 injection matrix.
#[test]
#[ignore = "needs a GPU"]
fn hyper_connection_at_the_35b_sizes_matches_f64_alone_and_in_rows() {
    use ferrotensor_backend::q4::{dequantize, quantize_rows, Q4Group};
    let g = gpu();
    let mut rng = Lcg(17);
    let mut d = HcData::random(2048, 4, 256, &mut rng);
    let total = d.hidden * d.streams;
    for v in &mut d.inject {
        *v = half::f16::from_f32(*v).to_f32();
    }
    let layer = HyperConnection::new(
        &g.ctx,
        (d.hidden, d.streams, d.lowrank),
        1e-6,
        &d.norm,
        &d.down,
        &d.up,
        Some(&d.inject),
        (true, true),
    )
    .expect("hyper-connection");
    let decode = |w: &[f32], out: usize, inp: usize| -> Vec<f32> {
        let words = quantize_rows(w, out, inp, Q4Group::DEFAULT).expect("quantize");
        let t = dequantize(&words, inp, out, Q4Group::DEFAULT);
        (0..out * inp)
            .map(|i| t[(i % inp) * out + i / inp])
            .collect()
    };
    d.down = decode(&d.down, d.lowrank, total);
    d.up = decode(&d.up, total, d.lowrank);
    let (rows, hidden) = (3, d.hidden);
    let x = rng.vec(rows * total, 2.0);
    let block = rng.vec(rows * hidden, 2.0);
    let run = |r: usize, n: usize| {
        let x = UnifiedTensor::new(&g.ctx, &x[r * total..][..n * total], &[n, total]);
        let b = UnifiedTensor::new(&g.ctx, &block[r * hidden..][..n * hidden], &[n, hidden]);
        let mixed = layer.mix(&g.ctx, &g.engine, &x).expect("mix");
        let out = layer
            .combine(&g.ctx, &g.engine, &x, &b, &mixed)
            .expect("combine");
        (read(&g, &mixed.block_input), read(&g, &out))
    };
    let together = run(0, rows);
    let mut worst = 0.0f64;
    for r in 0..rows {
        let x64 = f64s(&x[r * total..][..total]);
        let (want_mixed, inj) = d.reference(&x64, true);
        let want_out: Vec<f64> = (0..total)
            .map(|i| x64[i] + inj[i / hidden] * f64::from(block[r * hidden + i % hidden]))
            .collect();
        let (mixed, out) = run(r, 1);
        for (got, want) in [
            (&mixed[..], &want_mixed),
            (&together.0[r * hidden..][..hidden], &want_mixed),
            (&out[..], &want_out),
            (&together.1[r * total..][..total], &want_out),
        ] {
            let (err, scale) = max_err(got, want);
            worst = worst.max(err / scale);
        }
    }
    eprintln!("hyper-connection at the 35B sizes: worst relative error {worst:e}");
    assert!(worst < 1e-4, "{worst:e}");
}

#[test]
#[ignore = "needs a GPU"]
fn hyper_connection_matches_the_f64_reference() {
    let g = gpu();
    let mut rng = Lcg(3);
    let d = HcData::random(24, 4, 8, &mut rng);
    let layer = HyperConnection::new(
        &g.ctx,
        (d.hidden, d.streams, d.lowrank),
        1e-6,
        &d.norm,
        &d.down,
        &d.up,
        Some(&d.inject),
        (false, false),
    )
    .expect("hyper-connection");
    let x = rng.vec(d.hidden * d.streams, 2.0);
    let block_out = rng.vec(d.hidden, 1.0);
    let mixed = layer.mix(&g.ctx, &g.engine, &row(&g, &x)).expect("mix");
    let (want_mixed, inj) = d.reference(&f64s(&x), true);
    let (err_mix, scale_mix) = max_err(&read(&g, &mixed.block_input), &want_mixed);
    assert!(
        err_mix <= 1e-5 * scale_mix.max(1.0),
        "mix error {err_mix:e}"
    );

    let out = layer
        .combine(
            &g.ctx,
            &g.engine,
            &row(&g, &x),
            &row(&g, &block_out),
            &mixed,
        )
        .expect("combine");
    let mut want = Vec::new();
    for gi in 0..d.streams {
        for i in 0..d.hidden {
            want.push(f64::from(x[gi * d.hidden + i]) + inj[gi] * f64::from(block_out[i]));
        }
    }
    let (err, scale) = max_err(&read(&g, &out), &want);
    assert!(err <= 1e-5 * scale.max(1.0), "combine error {err:e}");
    eprintln!("hyper-connection: mix error {err_mix:e} of {scale_mix:e}, combine error {err:e} of {scale:e}");

    // The final mixer has no combine.
    let last = HyperConnection::new(
        &g.ctx,
        (d.hidden, d.streams, d.lowrank),
        1e-6,
        &d.norm,
        &d.down,
        &d.up,
        None,
        (false, false),
    )
    .expect("mixer");
    let mixed = last.mix(&g.ctx, &g.engine, &row(&g, &x)).expect("mix");
    let (want_mixed, _) = d.reference(&f64s(&x), false);
    let (err, scale) = max_err(&read(&g, &mixed.block_input), &want_mixed);
    assert!(err <= 1e-5 * scale.max(1.0), "final mixer error {err:e}");
    assert!(last
        .combine(
            &g.ctx,
            &g.engine,
            &row(&g, &x),
            &row(&g, &block_out),
            &mixed
        )
        .is_err());
}

// ------------------------------------------------------------ n-gram layer

/// The config of the tiny checkpoint's n-gram layer.
fn tiny_ngram_config() -> NgramConfig {
    NgramConfig {
        vocab: 256,
        ngram_size: 3,
        heads_per_ngram: 8,
        seed: 1234,
        eos: 1,
        ple_index: 0,
        vocab_base: 64,
        vocab_divisor: 512,
        embed_dim: 32,
        hidden: 128,
        streams: 4,
        conv_taps: 4,
        eps: 1e-6,
    }
}

/// Row ids that transformers 5.26.0 computed for the first ten tokens of the
/// first sequence of the tiny reference (`ngram_rows_0_layer1`). The token 1
/// is the EOS token, which ends a segment at position 6.
const TINY_TOKENS: [u32; 10] = [101, 208, 241, 191, 232, 120, 1, 75, 10, 230];
#[rustfmt::skip]
const TINY_ROWS: [[usize; 16]; 10] = [
    [0, 93, 165, 246, 329, 389, 484, 653, 660, 796, 948, 1077, 1125, 1331, 1485, 1607],
    [53, 93, 139, 289, 353, 447, 466, 618, 728, 799, 949, 1076, 1168, 1295, 1399, 1546],
    [26, 81, 174, 214, 333, 443, 463, 595, 720, 835, 911, 1033, 1203, 1244, 1436, 1501],
    [12, 89, 152, 264, 298, 449, 526, 608, 681, 775, 964, 1030, 1119, 1293, 1368, 1574],
    [60, 102, 150, 219, 336, 425, 549, 633, 681, 816, 872, 1030, 1112, 1255, 1392, 1606],
    [61, 95, 190, 243, 329, 375, 539, 562, 743, 798, 978, 1029, 1136, 1251, 1354, 1515],
    [27, 121, 174, 228, 290, 444, 472, 584, 703, 772, 949, 1014, 1165, 1289, 1447, 1510],
    [33, 81, 150, 244, 337, 414, 513, 603, 672, 805, 961, 979, 1153, 1319, 1436, 1598],
    [18, 114, 169, 283, 356, 373, 503, 644, 735, 790, 888, 1065, 1097, 1247, 1431, 1574],
    [37, 104, 157, 285, 305, 437, 505, 633, 694, 800, 885, 998, 1112, 1332, 1459, 1516],
];

#[test]
fn ngram_hasher_has_the_constants_and_ids_of_the_reference() {
    let mut h = NgramHasher::new(&tiny_ngram_config()).expect("hasher");
    assert_eq!(
        h.multipliers(),
        &[
            4_295_158_889_762_567_i64,
            35_454_616_657_218_897,
            19_285_316_470_915_801
        ]
    );
    assert_eq!(h.head_vocab_sizes()[..4], [67, 71, 73, 79]);
    assert_eq!(h.head_offsets()[..4], [0, 67, 138, 211]);
    assert_eq!(h.padded_rows(), 2048);
    for (t, token) in TINY_TOKENS.iter().enumerate() {
        assert_eq!(h.next_ids(*token), TINY_ROWS[t].to_vec(), "token {t}");
    }
    // After a reset the history is EOS again, so the first token repeats.
    h.reset();
    assert_eq!(h.next_ids(TINY_TOKENS[0]), TINY_ROWS[0].to_vec());
}

/// A reference for [`NgramPle`] in f64, given its rows.
struct PleData {
    cfg: NgramConfig,
    key_proj: Vec<f32>,
    value_proj: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

impl PleData {
    fn random(cfg: &NgramConfig, rng: &mut Lcg) -> Self {
        let total = cfg.hidden * cfg.streams;
        Self {
            cfg: cfg.clone(),
            key_proj: rng.vec(total * cfg.embed_dim, 0.5),
            value_proj: rng.vec(cfg.hidden * cfg.embed_dim, 0.5),
            norm_key: rng.vec(total, 0.5),
            norm_query: rng.vec(total, 0.5),
            norm_conv: rng.vec(total, 0.5),
            conv: rng.vec(total * cfg.conv_taps, 0.6),
        }
    }

    fn weights(&self) -> NgramPleWeights<'_> {
        NgramPleWeights {
            key_proj: &self.key_proj,
            value_proj: &self.value_proj,
            norm_key: &self.norm_key,
            norm_query: &self.norm_query,
            norm_conv: &self.norm_conv,
            conv1d: &self.conv,
        }
    }
}

struct RefPle<'a> {
    d: &'a PleData,
    conv: RefConv,
}

impl<'a> RefPle<'a> {
    fn new(d: &'a PleData) -> Self {
        Self {
            d,
            conv: RefConv::new(d.cfg.conv_taps, d.cfg.ngram_size),
        }
    }

    /// `Qwen4MoeTextPLELayer.forward` for one token; returns `hidden + output`.
    fn step(&mut self, hidden: &[f64], embedding: &[f64]) -> Vec<f64> {
        let c = &self.d.cfg;
        let total = c.hidden * c.streams;
        let key_normed = group_norm(
            &matvec(&self.d.key_proj, embedding, total),
            &self.d.norm_key,
            c.hidden,
            f64::from(c.eps),
        );
        let value = matvec(&self.d.value_proj, embedding, c.hidden);
        let query_normed = group_norm(hidden, &self.d.norm_query, c.hidden, f64::from(c.eps));
        let mut gated = Vec::with_capacity(total);
        for g in 0..c.streams {
            let dot: f64 = (0..c.hidden)
                .map(|i| key_normed[g * c.hidden + i] * query_normed[g * c.hidden + i])
                .sum::<f64>()
                / (c.hidden as f64).sqrt();
            let signed = dot.abs().max(1e-6).sqrt() * dot.signum();
            for v in &value {
                gated.push(sigmoid(signed) * v);
            }
        }
        let normed = group_norm(&gated, &self.d.norm_conv, c.hidden, f64::from(c.eps));
        let conv = self.conv.step(&self.d.conv, &normed);
        (0..total).map(|i| hidden[i] + gated[i] + conv[i]).collect()
    }
}

#[test]
#[ignore = "needs a GPU"]
fn ngram_layer_matches_the_f64_reference() {
    let g = gpu();
    let mut cfg = tiny_ngram_config();
    cfg.hidden = 16;
    let mut rng = Lcg(5);
    let data = PleData::random(&cfg, &mut rng);
    let hasher = NgramHasher::new(&cfg).expect("hasher");
    let dim = cfg.row_dim();
    let table = rng.vec(hasher.padded_rows() * dim, 1.0);
    let mut layer = NgramPle::new(
        &g.ctx,
        cfg.clone(),
        data.weights(),
        Box::new(VecRows::new(table.clone(), dim).expect("rows")),
        false,
    )
    .expect("layer");
    let mut reference = RefPle::new(&data);
    let mut ref_hasher = NgramHasher::new(&cfg).expect("hasher");
    // A token stream with EOS inside it and a repeated token.
    let tokens = [5u32, 9, 9, 200, 1, 77, 5, 9, 9, 1, 1, 33, 250, 0, 9, 5];
    let mut worst = 0.0f64;
    for (t, token) in tokens.iter().enumerate() {
        let hidden = rng.vec(cfg.hidden * cfg.streams, 1.0);
        // Rows read ahead for the right token, for another one, or not at all
        // must make no difference; nor must rows for more than one token.
        match t % 6 {
            0 => layer.prepare(&[*token]).expect("prepare"),
            1 => layer.prepare(&[*token ^ 3]).expect("prepare"),
            3 => layer
                .prepare(&[*token, tokens[(t + 1) % tokens.len()], *token])
                .expect("prepare"),
            _ => {}
        }
        let got = layer
            .apply(&g.ctx, &g.engine, &row(&g, &hidden), &[*token])
            .expect("apply");
        let embedding: Vec<f64> = ref_hasher
            .next_ids(*token)
            .iter()
            .flat_map(|id| f64s(&table[id * dim..(id + 1) * dim]))
            .collect();
        let want = reference.step(&f64s(&hidden), &embedding);
        let (err, scale) = max_err(&read(&g, &got), &want);
        assert!(
            err <= 1e-4 * scale.max(1.0),
            "token {t}: max error {err:e} of {scale:e}"
        );
        worst = worst.max(err / scale);
    }
    eprintln!("n-gram layer: worst relative error over 16 tokens {worst:e}");
}

// ------------------------------------------------- the tiny Qwen4 checkpoint

struct Npy {
    shape: Vec<usize>,
    data: Vec<f64>,
}

/// Reads a version 1 or 2 `.npy` file of f32, i32, i64 or u8 values.
fn read_npy(path: &std::path::Path) -> Npy {
    let bytes = std::fs::read(path).expect("npy file");
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let (header_len, start) = if bytes[6] == 1 {
        (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[start..start + header_len]).expect("header");
    let descr = header
        .split("'descr': '")
        .nth(1)
        .and_then(|s| s.split('\'').next())
        .expect("descr");
    assert!(!header.contains("'fortran_order': True"));
    let shape_text = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .expect("shape");
    let shape: Vec<usize> = shape_text
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let body = &bytes[start + header_len..];
    let data: Vec<f64> = match descr {
        "<f4" => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        "<i4" => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(i32::from_le_bytes(*b)))
            .collect(),
        "<i8" => body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect(),
        "|u1" => body.iter().map(|&b| f64::from(b)).collect(),
        other => panic!("unsupported npy type {other}"),
    };
    assert_eq!(data.len(), shape.iter().product::<usize>());
    Npy { shape, data }
}

struct Checkpoint {
    bytes: Arc<Vec<u8>>,
}

/// The name in the checkpoint of the tensor the runtime calls `name`: the
/// real checkpoint keeps the text model under `model.language_model.`.
fn checkpoint_name(name: &str) -> String {
    match name.strip_prefix("model.") {
        Some(rest) => format!("model.language_model.{rest}"),
        None => name.to_string(),
    }
}

impl Checkpoint {
    fn tensors(&self) -> safetensors::SafeTensors<'_> {
        safetensors::SafeTensors::deserialize(&self.bytes).expect("safetensors")
    }

    /// A tensor as f32 (the checkpoint stores bf16).
    fn f32(&self, name: &str) -> Vec<f32> {
        let name = checkpoint_name(name);
        let tensors = self.tensors();
        let view = tensors
            .tensor(&name)
            .unwrap_or_else(|_| panic!("tensor {name}"));
        assert_eq!(view.dtype(), safetensors::Dtype::BF16, "{name}");
        view.data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect()
    }
}

/// `y = moe(x)` for one token on the host: softmax router, top 2 renormalised,
/// SwiGLU experts, and the gated shared expert.
fn host_moe(ckpt: &Checkpoint, layer: usize, x: &[f64], cfg: &serde_json::Value) -> Vec<f64> {
    let hidden = x.len();
    let experts = cfg["num_experts"].as_u64().unwrap() as usize;
    let top_k = cfg["num_experts_per_tok"].as_u64().unwrap() as usize;
    let inter = cfg["moe_intermediate_size"].as_u64().unwrap() as usize;
    let shared_inter = cfg["shared_expert_intermediate_size"].as_u64().unwrap() as usize;
    let p = format!("model.layers.{layer}.mlp");
    let logits = matvec(&ckpt.f32(&format!("{p}.gate.weight")), x, experts);
    let max = logits.iter().cloned().fold(f64::MIN, f64::max);
    let exp: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    let probs: Vec<f64> = exp.iter().map(|e| e / sum).collect();
    let mut order: Vec<usize> = (0..experts).collect();
    order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap());
    let chosen = &order[..top_k];
    let norm: f64 = chosen.iter().map(|&e| probs[e]).sum();
    let swiglu = |gate: &[f32], up: &[f32], down: &[f32], inter: usize| -> Vec<f64> {
        let gate = matvec(gate, x, inter);
        let up = matvec(up, x, inter);
        let act: Vec<f64> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        matvec(down, &act, hidden)
    };
    let mlp = |prefix: &str, inter: usize| -> Vec<f64> {
        swiglu(
            &ckpt.f32(&format!("{prefix}.gate_proj.weight")),
            &ckpt.f32(&format!("{prefix}.up_proj.weight")),
            &ckpt.f32(&format!("{prefix}.down_proj.weight")),
            inter,
        )
    };
    // The experts are two fused tensors per layer: `gate_up_proj` holds the
    // gate rows, then the up rows, of every expert; `down_proj` the rest.
    let gate_up = ckpt.f32(&format!("{p}.experts.gate_up_proj"));
    let down = ckpt.f32(&format!("{p}.experts.down_proj"));
    let mut out = vec![0.0; hidden];
    for &e in chosen {
        let fused = &gate_up[e * 2 * inter * hidden..][..2 * inter * hidden];
        let y = swiglu(
            &fused[..inter * hidden],
            &fused[inter * hidden..],
            &down[e * hidden * inter..][..hidden * inter],
            inter,
        );
        for (o, v) in out.iter_mut().zip(&y) {
            *o += probs[e] / norm * v;
        }
    }
    let shared = mlp(&format!("{p}.shared_expert"), shared_inter);
    let gate = sigmoid(matvec(&ckpt.f32(&format!("{p}.shared_expert_gate.weight")), x, 1)[0]);
    for (o, v) in out.iter_mut().zip(&shared) {
        *o += gate * v;
    }
    out
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn tiny_qwen4_layers_match_transformers() {
    let required = matches!(
        std::env::var("FERROTENSOR_CI_QWEN4_SUITE").as_deref(),
        Ok("parity" | "fast")
    );
    let dir = match std::env::var("FERROTENSOR_QWEN4_TINY_FIXTURE") {
        Ok(val) => {
            assert!(
                !val.trim().is_empty() && std::path::Path::new(val.trim()).exists(),
                "FERROTENSOR_QWEN4_TINY_FIXTURE points to missing path {val}"
            );
            val
        }
        Err(_) if required => {
            panic!("CI requires FERROTENSOR_QWEN4_TINY_FIXTURE to be set, but it is missing")
        }
        Err(_) => {
            eprintln!("skipping: set FERROTENSOR_QWEN4_TINY_FIXTURE to the tiny fixture directory");
            return;
        }
    };
    let dir = std::path::PathBuf::from(dir);
    let g = gpu();
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config"))
            .expect("config json");
    // The real config nests the text model under `text_config`.
    let cfg = cfg["text_config"].clone();
    let num = |k: &str| cfg[k].as_u64().unwrap() as usize;
    let (hidden, streams, lowrank) = (num("hidden_size"), num("hc_count"), num("hc_lowrank"));
    let eps = cfg["rms_norm_eps"].as_f64().unwrap() as f32;
    let ckpt = Checkpoint {
        bytes: Arc::new(std::fs::read(dir.join("model.safetensors")).expect("checkpoint")),
    };

    // The n-gram table: 128 shards of 16 rows, read in place from the file.
    let ngram_config = NgramConfig {
        vocab: num("vocab_size"),
        ngram_size: num("ngram_size"),
        heads_per_ngram: num("heads_per_ngram"),
        seed: cfg["seed"].as_u64().unwrap(),
        eos: cfg["eos_token_id"].as_u64().unwrap() as u32,
        ple_index: 0,
        vocab_base: num("ngram_vocab_size_base"),
        vocab_divisor: num("make_ngram_vocab_size_divisible_by"),
        embed_dim: num("ple_embed_dim"),
        hidden,
        streams,
        conv_taps: num("ple_conv_kernel_size"),
        eps,
    };
    let ngram_config_for_ids = ngram_config.clone();
    let shard_count = num("split_ngram_parts");
    let row_dim = ngram_config.row_dim();
    let base = ckpt.bytes.as_ptr() as usize;
    let shards: Vec<_> = {
        let tensors = ckpt.tensors();
        (0..shard_count)
            .map(|s| {
                let name = checkpoint_name(&format!(
                    "model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                ));
                let data = tensors.tensor(&name).expect("shard").data();
                let start = data.as_ptr() as usize - base;
                ByteSlice::new(ckpt.bytes.clone(), start..start + data.len()).expect("slice")
            })
            .collect()
    };
    let rows_per_shard = ckpt
        .tensors()
        .tensor(&checkpoint_name(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        ))
        .expect("shard")
        .shape()[0];
    let table = ShardedBf16Rows::new(shards, rows_per_shard, row_dim).expect("table");
    assert_eq!(table.rows(), 2048);

    // Per layer: the n-gram layer (layer 1 only), the layers' weights and a
    // GDN layer with its own state.
    let layer_count = 3;
    let mut gdns = Vec::new();
    let mut attn_hc = Vec::new();
    let mut mlp_hc = Vec::new();
    for l in 0..layer_count {
        let p = format!("model.layers.{l}");
        let w = |n: &str| ckpt.f32(&format!("{p}.{n}"));
        let gdn_cfg = GatedDeltaNetConfig {
            hidden,
            key_heads: num("linear_num_key_heads"),
            value_heads: num("linear_num_value_heads"),
            key_dim: num("linear_key_head_dim"),
            value_dim: num("linear_value_head_dim"),
            conv_taps: num("linear_conv_kernel_dim"),
            eps,
        };
        let (qkv, z, b, a, conv, a_log, dt_bias, norm, out) = (
            w("linear_attn.in_proj_qkv.weight"),
            w("linear_attn.in_proj_z.weight"),
            w("linear_attn.in_proj_b.weight"),
            w("linear_attn.in_proj_a.weight"),
            w("linear_attn.conv1d.weight"),
            w("linear_attn.A_log"),
            w("linear_attn.dt_bias"),
            w("linear_attn.norm.weight"),
            w("linear_attn.out_proj.weight"),
        );
        gdns.push(
            GatedDeltaNet::new(
                &g.ctx,
                gdn_cfg,
                GatedDeltaNetWeights {
                    in_proj_qkv: &qkv,
                    in_proj_z: &z,
                    in_proj_b: &b,
                    in_proj_a: &a,
                    conv1d: &conv,
                    a_log: &a_log,
                    dt_bias: &dt_bias,
                    norm: &norm,
                    out_proj: &out,
                },
                false,
            )
            .expect("gdn"),
        );
        for (name, list) in [
            ("attn_hyper_connection", &mut attn_hc),
            ("mlp_hyper_connection", &mut mlp_hc),
        ] {
            let (norm, down, up, inject) = (
                w(&format!("{name}.hc_norm.weight")),
                w(&format!("{name}.input_mix_weight_down.weight")),
                w(&format!("{name}.input_mix_weight_up.weight")),
                w(&format!("{name}.block_inject_weight.weight")),
            );
            list.push(
                HyperConnection::new(
                    &g.ctx,
                    (hidden, streams, lowrank),
                    eps,
                    &norm,
                    &down,
                    &up,
                    Some(&inject),
                    (false, false),
                )
                .expect("hc"),
            );
        }
    }
    let ple_w = |n: &str| ckpt.f32(&format!("model.layers.1.ple.{n}"));
    let (key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d) = (
        ple_w("key_proj.weight"),
        ple_w("value_proj.weight"),
        ple_w("norm_key.weight"),
        ple_w("norm_query.weight"),
        ple_w("norm_conv.weight"),
        ple_w("conv1d.weight"),
    );
    let mut ple = NgramPle::new(
        &g.ctx,
        ngram_config,
        NgramPleWeights {
            key_proj: &key_proj,
            value_proj: &value_proj,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv1d: &conv1d,
        },
        Box::new(table),
        false,
    )
    .expect("ple");

    let tokens = read_npy(&dir.join("tokens.npy"));
    let seq_len = tokens.shape[1];
    let total = hidden * streams;
    let mut ids_hasher = NgramHasher::new(&ngram_config_for_ids).expect("hasher");

    // Each layer reads the reference input of its own layer (teacher forced),
    // so the error of a layer is its own and does not build on the layers
    // before it. Layer 1 has the n-gram layer (`ple_layer_ids` is [2]).
    for run in 0..tokens.shape[0] {
        let reference: Vec<Npy> = (0..=layer_count)
            .map(|l| read_npy(&dir.join(format!("hidden_{run}_{l}.npy"))))
            .collect();
        let rows_ref = read_npy(&dir.join(format!("ngram_rows_{run}_layer1.npy")));
        for gdn in &gdns {
            gdn.reset(&g.ctx);
        }
        ple.reset(&g.ctx);
        ids_hasher.reset();
        // (largest error, largest change the layer makes) per layer. The
        // output of a layer is its input plus a small change, so the error is
        // judged against the change.
        let mut worst = vec![(0.0f64, 0.0f64); layer_count];
        for t in 0..seq_len {
            let token = tokens.data[run * seq_len + t] as u32;
            let ids = ids_hasher.next_ids(token);
            let want_ids: Vec<usize> = rows_ref.data[t * 16..(t + 1) * 16]
                .iter()
                .map(|v| *v as usize)
                .collect();
            assert_eq!(ids, want_ids, "run {run} token {t}: n-gram row ids");
            for l in 0..layer_count {
                let input: Vec<f32> = reference[l].data[t * total..(t + 1) * total]
                    .iter()
                    .map(|v| *v as f32)
                    .collect();
                let got = run_layer(
                    &g,
                    &TinyLayer {
                        gdn: &gdns[l],
                        attn_hc: &attn_hc[l],
                        mlp_hc: &mlp_hc[l],
                    },
                    (l == 1).then_some(&mut ple),
                    (&input, token),
                    &|x: &[f64]| host_moe(&ckpt, l, x, &cfg),
                );
                let want = &reference[l + 1].data[t * total..(t + 1) * total];
                let (err, _) = max_err(&got, want);
                let change = want
                    .iter()
                    .zip(&input)
                    .map(|(w, i)| (w - f64::from(*i)).abs())
                    .fold(0.0f64, f64::max);
                worst[l].0 = worst[l].0.max(err);
                worst[l].1 = worst[l].1.max(change);
            }
        }
        for (l, (err, change)) in worst.iter().enumerate() {
            eprintln!(
                "tiny checkpoint run {run} layer {l}: max error {err:e} of the largest change {change:e} ({:.4}%)",
                100.0 * err / change
            );
            assert!(
                *err <= 1e-3 * change,
                "run {run} layer {l}: error {err:e} of the change {change:e}"
            );
        }
    }
}

struct TinyLayer<'a> {
    gdn: &'a GatedDeltaNet,
    attn_hc: &'a HyperConnection,
    mlp_hc: &'a HyperConnection,
}

/// One decoder layer of the tiny checkpoint for one token: the n-gram layer
/// when there is one, the attention hyper-connection around the Gated DeltaNet,
/// then the MLP hyper-connection around a block that runs on the host.
fn run_layer(
    g: &Gpu,
    layer: &TinyLayer<'_>,
    ple: Option<&mut NgramPle>,
    (input, token): (&[f32], u32),
    moe: &dyn Fn(&[f64]) -> Vec<f64>,
) -> Vec<f32> {
    let mut x = row(g, input);
    if let Some(ple) = ple {
        x = ple
            .apply(&g.ctx, &g.engine, &x, &[token])
            .expect("n-gram layer");
    }
    let mixed = layer.attn_hc.mix(&g.ctx, &g.engine, &x).expect("attn mix");
    let attn = layer
        .gdn
        .step(&g.ctx, &g.engine, &mixed.block_input)
        .expect("gdn");
    let x = layer
        .attn_hc
        .combine(&g.ctx, &g.engine, &x, &attn, &mixed)
        .expect("attn combine");
    let mixed = layer.mlp_hc.mix(&g.ctx, &g.engine, &x).expect("mlp mix");
    let block_in = f64s(&read(g, &mixed.block_input));
    let block_out: Vec<f32> = moe(&block_in).iter().map(|v| *v as f32).collect();
    let out = layer
        .mlp_hc
        .combine(&g.ctx, &g.engine, &x, &row(g, &block_out), &mixed)
        .expect("mlp combine");
    read(g, &out)
}
