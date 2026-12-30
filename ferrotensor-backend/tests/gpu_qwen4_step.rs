//! The fused kernels of a Qwen4 decode step at the sizes of Qwen4-35B-A3B
//! against f64 CPU references, and against the separate kernels they replace.
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_qwen4_step -- --ignored --nocapture
//! ```
//!
//! They run on an Apple GPU on Metal, and with `FERROTENSOR_SUBGROUP32=1` on a
//! device whose subgroups are always 32 threads. Elsewhere the tests say why
//! and stop.

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;
#[path = "common/subgroups32.rs"]
mod subgroups32;

use ferrotensor_backend::q4::{dequantize, quantize_rows, Q4Group};
use ferrotensor_backend::{
    ComputeEngine, DeltaCore, DeltaDims, DeltaList, GateAct, HyperKeep, HyperMixOut, HyperPending,
    HyperWeights, UnifiedTensor, WgpuContext,
};

const HIDDEN: usize = 2048;
const TOTAL: usize = 4 * HIDDEN;
const LOW: usize = 256;
const HEADS: usize = 32;
const DIM: usize = 128;
const DIMS: DeltaDims = DeltaDims {
    key_heads: 16,
    value_heads: 32,
    key_dim: 128,
    value_dim: 128,
};

struct Rng(u64);

impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

fn gpu() -> (gpu_lock::GpuLock, WgpuContext, ComputeEngine) {
    let lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    (lock, ctx, engine)
}

fn read(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(ctx)).unwrap()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn dot(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| f64::from(*a) * b).sum()
}

fn f16s(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
}

/// The largest difference over the rms of `want`.
fn error(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|w| w * w).sum::<f64>() / want.len() as f64).sqrt();
    let worst = got.iter().zip(want).fold(0.0f64, |m, (g, w)| {
        assert!(g.is_finite());
        m.max((f64::from(*g) - w).abs())
    });
    worst / rms
}

// ------------------------------------------------------- hyper-connections

struct Hyper {
    norm: Vec<f32>,
    /// `[LOW, TOTAL]` and `[TOTAL, LOW]` as the 4-bit values decode.
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
    gpu: [UnifiedTensor; 4],
}

impl Hyper {
    fn random(ctx: &WgpuContext, rng: &mut Rng) -> Self {
        let q4 = |w: &[f32], out: usize, inp: usize| {
            let words = quantize_rows(w, out, inp, Q4Group::DEFAULT).unwrap();
            let t = dequantize(&words, inp, out, Q4Group::DEFAULT);
            let host = (0..out * inp)
                .map(|i| t[(i % inp) * out + i / inp])
                .collect();
            let gpu = UnifiedTensor::from_q4_words(ctx, &words, [inp, out], Q4Group::DEFAULT);
            (host, gpu.unwrap())
        };
        let norm = rng.vec(TOTAL, 0.5);
        let (down, down_gpu) = q4(&rng.vec(LOW * TOTAL, 0.02), LOW, TOTAL);
        let (up, up_gpu) = q4(&rng.vec(TOTAL * LOW, 0.4), TOTAL, LOW);
        let inject = f16s(&rng.vec(4 * TOTAL, 0.02));
        let gpu = [
            UnifiedTensor::new(ctx, &norm, &[1, TOTAL]),
            down_gpu,
            up_gpu,
            UnifiedTensor::from_f32_as_f16(ctx, &inject, &[4, TOTAL]),
        ];
        Self {
            norm,
            down,
            up,
            inject,
            gpu,
        }
    }

    fn weights(&self, inject: bool) -> HyperWeights<'_> {
        let [norm, down, up, inj] = &self.gpu;
        HyperWeights {
            norm,
            down,
            up,
            inject: inject.then_some(inj),
            eps: 1e-6,
        }
    }

    /// The block input and the coefficients of one row of streams.
    fn reference(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut n = Vec::with_capacity(TOTAL);
        for (g, s) in x.chunks(HIDDEN).enumerate() {
            let mean = s.iter().map(|v| v * v).sum::<f64>() / HIDDEN as f64;
            let inv = 1.0 / (mean + f64::from(1e-6f32)).sqrt();
            let w = &self.norm[g * HIDDEN..];
            n.extend(
                s.iter()
                    .zip(w)
                    .map(|(v, w)| v * inv * (1.0 + f64::from(*w))),
            );
        }
        let low: Vec<f64> = self
            .down
            .chunks(TOTAL)
            .map(|row| dot(row, &n))
            .map(|v| v * sigmoid(v))
            .collect();
        let mut out = vec![0.0; HIDDEN];
        for (i, row) in self.up.chunks(LOW).enumerate() {
            out[i % HIDDEN] += 0.25 * sigmoid(dot(row, &low)) * n[i];
        }
        let coef = self
            .inject
            .chunks(TOTAL)
            .map(|r| sigmoid(dot(r, &n)))
            .collect();
        (out, coef)
    }
}

/// The kernels that `hyper_mix` replaces.
fn separate(
    ctx: &WgpuContext,
    e: &ComputeEngine,
    h: &Hyper,
    x: &UnifiedTensor,
) -> (UnifiedTensor, UnifiedTensor) {
    let [norm, down, up, inject] = &h.gpu;
    let new = |n: usize| UnifiedTensor::empty(ctx, &[1, n]);
    let (n, low, act, raw, gate) = (new(TOTAL), new(LOW), new(LOW), new(TOTAL), new(TOTAL));
    e.group_rms_norm(ctx, x, norm, &n, (HIDDEN, 4), 1e-6)
        .unwrap();
    e.matmul_q4b(ctx, &n, down, &low);
    e.silu(ctx, &low, &act);
    e.matmul_q4b(ctx, &act, up, &raw);
    e.sigmoid(ctx, &raw, &gate);
    let (out, inj, coef) = (new(HIDDEN), new(4), new(4));
    e.hc_mix(ctx, &gate, &n, &out, (HIDDEN, 4)).unwrap();
    e.matmul_bt_f16b(ctx, &n, inject, &inj);
    e.sigmoid(ctx, &inj, &coef);
    (out, coef)
}

#[test]
#[ignore = "needs a GPU"]
fn the_fused_hyper_connection_matches_f64_and_a_row_has_the_bits_of_a_step() {
    let (_lock, ctx, e) = gpu();
    if !subgroups32::run(&ctx, &e) {
        return;
    }
    let mut rng = Rng(3);
    let h = Hyper::random(&ctx, &mut rng);
    assert!(e.hyper_mix_routes(&ctx, &h.weights(true)));
    for rows in [1, 3, 8, 10] {
        let most = e.hyper_mix_rows(&ctx);
        if rows > most {
            println!("skipped: {rows} rows, one call takes {most} without FERROTENSOR_SUBGROUP32");
            continue;
        }
        hyper_rows(&ctx, &e, &h, &mut rng, rows);
    }
}

fn hyper_rows(ctx: &WgpuContext, e: &ComputeEngine, h: &Hyper, rng: &mut Rng, rows: usize) {
    let x = rng.vec(rows * TOTAL, 1.5);
    let block = rng.vec(rows * HIDDEN, 2.0);
    let coef = rng.vec(rows * 4, 1.0);
    let part = |v: &[f32], r: usize, n: usize| {
        let n = v.len() / rows * n;
        UnifiedTensor::new(ctx, &v[r * v.len() / rows..][..n], &[1, n])
    };
    let run = |r: usize, n: usize, inject: bool| -> HyperMixOut {
        let pending = HyperPending {
            block: &part(&block, r, n),
            coef: &part(&coef, r, n),
            scale: 2.0,
        };
        let x = part(&x, r, n);
        e.hyper_mix(ctx, &h.weights(inject), &x, Some(&pending))
            .unwrap()
    };
    let all = run(0, rows, true);
    let all_out = read(ctx, &all.block_input);
    let all_coef = read(ctx, all.coef.as_ref().unwrap());
    let all_streams = read(ctx, all.streams.as_ref().unwrap());
    let mut worst = [0.0f64; 5];
    let mut apart = [0.0f64; 2];
    for r in 0..rows {
        let one = run(r, 1, true);
        let (out, streams) = (read(ctx, &one.block_input), one.streams.unwrap());
        assert_eq!(out, all_out[r * HIDDEN..][..HIDDEN], "row {r}");
        assert_eq!(
            read(ctx, one.coef.as_ref().unwrap()),
            all_coef[r * 4..][..4]
        );
        assert_eq!(read(ctx, &streams), all_streams[r * TOTAL..][..TOTAL]);

        // The combine on its own, then the mix: the same bits.
        let combined = UnifiedTensor::empty(ctx, &[1, TOTAL]);
        let inputs = (&part(&x, r, 1), &part(&block, r, 1), &part(&coef, r, 1));
        e.hc_combine(ctx, inputs, &combined, (HIDDEN, 4), 2.0)
            .unwrap();
        assert_eq!(read(ctx, &combined), read(ctx, &streams), "combine {r}");
        let settled = e.hyper_mix(ctx, &h.weights(true), &combined, None).unwrap();
        assert!(settled.streams.is_none());
        assert_eq!(read(ctx, &settled.block_input), out, "settled {r}");

        // The last mixer has no injection matrix.
        let last = run(r, 1, false);
        assert!(last.coef.is_none());
        assert_eq!(read(ctx, &last.block_input), out, "without injection {r}");

        let want: Vec<f64> = (0..TOTAL)
            .map(|i| {
                let c = f64::from(coef[r * 4 + i / HIDDEN]);
                f64::from(x[r * TOTAL + i]) + 2.0 * c * f64::from(block[r * HIDDEN + i % HIDDEN])
            })
            .collect();
        let (want_out, want_coef) = h.reference(&want);
        ctx.hold_to_separate_kernels(true);
        assert!(!e.hyper_mix_routes(ctx, &h.weights(true)));
        let (old_out, old_coef) = separate(ctx, e, h, &combined);
        let (old_out, old_coef) = (read(ctx, &old_out), read(ctx, &old_coef));
        ctx.hold_to_separate_kernels(false);
        let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
        apart[0] = apart[0].max(error(&out, &wide(&old_out)));
        apart[1] = apart[1].max(error(&all_coef[r * 4..][..4], &wide(&old_coef)));
        for (w, now) in worst.iter_mut().zip([
            error(&read(ctx, &streams), &want),
            error(&out, &want_out),
            error(&all_coef[r * 4..][..4], &want_coef),
            error(&old_out, &want_out),
            error(&old_coef, &want_coef),
        ]) {
            *w = w.max(now);
        }
    }
    let [streams, out, coef, old_out, old_coef] = worst;
    println!(
        "hyper, {rows} rows, fused against separate: block input {:.2e}, coefficients {:.2e}",
        apart[0], apart[1]
    );
    println!(
        "hyper: streams {streams:.2e}, block input {out:.2e} (separate {old_out:.2e}), \
         coefficients {coef:.2e} (separate {old_coef:.2e})"
    );
    assert!(streams < 1e-6 && out < 1e-5 && coef < 1e-5);
    assert!(apart[0] < 2e-5 && apart[1] < 2e-5, "{rows}: {apart:?}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_mix_that_keeps_its_rows_is_as_right_as_one_that_does_not() {
    let (_lock, ctx, e) = gpu();
    let mut rng = Rng(5);
    if !subgroups32::run(&ctx, &e) {
        return;
    }
    let mut h = Hyper::random(&ctx, &mut rng);
    assert!(e.hyper_mix_routes(&ctx, &h.weights(true)));
    let kept = 12;
    for (rows, first_row) in [(1usize, 0usize), (1, 11), (4, 8), (3, 5), (10, 2)] {
        if rows > e.hyper_mix_rows(&ctx) {
            println!("skipped: {rows} rows without FERROTENSOR_SUBGROUP32");
            continue;
        }
        let new = |v: &[f32], n: usize| UnifiedTensor::new(&ctx, v, &[v.len() / n, n]);
        let streams = rng.vec(rows * TOTAL, 1.5);
        let x = new(&streams, TOTAL);
        let (block, scales) = (rng.vec(rows * HIDDEN, 2.0), rng.vec(rows * 4, 1.0));
        let pending = HyperPending {
            block: &new(&block, HIDDEN),
            coef: &new(&scales, 4),
            scale: 2.0,
        };
        let (old_x, old_coef) = (rng.vec(kept * HIDDEN, 1.0), rng.vec(kept * 4, 1.0));
        let (keep_x, keep_coef) = (new(&old_x, HIDDEN), new(&old_coef, 4));
        let keep = |first_row: usize| {
            Some(HyperKeep {
                block_input: &keep_x,
                coef: &keep_coef,
                first_row,
            })
        };
        let w = h.weights(true);
        let plain = e.hyper_mix(&ctx, &w, &x, Some(&pending)).unwrap();
        let both = e
            .hyper_mix_keeping(&ctx, &w, &x, Some(&pending), keep(first_row))
            .unwrap();
        let out = read(&ctx, &plain.block_input);
        let coef = read(&ctx, plain.coef.as_ref().unwrap());
        let (kept_out, kept_coef) = (
            read(&ctx, &both.block_input),
            read(&ctx, both.coef.as_ref().unwrap()),
        );
        // The two are different shaders, and a driver may add the parts of a
        // sum in another order in each. So both are held to the f64 result
        // and not to each other's bits. A value may be off by a rounding step of
        // the largest one for each of its sixteen roundings in a row: two for the
        // stream, four for the norm, six for the gate, four for the sum of the
        // streams. The worst seen is 9.1e-7, on a Tesla T4.
        let limit = |want: &[f64]| {
            let largest = want.iter().fold(0.0f64, |m, w| m.max(w.abs()));
            16.0 * f64::from(f32::EPSILON) * largest
        };
        for r in 0..rows {
            let row: Vec<f64> = (0..TOTAL)
                .map(|i| {
                    let c = f64::from(scales[r * 4 + i / HIDDEN]);
                    let b = f64::from(block[r * HIDDEN + i % HIDDEN]);
                    f64::from(streams[r * TOTAL + i]) + 2.0 * c * b
                })
                .collect();
            let (want_out, want_coef) = h.reference(&row);
            let (most_out, most_coef) = (limit(&want_out), limit(&want_coef));
            assert!(most_out < 1e-5 && most_coef < 1e-5);
            let off = |got: &[f32], want: &[f64]| {
                got.iter().zip(want).fold(0.0f64, |m, (g, w)| {
                    assert!(g.is_finite());
                    m.max((f64::from(*g) - w).abs())
                })
            };
            for (name, out, coef) in [("plain", &out, &coef), ("keeping", &kept_out, &kept_coef)] {
                let out = off(&out[r * HIDDEN..][..HIDDEN], &want_out);
                let coef = off(&coef[r * 4..][..4], &want_coef);
                println!(
                    "{name}, row {r} of {rows}: block input {out:.2e}, coefficients {coef:.2e}"
                );
                assert!(
                    out < most_out && coef < most_coef,
                    "{name}, row {r} of {rows}: over {most_out:.2e} or {most_coef:.2e}"
                );
            }
            // A mix without one of its two million gate weights is past the limit.
            let at = h.up.iter().position(|w| *w != 0.0).unwrap();
            let weight = std::mem::take(&mut h.up[at]);
            let without = off(&out[r * HIDDEN..][..HIDDEN], &h.reference(&row).0);
            h.up[at] = weight;
            println!("without a weight {without:.2e}, limit {most_out:.2e}");
            assert!(without > most_out, "row {r} of {rows}");
        }
        // What it keeps are its own bits.
        let mut want = (old_x, old_coef);
        want.0[first_row * HIDDEN..][..rows * HIDDEN].copy_from_slice(&kept_out);
        want.1[first_row * 4..][..rows * 4].copy_from_slice(&kept_coef);
        assert_eq!(read(&ctx, &keep_x), want.0);
        assert_eq!(read(&ctx, &keep_coef), want.1);

        // No room for the last row, no coefficients to keep.
        for (inject, first_row) in [(true, kept - rows + 1), (false, 0)] {
            assert!(e
                .hyper_mix_keeping(&ctx, &h.weights(inject), &x, None, keep(first_row))
                .is_err());
        }
    }
}

// -------------------------------------------------------------- state step

struct Layer {
    a: Vec<f32>,
    b: Vec<f32>,
    a_log: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
}

/// `[qk, v, z, x]` of some tokens, one after the other.
type Tokens = [Vec<f32>; 4];

struct State {
    matrices: UnifiedTensor,
    list: DeltaList,
}

struct Rig<'a> {
    ctx: &'a WgpuContext,
    e: &'a ComputeEngine,
    layer: Layer,
    gpu: [UnifiedTensor; 5],
}

const SCALE: f32 = 0.088_388_35;

impl<'a> Rig<'a> {
    fn new(ctx: &'a WgpuContext, e: &'a ComputeEngine, rng: &mut Rng) -> Self {
        let layer = Layer {
            a: f16s(&rng.vec(HEADS * HIDDEN, 0.03)),
            b: f16s(&rng.vec(HEADS * HIDDEN, 0.03)),
            a_log: rng.vec(HEADS, 1.0),
            // Slow decay, so that old tokens stay in the state.
            dt: rng.vec(HEADS, 1.0).iter().map(|v| v - 3.0).collect(),
            norm: rng.vec(DIM, 0.5).iter().map(|v| v + 1.0).collect(),
        };
        let gpu = [
            UnifiedTensor::from_f32_as_f16(ctx, &layer.a, &[HEADS, HIDDEN]),
            UnifiedTensor::from_f32_as_f16(ctx, &layer.b, &[HEADS, HIDDEN]),
            UnifiedTensor::new(ctx, &layer.a_log, &[1, HEADS]),
            UnifiedTensor::new(ctx, &layer.dt, &[1, HEADS]),
            UnifiedTensor::new(ctx, &layer.norm, &[1, DIM]),
        ];
        Self { ctx, e, layer, gpu }
    }

    fn state(&self) -> Option<State> {
        let list = DeltaList::for_layer(self.ctx, DIMS, (&self.gpu[0], &self.gpu[1]))?;
        let matrices = UnifiedTensor::zeros(self.ctx, &[HEADS, DIM, DIM]);
        self.e
            .delta_core_builds(self.ctx)
            .then_some(State { matrices, list })
    }

    fn upload(&self, t: &Tokens) -> [UnifiedTensor; 4] {
        [0, 1, 2, 3].map(|i| UnifiedTensor::new(self.ctx, &t[i], &[1, t[i].len()]))
    }

    /// Runs `rows` of `tokens` in one call; the other rows of the result are 0.
    fn run(&self, s: &State, tokens: &Tokens, rows: std::ops::Range<usize>) -> Vec<f32> {
        let [qk, v, z, x] = &self.upload(tokens);
        let [a, b, a_log, dt, norm] = &self.gpu;
        let input = DeltaCore {
            qk,
            v,
            z,
            x,
            proj_ab: (a, b),
            decay: (a_log, dt),
            norm,
            eps: (1e-6, 1e-6),
        };
        let out = UnifiedTensor::zeros(self.ctx, &[tokens[1].len() / 4096, 4096]);
        let state = (&s.matrices, &s.list);
        self.e
            .delta_core(self.ctx, &input, state, &out, SCALE, rows)
            .unwrap();
        read(self.ctx, &out)
    }

    /// One token through the kernels that `delta_core` replaces.
    fn separate(&self, state: &UnifiedTensor, tokens: &Tokens) -> Vec<f32> {
        let (ctx, e) = (self.ctx, self.e);
        let [qk, v, z, x] = &self.upload(tokens);
        let qk = qk.reshaped(&[HEADS, DIM]);
        let [a, b, a_log, dt, norm] = &self.gpu;
        let new = |n: usize| UnifiedTensor::empty(ctx, &[1, n]);
        let unit = UnifiedTensor::empty(ctx, &[HEADS, DIM]);
        e.l2_norm(ctx, &qk, &unit, 1e-6);
        let (raw_a, raw_b, decay, beta) = (new(HEADS), new(HEADS), new(HEADS), new(HEADS));
        e.matmul_bt_f16b(ctx, x, a, &raw_a);
        e.matmul_bt_f16b(ctx, x, b, &raw_b);
        e.sigmoid(ctx, &raw_b, &beta);
        e.exp_gate(ctx, &raw_a, a_log, dt, &decay).unwrap();
        let (core, out) = (new(4096), new(4096));
        e.delta_step(ctx, DIMS, &unit, v, (&decay, &beta), state, &core, SCALE)
            .unwrap();
        let gate = GateAct::Sigmoid;
        e.gated_rms_norm(ctx, (&core, z), norm, &out, (DIM, 1e-6), gate)
            .unwrap();
        read(ctx, &out)
    }
}

fn tokens(rng: &mut Rng, n: usize) -> Tokens {
    [
        rng.vec(n * 4096, 0.7),
        rng.vec(n * 4096, 1.0),
        rng.vec(n * 4096, 2.0),
        rng.vec(n * HIDDEN, 1.0),
    ]
}

/// Token `t` of several.
fn token(all: &Tokens, t: usize) -> Tokens {
    let part = |v: &[f32], n: usize| v[t * n..(t + 1) * n].to_vec();
    [
        part(&all[0], 4096),
        part(&all[1], 4096),
        part(&all[2], 4096),
        part(&all[3], HIDDEN),
    ]
}

/// One token of the layer in f64; `s` is `[HEADS][DIM][DIM]`.
fn reference(l: &Layer, s: &mut [f64], t: &Tokens) -> Vec<f64> {
    let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
    let unit = |v: &[f32]| {
        let n = (v.iter().map(|&t| f64::from(t).powi(2)).sum::<f64>() + f64::from(1e-6f32)).sqrt();
        v.iter().map(|&t| f64::from(t) / n).collect::<Vec<_>>()
    };
    let [qk, v, z, x] = t;
    let x = wide(x);
    let mut out = Vec::with_capacity(4096);
    for (h, s) in s.chunks_mut(DIM * DIM).enumerate() {
        let (q, k) = (
            unit(&qk[h / 2 * DIM..][..DIM]),
            unit(&qk[(16 + h / 2) * DIM..][..DIM]),
        );
        let a = dot(&l.a[h * HIDDEN..][..HIDDEN], &x) + f64::from(l.dt[h]);
        let decay = (-f64::from(l.a_log[h]).exp() * a.exp().ln_1p()).exp();
        let beta = sigmoid(dot(&l.b[h * HIDDEN..][..HIDDEN], &x));
        s.iter_mut().for_each(|e| *e *= decay);
        let mut y = vec![0.0; DIM];
        for j in 0..DIM {
            let kv: f64 = (0..DIM).map(|i| s[i * DIM + j] * k[i]).sum();
            let delta = (f64::from(v[h * DIM + j]) - kv) * beta;
            for i in 0..DIM {
                s[i * DIM + j] += k[i] * delta;
                y[j] += s[i * DIM + j] * q[i] * f64::from(SCALE);
            }
        }
        let mean = y.iter().map(|v| v * v).sum::<f64>() / DIM as f64;
        let inv = 1.0 / (mean + f64::from(1e-6f32)).sqrt();
        out.extend(
            (0..DIM)
                .map(|j| f64::from(l.norm[j]) * y[j] * inv * sigmoid(f64::from(z[h * DIM + j]))),
        );
    }
    out
}

#[test]
#[ignore = "needs a GPU"]
fn the_fused_state_step_matches_f64_for_one_two_and_three_tokens_a_call() {
    let (_lock, ctx, e) = gpu();
    if !subgroups32::run(&ctx, &e) {
        return;
    }
    let mut rng = Rng(9);
    let rig = Rig::new(&ctx, &e, &mut rng);
    let count = 24;
    let all = tokens(&mut rng, count);
    let mut state = vec![0.0f64; HEADS * DIM * DIM];
    let want: Vec<Vec<f64>> = (0..count)
        .map(|t| reference(&rig.layer, &mut state, &token(&all, t)))
        .collect();
    let old = UnifiedTensor::zeros(&ctx, &[HEADS, DIM, DIM]);
    let mut worst = 0.0f64;
    let mut separate = Vec::with_capacity(count);
    ctx.hold_to_separate_kernels(true);
    for (t, want) in want.iter().enumerate() {
        let out = rig.separate(&old, &token(&all, t));
        worst = worst.max(error(&out, want));
        separate.push(out.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
    }
    ctx.hold_to_separate_kernels(false);
    let old_state = error(&read(&ctx, &old), &state);
    println!("separate kernels: out {worst:.2e}, state after {count} tokens {old_state:.2e}");
    for rows in 1..=3 {
        let s = rig.state().unwrap();
        let (mut worst, mut apart) = (0.0f64, 0.0f64);
        for t in (0..count).step_by(rows) {
            let out = rig.run(&s, &all, t..t + rows);
            for (r, want) in want.iter().enumerate().skip(t).take(rows) {
                worst = worst.max(error(&out[r * 4096..][..4096], want));
                apart = apart.max(error(&out[r * 4096..][..4096], &separate[r]));
            }
        }
        assert!(s.list.pending() > 0, "the fold below has something to do");
        e.delta_fold(&ctx, &s.matrices, &s.list).unwrap();
        assert_eq!(s.list.pending(), 0);
        let left = error(&read(&ctx, &s.matrices), &state);
        println!("fused, {rows} a call: out {worst:.2e}, state {left:.2e}");
        println!("fused, {rows} a call, against separate: out {apart:.2e}");
        assert!(worst < 2e-5 && left < 2e-5, "{rows}: {worst:e} {left:e}");
        assert!(apart < 4e-5, "{rows}: {apart:e}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn undone_tokens_leave_no_trace_and_a_row_has_the_bits_of_a_step() {
    let (_lock, ctx, e) = gpu();
    if !subgroups32::run(&ctx, &e) {
        return;
    }
    let mut rng = Rng(21);
    let rig = Rig::new(&ctx, &e, &mut rng);
    let (all, other) = (tokens(&mut rng, 20), tokens(&mut rng, 3));
    let (plain, undone) = (rig.state().unwrap(), rig.state().unwrap());
    for t in 0..20 {
        // A row of a tensor of 20 tokens, and the same token on its own.
        let in_place = rig.run(&plain, &all, t..t + 1);
        // Three rejected tokens before each kept one. At a full list the first
        // call folds and starts the list again, the later ones see no room
        // used by the tokens that were dropped.
        rig.run(&undone, &other, 0..3);
        undone.list.undo(3).unwrap();
        let alone = rig.run(&undone, &token(&all, t), 0..1);
        let mut worst = 0.0f32;
        for (a, b) in in_place[t * 4096..][..4096].iter().zip(&alone) {
            worst = worst.max((a - b).abs());
        }
        // The fold falls on another token, which moves the last bits.
        assert!(worst < 1e-5, "token {t}: {worst:e}");
        if t < 5 {
            assert_eq!(in_place[t * 4096..][..4096], alone, "token {t}");
        }
    }
    assert!(undone.list.undo(9).is_err());
    assert!(undone.list.restore(9).is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn a_saved_list_continues_with_the_same_bits() {
    let (_lock, ctx, e) = gpu();
    if !subgroups32::run(&ctx, &e) {
        return;
    }
    let mut rng = Rng(33);
    let rig = Rig::new(&ctx, &e, &mut rng);
    let all = tokens(&mut rng, 14);
    let (run, loaded) = (rig.state().unwrap(), rig.state().unwrap());
    for t in 0..5 {
        rig.run(&run, &all, t..t + 1);
    }
    let copy = |from: &UnifiedTensor, to: &UnifiedTensor| {
        to.write_data(&ctx, bytemuck::cast_slice(&read(&ctx, from)));
    };
    copy(&run.matrices, &loaded.matrices);
    copy(run.list.tensor(), loaded.list.tensor());
    loaded.list.restore(run.list.pending()).unwrap();
    for t in 5..14 {
        let (a, b) = (
            rig.run(&run, &all, t..t + 1),
            rig.run(&loaded, &all, t..t + 1),
        );
        assert_eq!(a, b, "token {t}");
    }
}

// ------------------------------------------------- the one-row 4-bit product

#[test]
#[ignore = "needs a GPU"]
fn the_open_4_bit_product_of_one_row_matches_the_separate_kernel() {
    let (_lock, ctx, e) = gpu();
    if !subgroups32::run(&ctx, &e) {
        return;
    }
    let mut rng = Rng(41);
    for (k, n) in [(2048, 512), (2048, 9216), (256, 8192)] {
        let words = quantize_rows(&rng.vec(n * k, 0.1), n, k, Q4Group::DEFAULT).unwrap();
        let w = UnifiedTensor::from_q4_words(&ctx, &words, [k, n], Q4Group::DEFAULT).unwrap();
        if !e.runs_matvec_q4_open(&ctx, &w, k as u32) {
            println!("skipped: {k} into {n}, no 4-bit decode kernel is measured on this GPU");
            continue;
        }
        let x = UnifiedTensor::new(&ctx, &rng.vec(k, 1.0), &[1, k]);
        let run = |held: bool| {
            ctx.hold_to_separate_kernels(held);
            let out = UnifiedTensor::empty(&ctx, &[1, n]);
            e.matmul_q4b(&ctx, &x, &w, &out);
            let out = read(&ctx, &out);
            ctx.hold_to_separate_kernels(false);
            out
        };
        let old: Vec<f64> = run(true).iter().map(|&x| f64::from(x)).collect();
        let apart = error(&run(false), &old);
        println!("one row, {k} into {n}: open against separate {apart:.2e}");
        assert!(apart < 1e-5, "{k} into {n}: {apart:e}");
    }
}
