//! The Muon optimizer against an independent f64 reference on the host: the
//! Newton-Schulz iteration on square, tall and wide matrices, the singular
//! values it produces, whole optimizer steps, and a save and resume that
//! continues a run bit for bit.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test muon -- --ignored --test-threads=1
//! ```

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::arc_with_non_send_sync,
    clippy::needless_range_loop
)]

use std::collections::HashMap;
use std::sync::Arc;

use ferrotensor_autograd::{AdamW, Muon, Optimizer, OptimizerCheckpoint, Tensor, MUON_MOMENTUM};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

/// The quintic of Keller Jordan's Muon, written out again here.
const A: f64 = 3.4445f32 as f64;
const B: f64 = -4.775f32 as f64;
const C: f64 = 2.0315f32 as f64;

/// A rate and a decay big enough that the update and the decay both stand
/// well above the rounding of f32.
const LR: f32 = 0.05;
const WD: f32 = 0.1;

struct Rig {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
}

fn rig() -> Rig {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = Arc::new(ComputeEngine::new(&ctx));
    Rig { ctx, engine }
}

/// Deterministic pseudo-random values in [-scale, scale).
fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_f64(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// `a` (m x k) times `b` (k x n), row-major.
fn mm(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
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

/// The transpose of `a` (rows x cols).
fn tr(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; a.len()];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// The Newton-Schulz iteration as Keller Jordan writes it, in f64: divide by
/// the norm, put the long side first, five times `X = a X + (b A + c A A) X`
/// with `A = X X^T`, and put the matrix back.
fn newton_schulz_ref(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut m: Vec<f64> = x.iter().map(|v| v / (norm + 1e-7)).collect();
    let flip = rows > cols;
    let (mut r, mut c) = (rows, cols);
    if flip {
        m = tr(&m, rows, cols);
        (r, c) = (cols, rows);
    }
    for _ in 0..5 {
        let gram = mm(&m, r, c, &tr(&m, r, c), r);
        let gram2 = mm(&gram, r, r, &gram, r);
        let poly: Vec<f64> = gram
            .iter()
            .zip(&gram2)
            .map(|(g, g2)| B * g + C * g2)
            .collect();
        let bx = mm(&poly, r, r, &m, c);
        m = m.iter().zip(&bx).map(|(x, y)| A * x + y).collect();
    }
    if flip {
        m = tr(&m, r, c);
    }
    m
}

/// What five iterations do to a singular value `s`.
fn quintic5(mut s: f64) -> f64 {
    for _ in 0..5 {
        s = A * s + B * s.powi(3) + C * s.powi(5);
    }
    s
}

/// `n` x `k` with orthonormal columns, by Gram-Schmidt in f64.
fn orthonormal(n: usize, k: usize, seed: u64) -> Vec<f64> {
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for j in 0..k {
        let mut v = to_f64(&rand_vec(n, seed + j as u64, 1.0));
        for _ in 0..2 {
            for col in &cols {
                let dot: f64 = v.iter().zip(col).map(|(a, b)| a * b).sum();
                for (a, b) in v.iter_mut().zip(col) {
                    *a -= dot * b;
                }
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        cols.push(v.iter().map(|a| a / norm).collect());
    }
    let mut out = vec![0.0; n * k];
    for i in 0..n {
        for j in 0..k {
            out[i * k + j] = cols[j][i];
        }
    }
    out
}

/// `u diag(s) v^T` for `u` (rows x k) and `v` (cols x k).
fn from_svd(u: &[f64], s: &[f64], v: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let k = s.len();
    let us: Vec<f64> = (0..rows * k).map(|i| u[i] * s[i % k]).collect();
    mm(&us, rows, k, &tr(v, cols, k), cols)
}

/// `|got - want|_F / |want|_F`.
fn rel_fro(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "length");
    let err: f64 = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| (f64::from(a) - b).powi(2))
        .sum();
    let norm: f64 = want.iter().map(|b| b * b).sum();
    (err / norm).sqrt()
}

/// Checks `|got - want| <= rel * max(|want|, floor)` for every element.
fn assert_close(got: &[f32], want: &[f64], (rel, floor): (f64, f64), what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        let tol = rel * b.abs().max(floor);
        assert!(
            (f64::from(a) - b).abs() <= tol,
            "{what}[{i}]: got {a}, want {b}"
        );
    }
}

fn read(rig: &Rig, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(&rig.ctx)).expect("GPU readback")
}

/// The shapes the iteration runs on: square, tall, wide, and the 3:8 shape
/// of a SmolLM2 projection (576 x 1536) at a quarter of the size, both ways.
const SHAPES: [(usize, usize); 6] = [
    (48, 48),
    (96, 32),
    (32, 96),
    (144, 384),
    (384, 144),
    (7, 33),
];

#[test]
#[ignore = "needs a GPU"]
fn newton_schulz_matches_the_f64_iteration() {
    let rig = rig();
    let mut muon = Muon::new(Arc::clone(&rig.engine), LR, &HashMap::new());
    for (n, &(rows, cols)) in SHAPES.iter().enumerate() {
        let x = rand_vec(rows * cols, 50 + n as u64, 1.0);
        let input = UnifiedTensor::new(&rig.ctx, &x, &[rows, cols]);
        let out = muon.orthogonalize(&rig.ctx, &input).expect("orthogonalize");
        assert_eq!(out.shape, vec![rows, cols]);
        let got = read(&rig, &out);
        assert_eq!(bits(&read(&rig, &input)), bits(&x), "the input is kept");
        let want = newton_schulz_ref(&to_f64(&x), rows, cols);
        let err = rel_fro(&got, &want);
        assert!(err < 1e-3, "{rows}x{cols}: relative error {err}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn newton_schulz_puts_the_singular_values_in_the_quintic_band() {
    let rig = rig();
    let mut muon = Muon::new(Arc::clone(&rig.engine), LR, &HashMap::new());
    for (n, &(rows, cols)) in SHAPES.iter().enumerate() {
        let k = rows.min(cols);
        // Singular values from 1 down to 0.02, then divided by the norm as
        // the iteration does: the biggest is under 1 and the smallest is
        // about 0.005 for the longest ones.
        let sigma: Vec<f64> = (0..k)
            .map(|i| 0.02f64.powf(i as f64 / (k - 1) as f64))
            .collect();
        let norm = sigma.iter().map(|s| s * s).sum::<f64>().sqrt();
        let scaled: Vec<f64> = sigma.iter().map(|s| s / (norm + 1e-7)).collect();
        let after: Vec<f64> = scaled.iter().map(|&s| quintic5(s)).collect();
        // The band the quintic gives: no singular value of the output is
        // below 0.65 or above 1.2, whatever its size going in.
        for (s, a) in scaled.iter().zip(&after) {
            assert!((0.65..=1.2).contains(a), "{rows}x{cols}: {s} became {a}");
        }
        let u = orthonormal(rows, k, 1000 + 10 * n as u64);
        let v = orthonormal(cols, k, 5000 + 10 * n as u64);
        let x: Vec<f32> = from_svd(&u, &sigma, &v, rows, cols)
            .iter()
            .map(|&a| a as f32)
            .collect();
        let input = UnifiedTensor::new(&rig.ctx, &x, &[rows, cols]);
        let got = read(
            &rig,
            &muon.orthogonalize(&rig.ctx, &input).expect("orthogonalize"),
        );
        // The output has the singular vectors of the input and the singular
        // values `after`.
        let want = from_svd(&u, &after, &v, rows, cols);
        let err = rel_fro(&got, &want);
        assert!(err < 1e-3, "{rows}x{cols}: relative error {err}");
        // Its Gram matrix then has eigenvalues in the band squared, so the
        // sum of squares sits between k * 0.65^2 and k * 1.2^2.
        let sq: f64 = got.iter().map(|&a| f64::from(a).powi(2)).sum();
        let k = k as f64;
        assert!(
            sq > k * 0.65f64.powi(2) * 0.99 && sq < k * 1.2f64.powi(2) * 1.01,
            "{rows}x{cols}: sum of squares {sq}"
        );
    }
}

/// Parameter names with shapes: three hidden matrices (wide, tall, square),
/// a 2-D embedding and a norm scale, which stay with AdamW.
fn layout() -> Vec<(&'static str, Vec<usize>)> {
    vec![
        ("model.layers.0.self_attn.q_proj.weight", vec![8, 24]),
        ("model.layers.0.mlp.down_proj.weight", vec![24, 8]),
        ("model.layers.0.mlp.up_proj.weight", vec![16, 16]),
        ("model.embed_tokens.weight", vec![16, 8]),
        ("model.norm.weight", vec![8]),
    ]
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Tensors holding `weights` in the shapes of [`layout`], in its order.
fn make_params(rig: &Rig, weights: &[Vec<f32>]) -> (Vec<Tensor>, HashMap<String, Tensor>) {
    let params: Vec<Tensor> = layout()
        .iter()
        .zip(weights)
        .map(|((_, shape), w)| {
            let data = UnifiedTensor::new(&rig.ctx, w, shape);
            Tensor::new(Arc::clone(&rig.ctx), data)
        })
        .collect();
    let named = layout()
        .iter()
        .zip(&params)
        .map(|((name, _), p)| ((*name).to_string(), p.clone()))
        .collect();
    (params, named)
}

fn initial_weights() -> Vec<Vec<f32>> {
    layout()
        .iter()
        .enumerate()
        .map(|(i, (_, shape))| rand_vec(numel(shape), 7 + i as u64, 1.0))
        .collect()
}

/// The gradients of step `step` (from 1), the same for every run.
fn gradients(step: u64) -> Vec<Vec<f32>> {
    layout()
        .iter()
        .enumerate()
        .map(|(i, (_, shape))| rand_vec(numel(shape), 100 * step + i as u64, 0.5))
        .collect()
}

fn set_grads(rig: &Rig, params: &[Tensor], grads: &[Vec<f32>]) {
    for (((_, shape), p), g) in layout().iter().zip(params).zip(grads) {
        *p.grad.borrow_mut() = Some(UnifiedTensor::new(&rig.ctx, g, shape));
    }
}

fn weights_of(rig: &Rig, params: &[Tensor]) -> Vec<Vec<f32>> {
    params.iter().map(|p| read(rig, &p.data)).collect()
}

fn new_muon(rig: &Rig, named: &HashMap<String, Tensor>) -> Muon {
    let mut muon = Muon::new(Arc::clone(&rig.engine), LR, named);
    muon.set_weight_decay(WD);
    muon
}

fn step(rig: &Rig, muon: &mut Muon, params: &[Tensor], n: u64) {
    set_grads(rig, params, &gradients(n));
    muon.try_step(params).expect("step");
}

/// The host state of one parameter in the reference run.
struct RefParam {
    w: Vec<f64>,
    /// Muon's momentum, or AdamW's first moment.
    m: Vec<f64>,
    /// AdamW's second moment.
    v: Vec<f64>,
    hidden: bool,
    shape: Vec<usize>,
}

fn ref_params(weights: &[Vec<f32>]) -> Vec<RefParam> {
    layout()
        .into_iter()
        .zip(weights)
        .map(|((name, shape), w)| RefParam {
            w: to_f64(w),
            m: vec![0.0; w.len()],
            v: vec![0.0; w.len()],
            hidden: name.contains("_proj."),
            shape,
        })
        .collect()
}

/// One step on the host: Muon on the hidden matrices as Jordan and Moonshot
/// write it, AdamW (the optimizer's defaults, decay on 2-D tensors only) on
/// the others.
fn ref_step(params: &mut [RefParam], grads: &[Vec<f32>], t: i32) {
    let (lr, wd) = (f64::from(LR), f64::from(WD));
    let mu = f64::from(MUON_MOMENTUM);
    for (p, g) in params.iter_mut().zip(grads) {
        let g = to_f64(g);
        if p.hidden {
            let mut u = vec![0.0; g.len()];
            for i in 0..g.len() {
                p.m[i] = mu * p.m[i] + g[i];
                u[i] = g[i] + mu * p.m[i];
            }
            let (rows, cols) = (p.shape[0], p.shape[1]);
            let o = newton_schulz_ref(&u, rows, cols);
            let scale = 0.2 * (rows.max(cols) as f64).sqrt();
            for i in 0..g.len() {
                p.w[i] = p.w[i] * (1.0 - lr * wd) - lr * scale * o[i];
            }
        } else {
            let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
            // AdamW decays tensors of two or more dimensions: the embedding,
            // not the norm scale.
            let wd = if p.shape.len() >= 2 { wd } else { 0.0 };
            for i in 0..g.len() {
                p.m[i] = p.m[i] * b1 + (1.0 - b1) * g[i];
                p.v[i] = p.v[i] * b2 + (1.0 - b2) * g[i] * g[i];
                let m_hat = p.m[i] / (1.0 - b1.powi(t));
                let v_hat = p.v[i] / (1.0 - b2.powi(t));
                p.w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * p.w[i]);
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn one_and_three_steps_match_the_host_reference() {
    let rig = rig();
    let init = initial_weights();
    let (params, named) = make_params(&rig, &init);
    let mut muon = new_muon(&rig, &named);
    assert_eq!(muon.matrix_count(), 3, "three hidden matrices");
    let mut reference = ref_params(&init);
    for n in 1..=3u64 {
        step(&rig, &mut muon, &params, n);
        ref_step(&mut reference, &gradients(n), n as i32);
        let got = weights_of(&rig, &params);
        for (i, (name, _)) in layout().iter().enumerate() {
            assert_close(
                &got[i],
                &reference[i].w,
                (1e-4, 1.0),
                &format!("{name} after step {n}"),
            );
        }
    }
    // The comparison with the host reference above is what shows the Muon
    // rule ran; this only checks that the hidden weights moved at all.
    let end = weights_of(&rig, &params);
    for i in 0..3 {
        let moved: f64 = end[i]
            .iter()
            .zip(&init[i])
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(moved > 1e-3, "{} did not move", layout()[i].0);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_saved_state_continues_the_run_bit_for_bit() {
    let rig = rig();
    let init = initial_weights();

    // Four steps without a stop.
    let (all, all_named) = make_params(&rig, &init);
    let mut all_muon = new_muon(&rig, &all_named);
    for n in 1..=4u64 {
        step(&rig, &mut all_muon, &all, n);
    }

    // Two steps, a save, a new process in all but name, two more steps.
    let (first, first_named) = make_params(&rig, &init);
    let mut first_muon = new_muon(&rig, &first_named);
    for n in 1..=2u64 {
        step(&rig, &mut first_muon, &first, n);
    }
    let state = first_muon
        .save_state(&rig.ctx, &first_named)
        .expect("Muon saves its state");
    assert_eq!(state.kind(), "muon");
    let OptimizerCheckpoint::Muon(saved) = &state else {
        panic!("a Muon state");
    };
    assert_eq!(saved.buffers.len(), 3, "one momentum buffer per matrix");
    assert_eq!(saved.adamw.m_states.len(), 2, "AdamW holds the other two");
    assert_eq!(saved.adamw.t, 2.0);

    let (second, second_named) = make_params(&rig, &weights_of(&rig, &first));
    let mut second_muon = Muon::new(Arc::clone(&rig.engine), 0.0, &second_named);
    let load = second_muon
        .load_state(&rig.ctx, &second_named, &state)
        .expect("load");
    assert!(load.is_complete(), "{load:?}");
    assert_eq!(load.matched, 5);
    for n in 3..=4u64 {
        step(&rig, &mut second_muon, &second, n);
    }

    let (a, b) = (weights_of(&rig, &all), weights_of(&rig, &second));
    for (i, (name, _)) in layout().iter().enumerate() {
        assert_eq!(bits(&a[i]), bits(&b[i]), "{name}");
    }
    // And the state after four steps is the same too.
    let end = |muon: &Muon, named: &HashMap<String, Tensor>| match muon
        .save_state(&rig.ctx, named)
        .expect("state")
    {
        OptimizerCheckpoint::Muon(m) => m,
        OptimizerCheckpoint::AdamW(_) => panic!("Muon saved an AdamW state"),
    };
    let (ea, eb) = (end(&all_muon, &all_named), end(&second_muon, &second_named));
    for (name, t) in &ea.buffers {
        assert_eq!(bits(&t.data), bits(&eb.buffers[name].data), "buffer {name}");
    }
    assert_eq!(ea.adamw.t, eb.adamw.t);
}

#[test]
#[ignore = "needs a GPU"]
fn state_of_the_other_optimizer_or_the_wrong_shape_is_refused() {
    let rig = rig();
    let init = initial_weights();
    let (params, named) = make_params(&rig, &init);
    let mut muon = new_muon(&rig, &named);
    step(&rig, &mut muon, &params, 1);
    let state = muon.save_state(&rig.ctx, &named).expect("state");
    let OptimizerCheckpoint::Muon(saved) = &state else {
        panic!("a Muon state");
    };

    // AdamW's state does not go into Muon, and Muon's not into AdamW.
    let adamw_state = OptimizerCheckpoint::AdamW(saved.adamw.clone());
    let err = muon
        .load_state(&rig.ctx, &named, &adamw_state)
        .expect_err("AdamW state into Muon");
    assert!(err.contains("adamw") && err.contains("Muon"), "{err}");
    let mut adamw = AdamW::new(Arc::clone(&rig.engine), LR);
    let err = adamw
        .load_state(&rig.ctx, &named, &state)
        .expect_err("Muon state into AdamW");
    assert!(err.contains("muon") && err.contains("AdamW"), "{err}");

    // A momentum buffer of the wrong shape names its parameter, and the
    // optimizer keeps what it had.
    let victim = "model.layers.0.mlp.up_proj.weight";
    let mut bad = saved.clone();
    bad.buffers.get_mut(victim).expect("buffer").shape = vec![256];
    let err = muon
        .load_state(&rig.ctx, &named, &OptimizerCheckpoint::Muon(bad))
        .expect_err("a buffer of the wrong shape");
    assert!(err.contains(victim), "{err}");
    let OptimizerCheckpoint::Muon(after) = muon.save_state(&rig.ctx, &named).expect("state") else {
        panic!("a Muon state");
    };
    assert_eq!(after.buffers.len(), saved.buffers.len());
    for (name, t) in &saved.buffers {
        assert_eq!(bits(&t.data), bits(&after.buffers[name].data), "{name}");
    }
}
