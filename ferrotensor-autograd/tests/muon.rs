//! The Muon optimizer against an independent f64 reference on the host: one
//! step and three steps on square, tall and wide matrices, the Newton-Schulz
//! iteration and the singular values it leaves, a save and resume that
//! continues a run bit for bit, and a step that reads nothing back and keeps
//! one buffer per matrix.
//!
//! The reference is written here from the author's `muon.py`
//! (<https://github.com/KellerJordan/Muon>) in its layout, weights as
//! `[outputs, inputs]`, not from the optimizer under test.
//!
//! These need a GPU, so they are `#[ignore]`d by default. Run them with:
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

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use ferrotensor_autograd::{AdamW, Muon, Optimizer, OptimizerCheckpoint, Tensor, MUON_LR};
use ferrotensor_backend::{
    wgpu, ComputeEngine, KernelTiming, MemoryCategory, UnifiedTensor, WgpuContext,
};

/// The quintic of the author's implementation, written out again here.
const A: f64 = 3.4445;
const B: f64 = -4.775;
const C: f64 = 2.0315;

/// The momentum of the reference, `beta` of `muon.py`.
const BETA: f64 = 0.95;

/// AdamW's rate, Muon's rate and the decay in the stepping tests: big enough
/// that the update and the decay stand well above the rounding of f32.
const ADAM_LR: f32 = 0.01;
const HIDDEN_LR: f32 = 0.05;
const WD: f32 = 0.1;

/// Matrices as `(inputs, outputs)`, the way the engine stores a weight:
/// square, up and down projections, the 3:8 shape of SmolLM2's MLP (576 x
/// 1536) at a quarter of the size both ways, and one whose sides are coprime.
const SHAPES: [(usize, usize); 6] = [
    (48, 48),
    (96, 32),
    (32, 96),
    (144, 384),
    (384, 144),
    (7, 33),
];

struct Rig {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
}

fn rig() -> Rig {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = Arc::new(ComputeEngine::new(&ctx));
    Rig { ctx, engine }
}

/// A rig whose context times every kernel, or `None`, with the reason
/// printed, on an adapter without timestamp queries.
fn timed_rig() -> Option<Rig> {
    let ctx = pollster::block_on(WgpuContext::try_new_with_timing(
        wgpu::PowerPreference::HighPerformance,
        false,
        KernelTiming::On,
    ))
    .expect("context");
    if ctx.kernel_timing_mode().is_none() {
        eprintln!("skipped: {} has no timestamp queries", ctx.adapter_info());
        return None;
    }
    let ctx = Arc::new(ctx);
    let engine = Arc::new(ComputeEngine::new(&ctx));
    Some(Rig { ctx, engine })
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

/// The Newton-Schulz iteration as Keller Jordan writes it, in f64: put the
/// short side first, divide by the norm plus 1e-7, five times
/// `X = a X + (b A + c A A) X` with `A = X X^T`, and put the matrix back.
fn newton_schulz_ref(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let flip = rows > cols;
    let (r, c) = if flip { (cols, rows) } else { (rows, cols) };
    let mut m = if flip { tr(x, rows, cols) } else { x.to_vec() };
    let norm = m.iter().map(|v| v * v).sum::<f64>().sqrt();
    m.iter_mut().for_each(|v| *v /= norm + 1e-7);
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
        tr(&m, r, c)
    } else {
        m
    }
}

/// The settings of one reference step: the momentum's decay, whether the
/// update looks ahead along it (Nesterov) and the decay of the weight.
#[derive(Clone, Copy)]
struct RefMuon {
    beta: f64,
    nesterov: bool,
    wd: f64,
}

/// One step of `muon.py` on the host for a weight stored as `[inputs,
/// outputs]`. The reference holds it as `[outputs, inputs]`, so the gradient,
/// the momentum and the update are transposed into that layout and back:
/// `m.lerp_(g, 1 - beta)`, `u = g.lerp(m, beta)` (without Nesterov `u = m`),
/// the iteration on `u`, `u *= sqrt(max(1, outputs / inputs))`, then
/// `p *= 1 - lr * wd` and `p -= lr * u`.
fn muon_ref_step(
    w: &mut [f64],
    m: &mut [f64],
    g: &[f64],
    (inputs, outputs): (usize, usize),
    lr: f64,
    RefMuon { beta, nesterov, wd }: RefMuon,
) {
    let g = tr(g, inputs, outputs);
    let mut mt = tr(m, inputs, outputs);
    for (m, g) in mt.iter_mut().zip(&g) {
        *m += (g - *m) * (1.0 - beta);
    }
    let u: Vec<f64> = if nesterov {
        g.iter().zip(&mt).map(|(g, m)| g + (m - g) * beta).collect()
    } else {
        mt.clone()
    };
    let o = newton_schulz_ref(&u, outputs, inputs);
    let o = tr(&o, outputs, inputs);
    let scale = (outputs as f64 / inputs as f64).max(1.0).sqrt();
    for (w, o) in w.iter_mut().zip(&o) {
        *w = *w * (1.0 - lr * wd) - lr * scale * o;
    }
    m.copy_from_slice(&tr(&mt, outputs, inputs));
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

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Parameter names with shapes: three hidden matrices (wide, tall, square),
/// a 2-D embedding and a norm scale, which stay with AdamW.
fn layout() -> Vec<(String, Vec<usize>)> {
    [
        ("model.layers.0.self_attn.q_proj.weight", vec![8, 24]),
        ("model.layers.0.mlp.down_proj.weight", vec![24, 8]),
        ("model.layers.0.mlp.up_proj.weight", vec![16, 16]),
        ("model.embed_tokens.weight", vec![16, 8]),
        ("model.norm.weight", vec![8]),
    ]
    .into_iter()
    .map(|(name, shape)| (name.to_string(), shape))
    .collect()
}

/// Tensors holding `weights` in the shapes of `layout`, in its order.
fn make_params(
    rig: &Rig,
    layout: &[(String, Vec<usize>)],
    weights: &[Vec<f32>],
) -> (Vec<Tensor>, HashMap<String, Tensor>) {
    let params: Vec<Tensor> = layout
        .iter()
        .zip(weights)
        .map(|((_, shape), w)| {
            let data = UnifiedTensor::new(&rig.ctx, w, shape);
            Tensor::new(Arc::clone(&rig.ctx), data)
        })
        .collect();
    let named = layout
        .iter()
        .zip(&params)
        .map(|((name, _), p)| (name.clone(), p.clone()))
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
    for (p, g) in params.iter().zip(grads) {
        *p.grad.borrow_mut() = Some(UnifiedTensor::new(&rig.ctx, g, &p.data.shape));
    }
}

fn weights_of(rig: &Rig, params: &[Tensor]) -> Vec<Vec<f32>> {
    params.iter().map(|p| read(rig, &p.data)).collect()
}

/// Muon with the rates and the decay of the stepping tests.
fn new_muon(rig: &Rig, named: &HashMap<String, Tensor>) -> Muon {
    let mut muon = Muon::new(Arc::clone(&rig.engine), ADAM_LR, named);
    muon.set_muon_lr(HIDDEN_LR);
    muon.set_weight_decay(WD);
    muon
}

fn step(rig: &Rig, muon: &mut Muon, params: &[Tensor], n: u64) {
    set_grads(rig, params, &gradients(n));
    muon.try_step(params).expect("step");
}

#[test]
#[ignore = "needs a GPU"]
fn newton_schulz_matches_the_f64_iteration() {
    let rig = rig();
    let mut muon = Muon::new(Arc::clone(&rig.engine), ADAM_LR, &HashMap::new());
    for (n, &(rows, cols)) in SHAPES.iter().enumerate() {
        let x = rand_vec(rows * cols, 50 + n as u64, 1.0);
        let input = UnifiedTensor::new(&rig.ctx, &x, &[rows, cols]);
        let out = muon.orthogonalize(&rig.ctx, &input).expect("orthogonalize");
        assert_eq!(out.shape, vec![rows, cols]);
        let got = read(&rig, &out);
        assert_eq!(bits(&read(&rig, &input)), bits(&x), "the input is kept");
        let want = newton_schulz_ref(&to_f64(&x), rows, cols);
        let err = rel_fro(&got, &want);
        eprintln!("newton-schulz {rows}x{cols}: relative error {err:.2e}");
        assert!(err < 1e-5, "{rows}x{cols}: relative error {err}");
    }
}

/// A matrix at least twice as long as it is wide goes through the Gram matrix of
/// its shorter side, where rounding counts with the square of the condition
/// number. Run in one part instead of two, these are off by more than 1e-4.
#[test]
#[ignore = "needs a GPU"]
fn the_gram_iteration_holds_on_ill_conditioned_matrices() {
    let rig = rig();
    let mut muon = Muon::new(Arc::clone(&rig.engine), ADAM_LR, &HashMap::new());
    for (n, (rows, cols)) in [(96, 256), (256, 96), (192, 576)].into_iter().enumerate() {
        let k = usize::min(rows, cols);
        // Singular values from 1 down to 0.001.
        let sigma: Vec<f64> = (0..k)
            .map(|i| 0.001f64.powf(i as f64 / (k - 1) as f64))
            .collect();
        let u = orthonormal(rows, k, 2000 + 10 * n as u64);
        let v = orthonormal(cols, k, 6000 + 10 * n as u64);
        let x: Vec<f32> = from_svd(&u, &sigma, &v, rows, cols)
            .iter()
            .map(|&a| a as f32)
            .collect();
        let input = UnifiedTensor::new(&rig.ctx, &x, &[rows, cols]);
        let out = muon.orthogonalize(&rig.ctx, &input).expect("orthogonalize");
        let err = rel_fro(
            &read(&rig, &out),
            &newton_schulz_ref(&to_f64(&x), rows, cols),
        );
        eprintln!("ill-conditioned {rows}x{cols}: relative error {err:.2e}");
        assert!(err < 1e-5, "{rows}x{cols}: relative error {err}");
    }
}

/// The author's implementation states that the singular values of the
/// orthogonalised update are spread about like a uniform draw from 0.5 to
/// 1.5, for singular values that go in large enough (the quintic raises 0.003
/// and more to at least 0.65). The inputs have known singular vectors, so each
/// output singular value can be read as `u_i^T O v_i`.
#[test]
#[ignore = "needs a GPU"]
fn newton_schulz_puts_the_singular_values_in_the_reference_band() {
    let rig = rig();
    let mut muon = Muon::new(Arc::clone(&rig.engine), ADAM_LR, &HashMap::new());
    for (n, &(rows, cols)) in SHAPES.iter().enumerate() {
        let k = rows.min(cols);
        // Singular values from 1 down to 0.02, then divided by the norm as
        // the iteration does: the biggest is under 1 and the smallest is
        // about 0.005 for the longest ones.
        let sigma: Vec<f64> = (0..k)
            .map(|i| 0.02f64.powf(i as f64 / (k - 1) as f64))
            .collect();
        let norm = sigma.iter().map(|s| s * s).sum::<f64>().sqrt();
        let after: Vec<f64> = sigma.iter().map(|s| quintic5(s / (norm + 1e-7))).collect();
        for (s, a) in sigma.iter().zip(&after) {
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
        let out = to_f64(&got);
        let values: Vec<f64> = (0..k)
            .map(|i| {
                (0..rows)
                    .map(|r| {
                        let row: f64 = (0..cols).map(|c| out[r * cols + c] * v[c * k + i]).sum();
                        u[r * k + i] * row
                    })
                    .sum()
            })
            .collect();
        let low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        eprintln!("singular values {rows}x{cols}: {low:.3} to {high:.3}, relative error {err:.2e}");
        assert!(
            low >= 0.5 && high <= 1.5,
            "{rows}x{cols}: singular values from {low} to {high}"
        );
        assert!(err < 1e-5, "{rows}x{cols}: relative error {err}");
    }
}

/// From zero weights a step leaves `-lr * update`, so the weights show the
/// whole step. The rate is the optimizer's default, 0.02 in the reference.
#[test]
#[ignore = "needs a GPU"]
fn one_step_matches_the_reference_on_tall_wide_and_square_matrices() {
    let rig = rig();
    assert_eq!(MUON_LR, 0.02);
    let layout: Vec<(String, Vec<usize>)> = SHAPES
        .iter()
        .enumerate()
        .map(|(i, &(inputs, outputs))| {
            (
                format!("model.layers.{i}.mlp.up_proj.weight"),
                vec![inputs, outputs],
            )
        })
        .collect();
    let zeros: Vec<Vec<f32>> = layout.iter().map(|(_, s)| vec![0.0; numel(s)]).collect();
    let (params, named) = make_params(&rig, &layout, &zeros);
    let mut muon = Muon::new(Arc::clone(&rig.engine), ADAM_LR, &named);
    assert_eq!(muon.matrix_count(), SHAPES.len());
    let grads: Vec<Vec<f32>> = layout
        .iter()
        .enumerate()
        .map(|(i, (_, s))| rand_vec(numel(s), 900 + i as u64, 1.0))
        .collect();
    set_grads(&rig, &params, &grads);
    muon.try_step(&params).expect("step");
    for (i, &(inputs, outputs)) in SHAPES.iter().enumerate() {
        let mut want = vec![0.0; inputs * outputs];
        let mut momentum = want.clone();
        muon_ref_step(
            &mut want,
            &mut momentum,
            &to_f64(&grads[i]),
            (inputs, outputs),
            0.02,
            RefMuon {
                beta: BETA,
                nesterov: true,
                wd: 0.0,
            },
        );
        let got = read(&rig, &params[i].data);
        let err = rel_fro(&got, &want);
        eprintln!("one step {inputs} in, {outputs} out: relative error {err:.2e}");
        assert!(
            err <= 1e-5,
            "{inputs} in, {outputs} out: relative error {err}"
        );
    }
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

/// Step `t` on the host: the reference's Muon on the hidden matrices with the
/// settings `muon`, AdamW (the optimizer's defaults, decay on tensors of two
/// or more dimensions) on the others. `factor` is the schedule's share of both
/// rates.
fn ref_step(params: &mut [RefParam], grads: &[Vec<f32>], t: i32, factor: f64, muon: RefMuon) {
    let (lr, hidden_lr) = (f64::from(ADAM_LR) * factor, f64::from(HIDDEN_LR) * factor);
    let wd = f64::from(WD);
    for (p, g) in params.iter_mut().zip(grads) {
        let g = to_f64(g);
        if p.hidden {
            muon_ref_step(
                &mut p.w,
                &mut p.m,
                &g,
                (p.shape[0], p.shape[1]),
                hidden_lr,
                muon,
            );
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

/// Three steps with momentum, weight decay and a schedule that halves both
/// rates before the third one.
#[test]
#[ignore = "needs a GPU"]
fn three_steps_with_decay_and_a_schedule_match_the_reference() {
    let reference = RefMuon {
        beta: BETA,
        nesterov: true,
        wd: f64::from(WD),
    };
    three_steps_match_the_reference(|_| (), reference);
}

/// The same with another momentum, without Nesterov and with a decay of the
/// matrices that is not the one of the AdamW side, which the embedding keeps.
#[test]
#[ignore = "needs a GPU"]
fn three_steps_with_muon_settings_match_the_reference() {
    let (beta, decay) = (0.8f32, 0.4f32);
    let reference = RefMuon {
        beta: f64::from(beta),
        nesterov: false,
        wd: f64::from(decay),
    };
    three_steps_match_the_reference(
        |muon| {
            muon.momentum = beta;
            muon.nesterov = false;
            muon.set_muon_weight_decay(decay);
        },
        reference,
    );
}

/// Three steps of [`new_muon`] changed by `set_up` against the host's
/// reference with the settings `settings`.
fn three_steps_match_the_reference(set_up: impl Fn(&mut Muon), settings: RefMuon) {
    let rig = rig();
    let init = initial_weights();
    let (params, named) = make_params(&rig, &layout(), &init);
    let mut muon = new_muon(&rig, &named);
    set_up(&mut muon);
    assert_eq!(muon.matrix_count(), 3, "three hidden matrices");
    let mut reference = ref_params(&init);
    for n in 1..=3u64 {
        let factor = if n == 3 { 0.5 } else { 1.0 };
        muon.set_lr(ADAM_LR * factor);
        step(&rig, &mut muon, &params, n);
        ref_step(
            &mut reference,
            &gradients(n),
            n as i32,
            f64::from(factor),
            settings,
        );
        let got = weights_of(&rig, &params);
        for (i, (name, _)) in layout().iter().enumerate() {
            if reference[i].hidden {
                // The update itself, which is small next to the weight.
                let start = to_f64(&init[i]);
                let moved: Vec<f64> = reference[i]
                    .w
                    .iter()
                    .zip(&start)
                    .map(|(w, s)| w - s)
                    .collect();
                let got_moved: Vec<f32> = got[i].iter().zip(&init[i]).map(|(w, s)| w - s).collect();
                let err = rel_fro(&got_moved, &moved);
                eprintln!("{name} after step {n}: relative error of the move {err:.2e}");
                assert!(err <= 1e-5, "{name} after step {n}: {err}");
            } else {
                assert_close(
                    &got[i],
                    &reference[i].w,
                    (1e-5, 1.0),
                    &format!("{name} after step {n}"),
                );
            }
        }
    }
}

/// A zero gradient gives a zero update: the norm's `1e-7` keeps 0 / 0 out of
/// the step, so only the decay moves the weights.
#[test]
#[ignore = "needs a GPU"]
fn a_zero_gradient_leaves_every_weight_finite() {
    let rig = rig();
    let init = initial_weights();
    let (params, named) = make_params(&rig, &layout(), &init);
    let mut muon = new_muon(&rig, &named);
    let zeros: Vec<Vec<f32>> = init.iter().map(|w| vec![0.0; w.len()]).collect();
    for _ in 0..2 {
        set_grads(&rig, &params, &zeros);
        muon.try_step(&params).expect("step");
    }
    let got = weights_of(&rig, &params);
    let decay = (1.0 - f64::from(HIDDEN_LR) * f64::from(WD)).powi(2);
    for (i, (name, _)) in layout().iter().enumerate().take(3) {
        assert!(got[i].iter().all(|v| v.is_finite()), "{name}");
        let want: Vec<f64> = to_f64(&init[i]).iter().map(|w| w * decay).collect();
        assert_close(&got[i], &want, (1e-6, 1.0), name);
    }
    let OptimizerCheckpoint::Muon(state) = muon.save_state(&rig.ctx, &named).expect("state") else {
        panic!("a Muon state");
    };
    for (name, buffer) in &state.buffers {
        assert!(buffer.data.iter().all(|&v| v == 0.0), "momentum of {name}");
    }
}

/// Bytes of the live tensors tagged as optimizer state.
fn state_bytes(rig: &Rig) -> u64 {
    rig.ctx
        .memory()
        .current()
        .category(MemoryCategory::OptimizerState)
        .logical_bytes
}

/// What a step of `optimizer` keeps: the state bytes it adds under the
/// trainer's tag.
fn kept_by_a_step(rig: &Rig, optimizer: &mut dyn Optimizer, params: &[Tensor]) -> u64 {
    set_grads(rig, params, &gradients(1));
    let before = state_bytes(rig);
    {
        let _tag = rig.ctx.memory().scope(MemoryCategory::OptimizerState);
        optimizer.try_step(params).expect("step");
    }
    state_bytes(rig) - before
}

/// One momentum buffer per hidden matrix in place of AdamW's two moments, and
/// nothing else kept: the scratch space of the iteration is returned after
/// each step. A later step reads nothing back from the device and does not
/// wait for it.
#[test]
#[ignore = "needs a GPU"]
fn a_step_reads_nothing_back_and_keeps_one_buffer_per_matrix() {
    let rig = rig();
    let init = initial_weights();
    let elements = |i: usize| layout()[i].1.iter().product::<usize>() as u64;
    let hidden: u64 = (0..3).map(elements).sum();
    let rest: u64 = (3..layout().len()).map(elements).sum();

    let (params, _named) = make_params(&rig, &layout(), &init);
    let mut adamw = AdamW::new(Arc::clone(&rig.engine), ADAM_LR);
    let adamw_kept = kept_by_a_step(&rig, &mut adamw, &params);
    assert_eq!(adamw_kept, 8 * (hidden + rest), "two moments of 4 bytes");

    let (params, named) = make_params(&rig, &layout(), &init);
    let mut muon = new_muon(&rig, &named);
    let muon_kept = kept_by_a_step(&rig, &mut muon, &params);
    assert_eq!(muon_kept, 4 * hidden + 8 * rest);
    eprintln!("optimizer state: AdamW {adamw_kept} bytes, Muon {muon_kept} bytes");

    set_grads(&rig, &params, &gradients(2));
    let before = rig.ctx.gpu_counters();
    muon.try_step(&params).expect("step");
    let step = rig.ctx.gpu_counters().since(&before);
    assert_eq!(step.readbacks, 0, "no readback");
    // An upload may force a wait to free staging memory; the step asks for none.
    assert_eq!(step.synchronizes, step.forced_synchronizes, "no wait");
}

#[test]
#[ignore = "needs a GPU"]
fn a_saved_state_continues_the_run_bit_for_bit() {
    let rig = rig();
    let init = initial_weights();

    // Four steps without a stop; the schedule halves the rates after the
    // first one.
    let (all, all_named) = make_params(&rig, &layout(), &init);
    let mut all_muon = new_muon(&rig, &all_named);
    step(&rig, &mut all_muon, &all, 1);
    all_muon.set_lr(ADAM_LR * 0.5);
    for n in 2..=4u64 {
        step(&rig, &mut all_muon, &all, n);
    }

    // Two steps, a save, a new process in all but name, two more steps.
    let (first, first_named) = make_params(&rig, &layout(), &init);
    let mut first_muon = new_muon(&rig, &first_named);
    step(&rig, &mut first_muon, &first, 1);
    first_muon.set_lr(ADAM_LR * 0.5);
    step(&rig, &mut first_muon, &first, 2);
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

    // The loaded state restores the halved AdamW rate, and with it Muon's.
    let (second, second_named) = make_params(&rig, &layout(), &weights_of(&rig, &first));
    let mut second_muon = new_muon(&rig, &second_named);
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

/// Muon reads the schedule's share as the AdamW rate over the rate it was made
/// with. A rate of 0 from the schedule is a zero step; without a positive
/// rate to be made with there is no share to read, and a step refuses before
/// anything changes.
#[test]
#[ignore = "needs a GPU"]
fn a_zero_rate_is_a_zero_step_and_a_zero_base_rate_is_refused() {
    let rig = rig();
    let init = initial_weights();
    let unchanged = |params: &[Tensor], what: &str| {
        for (w, want) in weights_of(&rig, params).iter().zip(&init) {
            assert_eq!(bits(w), bits(want), "{what}");
        }
    };

    let (params, named) = make_params(&rig, &layout(), &init);
    let mut muon = new_muon(&rig, &named);
    muon.set_lr(0.0);
    step(&rig, &mut muon, &params, 1);
    unchanged(&params, "a schedule at 0");

    for base in [0.0, -1e-3, f32::NAN, f32::INFINITY] {
        let (params, named) = make_params(&rig, &layout(), &init);
        let mut muon = Muon::new(Arc::clone(&rig.engine), base, &named);
        // A rate set later does not make up for the one that is missing.
        muon.set_lr(ADAM_LR);
        set_grads(&rig, &params, &gradients(1));
        let err = muon
            .try_step(&params)
            .expect_err("a step without a base rate");
        assert!(err.contains("learning rate"), "{base}: {err}");
        unchanged(&params, &format!("made with {base}"));
    }
}

/// A saved state holds the AdamW rate and the rate it is read against, so a
/// Muon made with another rate continues the saved run bit for bit. A rate
/// that its own schedule sets afterwards is read against its own rate.
#[test]
#[ignore = "needs a GPU"]
fn a_saved_state_keeps_the_share_of_the_two_rates() {
    let rig = rig();
    let init = initial_weights();
    let all = layout();
    // With a norm and an embedding beside the matrices AdamW restores its rate
    // itself; with matrices only it has nothing to restore.
    for count in [all.len(), 3] {
        let part = &all[..count];
        // A run at half of its rate, saved after one step and taken one further.
        let (run, named) = make_params(&rig, part, &init);
        let mut muon = new_muon(&rig, &named);
        muon.set_lr(ADAM_LR * 0.5);
        step(&rig, &mut muon, &run, 1);
        let state = muon.save_state(&rig.ctx, &named).expect("state");
        let after_one = weights_of(&rig, &run);
        step(&rig, &mut muon, &run, 2);
        let after_two = weights_of(&rig, &run);

        // Step 2 by a Muon made with four times the rate, the saved state loaded.
        let resume = |new_rate: Option<f32>| {
            let (params, named) = make_params(&rig, part, &after_one);
            let mut muon = Muon::new(Arc::clone(&rig.engine), ADAM_LR * 4.0, &named);
            muon.set_muon_lr(HIDDEN_LR);
            muon.set_weight_decay(WD);
            let load = muon.load_state(&rig.ctx, &named, &state).expect("load");
            assert!(load.is_complete(), "{load:?}");
            if let Some(rate) = new_rate {
                muon.set_lr(rate);
            }
            step(&rig, &mut muon, &params, 2);
            weights_of(&rig, &params)
        };

        for (i, (got, want)) in resume(None).iter().zip(&after_two).enumerate() {
            assert_eq!(bits(got), bits(want), "{count} tensors: {}", part[i].0);
        }
        // Half of its own rate: the matrices move as in the saved run, which
        // was at half of its rate too.
        let scheduled = resume(Some(ADAM_LR * 2.0));
        for (i, (got, want)) in scheduled.iter().zip(&after_two).enumerate().take(3) {
            assert_eq!(bits(got), bits(want), "{count} tensors: {}", part[i].0);
        }
    }
}

/// One grid row holds 65,535 workgroups of 64. A matrix of more elements
/// needs a second one in every elementwise kernel of the step, and an element
/// that a kernel misses, or visits twice, stands out against the reference.
#[test]
#[ignore = "needs a GPU"]
fn a_matrix_past_one_dispatch_row_steps_as_the_reference() {
    const SHAPE: (usize, usize) = (16, 262_200);
    let rig = rig();
    let elements = SHAPE.0 * SHAPE.1;
    assert!(elements > 65_535 * 64);
    let name = "model.layers.0.mlp.up_proj.weight".to_string();
    let init = rand_vec(elements, 900, 1.0);
    let (params, named) = make_params(
        &rig,
        &[(name, vec![SHAPE.0, SHAPE.1])],
        std::slice::from_ref(&init),
    );
    let mut muon = new_muon(&rig, &named);
    assert_eq!(muon.matrix_count(), 1);

    let mut want = to_f64(&init);
    let mut momentum = vec![0.0; elements];
    for n in 1..=2 {
        let grad = rand_vec(elements, 900 + n, 0.5);
        set_grads(&rig, &params, std::slice::from_ref(&grad));
        muon.try_step(&params).expect("step");
        muon_ref_step(
            &mut want,
            &mut momentum,
            &to_f64(&grad),
            SHAPE,
            f64::from(HIDDEN_LR),
            RefMuon {
                beta: BETA,
                nesterov: true,
                wd: f64::from(WD),
            },
        );
    }

    // Two steps move a weight by up to 0.02 and the decay alone by up to
    // 0.01, so 1e-4 leaves room for the f32 sums over 262,200 terms only.
    let got = read(&rig, &params[0].data);
    // A NaN would drop out of the maximum below and pass.
    assert!(got.iter().all(|v| v.is_finite()), "a weight is not finite");
    let (at, worst) = got
        .iter()
        .zip(&want)
        .map(|(&got, want)| (f64::from(got) - want).abs())
        .enumerate()
        .fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
    eprintln!("{elements} elements: largest difference {worst:.2e} at {at}");
    assert!(worst <= 1e-4, "element {at} is off by {worst:e}");
}

/// Matrices of one shape go through the iteration together, in batches that
/// hold a fixed number of bytes of scratch. With room for three of shape
/// 48 x 96, seven of them take three batches, the last with one; matrices of
/// two other shapes sit between them. The 48 x 96 ones go through their Gram
/// matrix and the four of 64 x 64 iterate themselves, three to a batch. Each
/// must come out of two steps, with momentum and decay, bit for bit as it does
/// on its own.
#[test]
#[ignore = "needs a GPU"]
fn matrices_that_iterate_together_step_as_each_does_alone() {
    let rig = rig();
    let named_shape = |i: usize, module: &str, shape: [usize; 2]| {
        let name = format!("model.layers.{i}.{module}.weight");
        (name, shape.to_vec())
    };
    let mut layout: Vec<(String, Vec<usize>)> = (0..7)
        .map(|i| named_shape(i, "mlp.up_proj", [48, 96]))
        .collect();
    layout.insert(2, named_shape(10, "mlp.down_proj", [96, 48]));
    layout.insert(4, named_shape(11, "self_attn.q_proj", [64, 64]));
    layout.insert(6, named_shape(12, "mlp.down_proj", [96, 48]));
    layout.extend((13..16).map(|i| named_shape(i, "self_attn.o_proj", [64, 64])));
    // Three matrices of 48 x 96: the iterate twice and five 48 x 48 products.
    // A matrix of 64 x 64 takes 4 * 4 * 64 * 64 bytes, so three of those fit too.
    let batch_bytes = 3 * 4 * (2 * 48 * 96 + 5 * 48 * 48);
    let values_from = |seed: u64, scale: f32| -> Vec<Vec<f32>> {
        layout
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| rand_vec(numel(shape), seed + i as u64, scale))
            .collect()
    };
    let init = values_from(300, 1.0);
    let grads = [values_from(400, 0.5), values_from(500, 0.5)];

    let (params, named) = make_params(&rig, &layout, &init);
    let mut muon = new_muon(&rig, &named);
    muon.set_batch_bytes(batch_bytes);
    assert_eq!(muon.matrix_count(), layout.len());
    for step in &grads {
        set_grads(&rig, &params, step);
        muon.try_step(&params).expect("step");
    }
    let together = weights_of(&rig, &params);

    for (at, entry) in layout.iter().enumerate() {
        let (params, named) = make_params(
            &rig,
            std::slice::from_ref(entry),
            std::slice::from_ref(&init[at]),
        );
        let mut muon = new_muon(&rig, &named);
        for step in &grads {
            set_grads(&rig, &params, std::slice::from_ref(&step[at]));
            muon.try_step(&params).expect("step");
        }
        let alone = read(&rig, &params[0].data);
        assert!(alone.iter().all(|v| v.is_finite()), "{}", entry.0);
        assert!(bits(&alone) == bits(&together[at]), "{}", entry.0);
    }
}

/// The norms of the updates of one shape are finished in one dispatch, however
/// many matrices have that shape and however many batches they take. Five of
/// 48 x 96 and three of 64 x 64 go two to a batch.
#[test]
#[ignore = "needs a GPU"]
fn the_norms_of_one_shape_are_finished_in_one_dispatch() {
    let Some(rig) = timed_rig() else {
        return;
    };
    let layout: Vec<(String, Vec<usize>)> = (0..8)
        .map(|i| {
            let shape = if i < 5 { [48, 96] } else { [64, 64] };
            (
                format!("model.layers.{i}.mlp.up_proj.weight"),
                shape.to_vec(),
            )
        })
        .collect();
    let values_from = |seed: u64| -> Vec<Vec<f32>> {
        layout
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| rand_vec(numel(shape), seed + i as u64, 1.0))
            .collect()
    };
    let (params, named) = make_params(&rig, &layout, &values_from(600));
    let mut muon = new_muon(&rig, &named);
    muon.set_batch_bytes(2 * 4 * (2 * 48 * 96 + 5 * 48 * 48));
    assert_eq!(muon.matrix_count(), layout.len());
    set_grads(&rig, &params, &values_from(700));

    rig.ctx.synchronize();
    let before = rig.ctx.kernel_times();
    muon.try_step(&params).expect("step");
    rig.ctx.synchronize();
    let times = rig.ctx.kernel_times().since(&before);
    let dispatches: BTreeMap<&str, u64> = times
        .by_gpu_time()
        .into_iter()
        .map(|(name, time)| (name, time.dispatches))
        .collect();

    assert_eq!(
        dispatches.get("muon_finish_norms"),
        Some(&2),
        "{dispatches:?}"
    );
    assert_eq!(dispatches.get("muon_inverse_norm"), None, "{dispatches:?}");
    // The momentum pass sums the squares itself.
    assert_eq!(
        dispatches.get("sum_squares_partial"),
        None,
        "{dispatches:?}"
    );
    for once_a_matrix in ["muon_momentum", "muon_scale_into"] {
        assert_eq!(dispatches.get(once_a_matrix), Some(&8), "{dispatches:?}");
    }
}

/// A step records all its work into one submission, however long, and gives
/// it to the device when it ends; under a hold of the caller's it submits
/// nothing. With kernel timing, whose slots one submission of this length
/// would run out of, it submits as the recording fills and still runs.
#[test]
#[ignore = "needs a GPU"]
fn a_step_goes_to_the_device_in_one_submission() {
    let layout: Vec<(String, Vec<usize>)> = (0..16)
        .map(|i| (format!("model.layers.{i}.mlp.up_proj.weight"), vec![48, 96]))
        .collect();
    let values_from = |seed: u64| -> Vec<Vec<f32>> {
        layout
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| rand_vec(numel(shape), seed + i as u64, 1.0))
            .collect()
    };
    let prepare = |rig: &Rig| {
        let (params, named) = make_params(rig, &layout, &values_from(800));
        let mut muon = new_muon(rig, &named);
        // A batch to each matrix: more dispatches than one submission of the
        // context's own takes.
        muon.set_batch_bytes(1);
        set_grads(rig, &params, &values_from(900));
        muon.try_step(&params).expect("the first step");
        set_grads(rig, &params, &values_from(1000));
        rig.ctx.flush();
        (params, muon)
    };

    let rig = rig();
    let (params, mut muon) = prepare(&rig);
    let before = rig.ctx.gpu_counters();
    muon.try_step(&params).expect("step");
    let step = rig.ctx.gpu_counters().since(&before);
    assert!(step.dispatches > 256, "{}", step.dispatches);
    assert_eq!(step.submits, 1);

    set_grads(&rig, &params, &values_from(1100));
    let held = rig.ctx.hold().expect("hold");
    let before = rig.ctx.gpu_counters();
    muon.try_step(&params).expect("step under a hold");
    assert_eq!(rig.ctx.gpu_counters().since(&before).submits, 0);
    drop(held);
    for param in &params {
        assert!(read(&rig, &param.data).iter().all(|v| v.is_finite()));
    }

    let Some(timed) = timed_rig() else {
        return;
    };
    let (params, mut muon) = prepare(&timed);
    let before = timed.ctx.gpu_counters();
    muon.try_step(&params).expect("step with kernel timing");
    let submits = timed.ctx.gpu_counters().since(&before).submits;
    assert!(submits > 1, "{submits}");
}

#[test]
#[ignore = "needs a GPU"]
fn state_of_the_other_optimizer_or_the_wrong_shape_is_refused() {
    let rig = rig();
    let init = initial_weights();
    let (params, named) = make_params(&rig, &layout(), &init);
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
    let mut adamw = AdamW::new(Arc::clone(&rig.engine), ADAM_LR);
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
