//! The persistent loop (`engine.sram_loop_forward` and `_backward`, and the
//! `_train` pair that saves its steps): the forward against the same steps as
//! ordinary ops and against an f64 host reference, finite-difference gradient
//! checks of both backwards, the widest rows a workgroup holds, what a
//! training step allocates, and the calls the kernels refuse.
//!
//! These need a GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_sram_loop -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)]

use ferrotensor_backend::{
    ComputeEngine, DType, LoopAct, LoopGrads, LoopSaved, LoopSpec, LoopWeights, SramLoopError,
    UnifiedTensor, WgpuContext,
};

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

const EPS: f32 = 1e-5;
/// Largest difference of a forward value from the ordinary ops and from the
/// reference, relative to the value or absolute below 1.
const FORWARD_TOL: f64 = 5e-5;
/// The same for gradients.
const GRAD_TOL: f64 = 1e-4;

const ACTS: [LoopAct; 5] = [
    LoopAct::Identity,
    LoopAct::Relu,
    LoopAct::Silu,
    LoopAct::GeluTanh,
    LoopAct::GeluErf,
];

/// Places of the tensors in `Case::values` and in a list of gradients.
const H: usize = 0;
const S: usize = 1;
const W: usize = 2;
const B: usize = 3;
const WG: usize = 4;
const BG: usize = 5;
const NAMES: [&str; 6] = ["h", "norm", "linear", "bias", "gate", "gate bias"];

fn spec(steps: u32, act: LoopAct, residual: bool) -> LoopSpec {
    LoopSpec {
        steps,
        eps: EPS,
        act,
        residual,
    }
}

/// Deterministic pseudo-random values in [-1, 1).
fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The inputs of one loop on the host.
struct Case {
    rows: usize,
    hidden: usize,
    /// h, s, W, b and, gated, Wg and bg.
    values: Vec<Vec<f32>>,
    /// The gradient of the last state: the loss is `sum(cotangent * out)`.
    cotangent: Vec<f32>,
}

impl Case {
    fn new(rows: usize, hidden: usize, gated: bool, seed: u64) -> Self {
        let matrix = |seed| {
            let scale = 2.0 / (hidden as f32).sqrt();
            let mut w = rand_vec(hidden * hidden, seed);
            w.iter_mut().for_each(|x| *x *= scale);
            w
        };
        let mut values = vec![
            rand_vec(rows * hidden, seed),
            rand_vec(hidden, seed + 1)
                .iter()
                .map(|x| 1.0 + 0.5 * x)
                .collect(),
            matrix(seed + 2),
            rand_vec(hidden, seed + 3),
        ];
        if gated {
            values.push(matrix(seed + 4));
            values.push(rand_vec(hidden, seed + 5));
        }
        Self {
            rows,
            hidden,
            values,
            cotangent: rand_vec(rows * hidden, seed + 6),
        }
    }

    fn shape(&self, at: usize) -> Vec<usize> {
        match at {
            H => vec![self.rows, self.hidden],
            W | WG => vec![self.hidden, self.hidden],
            _ => vec![self.hidden],
        }
    }

    fn upload(&self, ctx: &WgpuContext) -> Vec<UnifiedTensor> {
        self.values
            .iter()
            .enumerate()
            .map(|(at, v)| UnifiedTensor::new(ctx, v, &self.shape(at)))
            .collect()
    }

    fn reference(&self) -> Vec<Vec<f64>> {
        self.values
            .iter()
            .map(|t| t.iter().map(|&x| f64::from(x)).collect())
            .collect()
    }

    fn cotangent_f64(&self) -> Vec<f64> {
        self.cotangent.iter().map(|&x| f64::from(x)).collect()
    }
}

fn weights(t: &[UnifiedTensor]) -> LoopWeights<'_> {
    LoopWeights {
        norm: &t[S],
        linear: &t[W],
        bias: &t[B],
        gate: t.get(WG..=BG).map(|g| (&g[0], &g[1])),
    }
}

// The f64 reference: the loop row by row on the host.

/// erf as `2/sqrt(pi) e^(-x^2) sum 2^n x^(2n+1) / (1 * 3 * ... * (2n+1))`,
/// whose terms are all of one sign.
fn erf(x: f64) -> f64 {
    if x.abs() > 6.0 {
        return x.signum();
    }
    let (mut term, mut sum, mut odd) = (x, x, 1.0);
    while term.abs() > 1e-17 * sum.abs() {
        odd += 2.0;
        term *= 2.0 * x * x / odd;
        sum += term;
    }
    std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp() * sum
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `sqrt(2 / pi)` and the cubic coefficient of the tanh GELU.
const GELU_C: f64 = 0.797_884_560_802_865_4;
const GELU_A: f64 = 0.044_715;

fn act(act: LoopAct, x: f64) -> f64 {
    match act {
        LoopAct::Identity => x,
        LoopAct::Relu => x.max(0.0),
        LoopAct::Silu => x * sigmoid(x),
        LoopAct::GeluTanh => 0.5 * x * (1.0 + (GELU_C * (x + GELU_A * x * x * x)).tanh()),
        LoopAct::GeluErf => x * 0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2)),
    }
}

fn slope(act: LoopAct, x: f64) -> f64 {
    match act {
        LoopAct::Identity => 1.0,
        LoopAct::Relu => f64::from(u8::from(x > 0.0)),
        LoopAct::Silu => sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x))),
        LoopAct::GeluTanh => {
            let t = (GELU_C * (x + GELU_A * x * x * x)).tanh();
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x)
        }
        LoopAct::GeluErf => {
            let density = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
            0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2)) + x * density
        }
    }
}

/// `x @ w + b` for one row.
fn row_matmul(x: &[f64], w: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = b.to_vec();
    for (&x, row) in x.iter().zip(w.chunks_exact(b.len())) {
        for (o, &w) in out.iter_mut().zip(row) {
            *o += x * w;
        }
    }
    out
}

/// What one step computes for one row.
struct Step {
    m: f64,
    n: Vec<f64>,
    a: Vec<f64>,
    /// Empty without a gate.
    g: Vec<f64>,
    /// What the activation is applied to.
    u: Vec<f64>,
    next: Vec<f64>,
}

fn step(p: &[Vec<f64>], h: &[f64], spec: LoopSpec) -> Step {
    let mean = h.iter().map(|x| x * x).sum::<f64>() / h.len() as f64;
    let m = 1.0 / (mean + f64::from(spec.eps)).sqrt();
    let n: Vec<f64> = h.iter().zip(&p[S]).map(|(h, s)| m * h * s).collect();
    let a = row_matmul(&n, &p[W], &p[B]);
    let g = if p.len() > WG {
        row_matmul(&n, &p[WG], &p[BG])
    } else {
        Vec::new()
    };
    let u: Vec<f64> = if g.is_empty() {
        a.clone()
    } else {
        g.iter().zip(&a).map(|(&g, a)| g * sigmoid(g) * a).collect()
    };
    let next = h
        .iter()
        .zip(&u)
        .map(|(h, &u)| act(spec.act, u) + if spec.residual { *h } else { 0.0 })
        .collect();
    Step {
        m,
        n,
        a,
        g,
        u,
        next,
    }
}

fn reference_forward(p: &[Vec<f64>], hidden: usize, spec: LoopSpec) -> Vec<f64> {
    p[H].chunks_exact(hidden)
        .flat_map(|row| {
            let mut h = row.to_vec();
            for _ in 0..spec.steps {
                h = step(p, &h, spec).next;
            }
            h
        })
        .collect()
}

fn reference_loss(p: &[Vec<f64>], c: &[f64], hidden: usize, spec: LoopSpec) -> f64 {
    let out = reference_forward(p, hidden, spec);
    out.iter().zip(c).map(|(o, c)| o * c).sum()
}

/// The gradients of [`reference_loss`] for every tensor of `p`, by the chain
/// rule with every state kept.
fn reference_backward(p: &[Vec<f64>], c: &[f64], hidden: usize, spec: LoopSpec) -> Vec<Vec<f64>> {
    let mut grads: Vec<Vec<f64>> = p.iter().map(|t| vec![0.0; t.len()]).collect();
    for (row, cotangent) in c.chunks_exact(hidden).enumerate() {
        let mut states = vec![p[H][row * hidden..][..hidden].to_vec()];
        for k in 1..spec.steps as usize {
            let next = step(p, &states[k - 1], spec).next;
            states.push(next);
        }
        let mut lambda = cotangent.to_vec();
        for h in states.iter().rev() {
            let st = step(p, h, spec);
            let dz: Vec<f64> = lambda
                .iter()
                .zip(&st.u)
                .map(|(l, &u)| l * slope(spec.act, u))
                .collect();
            let (da, dg): (Vec<f64>, Vec<f64>) = if st.g.is_empty() {
                (dz, Vec::new())
            } else {
                let da = dz.iter().zip(&st.g).map(|(d, &g)| d * g * sigmoid(g));
                let dg = dz
                    .iter()
                    .zip(&st.g)
                    .zip(&st.a)
                    .map(|((d, &g), a)| d * sigmoid(g) * (1.0 + g * (1.0 - sigmoid(g))) * a);
                (da.collect(), dg.collect())
            };
            let mut dn = vec![0.0; hidden];
            for (matrix, bias, d) in [(W, B, &da), (WG, BG, &dg)] {
                if d.is_empty() {
                    continue;
                }
                let rows = grads[matrix].chunks_exact_mut(hidden);
                let weights = p[matrix].chunks_exact(hidden);
                for (((dw, w), &n), dn) in rows.zip(weights).zip(&st.n).zip(&mut dn) {
                    dw.iter_mut().zip(d).for_each(|(dw, d)| *dw += n * d);
                    *dn += w.iter().zip(d).map(|(w, d)| w * d).sum::<f64>();
                }
                grads[bias].iter_mut().zip(d).for_each(|(b, d)| *b += d);
            }
            for ((ds, h), dn) in grads[S].iter_mut().zip(h).zip(&dn) {
                *ds += st.m * h * dn;
            }
            let shdn: f64 = p[S]
                .iter()
                .zip(h)
                .zip(&dn)
                .map(|((s, h), dn)| s * h * dn)
                .sum();
            let cube = st.m * st.m * st.m / hidden as f64;
            for ((((l, s), h), dn), keep) in lambda
                .iter_mut()
                .zip(&p[S])
                .zip(h)
                .zip(&dn)
                .zip(std::iter::repeat(spec.residual))
            {
                let through = st.m * s * dn - cube * h * shdn;
                *l = through + if keep { *l } else { 0.0 };
            }
        }
        grads[H][row * hidden..][..hidden].copy_from_slice(&lambda);
    }
    grads
}

// The GPU side.

fn setup() -> (WgpuContext, ComputeEngine) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    (ctx, engine)
}

fn host(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

fn gpu_forward(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    t: &[UnifiedTensor],
    spec: LoopSpec,
) -> Vec<f32> {
    let out = UnifiedTensor::empty(ctx, &t[H].shape);
    engine
        .sram_loop_forward(ctx, &t[H], &weights(t), spec, &out)
        .unwrap();
    host(ctx, &out)
}

/// The kernel's gradients, in the order of `Case::values`.
fn gpu_backward(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    t: &[UnifiedTensor],
    cotangent: &UnifiedTensor,
    spec: LoopSpec,
) -> Vec<Vec<f32>> {
    let grads = engine
        .sram_loop_backward(ctx, &t[H], cotangent, &weights(t), spec)
        .unwrap();
    read_gradients(ctx, t, grads)
}

/// The pair the tape runs: a forward that saves its steps and the backward of
/// what it saved. Returns the last state and the gradients, in the order of
/// `Case::values`.
fn gpu_train(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    t: &[UnifiedTensor],
    cotangent: &UnifiedTensor,
    spec: LoopSpec,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let out = UnifiedTensor::empty(ctx, &t[H].shape);
    let saved = engine
        .sram_loop_forward_train(ctx, &t[H], &weights(t), spec, &out)
        .unwrap();
    assert_eq!(saved.reads_saved_steps(), spec.steps <= 8, "{spec:?}");
    let grads = engine
        .sram_loop_backward_train(ctx, &t[H], cotangent, &weights(t), &saved)
        .unwrap();
    (host(ctx, &out), read_gradients(ctx, t, grads))
}

fn read_gradients(ctx: &WgpuContext, t: &[UnifiedTensor], grads: LoopGrads) -> Vec<Vec<f32>> {
    let mut out = vec![grads.hidden, grads.norm, grads.linear, grads.bias];
    if let Some((gate, gate_bias)) = grads.gate {
        out.extend([gate, gate_bias]);
    }
    out.iter()
        .zip(t)
        .map(|(grad, input)| {
            assert_eq!(
                grad.shape, input.shape,
                "a gradient takes its tensor's shape"
            );
            host(ctx, grad)
        })
        .collect()
}

/// The same steps as ordinary ops of the engine.
fn ordinary_ops(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    case: &Case,
    spec: LoopSpec,
) -> Vec<f32> {
    let t = case.upload(ctx);
    let shape = [case.rows, case.hidden];
    let new = || UnifiedTensor::empty(ctx, &shape);
    let repeat = |bias: &[f32]| UnifiedTensor::new(ctx, &bias.repeat(case.rows), &shape);
    let bias = repeat(&case.values[B]);
    let gate_bias = case.values.get(BG).map(|b| repeat(b));
    let linear = |n: &UnifiedTensor, matrix: &UnifiedTensor, bias: &UnifiedTensor| {
        let (product, sum) = (new(), new());
        engine.matmul(ctx, n, matrix, &product);
        engine.add(ctx, &product, bias, &sum);
        sum
    };
    let mut x = t[H].clone();
    for _ in 0..spec.steps {
        let n = new();
        engine.rms_norm_eps(ctx, &x, &t[S], &n, spec.eps);
        let mut u = linear(&n, &t[W], &bias);
        if let Some(gate_bias) = &gate_bias {
            let gated = new();
            engine.silu_gate_fused(ctx, &linear(&n, &t[WG], gate_bias), &u, &gated);
            u = gated;
        }
        let v = new();
        match spec.act {
            LoopAct::Identity => {}
            LoopAct::Relu => engine.relu(ctx, &u, &v),
            LoopAct::Silu => engine.silu(ctx, &u, &v),
            LoopAct::GeluTanh => engine.gelu_tanh(ctx, &u, &v),
            LoopAct::GeluErf => engine.gelu_erf(ctx, &u, &v),
        }
        let v = if spec.act == LoopAct::Identity { u } else { v };
        x = if spec.residual {
            let sum = new();
            engine.add(ctx, &x, &v, &sum);
            sum
        } else {
            v
        };
    }
    host(ctx, &x)
}

/// The largest `|got - want| / max(1, |want|)`.
#[track_caller]
fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "length");
    got.iter()
        .zip(want)
        .map(|(&got, &want)| (f64::from(got) - want).abs() / want.abs().max(1.0))
        // A NaN stays the worst.
        .fold(
            0.0,
            |worst, e| if e.is_nan() || e > worst { e } else { worst },
        )
}

/// The largest error seen and the configuration it came from; a NaN counts as the largest.
#[derive(Default)]
struct Worst {
    error: f64,
    at: String,
}

impl Worst {
    fn keep(&mut self, error: f64, at: &str) {
        if error.is_nan() || error > self.error {
            self.error = error;
            at.clone_into(&mut self.at);
        }
    }
}

#[track_caller]
fn assert_within(what: &str, got: &[f32], want: &[f64], tol: f64) -> f64 {
    let error = worst(got, want);
    // Written so that a NaN fails.
    assert!(error <= tol, "{what}: off by {error:e}, allowed {tol:e}");
    error
}

/// Forward and gradients of one case, from both backwards, against the f64
/// reference; returns the largest error of each.
#[track_caller]
fn check_against_reference(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    case: &Case,
    spec: LoopSpec,
) -> (f64, f64) {
    let t = case.upload(ctx);
    let p = case.reference();
    let what = format!(
        "rows {} width {} gated {} {spec:?}",
        case.rows,
        case.hidden,
        case.values.len() > WG
    );
    let out = gpu_forward(ctx, engine, &t, spec);
    let want = reference_forward(&p, case.hidden, spec);
    let forward = assert_within(&what, &out, &want, FORWARD_TOL);

    let cotangent = UnifiedTensor::new(ctx, &case.cotangent, &[case.rows, case.hidden]);
    let got = gpu_backward(ctx, engine, &t, &cotangent, spec);
    let (trained_out, trained) = gpu_train(ctx, engine, &t, &cotangent, spec);
    let want_out = reference_forward(&p, case.hidden, spec);
    let forward = forward.max(assert_within(
        &format!("{what}: the saving forward"),
        &trained_out,
        &want_out,
        FORWARD_TOL,
    ));
    let want = reference_backward(&p, &case.cotangent_f64(), case.hidden, spec);
    assert_eq!(got.len(), want.len(), "{what}");
    assert_eq!(trained.len(), want.len(), "{what}");
    let mut backward = 0.0f64;
    for (((got, trained), want), name) in got.iter().zip(&trained).zip(&want).zip(NAMES) {
        let error = assert_within(&format!("{what}: grad of {name}"), got, want, GRAD_TOL);
        let what = format!("{what}: grad of {name}, training pair");
        backward = backward
            .max(error)
            .max(assert_within(&what, trained, want, GRAD_TOL));
    }
    (forward, backward)
}

/// The root mean square of the errors whose largest [`worst`] returns.
fn rms_error(got: &[f32], want: &[f64]) -> f64 {
    let squares = got
        .iter()
        .zip(want)
        .map(|(&got, &want)| ((f64::from(got) - want) / want.abs().max(1.0)).powi(2));
    (squares.sum::<f64>() / got.len() as f64).sqrt()
}

/// Prints how the error of the loop kernel and of the ordinary ops grows over
/// steps 1 to 8 of a case. `loop` is the state after that many steps, `alone`
/// is that one step started from the reference's state, so it holds only what
/// the step itself adds.
fn print_error_by_step(ctx: &WgpuContext, engine: &ComputeEngine, case: &Case, spec: LoopSpec) {
    let gated = case.values.len() > WG;
    eprintln!("error by step, gated {gated} {spec:?}: largest (root mean square)");
    let mut before = case.values[H].clone();
    for steps in 1..=8 {
        let whole = LoopSpec { steps, ..spec };
        let one = LoopSpec { steps: 1, ..spec };
        let from_reference = Case {
            rows: case.rows,
            hidden: case.hidden,
            values: std::iter::once(before)
                .chain(case.values[S..].iter().cloned())
                .collect(),
            cotangent: case.cotangent.clone(),
        };
        let mut line = format!("  step {steps}:");
        for (name, case, spec) in [("loop", case, whole), ("alone", &from_reference, one)] {
            let want = reference_forward(&case.reference(), case.hidden, spec);
            let kernel = gpu_forward(ctx, engine, &case.upload(ctx), spec);
            let ops = ordinary_ops(ctx, engine, case, spec);
            for (side, got) in [("kernel", &kernel), ("ops", &ops)] {
                line += &format!(
                    " {name} {side} {:.2e} ({:.2e})",
                    worst(got, &want),
                    rms_error(got, &want)
                );
            }
        }
        eprintln!("{line}");
        before = reference_forward(&case.reference(), case.hidden, whole)
            .iter()
            .map(|&x| x as f32)
            .collect();
    }
}

/// Prints whether eight dispatches of one step end in the same bits as one
/// dispatch of eight steps, and the error after eight steps of the loop kernel
/// and of the ordinary ops over 32 seeds, since one seed can be a lucky one for
/// either side.
fn print_error_by_seed(ctx: &WgpuContext, engine: &ComputeEngine, spec: LoopSpec) {
    let (mut kernel_worse, mut log_ratio, mut same_bits) = (0, 0.0, 0);
    let (mut kernel_errors, mut ops_errors) = (Vec::new(), Vec::new());
    for seed in 0..32 {
        let mut case = Case::new(5, 64, true, 11 + 100 * seed);
        let want = reference_forward(&case.reference(), case.hidden, spec);
        let kernel = gpu_forward(ctx, engine, &case.upload(ctx), spec);
        let ops = ordinary_ops(ctx, engine, &case, spec);
        let (k, o) = (rms_error(&kernel, &want), rms_error(&ops, &want));
        kernel_worse += usize::from(k > o);
        log_ratio += (k / o).ln();
        kernel_errors.push(worst(&kernel, &want));
        ops_errors.push(worst(&ops, &want));
        for _ in 0..spec.steps {
            case.values[H] = gpu_forward(
                ctx,
                engine,
                &case.upload(ctx),
                LoopSpec { steps: 1, ..spec },
            );
        }
        same_bits += usize::from(
            case.values[H]
                .iter()
                .zip(&kernel)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        );
    }
    eprintln!("error by seed, gated true {spec:?}, 32 seeds:");
    eprintln!("  one-step dispatches end in the bits of the whole loop: {same_bits} of 32");
    eprintln!(
        "  kernel worse than ops: {kernel_worse} of 32, geometric mean of the ratio {:.2}",
        (log_ratio / 32.0).exp()
    );
    for (side, errors) in [("kernel", &mut kernel_errors), ("ops", &mut ops_errors)] {
        errors.sort_by(f64::total_cmp);
        let all: Vec<String> = errors.iter().map(|e| format!("{e:.1e}")).collect();
        eprintln!("  largest error, {side}, sorted: {}", all.join(" "));
    }
}

/// Which side computes a part of a step.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Kernel,
    Ops,
}

/// One step of the loop kernel with neither gate, activation nor residual:
/// `norm(h) * s @ w + b`.
fn kernel_linear(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    (h, s, w, b): (&[f32], &[f32], &[f32], &[f32]),
    eps: f32,
) -> Vec<f32> {
    let hidden = s.len();
    let t = [
        UnifiedTensor::new(ctx, h, &[h.len() / hidden, hidden]),
        UnifiedTensor::new(ctx, s, &[hidden]),
        UnifiedTensor::new(ctx, w, &[hidden, hidden]),
        UnifiedTensor::new(ctx, b, &[hidden]),
    ];
    let one = LoopSpec {
        eps,
        ..spec(1, LoopAct::Identity, false)
    };
    gpu_forward(ctx, engine, &t, one)
}

fn identity(hidden: usize) -> Vec<f32> {
    let mut w = vec![0.0; hidden * hidden];
    w.iter_mut().step_by(hidden + 1).for_each(|x| *x = 1.0);
    w
}

/// The normalized rows of `h`. The kernel's come out of a step whose matrix is
/// the identity, so its products only add zeros.
fn norm_by(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    side: Side,
    case: &Case,
    h: &[f32],
) -> Vec<f32> {
    let hidden = case.hidden;
    if side == Side::Kernel {
        let zeros = vec![0.0; hidden];
        let inputs = (h, &case.values[S][..], &identity(hidden)[..], &zeros[..]);
        return kernel_linear(ctx, engine, inputs, EPS);
    }
    let shape = [h.len() / hidden, hidden];
    let out = UnifiedTensor::empty(ctx, &shape);
    let s = UnifiedTensor::new(ctx, &case.values[S], &[hidden]);
    engine.rms_norm_eps(ctx, &UnifiedTensor::new(ctx, h, &shape), &s, &out, EPS);
    host(ctx, &out)
}

/// `n @ w + b`. The kernel gets each row of `n` as the scale of a row of ones,
/// whose norm without an epsilon is exactly 1.
fn linear_by(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    side: Side,
    n: &[f32],
    (w, b): (&[f32], &[f32]),
) -> Vec<f32> {
    let hidden = b.len();
    if side == Side::Kernel {
        let ones = vec![1.0; hidden];
        return n
            .chunks_exact(hidden)
            .flat_map(|row| kernel_linear(ctx, engine, (&ones, row, w, b), 0.0))
            .collect();
    }
    let rows = n.len() / hidden;
    let shape = [rows, hidden];
    let (product, sum) = (
        UnifiedTensor::empty(ctx, &shape),
        UnifiedTensor::empty(ctx, &shape),
    );
    let w = UnifiedTensor::new(ctx, w, &[hidden, hidden]);
    engine.matmul(ctx, &UnifiedTensor::new(ctx, n, &shape), &w, &product);
    let b = UnifiedTensor::new(ctx, &b.repeat(rows), &shape);
    engine.add(ctx, &product, &b, &sum);
    host(ctx, &sum)
}

/// `relu(silu(g) * a)` by the ordinary ops.
fn gate_by_ops(ctx: &WgpuContext, engine: &ComputeEngine, g: &[f32], a: &[f32]) -> Vec<f32> {
    let shape = [a.len()];
    let (gated, out) = (
        UnifiedTensor::empty(ctx, &shape),
        UnifiedTensor::empty(ctx, &shape),
    );
    engine.silu_gate_fused(
        ctx,
        &UnifiedTensor::new(ctx, g, &shape),
        &UnifiedTensor::new(ctx, a, &shape),
        &gated,
    );
    engine.relu(ctx, &gated, &out);
    host(ctx, &out)
}

/// Prints which sum of a step loses accuracy, over 32 gated ReLU cases: the
/// error of the norm and of the products of each side on the same inputs, and
/// the error after eight steps for each pairing of the kernel's and the
/// ordinary ops' norm and products, with the gate always by the ordinary ops.
fn print_error_by_part(ctx: &WgpuContext, engine: &ComputeEngine) {
    const SEEDS: usize = 32;
    const SIDES: [(Side, &str); 2] = [(Side::Kernel, "kernel"), (Side::Ops, "ops")];
    let whole = spec(8, LoopAct::Relu, false);
    // Per side: mean square and largest error of the norm, of the common factor
    // of a normalized row, and of the products.
    let mut squares = [[0.0f64; 3]; 2];
    let mut largest = [[0.0f64; 3]; 2];
    // Per pairing: the errors after eight steps.
    let mut chains: [Vec<(f64, f64)>; 4] = Default::default();
    let (mut exact_ones, mut kernel_bits, mut ops_bits) = (0, 0, 0);
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    for seed in 0..SEEDS {
        let case = Case::new(5, 64, true, 11 + 100 * seed as u64);
        let p = case.reference();
        let hidden = case.hidden;
        let matrices = [(W, B), (WG, BG)];
        let mut state = case.values[H].clone();
        let zeros = vec![0.0; hidden];
        for _ in 0..whole.steps {
            let state64: Vec<f64> = state.iter().map(|&x| f64::from(x)).collect();
            let rows: Vec<Step> = state64
                .chunks_exact(hidden)
                .map(|h| step(&p, h, whole))
                .collect();
            let want: Vec<f64> = rows.iter().flat_map(|r| r.n.clone()).collect();
            // The same input for the products of both sides.
            let n: Vec<f32> = want.iter().map(|&x| x as f32).collect();
            let back = linear_by(ctx, engine, Side::Kernel, &n, (&identity(hidden), &zeros));
            exact_ones += usize::from(same(&back, &n));
            for (at, (side, _)) in SIDES.into_iter().enumerate() {
                let mut keep = |part: usize, errors: &[f64]| {
                    let sum: f64 = errors.iter().map(|e| e * e).sum();
                    squares[at][part] += sum / errors.len() as f64;
                    let top = errors.iter().fold(0.0f64, |m, e| m.max(e.abs()));
                    largest[at][part] = largest[at][part].max(top);
                };
                let got = norm_by(ctx, engine, side, &case, &state);
                let errors: Vec<f64> = got
                    .iter()
                    .zip(&want)
                    .map(|(&got, want)| f64::from(got) - want)
                    .collect();
                keep(0, &errors);
                let factors: Vec<f64> = errors
                    .chunks_exact(hidden)
                    .zip(want.chunks_exact(hidden))
                    .map(|(e, w)| {
                        let along: f64 = e.iter().zip(w).map(|(e, w)| e * w).sum();
                        along / w.iter().map(|w| w * w).sum::<f64>()
                    })
                    .collect();
                keep(1, &factors);
                let mut errors = Vec::new();
                for (matrix, bias) in matrices {
                    let weights = (&case.values[matrix][..], &case.values[bias][..]);
                    let got = linear_by(ctx, engine, side, &n, weights);
                    for (got, n) in got.chunks_exact(hidden).zip(n.chunks_exact(hidden)) {
                        let n: Vec<f64> = n.iter().map(|&x| f64::from(x)).collect();
                        let want = row_matmul(&n, &p[matrix], &p[bias]);
                        errors.extend(got.iter().zip(&want).map(|(&g, w)| f64::from(g) - w));
                    }
                }
                keep(2, &errors);
            }
            state = rows
                .iter()
                .flat_map(|r| r.next.iter().map(|&x| x as f32))
                .collect();
        }
        let want = reference_forward(&p, hidden, whole);
        for (at, chain) in chains.iter_mut().enumerate() {
            let (norm, products) = (SIDES[at / 2].0, SIDES[at % 2].0);
            let mut x = case.values[H].clone();
            for _ in 0..whole.steps {
                let n = norm_by(ctx, engine, norm, &case, &x);
                let [a, g] = matrices.map(|(matrix, bias)| {
                    let weights = (&case.values[matrix][..], &case.values[bias][..]);
                    linear_by(ctx, engine, products, &n, weights)
                });
                x = gate_by_ops(ctx, engine, &g, &a);
            }
            chain.push((rms_error(&x, &want), worst(&x, &want)));
            if at == 0 {
                let kernel = gpu_forward(ctx, engine, &case.upload(ctx), whole);
                kernel_bits += usize::from(same(&x, &kernel));
            } else if at == 3 {
                ops_bits += usize::from(same(&x, &ordinary_ops(ctx, engine, &case, whole)));
            }
        }
    }
    let steps = SEEDS * whole.steps as usize;
    eprintln!("error by part, gated true {whole:?}, {SEEDS} seeds, {steps} single steps:");
    eprintln!("  the kernel's products got the chosen n exactly: {exact_ones} of {steps}");
    eprintln!("  kernel parts chained end in the kernel's bits: {kernel_bits} of {SEEDS}");
    eprintln!("  ops parts chained end in the ops' bits: {ops_bits} of {SEEDS}");
    for (part, name) in ["norm", "norm, factor of a row", "products"]
        .into_iter()
        .enumerate()
    {
        let rms = [0, 1].map(|side| (squares[side][part] / steps as f64).sqrt());
        eprintln!(
            "  {name}: root mean square (largest), kernel {:.2e} ({:.2e}), ops {:.2e} ({:.2e}), \
             ratio {:.2}",
            rms[0],
            largest[0][part],
            rms[1],
            largest[1][part],
            rms[0] / rms[1]
        );
    }
    for (at, chain) in chains.iter().enumerate() {
        let ratio: f64 = chain
            .iter()
            .zip(&chains[3])
            .map(|(x, ops)| (x.0 / ops.0).ln())
            .sum();
        let worse = chain.iter().zip(&chains[3]).filter(|(x, ops)| x.0 > ops.0);
        eprintln!(
            "  eight steps, norm by {}, products by {}: worse than all ops {} of {SEEDS}, \
             geometric mean of the ratio {:.2}, largest error {:.1e}",
            SIDES[at / 2].1,
            SIDES[at % 2].1,
            worse.count(),
            (ratio / SEEDS as f64).exp(),
            chain.iter().fold(0.0f64, |m, x| m.max(x.1))
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn forward_equals_the_ordinary_ops_and_the_reference() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    let mut kernel_to_ops = Worst::default();
    let mut kernel_to_reference = Worst::default();
    let mut ops_to_reference = Worst::default();
    for (gated, residual) in [(false, false), (false, true), (true, false), (true, true)] {
        // 5 rows of 64: a row's elements belong to several subgroups.
        let case = Case::new(5, 64, gated, 11);
        let t = case.upload(&ctx);
        for act in ACTS {
            for steps in [1, 4, 8] {
                let spec = spec(steps, act, residual);
                let out = gpu_forward(&ctx, &engine, &t, spec);
                let ops = ordinary_ops(&ctx, &engine, &case, spec);
                let ops_f64: Vec<f64> = ops.iter().map(|&x| f64::from(x)).collect();
                let want = reference_forward(&case.reference(), case.hidden, spec);
                let at = format!("gated {gated} {spec:?}");
                kernel_to_ops.keep(worst(&out, &ops_f64), &at);
                kernel_to_reference.keep(worst(&out, &want), &at);
                ops_to_reference.keep(worst(&ops, &want), &at);
            }
        }
    }
    // The case with the largest error on DX12.
    let case = Case::new(5, 64, true, 11);
    print_error_by_step(&ctx, &engine, &case, spec(8, LoopAct::Relu, false));
    print_error_by_seed(&ctx, &engine, spec(8, LoopAct::Relu, false));
    print_error_by_part(&ctx, &engine);
    // All three are printed before any assert, so a failing run reports them.
    for (what, seen) in [
        ("loop kernel vs ordinary ops", &kernel_to_ops),
        ("loop kernel vs f64 reference", &kernel_to_reference),
        ("ordinary ops vs f64 reference", &ops_to_reference),
    ] {
        eprintln!("forward, {what}: {:e} at {}", seen.error, seen.at);
    }
    for (what, seen) in [
        ("loop kernel vs f64 reference", &kernel_to_reference),
        ("loop kernel vs ordinary ops", &kernel_to_ops),
    ] {
        let Worst { error, at } = seen;
        // Written so that a NaN fails.
        assert!(
            *error <= FORWARD_TOL,
            "{what}, {at}: off by {error:e}, allowed {FORWARD_TOL:e}"
        );
    }
}

/// Central differences of the f64 reference's loss for one tensor of `p`.
fn finite_difference(
    p: &mut [Vec<f64>],
    at: usize,
    c: &[f64],
    hidden: usize,
    spec: LoopSpec,
) -> Vec<f64> {
    const STEP: f64 = 1e-6;
    (0..p[at].len())
        .map(|i| {
            let value = p[at][i];
            p[at][i] = value + STEP;
            let up = reference_loss(p, c, hidden, spec);
            p[at][i] = value - STEP;
            let down = reference_loss(p, c, hidden, spec);
            p[at][i] = value;
            (up - down) / (2.0 * STEP)
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn gradients_match_finite_differences() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    for steps in [1, 4, 8] {
        let (mut gpu, mut saved, mut oracle) = (0.0f64, 0.0f64, 0.0f64);
        for (gated, residual) in [(false, false), (false, true), (true, false), (true, true)] {
            let case = Case::new(2, 8, gated, 23);
            let t = case.upload(&ctx);
            let cotangent = UnifiedTensor::new(&ctx, &case.cotangent, &[2, 8]);
            let c = case.cotangent_f64();
            for act in ACTS {
                let spec = spec(steps, act, residual);
                let got = gpu_backward(&ctx, &engine, &t, &cotangent, spec);
                let (_, trained) = gpu_train(&ctx, &engine, &t, &cotangent, spec);
                let mut p = case.reference();
                let analytic = reference_backward(&p, &c, case.hidden, spec);
                assert_eq!(got.len(), p.len());
                assert_eq!(trained.len(), p.len());
                for (at, (got, trained)) in got.iter().zip(&trained).enumerate() {
                    let fd = finite_difference(&mut p, at, &c, case.hidden, spec);
                    let what = format!("gated {gated} {spec:?}: grad of {}", NAMES[at]);
                    gpu = gpu.max(assert_within(&what, got, &fd, GRAD_TOL));
                    let from = format!("{what}, from saved steps");
                    saved = saved.max(assert_within(&from, trained, &fd, GRAD_TOL));
                    // The reference backward the larger tests compare with.
                    for (a, f) in analytic[at].iter().zip(&fd) {
                        let error = (a - f).abs() / f.abs().max(1.0);
                        assert!(error <= 1e-6, "{what}: reference off by {error:e}");
                        oracle = oracle.max(error);
                    }
                }
            }
        }
        eprintln!(
            "K={steps}: worst vs finite difference: replaying kernel {gpu:e}, \
             saved-step kernel {saved:e}, f64 backward {oracle:e}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn rows_and_workgroups_match_the_reference() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    // (rows, width, gated, steps, act, residual)
    let cases = [
        // One row, with the elements of a row on several subgroups.
        (1, 64, false, 8, LoopAct::Silu, true),
        (1, 64, true, 5, LoopAct::GeluTanh, false),
        // 4 rows a workgroup and a last group with one.
        (9, 64, true, 9, LoopAct::GeluErf, true),
        // Narrow rows: many rows a workgroup, more lanes than elements.
        (3, 4, false, 7, LoopAct::Identity, true),
        (70, 8, true, 8, LoopAct::Relu, true),
        // More chunks of rows than gradient slices.
        (20, 1024, false, 2, LoopAct::Silu, true),
    ];
    for (rows, hidden, gated, steps, act, residual) in cases {
        let case = Case::new(rows, hidden, gated, 37);
        let spec = spec(steps, act, residual);
        let (forward, backward) = check_against_reference(&ctx, &engine, &case, spec);
        eprintln!(
            "rows {rows} width {hidden} gated {gated} K={steps} {act:?} residual {residual}: \
             forward {forward:e}, gradients {backward:e}"
        );
    }
}

/// The widest rows the workgroup arrays of each kernel hold: two vectors of
/// the width going forward, four (five with a gate) going back, and the
/// per-row scalars.
fn widest(ctx: &WgpuContext, gated: bool, backward: bool) -> usize {
    let bytes = ctx.profile().max_workgroup_storage_bytes as usize;
    let (vectors, scalars) = match (backward, gated) {
        (false, _) => (2, 16),
        (true, false) => (4, 32),
        (true, true) => (5, 32),
    };
    4 * ((bytes - scalars) / (16 * vectors))
}

#[test]
#[ignore = "needs a GPU"]
fn rows_up_to_the_workgroup_limit_run_and_wider_ones_are_refused() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    for (gated, backward) in [(false, false), (true, false), (false, true), (true, true)] {
        let hidden = widest(&ctx, gated, backward);
        let spec = spec(3, LoopAct::Silu, true);
        let what = format!("width {hidden} gated {gated} backward {backward}");

        // Just under: the kernels run, with the reference's values.
        let case = Case::new(1, hidden, gated, 41);
        let t = case.upload(&ctx);
        engine
            .sram_loop_check(&ctx, &t[H], &weights(&t), spec, backward)
            .expect("the widest row fits");
        if backward {
            let (forward, gradients) = check_against_reference(&ctx, &engine, &case, spec);
            eprintln!("{what}: forward {forward:e}, gradients {gradients:e}");
        } else {
            let out = gpu_forward(&ctx, &engine, &t, spec);
            let want = reference_forward(&case.reference(), hidden, spec);
            let error = assert_within(&what, &out, &want, FORWARD_TOL);
            eprintln!("{what}: forward {error:e}");
        }

        // Just over: refused, and nothing is written.
        let case = Case::new(1, hidden + 4, gated, 43);
        let t = case.upload(&ctx);
        let refused = engine.sram_loop_check(&ctx, &t[H], &weights(&t), spec, backward);
        assert!(
            matches!(refused, Err(SramLoopError::Unsupported(_))),
            "{what} + 4: {refused:?}"
        );
        let before = vec![7.0; hidden + 4];
        if backward {
            let cotangent = UnifiedTensor::new(&ctx, &case.cotangent, &[1, hidden + 4]);
            let refused = engine.sram_loop_backward(&ctx, &t[H], &cotangent, &weights(&t), spec);
            assert!(
                matches!(refused, Err(SramLoopError::Unsupported(_))),
                "{what} + 4"
            );
        } else {
            let out = UnifiedTensor::new(&ctx, &before, &[1, hidden + 4]);
            let refused = engine.sram_loop_forward(&ctx, &t[H], &weights(&t), spec, &out);
            assert!(
                matches!(refused, Err(SramLoopError::Unsupported(_))),
                "{what} + 4: {refused:?}"
            );
            assert_eq!(host(&ctx, &out), before, "{what} + 4 wrote");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_forward_is_one_dispatch_and_a_long_backward_splits() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();

    // Forward: one dispatch however many steps run.
    let case = Case::new(3, 64, true, 47);
    let t = case.upload(&ctx);
    let out = UnifiedTensor::empty(&ctx, &t[H].shape);
    for steps in [1, 8, 32] {
        let spec = spec(steps, LoopAct::Silu, true);
        engine
            .sram_loop_check(&ctx, &t[H], &weights(&t), spec, false)
            .unwrap();
        let before = ctx.gpu_counters();
        engine
            .sram_loop_forward(&ctx, &t[H], &weights(&t), spec, &out)
            .unwrap();
        let dispatches = ctx.gpu_counters().since(&before).dispatches;
        assert_eq!(dispatches, 1, "K={steps}");
    }

    // Backward: more rows of the widest gated width than one dispatch takes.
    // Gradients add over rows, so the two halves, each in one dispatch or
    // more, give what the whole gives.
    let hidden = widest(&ctx, true, true);
    let (rows, half) = (40, 20);
    let case = Case::new(rows, hidden, true, 53);
    let spec = spec(2, LoopAct::Silu, true);
    let part = |from: usize, to: usize| {
        let mut values = case.values.clone();
        values[H] = values[H][from * hidden..to * hidden].to_vec();
        let part = Case {
            rows: to - from,
            hidden,
            values,
            cotangent: case.cotangent[from * hidden..to * hidden].to_vec(),
        };
        let t = part.upload(&ctx);
        let cotangent = UnifiedTensor::new(&ctx, &part.cotangent, &[part.rows, hidden]);
        engine
            .sram_loop_check(&ctx, &t[H], &weights(&t), spec, true)
            .unwrap();
        let before = ctx.gpu_counters();
        let grads = gpu_backward(&ctx, &engine, &t, &cotangent, spec);
        (grads, ctx.gpu_counters().since(&before).dispatches)
    };
    let (whole, dispatches) = part(0, rows);
    let (first, _) = part(0, half);
    let (second, _) = part(half, rows);
    // One dispatch of sums, after at least two of the loop.
    assert!(dispatches >= 3, "{dispatches} dispatches");

    let dh: Vec<f64> = first[H]
        .iter()
        .chain(&second[H])
        .map(|&x| f64::from(x))
        .collect();
    assert_within("grad of h", &whole[H], &dh, GRAD_TOL);
    for at in [S, W, B, WG, BG] {
        let sum: Vec<f64> = first[at]
            .iter()
            .zip(&second[at])
            .map(|(&a, &b)| f64::from(a) + f64::from(b))
            .collect();
        assert_within(NAMES[at], &whole[at], &sum, GRAD_TOL);
    }
}

/// What `f` returns, with the dispatches and submissions it made.
fn counted<T>(ctx: &WgpuContext, f: impl FnOnce() -> T) -> (T, u64, u64) {
    let before = ctx.gpu_counters();
    let out = f();
    let made = ctx.gpu_counters().since(&before);
    (out, made.dispatches, made.submits)
}

#[test]
#[ignore = "needs a GPU"]
fn a_bound_on_the_work_of_a_dispatch_splits_it_without_changing_a_bit() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    // 20 rows of 1024 are 20 chunks for 7 slices, so the windows of the split
    // backward start at many places of the slices; a row is 2 products of the
    // matrix going forward and 7 going back, three rows a dispatch, and 4 from
    // saved steps, five rows a dispatch. 100 rows of 16 are 7 chunks, the last
    // of 4 rows, one a dispatch.
    for (rows, hidden, gated, steps, forward, backward, saved_loops) in [
        (20, 1024, false, 2, 6 << 20, 21 << 20, 4),
        (100, 16, true, 3, 1, 1, 7),
    ] {
        let case = Case::new(rows, hidden, gated, 67);
        let spec = spec(steps, LoopAct::Silu, true);
        let t = case.upload(&ctx);
        let cotangent = UnifiedTensor::new(&ctx, &case.cotangent, &[rows, hidden]);
        engine
            .sram_loop_check(&ctx, &t[H], &weights(&t), spec, true)
            .unwrap();
        let what = format!("{rows} rows of {hidden}");
        let out = UnifiedTensor::empty(&ctx, &t[H].shape);
        let (_, dispatches, _) = counted(&ctx, || {
            engine.sram_loop_forward(&ctx, &t[H], &weights(&t), spec, &out)
        });
        assert_eq!(dispatches, 1, "{what}: whole forward");
        let whole = host(&ctx, &out);
        let out = UnifiedTensor::empty(&ctx, &t[H].shape);
        let (ran, dispatches, submits) = counted(&ctx, || {
            engine.sram_loop_forward_split(&ctx, &t[H], &weights(&t), spec, &out, forward)
        });
        ran.unwrap();
        assert_eq!(dispatches, 7, "{what}: split forward");
        assert!(submits >= 7, "{what}: {submits} submissions going forward");
        assert_eq!(host(&ctx, &out), whole, "{what}: forward");

        let (grads, dispatches, _) = counted(&ctx, || {
            engine.sram_loop_backward(&ctx, &t[H], &cotangent, &weights(&t), spec)
        });
        // One dispatch of the loop and one that adds up its slices.
        assert_eq!(dispatches, 2, "{what}: whole backward");
        let whole = read_gradients(&ctx, &t, grads.unwrap());
        let (grads, dispatches, submits) = counted(&ctx, || {
            engine.sram_loop_backward_split(&ctx, &t[H], &cotangent, &weights(&t), spec, backward)
        });
        assert_eq!(dispatches, 7 + 1, "{what}: split backward");
        assert!(submits >= 7, "{what}: {submits} submissions going back");
        let split = read_gradients(&ctx, &t, grads.unwrap());
        for ((split, whole), name) in split.iter().zip(&whole).zip(NAMES) {
            assert_eq!(split, whole, "{what}: grad of {name}");
        }

        // The pair the tape runs splits the same way.
        let train = |bound: u64| {
            let out = UnifiedTensor::empty(&ctx, &t[H].shape);
            let (saved, ahead, _) = counted(&ctx, || {
                engine.sram_loop_forward_train_split(&ctx, &t[H], &weights(&t), spec, &out, bound)
            });
            (saved.unwrap(), host(&ctx, &out), ahead)
        };
        let back = |saved: &LoopSaved, bound: u64| {
            let (grads, made, _) = counted(&ctx, || {
                engine.sram_loop_backward_train_split(
                    &ctx,
                    &t[H],
                    &cotangent,
                    &weights(&t),
                    saved,
                    bound,
                )
            });
            (read_gradients(&ctx, &t, grads.unwrap()), made)
        };
        let unbounded = u64::MAX;
        let (saved, out_whole, dispatches) = train(unbounded);
        assert!(saved.reads_saved_steps(), "{what}");
        assert_eq!(dispatches, 1, "{what}: whole training forward");
        let (whole, dispatches) = back(&saved, unbounded);
        assert_eq!(dispatches, 2, "{what}: whole training backward");
        let (saved, out_split, dispatches) = train(forward);
        assert_eq!(dispatches, 7, "{what}: split training forward");
        assert_eq!(out_split, out_whole, "{what}: training forward");
        let (split, dispatches) = back(&saved, backward);
        assert_eq!(
            dispatches,
            saved_loops + 1,
            "{what}: split training backward"
        );
        for ((split, whole), name) in split.iter().zip(&whole).zip(NAMES) {
            assert_eq!(split, whole, "{what}: grad of {name}, training pair");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_training_step_allocates_the_same_however_many_steps_run() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    let (rows, hidden) = (64, 64);
    let case = Case::new(rows, hidden, true, 79);
    let t = case.upload(&ctx);
    let cotangent = UnifiedTensor::new(&ctx, &case.cotangent, &[rows, hidden]);
    // h, a and g of eight steps: 384 KiB.
    let saved_bytes = 8 * 3 * 4 * (rows * hidden) as u64;
    let mut first: Option<(Vec<u64>, u64)> = None;
    for steps in [1, 4, 8, 16, 64] {
        let spec = spec(steps, LoopAct::Silu, true);
        let out = UnifiedTensor::empty(&ctx, &t[H].shape);
        ctx.memory().record_lifetimes();
        let saved = engine
            .sram_loop_forward_train(&ctx, &t[H], &weights(&t), spec, &out)
            .unwrap();
        let grads = engine
            .sram_loop_backward_train(&ctx, &t[H], &cotangent, &weights(&t), &saved)
            .unwrap();
        let log = ctx.memory().take_lifetimes().expect("a recording");
        assert_eq!(saved.reads_saved_steps(), steps <= 8, "K={steps}");
        let mut sizes: Vec<u64> = log.buffers.iter().map(|b| b.requested_bytes).collect();
        sizes.sort_unstable();
        eprintln!(
            "K={steps}: {sizes:?} bytes asked, {} at once",
            log.peak_requested_bytes
        );
        assert!(sizes.contains(&saved_bytes), "K={steps}: {sizes:?}");
        match &first {
            Some((want, peak)) => {
                assert_eq!(&sizes, want, "K={steps}");
                assert_eq!(log.peak_requested_bytes, *peak, "K={steps}");
            }
            None => first = Some((sizes, log.peak_requested_bytes)),
        }
        drop((saved, grads));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_call_above_the_bound_of_a_dispatch_takes_two() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    // Just over 2^31 weight reads in all: 8 steps forward, and one step back,
    // which is 3 products of the matrix.
    for (rows, steps, backward) in [(257, 8, false), (683, 1, true)] {
        let case = Case::new(rows, 1024, false, 71);
        let spec = spec(steps, LoopAct::Relu, false);
        let t = case.upload(&ctx);
        engine
            .sram_loop_check(&ctx, &t[H], &weights(&t), spec, backward)
            .unwrap();
        if backward {
            let cotangent = UnifiedTensor::new(&ctx, &case.cotangent, &[rows, 1024]);
            let (grads, dispatches, _) = counted(&ctx, || {
                engine.sram_loop_backward(&ctx, &t[H], &cotangent, &weights(&t), spec)
            });
            grads.unwrap();
            assert_eq!(dispatches, 2 + 1, "{rows} rows back");
        } else {
            let out = UnifiedTensor::empty(&ctx, &t[H].shape);
            let (ran, dispatches, _) = counted(&ctx, || {
                engine.sram_loop_forward(&ctx, &t[H], &weights(&t), spec, &out)
            });
            ran.unwrap();
            assert_eq!(dispatches, 2, "{rows} rows forward");
        }
        ctx.synchronize();
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_loop_too_long_for_a_dispatch_is_refused_however_narrow() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    // One row of 4 reads 16 weights a step: the barriers of its steps are what
    // takes the time.
    let t = Case::new(1, 4, false, 73).upload(&ctx);
    let check = |steps| {
        let spec = spec(steps, LoopAct::Relu, false);
        engine.sram_loop_check(&ctx, &t[H], &weights(&t), spec, false)
    };
    assert_eq!(check(1 << 18), Ok(()));
    let longer = check((1 << 18) + 1);
    assert!(
        matches!(longer, Err(SramLoopError::Unsupported(_))),
        "{longer:?}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn a_backward_of_wide_rows_in_a_large_batch_is_not_side_by_side() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    // Gated rows of 768 have slices of 4.5 MB, seven of them under the cap of
    // 32 MiB: 64 rows run seven at a time, 4 rows all at once.
    for (rows, hidden, parallel) in [(64, 16, true), (64, 768, false), (4, 768, true)] {
        let t = Case::new(rows, hidden, true, 79).upload(&ctx);
        let spec = spec(2, LoopAct::Silu, true);
        let got = engine.sram_loop_backward_is_parallel(&ctx, &t[H], &weights(&t), spec);
        assert_eq!(got, Ok(parallel), "{rows} rows of {hidden}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn calls_the_kernels_do_not_take_are_refused() {
    let _guard = gpu_lock::lock();
    let (ctx, engine) = setup();
    let case = Case::new(2, 8, false, 59);
    let t = case.upload(&ctx);
    let good = spec(2, LoopAct::Relu, false);
    let check =
        |t: &[UnifiedTensor], spec| engine.sram_loop_check(&ctx, &t[H], &weights(t), spec, true);
    let input = |r: Result<(), SramLoopError>| matches!(r, Err(SramLoopError::Input(_)));
    let unsupported =
        |r: Result<(), SramLoopError>| matches!(r, Err(SramLoopError::Unsupported(_)));
    assert!(check(&t, good).is_ok());

    assert!(input(check(&t, spec(0, LoopAct::Relu, false))), "no steps");
    for at in [S, W, B] {
        let mut wrong = t.clone();
        wrong[at] = UnifiedTensor::zeros(&ctx, &[12]);
        assert!(input(check(&wrong, good)), "{} of 12", NAMES[at]);
    }
    let mut wrong = t.clone();
    wrong[W] = UnifiedTensor::empty_with_dtype(&ctx, &[8, 8], DType::FP16);
    assert!(input(check(&wrong, good)), "an f16 matrix");

    // Not a multiple of 4, and too long for one dispatch.
    let narrow = Case::new(2, 6, false, 61).upload(&ctx);
    assert!(unsupported(check(&narrow, good)), "width 6");
    let long = spec(1 << 30, LoopAct::Relu, false);
    assert!(unsupported(check(&t, long)), "K = 2^30");

    // The output may not be an input, and takes h's size.
    let same = engine.sram_loop_forward(&ctx, &t[H], &weights(&t), good, &t[H]);
    assert!(input(same), "out is h");
    let small = UnifiedTensor::zeros(&ctx, &[8]);
    let small = engine.sram_loop_forward(&ctx, &t[H], &weights(&t), good, &small);
    assert!(input(small), "out of 8 values");
    let small = UnifiedTensor::zeros(&ctx, &[8]);
    let small = engine.sram_loop_backward(&ctx, &t[H], &small, &weights(&t), good);
    assert!(
        matches!(small, Err(SramLoopError::Input(_))),
        "a cotangent of 8 values"
    );
}
