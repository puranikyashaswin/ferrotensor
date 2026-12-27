//! [`Tensor::sram_loop`] on the tape: the kernel path and the ordinary-op
//! fallback give the values and gradients of the same steps, the tape takes
//! the kernels only where they were measured faster, and every gradient
//! reaches its own tensor.
//!
//! These need a GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test sram_loop -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::arc_with_non_send_sync)]

use std::sync::Arc;

use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    ComputeEngine, LoopAct, LoopSpec, LoopWeights, SramLoopError, UnifiedTensor, WgpuContext,
};

/// Largest difference from the ops, relative to the value or absolute below 1.
const TOL: f32 = 1e-4;

fn setup() -> (Arc<WgpuContext>, ComputeEngine) {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    (ctx, engine)
}

/// Deterministic values in [-0.5, 0.5).
fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7919 + seed * 104_729) % 1009) as f32 / 1009.0 - 0.5)
        .collect()
}

fn tensor(ctx: &WgpuContext, shape: &[usize], seed: usize) -> UnifiedTensor {
    UnifiedTensor::new(ctx, &values(shape.iter().product(), seed), shape)
}

fn leaf(ctx: &Arc<WgpuContext>, data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, data, shape))
}

/// s, W, b and, gated, Wg and bg of width `width`, as new leaves.
fn weights(ctx: &Arc<WgpuContext>, width: usize, gated: bool) -> Vec<Tensor> {
    let shapes: [&[usize]; 5] = [
        &[width],
        &[width, width],
        &[width],
        &[width, width],
        &[width],
    ];
    let count = if gated { 5 } else { 3 };
    shapes[..count]
        .iter()
        .enumerate()
        .map(|(at, shape)| Tensor::new(ctx.clone(), tensor(ctx, shape, at + 2)))
        .collect()
}

/// The weights of a gated loop as the engine takes them.
fn loop_weights(w: &[Tensor]) -> LoopWeights<'_> {
    LoopWeights {
        norm: &w[0].data,
        linear: &w[1].data,
        bias: &w[2].data,
        gate: Some((&w[3].data, &w[4].data)),
    }
}

fn run(h: &Tensor, w: &[Tensor], spec: LoopSpec, engine: &ComputeEngine) -> Tensor {
    let gate = w.get(3..5).map(|g| (&g[0], &g[1]));
    Tensor::sram_loop(h, &w[0], &w[1], &w[2], gate, spec, engine).expect("the loop runs")
}

/// The steps [`Tensor::sram_loop`] documents, written as ops.
fn as_ops(h: &Tensor, w: &[Tensor], spec: LoopSpec, engine: &ComputeEngine) -> Tensor {
    let shape = h.data.shape.clone();
    let width = w[2].data.shape[0];
    let rows = shape.iter().product::<usize>() / width;
    let ones = UnifiedTensor::new(&h.ctx, &vec![1.0; rows], &[rows, 1]);
    let ones = Tensor::frozen(h.ctx.clone(), ones);
    let linear = |n: &Tensor, matrix: &Tensor, bias: &Tensor| {
        let bias = Tensor::matmul(&ones, &Tensor::reshape(bias, &[1, width]), engine);
        Tensor::add(&Tensor::matmul(n, matrix, engine), &bias, engine)
    };
    let mut x = Tensor::reshape(h, &[rows, width]);
    for _ in 0..spec.steps {
        let n = Tensor::rms_norm(&x, &w[0], spec.eps, engine);
        let mut u = linear(&n, &w[1], &w[2]);
        if let Some(gate) = w.get(3..5) {
            u = Tensor::silu_gate_fused(&linear(&n, &gate[0], &gate[1]), &u, engine);
        }
        let v = match spec.act {
            LoopAct::Identity => u,
            LoopAct::Relu => Tensor::relu(&u, engine),
            LoopAct::Silu => Tensor::silu(&u, engine),
            LoopAct::GeluTanh => Tensor::gelu_tanh(&u, engine),
            LoopAct::GeluErf => Tensor::gelu_erf(&u, engine),
        };
        x = if spec.residual {
            Tensor::add(&x, &v, engine)
        } else {
            v
        };
    }
    Tensor::reshape(&x, &shape)
}

fn read(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

fn gradient(t: &Tensor) -> Vec<f32> {
    let grad = t.grad.borrow();
    read(&t.ctx, grad.as_ref().expect("a gradient"))
}

/// Backward from `out` with a fixed gradient.
fn back(out: &Tensor, engine: &ComputeEngine) {
    *out.grad.borrow_mut() = Some(tensor(&out.ctx, &out.data.shape, 11));
    out.backward(engine);
}

#[track_caller]
fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(want.iter().any(|&x| x != 0.0), "{what}: all zero");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= TOL * w.abs().max(1.0),
            "{what} element {i}: {g} is not {w}"
        );
    }
}

// The f64 reference of the fallback's tests: the loop row by row on the host.

fn host(t: &Tensor) -> Vec<f64> {
    read(&t.ctx, &t.data).into_iter().map(f64::from).collect()
}

/// h, s, W, b and, gated, Wg and bg as the host sees them.
fn host_inputs(h: &Tensor, w: &[Tensor]) -> Vec<Vec<f64>> {
    std::iter::once(h).chain(w).map(host).collect()
}

/// The loop's last states for the inputs `p`, with ReLU or SiLU.
fn reference(p: &[Vec<f64>], spec: LoopSpec) -> Vec<f64> {
    assert!(matches!(spec.act, LoopAct::Relu | LoopAct::Silu));
    let silu = |x: f64| x / (1.0 + (-x).exp());
    let width = p[3].len();
    let linear = |n: &[f64], w: &[f64], b: &[f64]| {
        let mut out = b.to_vec();
        for (&n, row) in n.iter().zip(w.chunks_exact(width)) {
            out.iter_mut().zip(row).for_each(|(out, w)| *out += n * w);
        }
        out
    };
    p[0].chunks_exact(width)
        .flat_map(|row| {
            let mut h = row.to_vec();
            for _ in 0..spec.steps {
                let mean = h.iter().map(|x| x * x).sum::<f64>() / width as f64;
                let m = 1.0 / (mean + f64::from(spec.eps)).sqrt();
                let n: Vec<f64> = h.iter().zip(&p[1]).map(|(h, s)| h * m * s).collect();
                let mut u = linear(&n, &p[2], &p[3]);
                if p.len() > 4 {
                    let g = linear(&n, &p[4], &p[5]);
                    u.iter_mut().zip(g).for_each(|(u, g)| *u *= silu(g));
                }
                for (h, u) in h.iter_mut().zip(u) {
                    let v = if spec.act == LoopAct::Relu {
                        u.max(0.0)
                    } else {
                        silu(u)
                    };
                    *h = v + if spec.residual { *h } else { 0.0 };
                }
            }
            h
        })
        .collect()
}

/// The gradients of `sum(cotangent * out)` of the reference by the chain rule,
/// one for each input, for SiLU without the residual: rows of 1e16 are past
/// what central differences can step.
fn reference_gradients(p: &[Vec<f64>], cotangent: &[f64], spec: LoopSpec) -> Vec<Vec<f64>> {
    assert!(spec.act == LoopAct::Silu && !spec.residual);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let silu = |x: f64| x * sigmoid(x);
    let slope = |x: f64| sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x)));
    let width = p[3].len();
    let mut grads: Vec<Vec<f64>> = p.iter().map(|t| vec![0.0; t.len()]).collect();
    let mut lambda = cotangent.to_vec();
    for steps in (0..spec.steps).rev() {
        // The input of the step being taken back.
        let states = reference(p, LoopSpec { steps, ..spec });
        for (h, lambda) in states
            .chunks_exact(width)
            .zip(lambda.chunks_exact_mut(width))
        {
            let mean = h.iter().map(|x| x * x).sum::<f64>() / width as f64;
            let m = 1.0 / (mean + f64::from(spec.eps)).sqrt();
            let n: Vec<f64> = h.iter().zip(&p[1]).map(|(h, s)| h * m * s).collect();
            let mut dn = vec![0.0; width];
            for j in 0..width {
                // n W + b with the weights at `at`: 2 the linear, 4 the gate.
                let linear = |at: usize| {
                    let products = n.iter().enumerate().map(|(i, n)| n * p[at][i * width + j]);
                    p[at + 1][j] + products.sum::<f64>()
                };
                let a = linear(2);
                let g = (p.len() > 4).then(|| linear(4));
                let dz = lambda[j] * slope(g.map_or(a, |g| silu(g) * a));
                let mut back = |at: usize, d: f64| {
                    for i in 0..width {
                        grads[at][i * width + j] += n[i] * d;
                        dn[i] += p[at][i * width + j] * d;
                    }
                    grads[at + 1][j] += d;
                };
                back(2, g.map_or(dz, |g| dz * silu(g)));
                if let Some(g) = g {
                    back(4, dz * slope(g) * a);
                }
            }
            let shdn: f64 = (0..width).map(|i| p[1][i] * h[i] * dn[i]).sum();
            for i in 0..width {
                grads[1][i] += m * h[i] * dn[i];
                lambda[i] = m * p[1][i] * dn[i] - m.powi(3) * h[i] * shdn / width as f64;
            }
        }
    }
    grads[0] = lambda;
    grads
}

/// The largest difference of `got` from `want` and its element: absolute, or
/// relative to that element of `want`. A NaN sorts above every number.
fn worst(got: &[f32], want: &[f64], relative: bool) -> (f64, usize) {
    got.iter()
        .zip(want)
        .map(|(&got, &want)| match (f64::from(got) - want).abs() {
            off if relative && off != 0.0 => off / want.abs(),
            off => off,
        })
        .zip(0..)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("an element")
}

/// One tensor's lines of a report: the kernel's and the ops' values beside the
/// f64 reference at the element furthest from it, absolutely and relative to
/// it, and whether both are everywhere within `TOL` of the reference's largest
/// value.
///
/// For the rows of 1e16 below: from h to its gradient lie 4 steps of about
/// 2 H + 10 roundings forward and 2 H + 14 back, 224 roundings of 2^-24, and
/// the two terms of dh cancel little (their sizes add up to at most 1.3 of its
/// largest value), so f32 is good to about 2e-5 of that value. A lost
/// projection term is 0.28 of it, 0.02 with the gate.
fn compare(name: &str, kernel: &[f32], ops: &[f32], want: &[f64]) -> (bool, String) {
    assert_eq!([kernel.len(), ops.len()], [want.len(); 2], "{name}: length");
    let size = want.iter().fold(0.0f64, |size, w| size.max(w.abs()));
    let bound = f64::from(TOL) * size;
    let mut lines = format!("  {name}, allowed {bound:.2e}\n");
    for (kind, relative) in [("absolute", false), ("relative", true)] {
        let (k, at_k) = worst(kernel, want, relative);
        let (o, at_o) = worst(ops, want, relative);
        let i = if o.total_cmp(&k).is_gt() { at_o } else { at_k };
        lines += &format!(
            "    {kind}: kernel {k:.2e}, ops {o:.2e}; at {i}: kernel {:e}, ops {:e}, f64 {:e}\n",
            kernel[i], ops[i], want[i]
        );
    }
    let within = [kernel, ops]
        .iter()
        .all(|got| worst(got, want, false).0 <= bound);
    (within, lines)
}

/// `sum(cotangent * out)` of the reference.
fn loss(p: &[Vec<f64>], cotangent: &[f64], spec: LoopSpec) -> f64 {
    let out = reference(p, spec);
    out.iter().zip(cotangent).map(|(o, c)| o * c).sum()
}

/// The central difference of the reference's loss along `direction` in the
/// tensor `at`.
fn derivative(
    p: &mut [Vec<f64>],
    at: usize,
    direction: &[f64],
    cotangent: &[f64],
    spec: LoopSpec,
) -> f64 {
    const STEP: f64 = 1e-7;
    let value = p[at].clone();
    let mut moved = |sign: f64| {
        for ((x, v), d) in p[at].iter_mut().zip(&value).zip(direction) {
            *x = v + sign * STEP * d;
        }
        loss(p, cotangent, spec)
    };
    let difference = (moved(1.0) - moved(-1.0)) / (2.0 * STEP);
    p[at] = value;
    difference
}

/// Every gradient of `inputs` against central differences of the reference,
/// element by element.
#[track_caller]
fn assert_gradients(inputs: &[&Tensor], cotangent: &[f64], spec: LoopSpec) {
    let mut p: Vec<Vec<f64>> = inputs.iter().map(|t| host(t)).collect();
    for (at, input) in inputs.iter().enumerate() {
        let want: Vec<f32> = (0..p[at].len())
            .map(|i| {
                let mut unit = vec![0.0; p[at].len()];
                unit[i] = 1.0;
                derivative(&mut p, at, &unit, cotangent, spec) as f32
            })
            .collect();
        assert_close(&format!("grad of input {at}"), &gradient(input), &want);
    }
}

/// The gradients of `inputs` against central differences of the reference, one
/// for each tensor: along the signs of its gradient, where no two of its errors
/// cancel. For tensors too large to check element by element.
#[track_caller]
fn assert_gradients_along_signs(inputs: &[&Tensor], cotangent: &[f64], spec: LoopSpec) {
    let mut p: Vec<Vec<f64>> = inputs.iter().map(|t| host(t)).collect();
    for (at, input) in inputs.iter().enumerate() {
        let got: Vec<f64> = gradient(input).into_iter().map(f64::from).collect();
        let signs: Vec<f64> = got
            .iter()
            .map(|g| if *g == 0.0 { 0.0 } else { g.signum() })
            .collect();
        let got: f64 = got.iter().zip(&signs).map(|(g, s)| g * s).sum();
        let want = derivative(&mut p, at, &signs, cotangent, spec);
        assert!(
            want > 0.0 && (got - want).abs() <= 1e-4 * want,
            "grad of input {at}: {got} along its signs, the reference {want}"
        );
    }
}

/// One dispatch forward, a state of three dimensions and a graph in front of
/// the loop: the gradients reach the weights and the leaves behind `h`.
#[test]
#[ignore = "needs a GPU"]
fn the_kernel_path_matches_the_ops() {
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 4,
        eps: 1e-5,
        act: LoopAct::GeluTanh,
        residual: true,
    };
    let graph = |ctx: &Arc<WgpuContext>| {
        let q = Tensor::new(ctx.clone(), tensor(ctx, &[6, 16], 0));
        let p = Tensor::new(ctx.clone(), tensor(ctx, &[16, 16], 1));
        let h = Tensor::reshape(&Tensor::matmul(&q, &p, &engine), &[2, 3, 16]);
        let mut leaves = vec![q, p];
        leaves.extend(weights(ctx, 16, true));
        (h, leaves)
    };

    let (h, leaves) = graph(&ctx);
    let before = ctx.gpu_counters();
    let out = run(&h, &leaves[2..], spec, &engine);
    assert_eq!(ctx.gpu_counters().since(&before).dispatches, 1);
    assert_eq!(out.data.shape, [2, 3, 16]);

    let (h_ops, leaves_ops) = graph(&ctx);
    let want = as_ops(&h_ops, &leaves_ops[2..], spec, &engine);
    assert_close("out", &read(&ctx, &out.data), &read(&ctx, &want.data));

    back(&out, &engine);
    back(&want, &engine);
    let names = ["q", "p", "norm", "linear", "bias", "gate", "gate bias"];
    for ((got, want), name) in leaves.iter().zip(&leaves_ops).zip(names) {
        assert_close(name, &gradient(got), &gradient(want));
    }
}

/// A width no kernel takes runs as ordinary ops, with the values and
/// gradients of the reference.
#[test]
#[ignore = "needs a GPU"]
fn a_width_no_kernel_takes_runs_as_ops() {
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 4,
        eps: 1e-5,
        act: LoopAct::Silu,
        residual: false,
    };
    let h = Tensor::new(ctx.clone(), tensor(&ctx, &[3, 6], 0));
    let w = weights(&ctx, 6, true);
    let before = ctx.gpu_counters();
    let out = run(&h, &w, spec, &engine);
    assert!(ctx.gpu_counters().since(&before).dispatches > 1);

    let want = reference(&host_inputs(&h, &w), spec);
    let want: Vec<f32> = want.into_iter().map(|x| x as f32).collect();
    assert_close("out", &read(&ctx, &out.data), &want);

    back(&out, &engine);
    let cotangent: Vec<f64> = values(18, 11).into_iter().map(f64::from).collect();
    let inputs: Vec<&Tensor> = std::iter::once(&h).chain(&w).collect();
    assert_gradients(&inputs, &cotangent, spec);
}

/// Frozen weights get no gradient, and under [`no_grad`] nothing is recorded.
#[test]
#[ignore = "needs a GPU"]
fn frozen_weights_and_no_grad() {
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 4,
        eps: 1e-5,
        act: LoopAct::Relu,
        residual: true,
    };
    let h = Tensor::new(ctx.clone(), tensor(&ctx, &[2, 8], 0));
    let frozen: Vec<Tensor> = weights(&ctx, 8, true)
        .iter()
        .map(|w| Tensor::frozen(ctx.clone(), (*w.data).clone()))
        .collect();

    let before = ctx.gpu_counters();
    let out = run(&h, &frozen, spec, &engine);
    assert_eq!(ctx.gpu_counters().since(&before).dispatches, 1);
    assert!(out.requires_grad && out.creator.is_some());
    back(&out, &engine);
    let cotangent: Vec<f64> = values(16, 11).into_iter().map(f64::from).collect();
    let mut p = host_inputs(&h, &frozen);
    let want: Vec<f32> = (0..16)
        .map(|i| {
            let mut unit = vec![0.0; 16];
            unit[i] = 1.0;
            derivative(&mut p, 0, &unit, &cotangent, spec) as f32
        })
        .collect();
    assert_close("grad of h", &gradient(&h), &want);
    assert!(frozen.iter().all(|w| w.grad.borrow().is_none()));

    // With a frozen state too there is nothing to train, and the node keeps
    // no input's values, like every op of the crate.
    let still = Tensor::frozen(ctx.clone(), (*h.data).clone());
    let out = run(&still, &frozen, spec, &engine);
    assert!(!out.requires_grad);
    let saved = out.creator.expect("the loop's node").inputs();
    assert_eq!(saved.len(), 6);
    assert!(saved.iter().all(|t| read(&ctx, &t.data).len() == 1));

    let trainable = weights(&ctx, 8, true);
    let before = ctx.gpu_counters();
    let off = no_grad(|| run(&h, &trainable, spec, &engine));
    assert_eq!(ctx.gpu_counters().since(&before).dispatches, 1);
    assert!(!off.requires_grad && off.creator.is_none());
    let want = reference(&p, spec).into_iter().map(|x| x as f32);
    assert_close("no_grad", &read(&ctx, &off.data), &want.collect::<Vec<_>>());
}

/// Gradients of the loop and of the ops for a gradient of the last state that
/// is infinite where the ReLU of the last step is off: the ops drop it.
#[test]
#[ignore = "needs a GPU"]
fn an_infinite_gradient_on_an_inactive_relu_is_dropped_as_by_the_ops() {
    const H: usize = 8;
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 4,
        eps: 1e-5,
        act: LoopAct::Relu,
        residual: false,
    };
    // Unit 1 is off in every step: its update stays near -100, and the gate
    // near 100 keeps the product negative.
    let (mut bias, mut gate_bias) = (values(H, 4), values(H, 6));
    (bias[1], gate_bias[1]) = (-100.0, 100.0);
    let mut cotangent = values(2 * H, 11);
    cotangent[1] = f32::INFINITY;
    for gated in [false, true] {
        let inputs = || {
            let h = Tensor::new(ctx.clone(), tensor(&ctx, &[2, H], 0));
            let mut w = weights(&ctx, H, gated);
            w[2] = leaf(&ctx, &bias, &[H]);
            if gated {
                w[4] = leaf(&ctx, &gate_bias, &[H]);
            }
            (h, w)
        };
        let back = |out: &Tensor| {
            *out.grad.borrow_mut() = Some(UnifiedTensor::new(&ctx, &cotangent, &[2, H]));
            out.backward(&engine);
        };

        let (h, w) = inputs();
        let before = ctx.gpu_counters();
        let out = run(&h, &w, spec, &engine);
        assert_eq!(ctx.gpu_counters().since(&before).dispatches, 1);
        let (h_ops, w_ops) = inputs();
        let want = as_ops(&h_ops, &w_ops, spec, &engine);
        assert_eq!(read(&ctx, &out.data)[1], 0.0, "unit 1 is off");

        back(&out);
        back(&want);
        let what = |name: &str| format!("gated {gated}: {name}");
        assert_close(&what("h"), &gradient(&h), &gradient(&h_ops));
        let names = ["norm", "linear", "bias", "gate", "gate bias"];
        for ((got, want), name) in w.iter().zip(&w_ops).zip(names) {
            assert_close(&what(name), &gradient(got), &gradient(want));
        }
    }
}

/// Rows of about 1e16: the cube of the norm's factor is below the smallest
/// f32, and the gradient of h must still take off its projection on h.
#[test]
#[ignore = "needs a GPU"]
fn rows_too_large_to_cube_keep_the_projection_of_the_norm() {
    const H: usize = 8;
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 4,
        eps: 1e-5,
        act: LoopAct::Silu,
        residual: false,
    };
    let large: Vec<f32> = values(2 * H, 0).into_iter().map(|x| x * 2e16).collect();
    let cotangent: Vec<f64> = values(2 * H, 11).into_iter().map(f64::from).collect();
    let (mut close, mut report) = (true, String::new());
    for gated in [false, true] {
        let inputs = || (leaf(&ctx, &large, &[2, H]), weights(&ctx, H, gated));
        let (h, w) = inputs();
        let before = ctx.gpu_counters();
        let out = run(&h, &w, spec, &engine);
        assert_eq!(ctx.gpu_counters().since(&before).dispatches, 1);
        let (h_ops, w_ops) = inputs();
        let ops = as_ops(&h_ops, &w_ops, spec, &engine);
        back(&out, &engine);
        back(&ops, &engine);

        // Both paths against f64: the output, then every gradient. That of h
        // is about 1e-16, so each tensor is held to its own size.
        let p = host_inputs(&h, &w);
        let grads = reference_gradients(&p, &cotangent, spec);
        let size = grads[0].iter().fold(0.0f64, |size, g| size.max(g.abs()));
        assert!(size > 0.0 && size < 1e-12, "gated {gated}: size {size}");
        report += &format!("gated {gated}:\n");
        let mut check = |name: &str, kernel: &[f32], ops: &[f32], want: &[f64]| {
            let (within, lines) = compare(name, kernel, ops, want);
            close &= within;
            report += &lines;
        };
        let (kernel, ops) = (read(&ctx, &out.data), read(&ctx, &ops.data));
        check("out", &kernel, &ops, &reference(&p, spec));
        let leaves = std::iter::once(&h).chain(&w);
        let leaves_ops = std::iter::once(&h_ops).chain(&w_ops);
        let names = ["h", "norm", "linear", "bias", "gate", "gate bias"];
        for (((kernel, ops), want), name) in leaves.zip(leaves_ops).zip(&grads).zip(names) {
            let name = format!("grad of {name}");
            check(&name, &gradient(kernel), &gradient(ops), want);
        }
    }
    assert!(close, "off the f64 reference:\n{report}");
}

/// The tape runs the kernels only where measurement found them faster: rows of
/// at most 64 values, at most 64 rows and 4 to 8 steps. Past any of these the
/// same steps run as the ordinary ops, forward only and when recording.
#[test]
#[ignore = "needs a GPU"]
fn the_tape_takes_the_kernels_only_where_they_were_measured_faster() {
    let (ctx, engine) = setup();
    // (rows, width, steps, whether the tape takes the kernels)
    let cases = [
        (1, 16, 4, true),
        (64, 64, 4, true),
        (64, 64, 8, true),
        (2, 68, 4, false),
        (65, 64, 4, false),
        (2, 64, 3, false),
        (2, 64, 9, false),
    ];
    for (rows, width, steps, kernels) in cases {
        let spec = LoopSpec {
            steps,
            eps: 1e-5,
            act: LoopAct::Silu,
            residual: true,
        };
        let h = Tensor::new(ctx.clone(), tensor(&ctx, &[rows, width], 0));
        let w = weights(&ctx, width, true);
        let want = no_grad(|| as_ops(&h, &w, spec, &engine));
        let want = read(&ctx, &want.data);
        for train in [false, true] {
            let what = format!("{rows} rows of {width}, K={steps}, train {train}");
            let rule =
                engine.sram_loop_takes_kernels(&ctx, &h.data, &loop_weights(&w), spec, train);
            assert_eq!(rule, Ok(kernels), "{what}");
            let before = ctx.gpu_counters();
            let out = if train {
                run(&h, &w, spec, &engine)
            } else {
                no_grad(|| run(&h, &w, spec, &engine))
            };
            let dispatches = ctx.gpu_counters().since(&before).dispatches;
            assert_eq!(dispatches == 1, kernels, "{what}: {dispatches} dispatches");
            assert_eq!(out.creator.is_some(), train, "{what}");
            assert_close(&what, &read(&ctx, &out.data), &want);
        }
    }
}

/// A row wider than the tape takes runs as the ordinary ops, forward only and
/// when recording, with the values and gradients of the reference.
#[test]
#[ignore = "needs a GPU"]
fn a_row_wider_than_the_tape_takes_runs_as_ops() {
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 4,
        eps: 1e-5,
        act: LoopAct::Silu,
        residual: true,
    };
    let h = Tensor::new(ctx.clone(), tensor(&ctx, &[3, 68], 0));
    let w = weights(&ctx, 68, true);
    let want = reference(&host_inputs(&h, &w), spec);
    let want: Vec<f32> = want.into_iter().map(|x| x as f32).collect();

    let off = no_grad(|| {
        let before = ctx.gpu_counters();
        let off = run(&h, &w, spec, &engine);
        assert!(ctx.gpu_counters().since(&before).dispatches > 1, "forward");
        off
    });
    assert_close("forward only", &read(&ctx, &off.data), &want);

    let before = ctx.gpu_counters();
    let out = run(&h, &w, spec, &engine);
    assert!(ctx.gpu_counters().since(&before).dispatches > 1, "training");
    assert_close("training", &read(&ctx, &out.data), &want);
    back(&out, &engine);
    let cotangent: Vec<f64> = values(3 * 68, 11).into_iter().map(f64::from).collect();
    let inputs: Vec<&Tensor> = std::iter::once(&h).chain(&w).collect();
    assert_gradients_along_signs(&inputs, &cotangent, spec);
}

/// Gated rows too wide for the backward kernel but not for the forward one, on
/// whatever device this is: the tape takes the ops in both directions.
#[test]
#[ignore = "needs a GPU"]
fn a_backward_no_kernel_takes_runs_both_ways_as_ops() {
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 4,
        eps: 1e-5,
        act: LoopAct::Silu,
        residual: true,
    };
    // A gated row of H values takes 8 H + 16 bytes of workgroup memory going
    // forward and 20 H + 32 going back: the first width past the backward.
    let bytes = ctx.profile().max_workgroup_storage_bytes as usize;
    let width = 4 * ((bytes - 32) / 80 + 1);
    let h = Tensor::new(ctx.clone(), tensor(&ctx, &[1, width], 0));
    // Scaled so that sums of `width` products stay near 1.
    let w: Vec<Tensor> = weights(&ctx, width, true)
        .iter()
        .map(|w| {
            let mut data = read(&ctx, &w.data);
            if w.data.shape.len() == 2 {
                let scale = 4.0 / (width as f32).sqrt();
                data.iter_mut().for_each(|x| *x *= scale);
            }
            leaf(&ctx, &data, &w.data.shape)
        })
        .collect();
    let lw = loop_weights(&w);
    let forward = engine.sram_loop_check(&ctx, &h.data, &lw, spec, false);
    assert_eq!(forward, Ok(()), "width {width}");
    let backward = engine.sram_loop_check(&ctx, &h.data, &lw, spec, true);
    assert!(
        matches!(backward, Err(SramLoopError::Unsupported(_))),
        "width {width}: {backward:?}"
    );

    let before = ctx.gpu_counters();
    no_grad(|| run(&h, &w, spec, &engine));
    assert!(ctx.gpu_counters().since(&before).dispatches > 1, "forward");
    let before = ctx.gpu_counters();
    let out = run(&h, &w, spec, &engine);
    assert!(ctx.gpu_counters().since(&before).dispatches > 1, "training");

    let want = reference(&host_inputs(&h, &w), spec);
    let want: Vec<f32> = want.into_iter().map(|x| x as f32).collect();
    assert_close("out", &read(&ctx, &out.data), &want);

    back(&out, &engine);
    let cotangent: Vec<f64> = values(width, 11).into_iter().map(f64::from).collect();
    let inputs: Vec<&Tensor> = std::iter::once(&h).chain(&w).collect();
    assert_gradients_along_signs(&inputs, &cotangent, spec);
}

#[test]
#[ignore = "needs a GPU"]
fn wrong_inputs_are_errors() {
    let (ctx, engine) = setup();
    let spec = |steps| LoopSpec {
        steps,
        eps: 1e-5,
        act: LoopAct::Identity,
        residual: false,
    };
    let h = Tensor::new(ctx.clone(), tensor(&ctx, &[2, 8], 0));
    let w = weights(&ctx, 8, false);
    let refused = Tensor::sram_loop(&h, &w[0], &w[1], &w[2], None, spec(0), &engine);
    assert!(matches!(refused, Err(SramLoopError::Input(_))), "no steps");

    let short = Tensor::new(ctx.clone(), tensor(&ctx, &[5], 1));
    let refused = Tensor::sram_loop(&h, &w[0], &w[1], &short, None, spec(1), &engine);
    assert!(
        matches!(refused, Err(SramLoopError::Input(_))),
        "a bias of 5"
    );

    // Past the widest row the tape takes, the ops run it: after the checks.
    let h = Tensor::new(ctx.clone(), tensor(&ctx, &[2, 128], 0));
    let w = weights(&ctx, 128, false);
    let refused = Tensor::sram_loop(&h, &w[0], &w[1], &short, None, spec(4), &engine);
    assert!(
        matches!(refused, Err(SramLoopError::Input(_))),
        "a bias of 5 for rows of 128"
    );
}
