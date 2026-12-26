//! [`Tensor::sram_loop`] on the tape: the kernel path and the ordinary-op
//! fallback give the values and gradients of the same steps written as ops,
//! and every gradient reaches its own tensor.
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
    ComputeEngine, LoopAct, LoopSpec, SramLoopError, UnifiedTensor, WgpuContext,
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

/// A width no kernel takes runs as ordinary ops, with the same results.
#[test]
#[ignore = "needs a GPU"]
fn a_width_no_kernel_takes_runs_as_ops() {
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 3,
        eps: 1e-5,
        act: LoopAct::Silu,
        residual: false,
    };
    let inputs = || {
        let h = Tensor::new(ctx.clone(), tensor(&ctx, &[3, 6], 0));
        (h, weights(&ctx, 6, false))
    };

    let (h, w) = inputs();
    let before = ctx.gpu_counters();
    let out = run(&h, &w, spec, &engine);
    assert!(ctx.gpu_counters().since(&before).dispatches > 1);

    let (h_ops, w_ops) = inputs();
    let want = as_ops(&h_ops, &w_ops, spec, &engine);
    assert_close("out", &read(&ctx, &out.data), &read(&ctx, &want.data));

    back(&out, &engine);
    back(&want, &engine);
    assert_close("h", &gradient(&h), &gradient(&h_ops));
    for ((got, want), name) in w.iter().zip(&w_ops).zip(["norm", "linear", "bias"]) {
        assert_close(name, &gradient(got), &gradient(want));
    }
}

/// Frozen weights get no gradient, and under [`no_grad`] nothing is recorded.
#[test]
#[ignore = "needs a GPU"]
fn frozen_weights_and_no_grad() {
    let (ctx, engine) = setup();
    let spec = LoopSpec {
        steps: 2,
        eps: 1e-5,
        act: LoopAct::Relu,
        residual: true,
    };
    let h = Tensor::new(ctx.clone(), tensor(&ctx, &[2, 8], 0));
    let frozen: Vec<Tensor> = weights(&ctx, 8, true)
        .iter()
        .map(|w| Tensor::frozen(ctx.clone(), (*w.data).clone()))
        .collect();

    let out = run(&h, &frozen, spec, &engine);
    assert!(out.requires_grad && out.creator.is_some());
    back(&out, &engine);
    assert!(gradient(&h).iter().any(|&g| g != 0.0));
    assert!(frozen.iter().all(|w| w.grad.borrow().is_none()));

    let trainable = weights(&ctx, 8, true);
    let off = no_grad(|| run(&h, &trainable, spec, &engine));
    assert!(!off.requires_grad && off.creator.is_none());
    assert_close("no_grad", &read(&ctx, &off.data), &read(&ctx, &out.data));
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
}
