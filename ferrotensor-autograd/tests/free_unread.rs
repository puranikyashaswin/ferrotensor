//! Nodes keep only the inputs their backward reads. The same layer-shaped
//! graph is built twice: with the public ops (which store a stub for an
//! input that backward never reads) and with the nodes written out by hand
//! so that every input keeps its values. The loss and every gradient must
//! have the same bits, and the first graph must hold exactly the bytes of the
//! unread tensors less.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test free_unread -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic, clippy::arc_with_non_send_sync)]

use std::sync::{Arc, OnceLock};

use ferrotensor_autograd::{AddNode, AutogradNode, MatMulNode, ReshapeNode, ScaleNode, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

const T: usize = 8;
const K: usize = 16;
const R: usize = 4;
const SCALE: f32 = 0.5;

/// One device for every run: creating several is unreliable on some drivers.
fn gpu() -> &'static (Arc<WgpuContext>, ComputeEngine) {
    static GPU: OnceLock<(Arc<WgpuContext>, ComputeEngine)> = OnceLock::new();
    GPU.get_or_init(|| {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        (ctx, engine)
    })
}

/// Values that are not round numbers, so a wrong buffer shows in the bits.
fn values(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.37 + seed).sin()).collect()
}

fn to_host(t: &UnifiedTensor) -> Vec<f32> {
    let (ctx, _) = gpu();
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `out` with `node` as its creator and every input of the node kept whole,
/// as the ops stored them before they dropped the inputs backward never reads.
fn with_full_node(out: &Tensor, node: impl AutogradNode + 'static) -> Tensor {
    Tensor::with_creator(out.ctx.clone(), (*out.data).clone(), Arc::new(node))
}

/// The leaves of a graph and the frozen weight.
struct Leaves {
    x: Tensor,
    w: Tensor,
    a: Tensor,
    b: Tensor,
}

fn leaves() -> Leaves {
    let (ctx, _) = gpu();
    Leaves {
        x: Tensor::new(
            ctx.clone(),
            UnifiedTensor::new(ctx, &values(T * K, 0.1), &[T, K]),
        ),
        w: Tensor::frozen(
            ctx.clone(),
            UnifiedTensor::from_f32_as_f16(ctx, &values(K * K, 0.7), &[K, K]),
        ),
        a: Tensor::new(
            ctx.clone(),
            UnifiedTensor::new(ctx, &values(K * R, 1.3), &[K, R]),
        ),
        b: Tensor::new(
            ctx.clone(),
            UnifiedTensor::new(ctx, &values(R * K, 1.9), &[R, K]),
        ),
    }
}

/// A layer's shape: `s = scale(x)`, viewed as `[1, T, K]` and back to 2-D,
/// `y = s @ w` against a frozen weight, `z = x + y`, then an adapter on `z`
/// and a second residual add. With `full`, every node keeps all its inputs.
fn forward(l: &Leaves, full: bool) -> Tensor {
    let (_, engine) = gpu();
    let s = Tensor::scale(&l.x, SCALE, engine);
    let s = if full {
        with_full_node(
            &s,
            ScaleNode {
                input: l.x.clone(),
                factor: SCALE,
            },
        )
    } else {
        s
    };
    let reshape = |t: &Tensor, shape: &[usize]| {
        let out = Tensor::reshape(t, shape);
        if full {
            with_full_node(
                &out,
                ReshapeNode {
                    input: t.clone(),
                    original_shape: t.data.shape.clone(),
                },
            )
        } else {
            out
        }
    };
    let s3 = reshape(&s, &[1, T, K]);
    let s2 = reshape(&s3, &[T, K]);
    let y = Tensor::matmul(&s2, &l.w, engine);
    let y = if full {
        with_full_node(
            &y,
            MatMulNode {
                a: s2.clone(),
                b: l.w.clone(),
            },
        )
    } else {
        y
    };
    let add = |a: &Tensor, b: &Tensor| {
        let out = Tensor::add(a, b, engine);
        if full {
            with_full_node(
                &out,
                AddNode {
                    a: a.clone(),
                    b: b.clone(),
                },
            )
        } else {
            out
        }
    };
    let z = add(&l.x, &y);
    let adapted = Tensor::lora_matmul(&z, &l.w, (&l.a, &l.b), SCALE, engine);
    add(&z, &adapted)
}

fn grad_of(t: &Tensor) -> Vec<f32> {
    to_host(t.grad.borrow().as_ref().expect("a gradient"))
}

/// Runs backward from a fixed seed and returns the bits of the output and
/// of every gradient a LoRA step reads.
fn step(l: &Leaves, out: &Tensor) -> Vec<Vec<u32>> {
    let (ctx, engine) = gpu();
    let seed = UnifiedTensor::new(ctx, &values(T * K, 2.5), &[T, K]);
    out.accumulate_grad(engine, &seed);
    out.backward(engine);
    vec![
        bits(&to_host(&out.data)),
        bits(&grad_of(&l.x)),
        bits(&grad_of(&l.a)),
        bits(&grad_of(&l.b)),
    ]
}

#[test]
#[ignore = "needs a GPU"]
fn gradients_have_the_bits_of_the_graph_that_keeps_every_input() {
    let (stubbed, full) = (leaves(), leaves());
    let got = step(&stubbed, &forward(&stubbed, false));
    let want = step(&full, &forward(&full, true));
    for (name, (g, w)) in ["output", "dx", "dA", "dB"]
        .iter()
        .zip(got.iter().zip(&want))
    {
        assert_eq!(g, w, "{name} changed");
    }
    // The comparison would pass on two zero gradients; these are not.
    assert!(got[1..].iter().all(|g| g.iter().any(|&b| b != 0)));
}

#[test]
#[ignore = "needs a GPU"]
fn the_graph_holds_the_unread_tensors_less() {
    let (ctx, _) = gpu();
    let mem = ctx.memory();
    let logical = || mem.current().logical_bytes;

    let stub_bytes = {
        let before = logical();
        let stub = UnifiedTensor::empty(ctx, &[1]);
        let bytes = logical() - before;
        drop(stub);
        bytes
    };
    assert!(stub_bytes > 0);

    let l = leaves();
    ctx.synchronize();
    let base = logical();
    let kept_stubbed = forward(&l, false);
    ctx.synchronize();
    let stubbed = logical() - base;
    drop(kept_stubbed);

    let base = logical();
    let kept_full = forward(&l, true);
    ctx.synchronize();
    let full = logical() - base;
    drop(kept_full);

    // Unread after forward: the scaled input `s` (one buffer under its two
    // views), the frozen matmul's product `y` and the adapter's output. Six
    // inputs became one-element stubs: `s` into the first reshape, its view
    // into the second, the view into the matmul, `y` and `z` into adds, and
    // the adapter's output into the last add.
    let unread = 3 * (T * K * 4) as u64;
    let stubs = 6 * stub_bytes;
    assert_eq!(
        full - stubbed,
        unread - stubs,
        "full {full}, stubbed {stubbed}"
    );
}
