//! `Tensor::backward_release` returns an activation's buffer to the pool once
//! the backward pass has used it for the last time, and gives the gradients
//! `Tensor::backward` gives, bit for bit.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test release -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::arc_with_non_send_sync)]

use std::cell::RefCell;
use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, OnceLock};

use ferrotensor_autograd::BackwardError::GraphReleased;
use ferrotensor_autograd::{
    checkpoint, checkpoint_single, checkpoint_with_params, AdamW, CheckpointedNode, Tensor,
};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

/// Elements of a tensor of the chain. Its 4,096 bytes are a size class of
/// the pool, so every buffer is exactly as large as its tensor.
const N: usize = 1024;
const S: u64 = 4096;
/// Products in the chain.
const L: u64 = 5;

struct Gpu(Arc<WgpuContext>, Arc<ComputeEngine>);

/// One device for every run: creating several is unreliable on some drivers.
fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = Arc::new(ComputeEngine::new(&ctx));
        Gpu(ctx, engine)
    })
}

/// Values that are not round numbers, so a wrong buffer shows in the bits.
fn values(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * 0.37 + seed).sin()).collect()
}

fn leaf(shape: &[usize], seed: f32) -> Tensor {
    let Gpu(ctx, _) = gpu();
    let data = values(shape.iter().product(), seed);
    Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &data, shape))
}

fn frozen(shape: &[usize], seed: f32) -> Tensor {
    let t = leaf(shape, seed);
    Tensor {
        requires_grad: false,
        ..t
    }
}

/// `t` with `requires_grad` turned off, as a caller writes it to stop a
/// gradient: the same values, gradient slot and creator.
fn detached(t: &Tensor) -> Tensor {
    Tensor {
        requires_grad: false,
        ..t.clone()
    }
}

fn bits(t: &UnifiedTensor) -> Vec<u32> {
    let v = pollster::block_on(t.to_vec(&gpu().0)).expect("GPU readback");
    v.iter().map(|x| x.to_bits()).collect()
}

fn grad_bits(leaves: &[Tensor]) -> Vec<Vec<u32>> {
    leaves
        .iter()
        .map(|t| bits(t.grad.borrow().as_ref().expect("leaf gradient")))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Keep,
    Release,
}

fn backward(t: &Tensor, mode: Mode) {
    match mode {
        Mode::Keep => t.backward(&gpu().1),
        Mode::Release => t.backward_release(&gpu().1).expect("a fresh graph"),
    }
}

/// Drops what earlier tests left in the pool: an idle buffer may serve a
/// tensor half its size, and its extra bytes would count.
fn empty_pool() {
    let Gpu(ctx, _) = gpu();
    ctx.synchronize();
    ctx.pool.clear();
}

fn live_buffers() -> u64 {
    let now = gpu().0.memory().current();
    now.categories.iter().map(|c| c.buffers).sum()
}

fn pool_requests() -> u64 {
    let pool = &gpu().0.pool;
    pool.buffers_created() + pool.buffers_reused()
}

/// Bytes and buffers of one backward pass.
#[derive(Debug, PartialEq)]
struct Pass {
    live_before: u64,
    peak: u64,
    live_after: u64,
    /// Buffers that went back to the pool.
    returned: u64,
}

/// Measures one backward pass from the tensor `build` returns, next to the
/// leaves it was computed from, and reads the gradients of those.
fn pass(mode: Mode, build: impl Fn() -> (Tensor, Vec<Tensor>)) -> (Pass, Vec<Vec<u32>>) {
    let memory = gpu().0.memory();
    empty_pool();
    let base = memory.live_bytes();
    let (y, leaves) = build();
    let live_before = memory.live_bytes() - base;
    let (buffers, requests) = (live_buffers(), pool_requests());
    memory.reset_peak();
    backward(&y, mode);
    let peak = memory.peak_live_bytes() - base;
    let live_after = memory.live_bytes() - base;
    // Drawn from the pool or live before, and not live now. The seed of
    // ones came and went outside the pool.
    let returned = buffers + (pool_requests() - requests) - live_buffers();
    let pass = Pass {
        live_before,
        peak,
        live_after,
        returned,
    };
    (pass, grad_bits(&leaves))
}

/// `h_i = h_{i-1} * p_i` for `L` products from the trainable leaf `h_0`. Each
/// op saves `h_{i-1}` and `p_i` and makes a gradient for both.
fn chain() -> (Tensor, Vec<Tensor>) {
    let mut leaves = vec![leaf(&[N], 0.1)];
    let mut h = leaves[0].clone();
    for i in 0..L {
        let p = leaf(&[N], 1.0 + i as f32);
        h = Tensor::mul(&h, &p, &gpu().1);
        leaves.push(p);
    }
    (h, leaves)
}

#[test]
#[ignore = "needs a GPU"]
fn a_chain_peaks_at_the_hand_computed_bytes() {
    // Tensors of S bytes. Before backward: h_0, the L parameters and the L
    // products, h_L being held by the caller. The seed adds one, and each op
    // two gradients while its own output's gradient is still there.
    let before = 2 * L + 1;

    // Kept: an op leaves one tensor more than it found (the parameter's
    // gradient; the gradient it was given goes, the one it passes on stays),
    // so the last of the L ops peaks at `before + 1 + (L - 1) + 2`. In the
    // end the L + 1 gradients of the leaves were added. The gradients of
    // h_1 to h_{L-1} went back to the pool.
    let (kept, kept_grads) = pass(Mode::Keep, chain);
    assert_eq!(
        kept,
        Pass {
            live_before: before * S,
            peak: (3 * L + 3) * S,
            live_after: (3 * L + 2) * S,
            returned: L - 1,
        }
    );

    // Released: an op also gives back the activation it read, so every op
    // starts from the same bytes and none peaks above the first. h_1 to
    // h_{L-1} are gone in the end and went back to the pool too.
    let (released, released_grads) = pass(Mode::Release, chain);
    assert_eq!(
        released,
        Pass {
            live_before: before * S,
            peak: (2 * L + 4) * S,
            live_after: (2 * L + 3) * S,
            returned: 2 * (L - 1),
        }
    );
    assert_eq!(kept.peak - released.peak, (L - 1) * S);
    assert_eq!(kept_grads, released_grads);
}

/// The chain as one checkpointed computation of `h_0`, which captures the
/// parameters.
#[test]
#[ignore = "needs a GPU"]
fn a_checkpointed_chain_peaks_at_the_hand_computed_bytes() {
    let build = || {
        let leaves: Vec<Tensor> = (0..=L).map(|i| leaf(&[N], 0.1 + i as f32)).collect();
        let params = leaves[1..].to_vec();
        let y = checkpoint_with_params(
            vec![leaves[0].clone()],
            &leaves[1..],
            move |i, e| {
                let mut h = i[0].clone();
                for p in &params {
                    h = Tensor::mul(&h, p, e);
                }
                vec![h]
            },
            &gpu().1,
        )
        .pop()
        .expect("one output");
        (y, leaves)
    };
    // Before backward: h_0, the L parameters and y. The seed and the L - 1
    // products an op of the replay saved make 2L + 2. The replay's last op
    // adds two gradients and gives back the product it read, since the seed
    // is still held: 2L + 3. Every op before it adds two, 2L + 5, and gives
    // back the gradient it was given and the product it read. A replay that
    // kept its products until its end would peak at 3L + 4.
    //
    // The pass around the replay has one op, which saved no activation, so
    // both modes are the same. Of the 3L tensors the replay drew from the
    // pool, the gradients of the L + 1 leaves are left.
    let expected = Pass {
        live_before: (L + 2) * S,
        peak: (2 * L + 5) * S,
        live_after: (2 * L + 3) * S,
        returned: 2 * L - 1,
    };
    let (kept, kept_grads) = pass(Mode::Keep, build);
    assert_eq!(kept, expected);
    let (released, released_grads) = pass(Mode::Release, build);
    assert_eq!(released, expected);
    assert_eq!(kept_grads, released_grads);
}

#[test]
#[ignore = "needs a GPU"]
fn a_released_checkpoint_drops_what_its_computation_captured() {
    // y = x * t replayed, where nothing but the computation holds t = a * b.
    let build = || {
        let leaves: Vec<Tensor> = (0..3).map(|i| leaf(&[N], 0.3 + i as f32)).collect();
        let t = Tensor::mul(&leaves[0], &leaves[1], &gpu().1);
        let y = checkpoint_single(
            leaves[2].clone(),
            move |x, e| Tensor::mul(x, &t, e),
            &gpu().1,
        );
        (y, leaves)
    };
    // Three leaves, t and y, then the seed. The replayed product comes and
    // goes, and its op adds gradients for x and t: 8. The op of t adds two,
    // 10, and gives back the gradient of t. The seed goes after the replay.
    let (kept, kept_grads) = pass(Mode::Keep, build);
    assert_eq!(
        kept,
        Pass {
            live_before: 5 * S,
            peak: 10 * S,
            live_after: 8 * S,
            returned: 2,
        }
    );
    // Released, t goes with the computation.
    let (released, released_grads) = pass(Mode::Release, build);
    assert_eq!(
        released,
        Pass {
            live_before: 5 * S,
            peak: 10 * S,
            live_after: 7 * S,
            returned: 3,
        }
    );
    assert_eq!(kept_grads, released_grads);
}

#[test]
#[ignore = "needs a GPU"]
fn a_tensor_with_two_consumers_peaks_at_the_hand_computed_bytes() {
    // y = (h * q) * h with h = x * p: the gradient of h is a sum.
    let build = || {
        let leaves: Vec<Tensor> = (0..3).map(|i| leaf(&[N], 0.3 + i as f32)).collect();
        let [x, p, q] = [&leaves[0], &leaves[1], &leaves[2]];
        let h = Tensor::mul(x, p, &gpu().1);
        let y = Tensor::mul(&Tensor::mul(&h, q, &gpu().1), &h, &gpu().1);
        (y, leaves)
    };
    // Three leaves and three products, then the seed. The last product
    // leaves a gradient for `h * q` and one for h: 8 tensors. The next one
    // adds two, 10, and gives back the gradient it was given before the sum
    // for h is allocated, so the sum makes it 10 again and not 11. After the
    // sum the two terms go, 8, and the first product adds two: 10.
    let (kept, kept_grads) = pass(Mode::Keep, build);
    assert_eq!(
        kept,
        Pass {
            live_before: 6 * S,
            peak: 10 * S,
            live_after: 9 * S,
            returned: 4,
        }
    );
    // Released, `h * q` goes with the last product and h with the one before
    // it, when both of its consumers are done.
    let (released, released_grads) = pass(Mode::Release, build);
    assert_eq!(
        released,
        Pass {
            live_before: 6 * S,
            peak: 9 * S,
            live_after: 7 * S,
            returned: 6,
        }
    );
    assert_eq!(kept_grads, released_grads);
}

#[test]
#[ignore = "needs a GPU"]
fn ops_that_need_no_gradient_save_nothing() {
    let Gpu(ctx, engine) = gpu();
    let memory = ctx.memory();
    let run = |mode| {
        empty_pool();
        let base = memory.live_bytes();
        let x = frozen(&[N], 0.1);
        let p = leaf(&[N], 0.7);
        // The second product reads the first one, and no backward ever will.
        let h = Tensor::mul(&Tensor::mul(&x, &x, engine), &x, engine);
        assert!(!h.requires_grad && h.creator.is_some());
        let y = Tensor::mul(&h, &p, engine);
        drop(h);
        let before = memory.live_bytes() - base;
        memory.reset_peak();
        backward(&y, mode);
        // Walks through the ops that saved nothing.
        y.zero_grad_graph();
        assert!(p.grad.borrow().is_none());
        (before, memory.peak_live_bytes() - base)
    };
    // x, p, h and y, then the seed and two gradients.
    assert_eq!(run(Mode::Keep), (4 * S, 7 * S));
    assert_eq!(run(Mode::Release), (4 * S, 7 * S));
}

/// The three cases of `AutogradNode::inputs`, and an op that kept everything.
#[test]
#[ignore = "needs a GPU"]
fn an_op_shows_its_inputs_without_values_it_has_no_use_for() {
    let Gpu(_, engine) = gpu();
    const SIDE: usize = 32;
    let shape = [SIDE, SIDE];
    let (x, w) = (frozen(&shape, 0.1), frozen(&shape, 0.7));
    let p = leaf(&shape, 0.9);
    let h = Tensor::matmul(&x, &p, engine);
    let released = Tensor::matmul(&x, &p, engine);
    released.backward_release(engine).expect("a fresh graph");

    for (y, inputs, values, saved) in [
        // Backward multiplies the gradient with `x`, and the leaf is there.
        (h.clone(), [&x, &p], [N, N], true),
        // For the gradient of `h` it needs the frozen weight only.
        (Tensor::matmul(&h, &w, engine), [&h, &w], [1, N], true),
        (Tensor::matmul(&x, &w, engine), [&x, &w], [1, 1], false),
        (released, [&x, &p], [1, N], false),
    ] {
        let op = y.creator.expect("an op made it");
        let shown = op.inputs();
        assert_eq!(shown.len(), 2);
        for ((shown, input), values) in shown.iter().zip(inputs).zip(values) {
            assert_eq!(shown.data.shape, shape);
            assert_eq!(shown.requires_grad, input.requires_grad);
            assert!(Arc::ptr_eq(&shown.grad, &input.grad));
            assert_eq!(shown.creator.is_some(), input.creator.is_some());
            assert_eq!(bits(&shown.data).len(), values);
        }
        let by_hand = catch_unwind(AssertUnwindSafe(|| op.backward(&x.data, engine).len()));
        assert_eq!(by_hand.ok(), saved.then_some(2));
    }
}

/// A caller may ask for a gradient after the op ran without one: the op has
/// nothing to pass on, and the other gradients are as before.
#[test]
#[ignore = "needs a GPU"]
fn a_gradient_asked_for_later_ends_at_an_op_that_saved_nothing() {
    let Gpu(_, engine) = gpu();
    let run = |mode, requires_grad| {
        let x = frozen(&[N], 0.1);
        let p = leaf(&[N], 0.7);
        let h = Tensor {
            requires_grad,
            ..Tensor::mul(&x, &x, engine)
        };
        backward(&Tensor::mul(&h, &p, engine), mode);
        assert!(x.grad.borrow().is_none() && h.grad.borrow().is_none());
        grad_bits(&[p])
    };
    let expected = run(Mode::Keep, false);
    assert_eq!(run(Mode::Keep, true), expected);
    assert_eq!(run(Mode::Release, true), expected);
}

#[test]
#[ignore = "needs a GPU"]
fn ops_behind_a_detached_tensor_are_released_before_the_first_gradient() {
    let Gpu(ctx, engine) = gpu();
    let memory = ctx.memory();
    let peak = |mode| {
        empty_pool();
        let base = memory.live_bytes();
        let leaves = [leaf(&[N], 0.1), leaf(&[N], 0.7)];
        let [x, p] = &leaves;
        let h = Tensor::mul(&Tensor::mul(x, x, engine), x, engine);
        let detached = Tensor {
            requires_grad: false,
            ..h
        };
        let y = Tensor::mul(&detached, p, engine);
        drop(detached);
        memory.reset_peak();
        backward(&y, mode);
        assert!(x.grad.borrow().is_none());
        (
            memory.peak_live_bytes() - base,
            grad_bits(std::slice::from_ref(p)),
        )
    };
    // x, p, x * x, h, y, the seed and two gradients.
    let (kept, kept_grad) = peak(Mode::Keep);
    assert_eq!(kept, 8 * S);
    let (released, released_grad) = peak(Mode::Release);
    assert_eq!(released, 7 * S);
    assert_eq!(kept_grad, released_grad);
}

const T: usize = 6;
const K: usize = 16;
const R: usize = 4;

/// Weights of [`layer`]: a frozen f32 weight, an adapter pair, a norm and a
/// trainable matrix.
struct Weights {
    w: Tensor,
    a: Tensor,
    b: Tensor,
    norm: Tensor,
    m: Tensor,
}

fn weights() -> Weights {
    Weights {
        w: frozen(&[K, K], 0.7),
        a: leaf(&[K, R], 1.3),
        b: leaf(&[R, K], 1.9),
        norm: leaf(&[K], 2.3),
        m: leaf(&[K, K], 3.1),
    }
}

impl Weights {
    fn trainable(&self) -> Vec<Tensor> {
        [&self.a, &self.b, &self.norm, &self.m]
            .map(Tensor::clone)
            .to_vec()
    }
}

/// A layer whose activations have several consumers: `x` is read by the
/// norm and the residual add, `gate` by the activation and the product.
fn layer(x: &Tensor, w: &Weights) -> Tensor {
    let Gpu(_, engine) = gpu();
    let h = Tensor::rms_norm(x, &w.norm, 1e-5, engine);
    let y = Tensor::matmul(&h, &w.w, engine);
    let y = Tensor::add(
        &y,
        &Tensor::matmul(&Tensor::matmul(&h, &w.a, engine), &w.b, engine),
        engine,
    );
    let gate = Tensor::matmul(&h, &w.m, engine);
    let y = Tensor::add(
        &y,
        &Tensor::mul(&gate, &Tensor::silu(&gate, engine), engine),
        engine,
    );
    Tensor::add(x, &y, engine)
}

/// Two layers, the second checkpointed: its replay is a graph of its own.
fn model(x: &Tensor, first: &Weights, second: &Arc<Weights>) -> Tensor {
    let Gpu(_, engine) = gpu();
    let h = layer(x, first);
    let replayed = second.clone();
    checkpoint_with_params(
        vec![h],
        &second.trainable(),
        move |i, _| vec![layer(&i[0], &replayed)],
        engine,
    )
    .pop()
    .expect("one output")
}

#[test]
#[ignore = "needs a GPU"]
fn two_adamw_steps_have_the_same_bits() {
    let Gpu(_, engine) = gpu();
    let run = |mode| {
        let (first, second) = (weights(), Arc::new(weights()));
        let mut params = first.trainable();
        params.extend(second.trainable());
        let mut optimizer = AdamW::new(engine.clone(), 1e-2);
        let mut seen = Vec::new();
        for step in 0..2 {
            let x = leaf(&[T, K], 0.1 + step as f32);
            let y = model(&x, &first, &second);
            backward(&y, mode);
            // What the caller holds keeps its values.
            seen.push(bits(&y.data));
            seen.extend(grad_bits(&params));
            seen.extend(grad_bits(&[x]));
            optimizer.step(&params);
            for p in &params {
                p.zero_grad();
            }
        }
        seen.extend(params.iter().map(|p| bits(&p.data)));
        seen
    };
    let kept = run(Mode::Keep);
    assert!(
        kept.iter().flatten().any(|b| f32::from_bits(*b) != 0.0),
        "every value is zero"
    );
    assert_eq!(kept, run(Mode::Release));
}

/// Eight layers over 512 positions, so that activations are nearly all of the
/// memory: 32 KiB each, against 1 KiB for the largest weight.
#[test]
#[ignore = "needs a GPU"]
fn a_deep_model_peaks_lower() {
    let Gpu(ctx, engine) = gpu();
    let memory = ctx.memory();
    let layers: Vec<Weights> = (0..8).map(|_| weights()).collect();
    let params: Vec<Tensor> = layers.iter().flat_map(Weights::trainable).collect();
    let run = |mode| {
        empty_pool();
        let base = memory.live_bytes();
        let mut h = leaf(&[512, K], 0.1);
        for w in &layers {
            h = layer(&h, w);
        }
        let y = Tensor::scale(&h, 0.5, engine);
        drop(h);
        let forward = memory.live_bytes() - base;
        let (buffers, requests) = (live_buffers(), pool_requests());
        memory.reset_peak();
        backward(&y, mode);
        let peak = memory.peak_live_bytes() - base;
        let held = memory.peak_held_bytes() - base;
        let returned = buffers + (pool_requests() - requests) - live_buffers();
        let seen = (bits(&y.data), grad_bits(&params));
        for p in &params {
            p.zero_grad();
        }
        let _ = writeln!(
            std::io::stderr(),
            "{mode:?}: {forward} bytes live after the forward pass, backward peaks at {peak} \
             live and {held} held, {returned} buffers returned during it",
        );
        (peak, held, returned, seen)
    };
    let (kept_peak, kept_held, kept_returned, kept) = run(Mode::Keep);
    let (peak, held, returned, released) = run(Mode::Release);
    assert_eq!(kept, released);
    assert!(peak < kept_peak, "{peak} live, {kept_peak} when kept");
    assert!(held < kept_held, "{held} held, {kept_held} when kept");
    assert!(
        returned > kept_returned,
        "{returned} against {kept_returned}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn a_released_graph_is_an_error_and_never_a_leaf() {
    let Gpu(_, engine) = gpu();
    let (x, w) = (leaf(&[T, K], 0.1), weights());
    let y = layer(&x, &w);
    y.backward_release(engine).expect("a fresh graph");
    let once = grad_bits(&w.trainable());

    assert_eq!(y.backward_release(engine), Err(GraphReleased));
    let kept = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| y.backward(engine)));
    assert!(kept.is_err(), "backward walked a released graph");
    assert_eq!(
        grad_bits(&w.trainable()),
        once,
        "a failed pass changed a gradient"
    );
    assert!(y.grad.borrow().is_none(), "a failed pass left its seed");

    // The ops are still there, with the shapes of their inputs.
    let shapes: Vec<Vec<usize>> = y
        .creator
        .as_ref()
        .expect("a released op is no leaf")
        .inputs()
        .iter()
        .map(|t| t.data.shape.clone())
        .collect();
    assert_eq!(shapes, [[T, K], [T, K]]);
    y.zero_grad_graph();
    for t in w.trainable().iter().chain([&x]) {
        assert!(t.grad.borrow().is_none(), "a leaf kept its gradient");
    }

    // A new op on a released graph's output meets the same error.
    let z = Tensor::silu(&y, engine);
    assert_eq!(z.backward_release(engine), Err(GraphReleased));
}

/// `h * p` reads a detached copy of `h`, so it needs none of the ops an
/// earlier pass released behind `h`: a state carried from step to step.
#[test]
#[ignore = "needs a GPU"]
fn a_pass_needs_no_op_behind_a_detached_tensor() {
    let Gpu(_, engine) = gpu();
    for (captured, mode) in [
        (false, Mode::Keep),
        (false, Mode::Release),
        (true, Mode::Keep),
        (true, Mode::Release),
    ] {
        let [x, p] = [0.1, 0.7].map(|seed| leaf(&[N], seed));
        let h = Tensor::silu(&Tensor::silu(&x, engine), engine);
        h.backward_release(engine).expect("a fresh graph");
        let once = grad_bits(std::slice::from_ref(&x));

        let d = detached(&h);
        let y = if captured {
            checkpoint_single(p.clone(), move |p, e| Tensor::mul(&d, p, e), engine)
        } else {
            Tensor::mul(&d, &p, engine)
        };
        backward(&y, mode);
        // The gradient of a product seeded with ones is its other factor.
        assert_eq!(grad_bits(&[p]), [bits(&h.data)], "{captured}, {mode:?}");
        assert_eq!(grad_bits(&[x]), once, "{captured}, {mode:?}");
    }
}

/// The pass reads the detached copy first, but then `h` itself, whose op it
/// needs.
#[test]
#[ignore = "needs a GPU"]
fn a_released_tensor_read_next_to_its_detached_copy_is_an_error() {
    let Gpu(_, engine) = gpu();
    let [x, p] = [0.1, 0.7].map(|seed| leaf(&[N], seed));
    let released = Tensor::silu(&x, engine);
    released.backward_release(engine).expect("a fresh graph");
    let once = grad_bits(std::slice::from_ref(&x));
    for h in [released.clone(), Tensor::silu(&released, engine)] {
        let y = Tensor::add(&Tensor::mul(&detached(&h), &p, engine), &h, engine);
        assert_eq!(y.backward_release(engine), Err(GraphReleased));
        assert!(p.grad.borrow().is_none(), "half a gradient");
    }
    assert_eq!(grad_bits(&[x]), once);
}

/// A gradient set by hand starts a walk as the root does, here behind a
/// detached tensor.
#[test]
#[ignore = "needs a GPU"]
fn a_gradient_set_on_a_released_tensor_is_an_error() {
    let Gpu(_, engine) = gpu();
    let [x, p] = [0.1, 0.7].map(|seed| leaf(&[N], seed));
    let released = Tensor::silu(&x, engine);
    released.backward_release(engine).expect("a fresh graph");
    let once = grad_bits(std::slice::from_ref(&x));
    let h = Tensor::silu(&released, engine);
    let y = Tensor::mul(&detached(&h), &p, engine);
    released.accumulate_grad(engine, &p.data);
    assert_eq!(y.backward_release(engine), Err(GraphReleased));
    assert!(p.grad.borrow().is_none(), "half a gradient");
    assert_eq!(grad_bits(&[x]), once);
}

/// The inputs of a checkpointed op do not show the weights its computation
/// captured, so a frozen input must not make its release look harmless.
#[test]
#[ignore = "needs a GPU"]
fn a_released_checkpoint_of_a_frozen_input_is_an_error() {
    let Gpu(_, engine) = gpu();
    let (x, p) = (frozen(&[N], 0.1), leaf(&[N], 0.7));
    let captured = p.clone();
    let y = checkpoint_with_params(
        vec![x],
        std::slice::from_ref(&p),
        move |i, e| vec![Tensor::mul(&i[0], &captured, e)],
        engine,
    )
    .pop()
    .expect("one output");
    y.backward_release(engine).expect("a fresh graph");
    let once = grad_bits(std::slice::from_ref(&p));
    assert_eq!(y.backward_release(engine), Err(GraphReleased));
    assert_eq!(grad_bits(&[p]), once);
}

/// Computations that read `t`, whose op an earlier pass released. No replay
/// can run, and a pass has to say so before it adds a gradient.
#[test]
#[ignore = "needs a GPU"]
fn a_checkpoint_that_captured_a_released_tensor_is_an_error() {
    type Compute = fn(&Tensor, &Tensor) -> Tensor;
    let Gpu(_, engine) = gpu();
    let computations: [(&str, Compute); 5] = [
        ("reads it", |x, t| {
            let t = t.clone();
            checkpoint_single(x.clone(), move |x, e| Tensor::mul(x, &t, e), &gpu().1)
        }),
        ("reads what a live op made of it", |x, t| {
            let live = Tensor::silu(t, &gpu().1);
            checkpoint_single(x.clone(), move |x, e| Tensor::mul(x, &live, e), &gpu().1)
        }),
        ("holds a checkpoint that reads it", |x, t| {
            let t = t.clone();
            let outer = move |x: &Tensor, e: &ComputeEngine| {
                let t = t.clone();
                checkpoint_single(x.clone(), move |x, e| Tensor::mul(x, &t, e), e)
            };
            checkpoint_single(x.clone(), outer, &gpu().1)
        }),
        ("reads the output of another that reads it", |x, t| {
            let (first, second) = (t.clone(), t.clone());
            let y = checkpoint_single(x.clone(), move |x, e| Tensor::mul(x, &first, e), &gpu().1);
            checkpoint_single(y, move |y, e| Tensor::mul(y, &second, e), &gpu().1)
        }),
        ("trains nothing but it", |x, t| {
            let x = Tensor {
                requires_grad: false,
                ..x.clone()
            };
            let captured = t.clone();
            checkpoint_with_params(
                vec![x],
                std::slice::from_ref(t),
                move |i, e| vec![Tensor::mul(&i[0], &captured, e)],
                &gpu().1,
            )
            .pop()
            .expect("one output")
        }),
    ];
    for (computation, run) in computations {
        let [w, x, early] = [0.1, 0.5, 0.9].map(|seed| leaf(&[N], seed));
        let t = Tensor::scale(&w, 0.5, engine);
        t.backward_release(engine).expect("a fresh graph");
        let once = grad_bits(std::slice::from_ref(&w));

        // The walk meets `early` before the checkpoint.
        let y = Tensor::add(&run(&x, &t), &Tensor::mul(&early, &early, engine), engine);
        assert_eq!(
            y.backward_release(engine),
            Err(GraphReleased),
            "{computation}"
        );
        let kept = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| y.backward(engine)));
        assert!(kept.is_err(), "{computation}: backward found no error");
        for t in [&x, &t, &early, &y] {
            assert!(t.grad.borrow().is_none(), "{computation}: a gradient");
        }
        assert_eq!(grad_bits(&[w]), once, "{computation}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_checkpoint_output_that_reads_no_released_tensor_trains() {
    let Gpu(_, engine) = gpu();
    let [w, x, twin] = [0.1, 0.5, 0.5].map(|seed| leaf(&[N], seed));
    let t = Tensor::scale(&w, 0.5, engine);
    t.backward_release(engine).expect("a fresh graph");
    let outputs = checkpoint(
        vec![x.clone()],
        move |i, e| vec![Tensor::mul(&i[0], &t, e), Tensor::silu(&i[0], e)],
        engine,
    );
    assert_eq!(outputs[0].backward_release(engine), Err(GraphReleased));
    assert_eq!(outputs[1].backward_release(engine), Ok(()));
    Tensor::silu(&twin, engine).backward(engine);
    assert_eq!(grad_bits(&[x]), grad_bits(&[twin]));
}

/// Nobody looked at the computation of a node made by hand, so its replay
/// finds the released op.
#[test]
#[ignore = "needs a GPU"]
fn a_replay_that_meets_a_released_op_is_an_error() {
    let Gpu(ctx, engine) = gpu();
    let [w, x] = [0.1, 0.5].map(|seed| leaf(&[N], seed));
    let t = Tensor::scale(&w, 0.5, engine);
    t.backward_release(engine).expect("a fresh graph");
    let once = grad_bits(std::slice::from_ref(&w));
    let data = Tensor::mul(&x, &t, engine).data.as_ref().clone();
    let node = CheckpointedNode {
        inputs: vec![x.clone()],
        checkpoint_fn: Arc::new(move |i: &[Tensor], e: &ComputeEngine| {
            vec![Tensor::mul(&i[0], &t, e)]
        }),
        output_index: 0,
    };
    let y = Tensor::with_creator(ctx.clone(), data, Arc::new(node));
    assert_eq!(y.backward_release(engine), Err(GraphReleased));
    assert!(x.grad.borrow().is_none(), "half a gradient");
    assert_eq!(grad_bits(&[w]), once);
}

#[test]
#[ignore = "needs a GPU"]
fn two_losses_share_ops_when_the_last_pass_releases_them() {
    let Gpu(_, engine) = gpu();
    let run = |last| {
        let (x, w) = (leaf(&[T, K], 0.1), weights());
        let shared = layer(&x, &w);
        let silu = Tensor::silu(&shared, engine);
        let scaled = Tensor::scale(&shared, 0.5, engine);
        silu.backward(engine);
        let once = grad_bits(&w.trainable());
        backward(&scaled, last);
        let twice = grad_bits(&w.trainable());
        assert_ne!(once, twice, "the second loss added nothing");
        twice
    };
    assert_eq!(run(Mode::Keep), run(Mode::Release));
}

/// `f(h)` replayed, plus `t`, where `f` also reads `t` without declaring it.
/// The walk passes `t`'s ops before it reaches the replay that needs them.
#[test]
#[ignore = "needs a GPU"]
fn a_replay_reaches_the_ops_of_a_tensor_it_captured() {
    let Gpu(_, engine) = gpu();
    let run = |mode| {
        let leaves = [leaf(&[N], 0.1), leaf(&[N], 0.9)];
        let h = Tensor::silu(&leaves[0], engine);
        let t = Tensor::mul(&Tensor::silu(&leaves[1], engine), &leaves[1], engine);
        let captured = t.clone();
        let replayed = checkpoint(
            vec![h],
            move |i, e| vec![Tensor::mul(&i[0], &captured, e)],
            engine,
        )
        .pop()
        .expect("one output");
        let y = Tensor::add(&replayed, &t, engine);
        backward(&y, mode);
        grad_bits(&leaves)
    };
    assert_eq!(run(Mode::Keep), run(Mode::Release));
}

/// `d * w * h` replayed, where `d` is an input, `h` is captured, and `d` is a
/// detached copy of `h`. The replay sends a gradient to `h` alone.
#[test]
#[ignore = "needs a GPU"]
fn a_replay_reaches_the_ops_of_a_tensor_whose_detached_copy_is_an_input() {
    let Gpu(_, engine) = gpu();
    let run = |mode| {
        let leaves = [leaf(&[N], 0.1), leaf(&[N], 0.9)];
        let [x, w] = &leaves;
        let h = Tensor::silu(&Tensor::silu(x, engine), engine);
        let square = Tensor::mul(&h, &h, engine);
        let y = checkpoint(
            vec![detached(&h), w.clone()],
            move |i, e| vec![Tensor::mul(&Tensor::mul(&i[0], &i[1], e), &h, e)],
            engine,
        )
        .pop()
        .expect("one output");
        backward(&y, mode);
        let grads = grad_bits(&leaves);
        assert_eq!(grads[1], bits(&square.data), "{mode:?}");
        grads
    };
    assert_eq!(run(Mode::Keep), run(Mode::Release));
}

/// Two tensors with one creator and a gradient slot each: the op runs
/// backward once per slot.
#[test]
#[ignore = "needs a GPU"]
fn an_op_two_tensors_share_is_released_after_the_second() {
    let Gpu(_, engine) = gpu();
    let run = |mode| {
        let x = leaf(&[N], 0.1);
        let t = Tensor::silu(&Tensor::silu(&x, engine), engine);
        let twin = Tensor {
            grad: Arc::new(RefCell::new(None)),
            ..t.clone()
        };
        let y = Tensor::mul(&t, &twin, engine);
        backward(&y, mode);
        grad_bits(&[x])
    };
    assert_eq!(run(Mode::Keep), run(Mode::Release));
}
