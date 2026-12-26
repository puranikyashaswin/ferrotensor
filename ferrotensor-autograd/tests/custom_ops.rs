//! What an op written outside the crate owes the graph (see `AutogradNode`),
//! and that breaking it is no silent loss of a gradient.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test custom_ops -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::arc_with_non_send_sync)]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use ferrotensor_autograd::BackwardError::{GradientCount, GraphReleased};
use ferrotensor_autograd::{checkpoint, AutogradNode, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

const SHAPE: [usize; 2] = [4, 16];

fn setup() -> (Arc<WgpuContext>, ComputeEngine) {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    (ctx, engine)
}

fn values(ctx: &WgpuContext, seed: f32) -> UnifiedTensor {
    let n: usize = SHAPE.iter().product();
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37 + seed).sin()).collect();
    UnifiedTensor::new(ctx, &values, &SHAPE)
}

fn grad_bits(t: &Tensor) -> Vec<u32> {
    let grad = t.grad.borrow().clone().expect("a gradient");
    let values = pollster::block_on(grad.to_vec(&t.ctx)).expect("GPU readback");
    values.iter().map(|v| v.to_bits()).collect()
}

/// `x * w` that returns only the gradient of `x`, and adds that of `w` itself.
struct AddsItself {
    x: Tensor,
    w: Tensor,
    /// Whether `w` is among the inputs.
    listed: bool,
}

impl AutogradNode for AddsItself {
    fn inputs(&self) -> Vec<Tensor> {
        let mut inputs = vec![self.x.clone()];
        inputs.extend(self.listed.then(|| self.w.clone()));
        inputs
    }

    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.x.ctx;
        let x_grad = UnifiedTensor::empty(ctx, &SHAPE);
        let w_grad = UnifiedTensor::empty(ctx, &SHAPE);
        engine.mul_backward(ctx, grad, &self.x.data, &self.w.data, &x_grad, &w_grad);
        self.w.accumulate_grad(engine, &w_grad);
        vec![x_grad]
    }
}

#[test]
#[ignore = "needs a GPU"]
fn an_op_that_adds_a_gradient_itself_trains_whatever_its_inputs_require() {
    let (ctx, engine) = setup();
    for release in [false, true] {
        let x = Tensor::frozen(ctx.clone(), values(&ctx, 0.1));
        let [w, listed] = [0.7; 2].map(|seed| Tensor::new(ctx.clone(), values(&ctx, seed)));
        let product = Tensor::mul(&x, &listed, &engine);
        let node = AddsItself {
            x: x.clone(),
            w: w.clone(),
            listed: false,
        };
        let data = product.data.as_ref().clone();
        let y = Tensor {
            requires_grad: true,
            ..Tensor::with_creator(ctx.clone(), data, Arc::new(node))
        };
        product.backward(&engine);
        if release {
            assert_eq!(y.backward_release(&engine), Ok(()));
            // Its inputs do not show what another pass would miss.
            assert_eq!(y.backward_release(&engine), Err(GraphReleased));
        } else {
            y.backward(&engine);
        }
        assert_eq!(grad_bits(&w), grad_bits(&listed), "release: {release}");
        assert!(x.grad.borrow().is_none(), "the frozen input got a gradient");
    }
}

/// Hands its gradient on `gradients` times.
struct Copies {
    inputs: Vec<Tensor>,
    gradients: usize,
}

impl AutogradNode for Copies {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.clone()
    }

    fn backward(&self, grad: &UnifiedTensor, _engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        vec![grad.clone(); self.gradients]
    }
}

/// The output of a [`Copies`], recorded in the graph or replayed by a
/// checkpoint.
fn copies(inputs: &[&Tensor], gradients: usize, replayed: bool, engine: &ComputeEngine) -> Tensor {
    let inputs: Vec<Tensor> = inputs.iter().copied().cloned().collect();
    let run = move |inputs: &[Tensor], _: &ComputeEngine| {
        let ctx = inputs[0].ctx.clone();
        let data = values(&ctx, 0.0);
        let inputs = inputs.to_vec();
        let node = Arc::new(Copies { inputs, gradients });
        vec![Tensor::with_creator(ctx, data, node)]
    };
    let mut outputs = if replayed {
        checkpoint(inputs, run, engine)
    } else {
        run(&inputs, engine)
    };
    outputs.pop().expect("one output")
}

/// The message `backward` panics with, if it does.
fn panic_of_backward(y: &Tensor, engine: &ComputeEngine) -> Option<String> {
    let pass = catch_unwind(AssertUnwindSafe(|| y.backward(engine)));
    pass.err()
        .map(|e| *e.downcast::<String>().expect("a formatted message"))
}

/// The gradient [`Copies`] hands on: what a pass starts from.
fn ones() -> Vec<u32> {
    vec![1.0f32.to_bits(); SHAPE.iter().product()]
}

/// The op trains a second tensor and forgot to list it.
#[test]
#[ignore = "needs a GPU"]
fn an_extra_gradient_is_dropped_by_backward_and_an_error_of_backward_release() {
    let (ctx, engine) = setup();
    let extra = GradientCount {
        gradients: 2,
        inputs: 1,
    };
    for replayed in [false, true] {
        let x = Tensor::new(ctx.clone(), values(&ctx, 0.1));
        let y = copies(&[&x], 2, replayed, &engine);
        assert_eq!(panic_of_backward(&y, &engine), None);
        assert_eq!(grad_bits(&x), ones(), "replayed: {replayed}");
        assert_eq!(y.backward_release(&engine), Err(extra));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn an_input_left_without_a_gradient_is_a_panic_or_an_error() {
    let (ctx, engine) = setup();
    let missing = GradientCount {
        gradients: 1,
        inputs: 2,
    };
    for replayed in [false, true] {
        let [x, w] = [0.1, 0.7].map(|seed| Tensor::new(ctx.clone(), values(&ctx, seed)));
        let y = copies(&[&x, &w], 1, replayed, &engine);
        let panic = panic_of_backward(&y, &engine);
        assert_eq!(panic, Some(missing.to_string()), "replayed: {replayed}");
        assert_eq!(y.backward_release(&engine), Err(missing));

        // The one gradient is that of `w` and does not even fit the first input.
        let one = Tensor::new(ctx.clone(), UnifiedTensor::new(&ctx, &[1.0], &[1]));
        let y = copies(&[&one, &w], 1, replayed, &engine);
        assert_eq!(y.backward_release(&engine), Err(missing));

        // Nobody waits for the gradient of a frozen input.
        x.zero_grad();
        let frozen = Tensor::frozen(ctx.clone(), values(&ctx, 1.3));
        let y = copies(&[&x, &frozen], 1, replayed, &engine);
        assert_eq!(panic_of_backward(&y, &engine), None);
        assert_eq!(grad_bits(&x), ones());
        x.zero_grad();
        assert_eq!(y.backward_release(&engine), Ok(()));
        assert_eq!(grad_bits(&x), ones());
    }
}

/// It returns one gradient for two inputs, but the other one is there.
#[test]
#[ignore = "needs a GPU"]
fn an_op_that_adds_the_gradient_of_an_input_itself_trains_it() {
    let (ctx, engine) = setup();
    let leaves = || [0.1, 0.7].map(|seed| Tensor::new(ctx.clone(), values(&ctx, seed)));
    let ([x, w], twins) = (leaves(), leaves());
    let product = Tensor::mul(&twins[0], &twins[1], &engine);
    product.backward(&engine);

    let data = product.data.as_ref().clone();
    let node = AddsItself {
        x: x.clone(),
        w: w.clone(),
        listed: true,
    };
    let y = Tensor::with_creator(ctx.clone(), data, Arc::new(node));
    assert_eq!(panic_of_backward(&y, &engine), None);
    assert_eq!([&x, &w].map(grad_bits), twins.each_ref().map(grad_bits));
    let short = GradientCount {
        gradients: 1,
        inputs: 2,
    };
    assert_eq!(y.backward_release(&engine), Err(short));
}

/// No input leads to `t`, so only the walk finds out that its op is needed.
#[test]
#[ignore = "needs a GPU"]
fn a_gradient_added_to_a_released_tensor_is_an_error() {
    let (ctx, engine) = setup();
    let leaf = Tensor::new(ctx.clone(), values(&ctx, 0.1));
    let t = Tensor::scale(&leaf, 0.5, &engine);
    t.backward_release(&engine).expect("a fresh graph");
    let once = grad_bits(&leaf);
    // Behind the detached input, the walk still passes `t`, after the op.
    let x = Tensor {
        requires_grad: false,
        ..Tensor::scale(&t, 2.0, &engine)
    };
    let node = AddsItself {
        x,
        w: t.clone(),
        listed: false,
    };
    let y = Tensor {
        requires_grad: true,
        ..Tensor::with_creator(ctx.clone(), values(&ctx, 0.0), Arc::new(node))
    };
    assert_eq!(y.backward_release(&engine), Err(GraphReleased));
    assert_eq!(grad_bits(&leaf), once);
}
