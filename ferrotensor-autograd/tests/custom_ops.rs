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

use ferrotensor_autograd::{AutogradNode, GraphReleased, Tensor};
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

/// `x * w` that lists only `x`, and adds the gradient of `w` itself.
struct AddsItself {
    x: Tensor,
    w: Tensor,
}

impl AutogradNode for AddsItself {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.x.clone()]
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
    let node = AddsItself { x, w: t.clone() };
    let y = Tensor {
        requires_grad: true,
        ..Tensor::with_creator(ctx.clone(), values(&ctx, 0.0), Arc::new(node))
    };
    assert_eq!(y.backward_release(&engine), Err(GraphReleased));
    assert_eq!(grad_bits(&leaf), once);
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

#[test]
#[ignore = "needs a GPU"]
fn a_gradient_that_reaches_no_tensor_is_a_panic() {
    let (ctx, engine) = setup();
    let x = Tensor::new(ctx.clone(), values(&ctx, 0.1));
    let w = Tensor::new(ctx.clone(), values(&ctx, 0.7));
    let frozen = Tensor::frozen(ctx.clone(), values(&ctx, 1.3));
    for release in [false, true] {
        // The message a pass panics with, if it does.
        let panic = |inputs: &[&Tensor], gradients| {
            let node = Copies {
                inputs: inputs.iter().copied().cloned().collect(),
                gradients,
            };
            let y = Tensor::with_creator(ctx.clone(), values(&ctx, 0.0), Arc::new(node));
            let pass = catch_unwind(AssertUnwindSafe(|| {
                if release {
                    y.backward_release(&engine).expect("a fresh graph");
                } else {
                    y.backward(&engine);
                }
            }));
            pass.err()
                .map(|e| *e.downcast::<String>().expect("a formatted message"))
        };

        // It trains `w` too and forgot to list it.
        let unlisted = panic(&[&x], 2).expect("a gradient was dropped");
        assert!(
            unlisted.starts_with("an op returned 2 gradients for 1 inputs"),
            "{unlisted}"
        );
        let missing = panic(&[&x, &w], 1).expect("an input was left without its gradient");
        assert!(
            missing.starts_with("an op returned 1 gradients for 2 inputs"),
            "{missing}"
        );
        assert!(x.grad.borrow().is_none() && w.grad.borrow().is_none());

        // Nobody waits for the gradient of a frozen input.
        assert_eq!(panic(&[&x, &frozen], 1), None);
        assert!(x.grad.borrow_mut().take().is_some());
    }
}
