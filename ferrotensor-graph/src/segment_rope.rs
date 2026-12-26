//! RoPE of the rows of a packed batch that runs as one sequence: every row is
//! rotated by its place inside its own sequence.

use ferrotensor_autograd::{AutogradNode, Tensor};
use ferrotensor_backend::{ComputeEngine, RopeFreqs, UnifiedTensor};
use std::sync::Arc;

/// Rotate `input`, `[rows, heads * head_dim]`, row by row at the position each
/// row has inside its segment of `segments` (the table of
/// [`segment_mask`](ferrotensor_backend::segment_mask) over those rows).
#[expect(
    clippy::arc_with_non_send_sync,
    reason = "tensors are single-threaded handles (the autograd crate allows the same)"
)]
pub(crate) fn rope_segments(
    input: &Tensor,
    head_dim: usize,
    segments: &Tensor,
    (theta, inv_freq): (f32, Option<&RopeFreqs>),
    engine: &ComputeEngine,
) -> Tensor {
    let out = UnifiedTensor::empty(&input.ctx, &input.data.shape);
    let io = (input.data.as_ref(), &out);
    let freqs = (theta, inv_freq);
    engine.rope_segments_to(&input.ctx, io, head_dim, &segments.data, freqs, false);
    let node = Arc::new(SegmentRope {
        input: edge(input),
        head_dim,
        segments: segments.clone(),
        theta,
        inv_freq: inv_freq.cloned(),
    });
    Tensor::with_creator(input.ctx.clone(), out, node)
}

/// `t` as a graph edge without its values: the gradient of a rotation never
/// reads its input, so the input need not live until backward. Autograd does
/// the same for its own rotation (`Tensor::without_values`, private to it).
fn edge(t: &Tensor) -> Tensor {
    if t.creator.is_none() {
        return t.clone();
    }
    let mut stub = UnifiedTensor::empty(&t.ctx, &[1]);
    stub.shape.clone_from(&t.data.shape);
    Tensor {
        data: Arc::new(stub),
        ..t.clone()
    }
}

struct SegmentRope {
    input: Tensor,
    head_dim: usize,
    segments: Tensor,
    theta: f32,
    inv_freq: Option<RopeFreqs>,
}

impl AutogradNode for SegmentRope {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.input.ctx;
        let grad_in = UnifiedTensor::empty(ctx, &self.input.data.shape);
        let freqs = (self.theta, self.inv_freq.as_ref());
        engine.rope_segments_to(
            ctx,
            (grad, &grad_in),
            self.head_dim,
            &self.segments.data,
            freqs,
            true,
        );
        vec![grad_in]
    }
}
