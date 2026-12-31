//! Reverse-mode automatic differentiation over [`ferrotensor_backend`] GPU tensors.
//!
//! A [`Tensor`] wraps a [`UnifiedTensor`] with a gradient slot and the
//! [`AutogradNode`] that produced it. Ops such as [`Tensor::matmul`] run a
//! GPU kernel and record a node; [`Tensor::backward`] walks the graph in
//! reverse topological order and accumulates gradients into every input.
//! The crate also provides [`AdamW`], learning-rate schedulers and
//! gradient [`checkpoint`]ing. This is the engine behind `ferrotensor-graph` and
//! `ferrotensor-trainer`.

// `Tensor` shares `Arc<RefCell<..>>` gradient slots across clones; the graph
// is single-threaded, and the field types are public API used by
// ferrotensor-graph and ferrotensor-trainer.
#![allow(clippy::arc_with_non_send_sync)]

use ferrotensor_backend::{
    AdamParams, AttentionOptions, ComputeEngine, DType, Epilogue, FlatLayout, LayerNormError,
    LoraGrad, PendingReadbacks, ReadbackError, RopeFreqs, StagingPool, UnifiedTensor, WgpuContext,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

mod graph;
pub use graph::BackwardError;
use graph::{Edge, RecordedNode};
mod fused;
pub use fused::{
    AttentionGeometry, FusedAttentionNode, FusedGateUpNode, FusedLora, FusedProjections,
};
mod muon;
pub use muon::{is_muon_param, muon_scale, Muon, MuonCheckpoint, MUON_LR, MUON_MOMENTUM};
mod sram_loop;
pub use sram_loop::SramLoopOp;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
    static ADAPTERS_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Run `f` with every LoRA adapter switched off on this thread: a layer that
/// holds an adapter returns the output of its base weight alone, as if the
/// adapter were not there. The base weights are read in place, so a
/// reference model costs no second copy of them.
///
/// Calls nest, and the previous state is restored when `f` returns or
/// panics. Run it inside [`no_grad`] when no gradient is wanted.
pub fn without_adapters<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ADAPTERS_ENABLED.with(|enabled| enabled.set(self.0));
        }
    }
    let _restore = Restore(ADAPTERS_ENABLED.with(|enabled| enabled.replace(false)));
    f()
}

/// Whether LoRA adapters are applied on this thread: `false` inside
/// [`without_adapters`].
pub fn adapters_enabled() -> bool {
    ADAPTERS_ENABLED.with(Cell::get)
}

/// Whether ops are recorded for a gradient on this thread: `false` inside
/// [`no_grad`].
pub fn grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// Run `f` without recording ops on this thread: every tensor an op returns
/// inside `f` has no creator and requires no gradient, so the op's inputs are
/// released as soon as nothing else holds them (inference and evaluation).
///
/// Calls nest, and the previous state is restored when `f` returns or
/// panics. Do not call [`Tensor::backward`] inside `f`: a [`checkpoint`]ed
/// block replays its forward during backward and would record nothing.
///
/// # Example
/// ```no_run
/// use ferrotensor_autograd::{no_grad, Tensor};
/// use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
/// use std::sync::Arc;
///
/// let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
/// let engine = ComputeEngine::new(&ctx);
/// let w = Tensor::new(ctx.clone(), UnifiedTensor::new(&ctx, &[1.0, 2.0], &[1, 2]));
/// let y = no_grad(|| Tensor::scale(&w, 3.0, &engine));
/// assert!(y.creator.is_none() && !y.requires_grad);
/// ```
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|enabled| enabled.set(self.0));
        }
    }
    let _restore = Restore(GRAD_ENABLED.with(|enabled| enabled.replace(false)));
    f()
}

/// A recorded op: maps the output gradient to one gradient per input.
///
/// # Every tensor the op trains is an input
///
/// [`inputs`](AutogradNode::inputs) is all the graph knows about an op. The
/// output requires a gradient, and the op runs backward, only when a tensor
/// listed there requires one. A trainable tensor the op reads but does not
/// list gets no gradient from [`Tensor::backward`], hands none on to the op
/// that made it, and is not cleared by [`Tensor::zero_grad_graph`].
///
/// An op that cannot list a tensor it trains has to add that gradient itself,
/// with [`Tensor::accumulate_grad`], and `requires_grad` of its output has to
/// be set by hand for the op to run whatever its inputs require.
/// [`checkpoint_with_params`] does both for the weights a computation
/// captured.
pub trait AutogradNode {
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order. The
    /// one of an input that requires no gradient is never read, so a
    /// placeholder of any size will do.
    ///
    /// [`Tensor::backward_release`] returns an error when there are more
    /// gradients than inputs, or none for an input that requires one.
    /// [`Tensor::backward`] drops a gradient that has no input, and panics
    /// when an input that requires a gradient is left without any.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor>;
    /// The tensors this op consumed, with every tensor it trains among them.
    ///
    /// Called on a [`Tensor::creator`], it returns each input with its shape,
    /// `requires_grad`, gradient slot and creator, but with its values only
    /// while the op's backward has a use for them. Otherwise `data` is one
    /// uninitialised `f32` under the full shape, which no op may read. That is
    /// so for:
    ///
    /// - every input of an op of this crate when none of them requires a
    ///   gradient, from the start;
    /// - every input but the trainable leaves once
    ///   [`Tensor::backward_release`] has released the op;
    /// - the output of another op that this op's backward does not read.
    fn inputs(&self) -> Vec<Tensor>;
    /// Adds this op's input gradients straight into the inputs' gradient
    /// slots and returns `true`, or returns `false` (the default) so that
    /// [`Tensor::backward`] adds the gradients
    /// [`backward`](AutogradNode::backward) returns.
    ///
    /// Ops whose gradients are matmul products override it, so the matmul
    /// adds into the slot (see [`Tensor::accumulate_grad_with`]) instead of
    /// writing a new buffer that a second kernel then adds.
    fn backward_accumulate(&self, _grad: &UnifiedTensor, _engine: &ComputeEngine) -> bool {
        false
    }
    /// [`backward`](AutogradNode::backward) for a node that replays a
    /// computation, whose pass can end in an error. With `strict` it is the
    /// pass of [`Tensor::backward_release`].
    #[doc(hidden)]
    fn try_backward(
        &self,
        grad: &UnifiedTensor,
        _strict: bool,
        engine: &ComputeEngine,
    ) -> Result<Vec<UnifiedTensor>, BackwardError> {
        Ok(self.backward(grad, engine))
    }
    /// The graph's record of this op. [`Tensor::with_creator`] makes it; no
    /// other node has one.
    #[doc(hidden)]
    fn recorded(&self) -> Option<&RecordedNode> {
        None
    }
}

/// A GPU tensor that records the ops applied to it for backpropagation.
///
/// Clones share data, gradient and creator.
#[derive(Clone)]
pub struct Tensor {
    /// The values (shared between clones).
    pub data: Arc<UnifiedTensor>,
    /// Accumulated gradient. After [`Tensor::backward`] only leaves hold one:
    /// the gradient of a tensor produced by an op is released as soon as it
    /// has been propagated to that op's inputs.
    pub grad: Arc<RefCell<Option<UnifiedTensor>>>,
    /// GPU context the data lives in.
    pub ctx: Arc<WgpuContext>,
    /// The op that produced this tensor (`None` for leaves). It stays set
    /// after [`Tensor::backward_release`] has released what the op saved, but
    /// calling its [`backward`](AutogradNode::backward) by hand panics then,
    /// and for an op of this crate also when no input requires a gradient.
    pub creator: Option<Arc<dyn AutogradNode>>,
    /// Whether backward computes a gradient for this tensor. Leaves made
    /// with [`Tensor::new`] require one; [`Tensor::frozen`] leaves (e.g.
    /// pretrained weights under LoRA) do not, and an op's output requires
    /// one only if some input does, so frozen subgraphs are skipped.
    pub requires_grad: bool,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.data.shape)
            .finish()
    }
}

impl Tensor {
    /// A leaf tensor holding `data`.
    pub fn new(ctx: Arc<WgpuContext>, data: UnifiedTensor) -> Self {
        Self {
            data: Arc::new(data),
            grad: Arc::new(RefCell::new(None)),
            ctx,
            creator: None,
            requires_grad: true,
        }
    }

    /// A leaf tensor that never receives a gradient (a constant or a frozen
    /// weight).
    pub fn frozen(ctx: Arc<WgpuContext>, data: UnifiedTensor) -> Self {
        Self {
            requires_grad: false,
            ..Self::new(ctx, data)
        }
    }

    /// A tensor produced by the op `creator`; inside [`no_grad`] the node is
    /// dropped and the tensor is a leaf that requires no gradient.
    ///
    /// The graph owns the node from here on:
    /// [`backward_release`](Self::backward_release) drops it as soon as it has
    /// run, and with it every tensor that only the node still held. What an op
    /// of your own owes the graph is described at [`AutogradNode`].
    pub fn with_creator(
        ctx: Arc<WgpuContext>,
        data: UnifiedTensor,
        creator: Arc<dyn AutogradNode>,
    ) -> Tensor {
        if !GRAD_ENABLED.with(Cell::get) {
            return Self::frozen(ctx, data);
        }
        let requires_grad = creator.inputs().iter().any(|t| t.requires_grad);
        let creator = if creator.recorded().is_some() {
            creator
        } else {
            Arc::new(RecordedNode::new(creator))
        };
        Tensor {
            data: Arc::new(data),
            grad: Arc::new(RefCell::new(None)),
            ctx,
            creator: Some(creator),
            requires_grad,
        }
    }

    /// [`with_creator`](Self::with_creator) for the ops of this crate, which
    /// list every tensor they train. When no input requires a gradient, the
    /// op never runs backward and what its node saved is dropped here.
    pub(crate) fn from_op(
        ctx: Arc<WgpuContext>,
        data: UnifiedTensor,
        node: Arc<dyn AutogradNode>,
    ) -> Tensor {
        let output = Self::with_creator(ctx, data, node);
        if let (false, Some(op)) = (output.requires_grad, output.op()) {
            op.set_unneeded();
        }
        output
    }

    /// The graph's record of the op that produced this tensor.
    fn op(&self) -> Option<&RecordedNode> {
        self.creator.as_ref().and_then(|node| node.recorded())
    }

    /// This tensor as a graph edge that holds no values.
    ///
    /// The result shares this tensor's gradient slot, creator and
    /// `requires_grad`, and reports its shape, but its buffer is one element:
    /// a node that stores it keeps the graph walk and the gradient routing
    /// without keeping the activation alive until backward. Only a node whose
    /// backward never reads the input's values may store one. A leaf has no
    /// activation to free (its owner holds it), so it is returned as it is.
    /// It stays inside the crate because an op run on the result would read
    /// past the one-element buffer.
    pub(crate) fn without_values(&self) -> Tensor {
        if self.creator.is_none() {
            return self.clone();
        }
        Edge::of(self).tensor()
    }

    /// The input of a matmul against `weight`, as the node should store it:
    /// backward reads the input only for the weight's gradient, so a frozen
    /// weight (a leaf that needs no gradient) leaves it unread.
    fn saved_for(&self, weight: &Tensor) -> Tensor {
        if weight.creator.is_none() && !weight.requires_grad {
            self.without_values()
        } else {
            self.clone()
        }
    }

    /// Backpropagate from this tensor (seeded with ones unless a gradient is
    /// already set) and accumulate gradients into the leaves of its graph.
    /// Gradients of intermediate tensors, this one included (when it requires
    /// a gradient), are released as
    /// they are used, so calling `backward` again adds one more copy of the
    /// gradient to each leaf.
    ///
    /// The activations the graph saved stay allocated until the graph is
    /// dropped; [`backward_release`](Self::backward_release) frees them on
    /// the way.
    ///
    /// # Panics
    ///
    /// Panics in two cases, where a gradient would otherwise be missing without
    /// a word:
    ///
    /// - The pass needs an op that an earlier
    ///   [`backward_release`](Self::backward_release) released.
    /// - An op returns no gradient for an input that requires one, and nothing
    ///   else gave that input one either.
    #[track_caller]
    #[expect(
        clippy::panic,
        reason = "documented panic; backward_release returns the error"
    )]
    pub fn backward(&self, engine: &ComputeEngine) {
        if let Err(error) = graph::backward(&Edge::of(self), None, false, engine) {
            panic!("{error}");
        }
    }

    /// [`backward`](Self::backward) for the last pass over a graph: every op
    /// releases the tensors it saved once its backward has run, so an
    /// activation that nothing else holds makes room for the gradients still
    /// to come. The gradients have the same bits.
    ///
    /// An op that gets no gradient in this pass is released too, such as every
    /// op behind a tensor that had `requires_grad` turned off. A pass that
    /// needs one of them has to run before this one.
    ///
    /// A tensor held outside the graph (this one, or logits kept for a
    /// metric) keeps its values. The graph can still be walked, by
    /// [`zero_grad_graph`](Self::zero_grad_graph) for one, but not
    /// backpropagated through again. To train on two losses that share ops,
    /// call [`backward`](Self::backward) on the first.
    ///
    /// A [`checkpoint`]ed op also releases its computation, and with it the
    /// tensors the computation captured. The ops that made those tensors are
    /// the exception: a replay may need them at any time, so they keep what
    /// they saved until the graph is dropped.
    ///
    /// # Errors
    ///
    /// Returns [`BackwardError::GraphReleased`] when this pass needs an op that
    /// an earlier call released, in this graph or behind a tensor that a
    /// checkpointed computation captured. No gradient has changed then. Two
    /// cases show only during the pass and leave the gradients incomplete: a
    /// computation that reads other tensors on a replay than it read at first,
    /// and an op that adds a gradient to a released tensor itself.
    ///
    /// Returns [`BackwardError::GradientCount`] when an op returns more
    /// gradients than it has inputs, or none for an input that requires one.
    /// The pass ends at that op, so the gradients are incomplete.
    pub fn backward_release(&self, engine: &ComputeEngine) -> Result<(), BackwardError> {
        graph::backward(&Edge::of(self), Some(0), true, engine)
    }

    /// Add `new_grad` to this tensor's gradient.
    ///
    /// The first gradient is kept as given: the stored gradient then shares
    /// its GPU buffer with `new_grad`, so the caller must not write into
    /// `new_grad` afterwards. A later gradient is summed into a new buffer.
    pub fn accumulate_grad(&self, engine: &ComputeEngine, new_grad: &UnifiedTensor) {
        graph::accumulate_grad(&self.grad, &self.ctx, &self.data.shape, engine, new_grad);
    }

    /// Add a matmul product to this tensor's gradient: `run(out, ep)` records
    /// a matmul that stores `ep.alpha * product + ep.beta * out` in `out`.
    ///
    /// When this tensor already has a gradient that nothing else shares, the
    /// product is added into it in place (`Epilogue::ACCUMULATE`); the kernel
    /// rounds the product to f32 and then adds, so the result has the bits
    /// [`accumulate_grad`](Self::accumulate_grad) gives. A shared gradient is
    /// left untouched and the sum goes to a new buffer, as there.
    pub fn accumulate_grad_with(
        &self,
        engine: &ComputeEngine,
        run: impl FnOnce(&UnifiedTensor, Epilogue),
    ) {
        let mut grad_ref = self.grad.borrow_mut();
        let size: usize = self.data.shape.iter().product();
        match grad_ref.as_ref() {
            Some(existing)
                if existing.is_unique() && existing.shape.iter().product::<usize>() == size =>
            {
                run(existing, Epilogue::ACCUMULATE);
            }
            Some(existing) => {
                let product = UnifiedTensor::empty(&self.ctx, &self.data.shape);
                run(&product, Epilogue::STORE);
                let res = UnifiedTensor::empty(&self.ctx, &self.data.shape);
                engine.add(&self.ctx, existing, &product, &res);
                *grad_ref = Some(res);
            }
            None => {
                let product = UnifiedTensor::empty(&self.ctx, &self.data.shape);
                run(&product, Epilogue::STORE);
                *grad_ref = Some(product);
            }
        }
    }

    /// Clear this tensor's gradient.
    pub fn zero_grad(&self) {
        *self.grad.borrow_mut() = None;
    }

    /// Clear the gradients of every tensor in this tensor's graph.
    pub fn zero_grad_graph(&self) {
        for edge in graph::topological_order(Edge::of(self)) {
            edge.zero_grad();
        }
    }
}

/// Backward node of [`Tensor::matmul`].
pub struct MatMulNode {
    /// Left operand `[M, K]`; holds no values when `b` is a frozen leaf,
    /// whose backward does not read it.
    pub a: Tensor,
    /// Right operand `[K, N]`.
    pub b: Tensor,
}
impl AutogradNode for MatMulNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        // Inputs that need no gradient get a placeholder that backward
        // never reads, which skips a matmul per frozen weight.
        let grad_a = if self.a.requires_grad {
            let g = UnifiedTensor::empty(&self.a.ctx, &self.a.data.shape);
            match self.b.data.dtype {
                DType::FP16 => engine.matmul_bt_f16b(&self.a.ctx, grad, &self.b.data, &g),
                DType::Q4 => engine.matmul_bt_q4b(&self.a.ctx, grad, &self.b.data, &g),
                DType::Q8 => engine.matmul_bt_q8b(&self.a.ctx, grad, &self.b.data, &g),
                DType::FP32 => engine.matmul_bt(&self.a.ctx, grad, &self.b.data, &g),
            }
            g
        } else {
            UnifiedTensor::empty(&self.a.ctx, &[1])
        };
        let grad_b = if self.b.requires_grad {
            let g = UnifiedTensor::empty(&self.b.ctx, &self.b.data.shape);
            engine.matmul_at(&self.a.ctx, &self.a.data, grad, &g);
            g
        } else {
            UnifiedTensor::empty(&self.b.ctx, &[1])
        };
        vec![grad_a, grad_b]
    }
    /// The same gradients as [`backward`](AutogradNode::backward), each
    /// added into its input's slot by the matmul that computes it.
    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        let ctx = &self.a.ctx;
        if self.a.requires_grad {
            self.a.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_bt_into(ctx, grad, &self.b.data, out, ep);
            });
        }
        if self.b.requires_grad {
            self.b.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_at_into(ctx, &self.a.data, grad, out, ep);
            });
        }
        true
    }
}

/// Backward node of [`Tensor::matmul_bt`]: `y = a @ b^T`.
pub struct MatMulBtNode {
    /// Left operand `[M, K]`; holds no values when `b` is a frozen leaf.
    pub a: Tensor,
    /// Right operand `[N, K]`, used as its transpose.
    pub b: Tensor,
}
impl AutogradNode for MatMulBtNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        // As in MatMulNode, an input that needs no gradient gets a
        // placeholder that backward never reads.
        let grad_a = if self.a.requires_grad {
            // dA[M, K] = grad[M, N] @ b[N, K]: the plain layout, so b is
            // read in the order it is stored.
            let g = UnifiedTensor::empty(&self.a.ctx, &self.a.data.shape);
            match self.b.data.dtype {
                DType::FP16 => engine.matmul_f16b(&self.a.ctx, grad, &self.b.data, &g),
                _ => engine.matmul(&self.a.ctx, grad, &self.b.data, &g),
            }
            g
        } else {
            UnifiedTensor::empty(&self.a.ctx, &[1])
        };
        let grad_b = if self.b.requires_grad {
            // dB[N, K] = grad[M, N]^T @ a[M, K]
            let g = UnifiedTensor::empty(&self.b.ctx, &self.b.data.shape);
            engine.matmul_at(&self.a.ctx, grad, &self.a.data, &g);
            g
        } else {
            UnifiedTensor::empty(&self.b.ctx, &[1])
        };
        vec![grad_a, grad_b]
    }
    /// The same gradients as [`backward`](AutogradNode::backward), each
    /// added into its input's slot by the matmul that computes it.
    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        let ctx = &self.a.ctx;
        if self.a.requires_grad {
            self.a.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_into(ctx, grad, &self.b.data, out, ep);
            });
        }
        if self.b.requires_grad {
            self.b.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_at_into(ctx, grad, &self.a.data, out, ep);
            });
        }
        true
    }
}

/// Backward node of [`Tensor::matmul_half`]: `y = x @ half(w)` where `w` is an
/// f32 master weight and `half` its f16 copy.
pub struct MatMulHalfNode {
    /// Input `[M, K]`.
    pub x: Tensor,
    /// The f32 master weight `[K, N]`, which receives the weight gradient.
    pub w: Tensor,
    /// The f16 copy of `w` that forward and the input gradient read.
    pub half: UnifiedTensor,
}
impl AutogradNode for MatMulHalfNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.x.clone(), self.w.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        // Inputs that need no gradient get a placeholder that backward
        // never reads, as in MatMulNode.
        let grad_x = if self.x.requires_grad {
            let g = UnifiedTensor::empty(&self.x.ctx, &self.x.data.shape);
            engine.matmul_bt_f16b(&self.x.ctx, grad, &self.half, &g);
            g
        } else {
            UnifiedTensor::empty(&self.x.ctx, &[1])
        };
        let grad_w = if self.w.requires_grad {
            let g = UnifiedTensor::empty(&self.w.ctx, &self.w.data.shape);
            engine.matmul_at_mixed_into(&self.x.ctx, &self.x.data, grad, &g, Epilogue::STORE);
            g
        } else {
            UnifiedTensor::empty(&self.w.ctx, &[1])
        };
        vec![grad_x, grad_w]
    }
    /// The same gradients as [`backward`](AutogradNode::backward), each
    /// added into its input's slot by the matmul that computes it.
    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        let ctx = &self.x.ctx;
        if self.x.requires_grad {
            self.x.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_bt_into(ctx, grad, &self.half, out, ep);
            });
        }
        if self.w.requires_grad {
            self.w.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_at_mixed_into(ctx, &self.x.data, grad, out, ep);
            });
        }
        true
    }
}

/// Backward node of [`Tensor::lora_matmul`]: `y = x @ w + scale * (x @ a) @ b`.
pub struct LoraMatMulNode {
    /// Input `[M, K]`.
    pub x: Tensor,
    /// Base weight `[K, N]` (f32, f16, 4-bit or 8-bit).
    pub w: Tensor,
    /// Adapter down-projection `[K, R]`.
    pub a: Tensor,
    /// Adapter up-projection `[R, N]`.
    pub b: Tensor,
    /// `scale * (x @ a)`, `[M, R]`, kept from the forward pass.
    pub xa: UnifiedTensor,
    /// The adapter's scale, `alpha / rank`.
    pub scale: f32,
}
impl LoraMatMulNode {
    /// The gradient of `x @ a`: `scale * grad @ b^T`, with the bits of the
    /// separate matmul and scale ops.
    fn grad_xa(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> UnifiedTensor {
        let g = UnifiedTensor::empty(&self.x.ctx, &self.xa.shape);
        let ep = Epilogue::scaled(self.scale);
        engine.matmul_bt_into(&self.x.ctx, grad, &self.b.data, &g, ep);
        g
    }

    /// Writes `grad_a = beta * grad_a + x^T g_xa` and `grad_b = beta * grad_b +
    /// xa^T grad` with the token-tiled kernels of the grouped LoRA path: the
    /// rows are summed in tiles by separate workgroups and the tile sums are
    /// added in a fixed order, so the bits do not change from run to run.
    /// Returns whether it ran; when it did not (an adapter that needs no
    /// gradient, a tensor that is not f32, a device without the kernels)
    /// nothing was written and the caller runs the separate matmuls.
    fn tiled_grads(
        &self,
        engine: &ComputeEngine,
        grad: &UnifiedTensor,
        g_xa: &UnifiedTensor,
        (grad_a, grad_b, beta): (&UnifiedTensor, &UnifiedTensor, f32),
    ) -> bool {
        if !(self.a.requires_grad && self.b.requires_grad)
            || !engine.lora_group_reduces(self.xa.shape[1])
        {
            return false;
        }
        // `xa` already holds the scale, which `g_xa` has too: no scale here.
        let proj = LoraGrad {
            dy: grad,
            grad_a,
            grad_b,
            scale: 1.0,
        };
        engine
            .lora_grads_grouped(&self.x.ctx, [&self.x.data, &self.xa, g_xa], &[proj], beta)
            .is_ok()
    }

    /// [`tiled_grads`](Self::tiled_grads) into the gradient slots of `a` and
    /// `b`: in place when both slots hold a gradient nothing else shares,
    /// else through fresh buffers that are added to what a slot held.
    fn tiled_grads_into_slots(
        &self,
        engine: &ComputeEngine,
        grad: &UnifiedTensor,
        g_xa: &UnifiedTensor,
    ) -> bool {
        let ctx = &self.x.ctx;
        let size = |t: &UnifiedTensor| t.shape.iter().product::<usize>();
        let params = [&self.a, &self.b];
        let in_place = params.iter().all(|p| {
            p.grad
                .borrow()
                .as_ref()
                .is_some_and(|g| g.is_unique() && size(g) == size(&p.data))
        });
        let targets = params.map(|p| match p.grad.borrow().as_ref() {
            Some(g) if in_place => g.clone(),
            _ => UnifiedTensor::empty(ctx, &p.data.shape),
        });
        let beta = if in_place { 1.0 } else { 0.0 };
        if !self.tiled_grads(engine, grad, g_xa, (&targets[0], &targets[1], beta)) {
            return false;
        }
        if !in_place {
            for (p, target) in params.into_iter().zip(targets) {
                let mut slot = p.grad.borrow_mut();
                *slot = Some(match slot.take() {
                    Some(existing) => {
                        let sum = UnifiedTensor::empty(ctx, &p.data.shape);
                        engine.add(ctx, &existing, &target, &sum);
                        sum
                    }
                    None => target,
                });
            }
        }
        true
    }
}
impl AutogradNode for LoraMatMulNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![
            self.x.clone(),
            self.w.clone(),
            self.a.clone(),
            self.b.clone(),
        ]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.x.ctx;
        // Inputs that need no gradient get a placeholder, as in MatMulNode.
        let slot = |t: &Tensor| {
            let shape: &[usize] = if t.requires_grad { &t.data.shape } else { &[1] };
            UnifiedTensor::empty(ctx, shape)
        };
        let (grad_x, grad_w, grad_a, grad_b) =
            (slot(&self.x), slot(&self.w), slot(&self.a), slot(&self.b));
        let mut tiled = false;
        if self.x.requires_grad || self.a.requires_grad {
            let g_xa = self.grad_xa(grad, engine);
            if self.x.requires_grad {
                engine.matmul_bt_into(ctx, &g_xa, &self.a.data, &grad_x, Epilogue::STORE);
            }
            tiled = self.tiled_grads(engine, grad, &g_xa, (&grad_a, &grad_b, 0.0));
            if self.a.requires_grad && !tiled {
                engine.matmul_at_into(ctx, &self.x.data, &g_xa, &grad_a, Epilogue::STORE);
            }
        }
        if self.x.requires_grad {
            engine.matmul_bt_into(ctx, grad, &self.w.data, &grad_x, Epilogue::ACCUMULATE);
        }
        if self.w.requires_grad {
            engine.matmul_at_into(ctx, &self.x.data, grad, &grad_w, Epilogue::STORE);
        }
        if self.b.requires_grad && !tiled {
            engine.matmul_at_into(ctx, &self.xa, grad, &grad_b, Epilogue::STORE);
        }
        vec![grad_x, grad_w, grad_a, grad_b]
    }
    /// Adds the gradients into the inputs' slots in the order the separate
    /// matmul, scale and add ops reached them: the adapter's share of `x`'s
    /// gradient before the base weight's, so every sum keeps its bits.
    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        let ctx = &self.x.ctx;
        let mut tiled = false;
        if self.x.requires_grad || self.a.requires_grad {
            let g_xa = self.grad_xa(grad, engine);
            if self.x.requires_grad {
                self.x.accumulate_grad_with(engine, |out, ep| {
                    engine.matmul_bt_into(ctx, &g_xa, &self.a.data, out, ep);
                });
            }
            tiled = self.tiled_grads_into_slots(engine, grad, &g_xa);
            if self.a.requires_grad && !tiled {
                self.a.accumulate_grad_with(engine, |out, ep| {
                    engine.matmul_at_into(ctx, &self.x.data, &g_xa, out, ep);
                });
            }
        }
        if self.b.requires_grad && !tiled {
            self.b.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_at_into(ctx, &self.xa, grad, out, ep);
            });
        }
        if self.x.requires_grad {
            self.x.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_bt_into(ctx, grad, &self.w.data, out, ep);
            });
        }
        if self.w.requires_grad {
            self.w.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_at_into(ctx, &self.x.data, grad, out, ep);
            });
        }
        true
    }
}

/// Backward node of [`Tensor::add`].
pub struct AddNode {
    /// Left operand; holds no values, as backward only reads the gradient.
    pub a: Tensor,
    /// Right operand; holds no values.
    pub b: Tensor,
}
impl AutogradNode for AddNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        // Both gradients equal `grad`, so an op's output gets `grad` itself:
        // its gradient is only ever written in place by
        // `accumulate_grad_with`, which copies a buffer anything else holds.
        // A parameter's gradient is scaled and clipped in place before the
        // optimizer step, so a leaf gets a buffer of its own.
        let own = |t: &Tensor| {
            if t.creator.is_some() || !t.requires_grad {
                return grad.clone();
            }
            let copy = UnifiedTensor::empty(&t.ctx, &grad.shape);
            engine.copy_tensor(&t.ctx, grad, &copy, 0);
            copy
        };
        vec![own(&self.a), own(&self.b)]
    }
}

/// Backward node of [`Tensor::mul`].
pub struct MulNode {
    /// Left operand.
    pub a: Tensor,
    /// Right operand.
    pub b: Tensor,
}
impl AutogradNode for MulNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_a = UnifiedTensor::empty(&self.a.ctx, &self.a.data.shape);
        let grad_b = UnifiedTensor::empty(&self.b.ctx, &self.b.data.shape);
        engine.mul_backward(
            &self.a.ctx,
            grad,
            &self.a.data,
            &self.b.data,
            &grad_a,
            &grad_b,
        );
        vec![grad_a, grad_b]
    }
}

/// Backward node of [`Tensor::scale`].
pub struct ScaleNode {
    /// Tensor before scaling.
    pub input: Tensor,
    /// Constant factor.
    pub factor: f32,
}
impl AutogradNode for ScaleNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_in = UnifiedTensor::empty(&self.input.ctx, &self.input.data.shape);
        engine.copy_tensor(&self.input.ctx, grad, &grad_in, 0);
        engine.gradient_scale(&self.input.ctx, &grad_in, self.factor);
        vec![grad_in]
    }
}

/// Backward node of [`Tensor::sub`].
pub struct SubNode {
    /// Left operand.
    pub a: Tensor,
    /// Right operand.
    pub b: Tensor,
}
impl AutogradNode for SubNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_a = UnifiedTensor::empty(&self.a.ctx, &self.a.data.shape);
        let grad_b = UnifiedTensor::empty(&self.b.ctx, &self.b.data.shape);
        engine.sub_backward(&self.a.ctx, grad, &grad_a, &grad_b);
        vec![grad_a, grad_b]
    }
}

/// Backward node of [`Tensor::silu`].
pub struct SiLUNode {
    /// Input of the activation.
    pub input: Tensor,
}
impl AutogradNode for SiLUNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_in = UnifiedTensor::empty(&self.input.ctx, &self.input.data.shape);
        engine.silu_backward(&self.input.ctx, grad, &self.input.data, &grad_in);
        vec![grad_in]
    }
}

/// Backward node of [`Tensor::relu`].
pub struct ReluNode {
    /// Input of the activation.
    pub input: Tensor,
}
impl AutogradNode for ReluNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_in = UnifiedTensor::empty(&self.input.ctx, &self.input.data.shape);
        engine.relu_backward(&self.input.ctx, grad, &self.input.data, &grad_in);
        vec![grad_in]
    }
}

/// Backward node of [`Tensor::gelu_tanh`].
pub struct GeluTanhNode {
    /// Input of the activation.
    pub input: Tensor,
}
impl AutogradNode for GeluTanhNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_in = UnifiedTensor::empty(&self.input.ctx, &self.input.data.shape);
        engine.gelu_tanh_backward(&self.input.ctx, grad, &self.input.data, &grad_in);
        vec![grad_in]
    }
}

/// Backward node of [`Tensor::gelu_erf`].
pub struct GeluErfNode {
    /// Input of the activation.
    pub input: Tensor,
}
impl AutogradNode for GeluErfNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_in = UnifiedTensor::empty(&self.input.ctx, &self.input.data.shape);
        engine.gelu_erf_backward(&self.input.ctx, grad, &self.input.data, &grad_in);
        vec![grad_in]
    }
}

/// Backward node of [`Tensor::softmax`] (row-wise over the last dim).
pub struct SoftmaxNode {
    /// Input logits.
    pub input: Tensor,
    /// Softmax output (reused by the backward pass).
    pub output: Tensor,
}
impl AutogradNode for SoftmaxNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_in = UnifiedTensor::empty(&self.input.ctx, &self.input.data.shape);
        engine.softmax_backward(&self.input.ctx, grad, &self.output.data, &grad_in);
        vec![grad_in]
    }
}

/// Backward node of [`Tensor::reshape`].
pub struct ReshapeNode {
    /// Tensor before the reshape.
    pub input: Tensor,
    /// Shape to restore for the gradient.
    pub original_shape: Vec<usize>,
}
impl AutogradNode for ReshapeNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, _engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        vec![grad.reshaped(&self.original_shape)]
    }
}

/// Rotate `data` (`[batch, seq, hidden]` or `[seq, hidden]`, heads of
/// `head_dim` packed in `hidden`) by the RoPE angles of positions
/// `pos..pos + seq`; `inverse` rotates back (the transpose, used for the
/// gradient).
pub fn apply_rope_in_place(
    data: &mut [f32],
    shape: &[usize],
    head_dim: usize,
    pos: usize,
    inverse: bool,
) {
    apply_rope_theta_in_place(data, shape, head_dim, pos, 10000.0, inverse);
}

/// [`apply_rope_in_place`] with base frequency `theta`.
pub fn apply_rope_theta_in_place(
    data: &mut [f32],
    shape: &[usize],
    head_dim: usize,
    pos: usize,
    theta: f32,
    inverse: bool,
) {
    apply_rope_partial_in_place(data, shape, head_dim, head_dim, pos, theta, inverse);
}

/// [`apply_rope_theta_in_place`] rotating only the first `rotary_dim` values
/// of each head, pairing `(d, d + rotary_dim / 2)` and leaving
/// `[rotary_dim, head_dim)` unchanged.
#[expect(
    clippy::panic,
    reason = "shape precondition of an op that returns no Result"
)]
pub fn apply_rope_partial_in_place(
    data: &mut [f32],
    shape: &[usize],
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
    inverse: bool,
) {
    assert!(
        rotary_dim > 0 && rotary_dim <= head_dim && rotary_dim.is_multiple_of(2),
        "rotary_dim ({rotary_dim}) must be positive, even, and at most head_dim ({head_dim})"
    );
    let (batch, seq_len, hidden) = match shape {
        [batch, seq_len, hidden] => (*batch, *seq_len, *hidden),
        [seq_len, hidden] => (1, *seq_len, *hidden),
        other => panic!("RoPE expects 2D or 3D tensor, got {other:?}"),
    };
    let rotary_half = rotary_dim / 2;
    let num_heads = hidden / head_dim;
    let sign = if inverse { -1.0 } else { 1.0 };

    for batch_idx in 0..batch {
        for token_idx in 0..seq_len {
            let token_pos = (pos + token_idx) as f32;
            let token_base = (batch_idx * seq_len + token_idx) * hidden;
            for head_idx in 0..num_heads {
                let head_base = token_base + head_idx * head_dim;
                for dim_idx in 0..rotary_half {
                    let freq_exp = -2.0 * dim_idx as f32 / rotary_dim as f32;
                    let angle = sign * token_pos * theta.powf(freq_exp);
                    let cos_a = angle.cos();
                    let sin_a = angle.sin();
                    let idx1 = head_base + dim_idx;
                    let idx2 = head_base + dim_idx + rotary_half;
                    let v1 = data[idx1];
                    let v2 = data[idx2];
                    data[idx1] = v1 * cos_a - v2 * sin_a;
                    data[idx2] = v1 * sin_a + v2 * cos_a;
                }
            }
        }
    }
}

/// Backward node of [`Tensor::rope`].
pub struct RoPENode {
    /// Input before rotation.
    pub input: Tensor,
    /// Size of each attention head.
    pub head_dim: usize,
    /// Leading dimensions of each head rotated by RoPE (`head_dim` for full RoPE).
    pub rotary_dim: usize,
    /// Position of the first token.
    pub pos: usize,
    /// RoPE base frequency.
    pub theta: f32,
    /// Inverse frequency of each rotation pair, when it is not derived from
    /// `theta` (scaled RoPE).
    pub inv_freq: Option<RopeFreqs>,
}
impl AutogradNode for RoPENode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        // The gradient of a rotation is the inverse rotation; it is written
        // to a new buffer so the upstream gradient is left untouched.
        let ctx = &self.input.ctx;
        let grad_in = UnifiedTensor::empty(ctx, &self.input.data.shape);
        let dims = (self.head_dim, self.rotary_dim);
        let freqs = (self.theta, self.inv_freq.as_ref());
        engine.rope_freqs_partial_inverse_to(ctx, (grad, &grad_in), dims, self.pos, freqs);
        vec![grad_in]
    }
}

/// Gradients of `y = x * w / sqrt(mean(x^2) + eps)` (per row of `hidden`
/// elements) with respect to `x` and `w`, given the output gradient `g`.
pub fn rms_norm_backward_cpu(
    x: &[f32],
    g: &[f32],
    w: &[f32],
    eps: f32,
    hidden: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut grad_x = vec![0.0f32; x.len()];
    let mut grad_w = vec![0.0f32; w.len()];
    for ((x_row, g_row), gx_row) in x
        .chunks(hidden)
        .zip(g.chunks(hidden))
        .zip(grad_x.chunks_mut(hidden))
    {
        let mean_sq = x_row.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
        let inv_rms = 1.0 / (mean_sq + eps).sqrt();
        let mut dot = 0.0f32;
        for idx in 0..hidden {
            dot += g_row[idx] * w[idx] * x_row[idx];
            grad_w[idx] += g_row[idx] * x_row[idx] * inv_rms;
        }
        for idx in 0..hidden {
            gx_row[idx] =
                g_row[idx] * w[idx] * inv_rms - x_row[idx] * dot * inv_rms.powi(3) / hidden as f32;
        }
    }
    (grad_x, grad_w)
}

/// Backward node of [`Tensor::rms_norm`].
pub struct RMSNormNode {
    /// Normalized input.
    pub input: Tensor,
    /// Per-feature scale.
    pub weight: Tensor,
    /// Epsilon inside the square root.
    pub eps: f32,
}
impl AutogradNode for RMSNormNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone(), self.weight.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.input.ctx;
        let grad_x = UnifiedTensor::empty(ctx, &self.input.data.shape);
        let grad_w = UnifiedTensor::empty(ctx, &self.weight.data.shape);
        // A frozen norm weight's gradient is never read, so its kernel is
        // skipped; `grad_w` only fills the weight's place in the result.
        let wanted = self.weight.requires_grad.then_some(&grad_w);
        engine.rms_norm_backward(
            ctx,
            &self.input.data,
            &self.weight.data,
            grad,
            &grad_x,
            wanted,
            self.eps,
        );
        vec![grad_x, grad_w]
    }
    /// The same gradients as [`backward`](AutogradNode::backward), with the
    /// input gradient added into the input's slot by the norm kernel itself.
    ///
    /// A residual stream's tensor already holds the skip connection's
    /// gradient when its norm runs, so this removes the `add` that would sum
    /// the two. A frozen input has no slot, so that case keeps the default.
    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        if !self.input.requires_grad {
            return false;
        }
        let ctx = &self.input.ctx;
        let grad_w = self
            .weight
            .requires_grad
            .then(|| UnifiedTensor::empty(ctx, &self.weight.data.shape));
        self.input.accumulate_grad_with(engine, |out, ep| {
            engine.rms_norm_backward_beta(
                ctx,
                &self.input.data,
                &self.weight.data,
                grad,
                (out, ep.beta),
                grad_w.as_ref(),
                self.eps,
            );
        });
        if let Some(grad_w) = &grad_w {
            self.weight.accumulate_grad(engine, grad_w);
        }
        true
    }
}

/// Backward node of [`Tensor::layer_norm`].
pub struct LayerNormNode {
    /// Normalized input.
    pub input: Tensor,
    /// Per-feature scale.
    pub weight: Tensor,
    /// Per-feature shift.
    pub bias: Tensor,
    /// Each row's mean and reciprocal standard deviation, `[rows, 2]`, from
    /// the forward pass.
    pub stats: UnifiedTensor,
}
impl AutogradNode for LayerNormNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone(), self.weight.clone(), self.bias.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.input.ctx;
        let grad_x = UnifiedTensor::empty(ctx, &self.input.data.shape);
        // A frozen parameter's gradient is never read, so its sum over rows
        // is skipped; its slot in the result is a one-element placeholder.
        let slot = |t: &Tensor| {
            let shape: &[usize] = if t.requires_grad { &t.data.shape } else { &[1] };
            UnifiedTensor::empty(ctx, shape)
        };
        let (grad_w, grad_b) = (slot(&self.weight), slot(&self.bias));
        engine.layer_norm_backward(
            ctx,
            &self.input.data,
            &self.weight.data,
            grad,
            &self.stats,
            &grad_x,
            self.weight.requires_grad.then_some(&grad_w),
            self.bias.requires_grad.then_some(&grad_b),
        );
        vec![grad_x, grad_w, grad_b]
    }
}

/// Backward node of [`Tensor::select_token`].
pub struct SelectTokenNode {
    /// Logits `[seq, vocab]`.
    pub input: Tensor,
    /// Selected row.
    pub token_index: usize,
    /// Row length.
    pub vocab_size: usize,
}
impl AutogradNode for SelectTokenNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.input.ctx;
        let full_grad = UnifiedTensor::zeros_on_gpu(ctx, &self.input.data.shape);
        let byte_offset = self.token_index * self.vocab_size * std::mem::size_of::<f32>();
        engine.copy_tensor(ctx, grad, &full_grad, byte_offset);
        vec![full_grad]
    }
}

/// Backward node of [`Tensor::embedding`].
pub struct EmbeddingNode {
    /// Table `[vocab, hidden]`.
    pub table: Tensor,
    /// The looked-up id of each output row, in order.
    pub ids: Vec<u32>,
}
impl AutogradNode for EmbeddingNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.table.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn backward(&self, grad: &UnifiedTensor, _engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let hidden = self.table.data.shape[1];
        let output_grad = pollster::block_on(grad.to_vec(&self.table.ctx))
            .expect("GPU device lost during readback");
        let mut table_grad = vec![0.0f32; self.table.data.shape.iter().product()];
        // A repeated id sums the gradients of all its positions; an id outside
        // the table looked up zeros, so it gets nothing.
        for (&id, row_grad) in self.ids.iter().zip(output_grad.chunks_exact(hidden)) {
            let start = id as usize * hidden;
            if let Some(row) = table_grad.get_mut(start..start + hidden) {
                for (sum, g) in row.iter_mut().zip(row_grad) {
                    *sum += g;
                }
            }
        }
        vec![UnifiedTensor::new(
            &self.table.ctx,
            &table_grad,
            &self.table.data.shape,
        )]
    }
}

/// Backward node of [`Tensor::embedding_gpu`].
pub struct GpuEmbeddingNode {
    /// Table `[vocab, hidden]`.
    pub table: Tensor,
    /// The looked-up id of each output row, in order.
    pub ids: Vec<u32>,
}
impl AutogradNode for GpuEmbeddingNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.table.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.table.ctx;
        // The ids are known on the host, so the index of which positions
        // feed which row is built here and the gradient never comes back.
        let (index, slots) =
            ComputeEngine::embedding_scatter_index(&self.ids, self.table.data.shape[0]);
        let index_buf = UnifiedTensor::from_u32(ctx, &index, &[index.len()]);
        let table_grad = UnifiedTensor::empty(ctx, &self.table.data.shape);
        engine.embedding_scatter(ctx, grad, &index_buf, slots, &table_grad);
        vec![table_grad]
    }
}

/// Backward node of [`Tensor::scatter_rows`].
pub struct ScatterRowsNode {
    /// Input `[rows.len(), hidden]`.
    pub input: Tensor,
    /// The output row of each input row, in order.
    pub rows: Vec<u32>,
}
impl AutogradNode for ScatterRowsNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.input.ctx;
        let id_buf = UnifiedTensor::from_u32(ctx, &self.rows, &[self.rows.len()]);
        let input_grad = UnifiedTensor::empty(ctx, &self.input.data.shape);
        engine.embedding_gather(ctx, grad, &id_buf, &input_grad);
        vec![input_grad]
    }
}

/// Backward node of [`Tensor::mse_loss`].
pub struct MSELossNode {
    /// Predictions.
    pub pred: Tensor,
    /// Targets.
    pub target: Tensor,
}
impl AutogradNode for MSELossNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.pred.clone(), self.target.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_in = UnifiedTensor::empty(&self.pred.ctx, &self.pred.data.shape);
        engine.mse_loss_backward(&self.pred.ctx, &self.pred.data, &self.target.data, &grad_in);
        let upstream = pollster::block_on(grad.to_vec(&self.pred.ctx))
            .expect("GPU device lost during readback")
            .first()
            .copied()
            .unwrap_or(1.0);
        if (upstream - 1.0).abs() > f32::EPSILON {
            engine.gradient_scale(&self.pred.ctx, &grad_in, upstream);
        }
        // d/d(target) of 0.5 * (pred - target)^2 is the negated pred gradient.
        let grad_target = UnifiedTensor::empty(&self.target.ctx, &self.target.data.shape);
        engine.copy_tensor(&self.target.ctx, &grad_in, &grad_target, 0);
        engine.gradient_scale(&self.target.ctx, &grad_target, -1.0);
        vec![grad_in, grad_target]
    }
}

/// Cross-entropy loss node for LLM training
/// Forward: `-log(softmax(logits)[target])`
/// Backward: `softmax(logits) - one_hot(target)`
pub struct CrossEntropyLossNode {
    /// Logits `[vocab]`.
    pub logits: Tensor,
    /// Target class.
    pub target_idx: u32,
}
impl AutogradNode for CrossEntropyLossNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.logits.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_logits = UnifiedTensor::empty(&self.logits.ctx, &self.logits.data.shape);
        engine.cross_entropy_backward(
            &self.logits.ctx,
            &self.logits.data,
            self.target_idx,
            &grad_logits,
        );
        let upstream = pollster::block_on(grad.to_vec(&self.logits.ctx))
            .expect("GPU device lost during readback")
            .first()
            .copied()
            .unwrap_or(1.0);
        if (upstream - 1.0).abs() > f32::EPSILON {
            engine.gradient_scale(&self.logits.ctx, &grad_logits, upstream);
        }
        vec![grad_logits]
    }
}

/// Fused SiLU-Gate node for Llama MLP
/// Forward: out = SiLU(up) * gate
/// Reduces memory bandwidth by 2x compared to separate ops
pub struct SiLUGateNode {
    /// Input passed through SiLU.
    pub up: Tensor,
    /// Multiplicative gate.
    pub gate: Tensor,
}
impl AutogradNode for SiLUGateNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.up.clone(), self.gate.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_up = UnifiedTensor::empty(&self.up.ctx, &self.up.data.shape);
        let grad_gate = UnifiedTensor::empty(&self.gate.ctx, &self.gate.data.shape);
        engine.silu_gate_backward(
            &self.up.ctx,
            &self.up.data,
            &self.gate.data,
            grad,
            &grad_up,
            &grad_gate,
        );
        vec![grad_up, grad_gate]
    }
}

/// Backward node of [`Tensor::conv1d`].
pub struct Conv1dNode {
    /// Input `[dim, seq_len]`.
    pub input: Tensor,
    /// Depthwise kernel `[dim, 3]`.
    pub weight: Tensor,
    /// Bias `[dim]`.
    pub bias: Tensor,
}
impl AutogradNode for Conv1dNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone(), self.weight.clone(), self.bias.clone()]
    }
    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let ctx = &self.input.ctx;
        // Zeroed: the kernel leaves input elements past `dim * seq_len` alone.
        let grad_input = UnifiedTensor::zeros(ctx, &self.input.data.shape);
        // Zeroed too: the kernel writes only the rows that the input holds.
        let grad_weight = UnifiedTensor::zeros(ctx, &self.weight.data.shape);
        let grad_bias = UnifiedTensor::zeros(ctx, &self.bias.data.shape);
        engine.conv1d_backward(
            ctx,
            &self.input.data,
            &self.weight.data,
            grad,
            &grad_input,
            &grad_weight,
            &grad_bias,
        );
        vec![grad_input, grad_weight, grad_bias]
    }
}

// --- Gradient Checkpointing ---
// Saves memory by recomputing activations during backward pass instead of storing them.
// Key for training large models on limited memory devices.

/// A forward computation that [`checkpoint`] can replay during backward.
///
/// The computation may capture `Tensor`s (weights, LoRA adapters); the graph
/// is single-threaded, so no `Send`/`Sync` bound is needed.
pub trait CheckpointFn {
    /// Run the forward computation on `inputs`.
    fn forward(&self, inputs: &[Tensor], engine: &ComputeEngine) -> Vec<Tensor>;
}

impl<F> CheckpointFn for F
where
    F: Fn(&[Tensor], &ComputeEngine) -> Vec<Tensor>,
{
    fn forward(&self, inputs: &[Tensor], engine: &ComputeEngine) -> Vec<Tensor> {
        self(inputs, engine)
    }
}

/// Backward node of one output of a checkpointed computation: drops the
/// forward activations and recomputes them when gradients are needed.
pub struct CheckpointedNode {
    /// Inputs of the checkpointed computation.
    pub inputs: Vec<Tensor>,
    /// The computation to replay.
    pub checkpoint_fn: Arc<dyn CheckpointFn>,
    /// Which of the computation's outputs this node produced.
    pub output_index: usize,
}

impl AutogradNode for CheckpointedNode {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.clone()
    }

    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    ///
    /// # Panics
    ///
    /// Panics when the replay does; see [`Tensor::backward`].
    #[expect(
        clippy::panic,
        reason = "documented panic; a pass over the graph calls try_backward"
    )]
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        match self.try_backward(grad, false, engine) {
            Ok(grads) => grads,
            Err(error) => panic!("{error}"),
        }
    }

    fn try_backward(
        &self,
        grad: &UnifiedTensor,
        strict: bool,
        engine: &ComputeEngine,
    ) -> Result<Vec<UnifiedTensor>, BackwardError> {
        // Replay the forward pass from fresh leaves that share the input
        // data, backpropagate through the recomputed graph, and read the
        // gradients that reach the leaves.
        //
        // `grad` may share its buffer with another gradient, so it is only
        // read. The nested backward adds the gradients of captured
        // parameters straight into their own slots, releases the replay's
        // intermediate gradients and activations as it goes, and everything
        // else the replay created is dropped when this function returns. It
        // releases no op recorded before the replay: that is up to the walk
        // this node is part of.
        let leaves: Vec<Tensor> = self
            .inputs
            .iter()
            .map(|t| {
                let data = t.data.as_ref().clone();
                if t.requires_grad {
                    Tensor::new(t.ctx.clone(), data)
                } else {
                    Tensor::frozen(t.ctx.clone(), data)
                }
            })
            .collect();
        let first = graph::next_serial();
        let output = {
            let outputs = self.checkpoint_fn.forward(&leaves, engine);
            // Without its values, which only an op that saved them reads.
            Edge::of(&outputs[self.output_index])
        };
        output.accumulate_grad(engine, grad);
        graph::backward(&output, Some(first), strict, engine)?;
        let grads = leaves
            .iter()
            .map(|leaf| {
                if !leaf.requires_grad {
                    // Never read: backward skips inputs that need no gradient.
                    return UnifiedTensor::empty(&leaf.ctx, &[1]);
                }
                leaf.grad
                    .borrow()
                    .clone()
                    .unwrap_or_else(|| UnifiedTensor::zeros(&leaf.ctx, &leaf.data.shape))
            })
            .collect();
        Ok(grads)
    }
}

/// Gradient checkpointing: run `forward_fn` now but keep only its outputs;
/// the intermediate activations are recomputed during backward, trading
/// compute for memory.
///
/// `forward_fn` has to read the same tensors on every run.
pub fn checkpoint<F>(inputs: Vec<Tensor>, forward_fn: F, engine: &ComputeEngine) -> Vec<Tensor>
where
    F: Fn(&[Tensor], &ComputeEngine) -> Vec<Tensor> + 'static,
{
    let first = graph::next_serial();
    let outputs = forward_fn(&inputs, engine);
    let checkpoint_fn: Arc<dyn CheckpointFn> = Arc::new(forward_fn);
    outputs
        .into_iter()
        .enumerate()
        .map(|(output_index, output)| {
            let can_replay = graph::keep_captured(&output, &inputs, first);
            let node = Arc::new(CheckpointedNode {
                inputs: inputs.clone(),
                checkpoint_fn: checkpoint_fn.clone(),
                output_index,
            });
            // The output's own graph is dropped here; only its data is kept.
            let data = output.data.as_ref().clone();
            let output = Tensor::with_creator(output.ctx.clone(), data, node);
            if let (false, Some(op)) = (can_replay, output.op()) {
                // So that a pass over it is an error before it adds a gradient.
                op.release();
            }
            output
        })
        .collect()
}

/// [`checkpoint`] for a single-input, single-output function.
///
/// For a computation that captures weights, use [`checkpoint_with_params`].
#[expect(
    clippy::expect_used,
    reason = "the wrapper closure always returns exactly one tensor"
)]
pub fn checkpoint_single<F>(input: Tensor, forward_fn: F, engine: &ComputeEngine) -> Tensor
where
    F: Fn(&Tensor, &ComputeEngine) -> Tensor + 'static,
{
    let wrapper = move |inputs: &[Tensor], eng: &ComputeEngine| -> Vec<Tensor> {
        vec![forward_fn(&inputs[0], eng)]
    };
    checkpoint(vec![input], wrapper, engine)
        .pop()
        .expect("checkpointed function returned one output")
}

/// [`checkpoint`] for a computation that also reads tensors it captures
/// (weights, LoRA adapters) rather than receiving them as `inputs`.
///
/// Captured tensors that require a gradient receive it during backward,
/// when the computation is replayed: once per backward pass through the
/// output, added to whatever their gradient slots already hold. The outer
/// graph cannot see them, so the outputs are marked as requiring a gradient
/// whenever any of `params` does; otherwise a computation whose `inputs` are
/// all frozen (the first decoder block reads the frozen embedding output)
/// would be skipped by backward. Pass every captured tensor that may require
/// a gradient in `params`.
///
/// The replay costs a second run of `forward_fn` during backward.
///
/// Checkpointing each decoder block keeps one activation per block:
/// ```text
/// let block = layer.clone(); // shares weights and gradient slots
/// let params = block.params();
/// let out = checkpoint_with_params(vec![x], &params, move |i, e| {
///     vec![block.forward(e, &i[0], 0, None, None)]
/// }, engine);
/// ```
pub fn checkpoint_with_params<F>(
    inputs: Vec<Tensor>,
    params: &[Tensor],
    forward_fn: F,
    engine: &ComputeEngine,
) -> Vec<Tensor>
where
    F: Fn(&[Tensor], &ComputeEngine) -> Vec<Tensor> + 'static,
{
    let params_need_grad = params.iter().any(|p| p.requires_grad);
    let mut outputs = checkpoint(inputs, forward_fn, engine);
    if params_need_grad {
        for output in &mut outputs {
            output.requires_grad = true;
        }
    }
    outputs
}

impl Tensor {
    /// Reshape (same element count); the gradient is reshaped back.
    pub fn reshape(input: &Tensor, new_shape: &[usize]) -> Tensor {
        let out_data = input.data.reshaped(new_shape);
        let node = Arc::new(ReshapeNode {
            input: input.without_values(),
            original_shape: input.data.shape.clone(),
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }

    /// Flatten `[batch, seq, hidden]` to `[batch * seq, hidden]` (2-D inputs pass through).
    #[expect(
        clippy::panic,
        reason = "shape precondition of an op that returns Tensor"
    )]
    pub fn reshape_2d(input: &Tensor) -> Tensor {
        match input.data.shape.as_slice() {
            [_, _] => input.clone(),
            [batch, seq, hidden] => Tensor::reshape(input, &[*batch * *seq, *hidden]),
            shape => panic!("reshape_2d expects 2D or 3D tensor, got {shape:?}"),
        }
    }

    /// Reshape `[batch * seq, hidden]` back to `[batch, seq, hidden]`.
    #[expect(
        clippy::expect_used,
        reason = "shape precondition: input has at least one dimension"
    )]
    pub fn unflatten_last(input: &Tensor, batch: usize, seq: usize) -> Tensor {
        let hidden = *input
            .data
            .shape
            .last()
            .expect("unflatten_last requires a non-empty shape");
        Tensor::reshape(input, &[batch, seq, hidden])
    }

    /// Matrix product of `[M, K]` and `[K, N]`.
    ///
    /// `b` may be stored as f16 ([`UnifiedTensor::from_f32_as_f16`]) when it
    /// does not require a gradient, as for frozen base weights; the product
    /// is still computed in f32. `b` may also be 4-bit
    /// ([`UnifiedTensor::from_f32_as_q4`]) under the same condition; the
    /// input gradient then reads the same 4-bit tensor. An 8-bit `b`
    /// ([`UnifiedTensor::from_f32_as_q8`]) works the same way: forward reads
    /// it as `a @ b` and the input gradient reads the same tensor as `dY @ bᵀ`.
    ///
    /// # Panics
    ///
    /// If `b` is f16, 4-bit or 8-bit and requires a gradient: such weights
    /// are never trainable.
    pub fn matmul(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_shape = vec![a.data.shape[0], b.data.shape[1]];
        let out_data = UnifiedTensor::empty(&a.ctx, &out_shape);
        match b.data.dtype {
            DType::FP16 => {
                assert!(
                    !b.requires_grad,
                    "matmul: an f16 right operand must not require a gradient"
                );
                engine.matmul_f16b(&a.ctx, &a.data, &b.data, &out_data);
            }
            DType::Q4 => {
                assert!(
                    !b.requires_grad,
                    "matmul: a 4-bit right operand must not require a gradient"
                );
                engine.matmul_q4b(&a.ctx, &a.data, &b.data, &out_data);
            }
            DType::Q8 => {
                assert!(
                    !b.requires_grad,
                    "matmul: an 8-bit right operand must not require a gradient"
                );
                engine.matmul_q8b(&a.ctx, &a.data, &b.data, &out_data);
            }
            DType::FP32 => engine.matmul(&a.ctx, &a.data, &b.data, &out_data),
        }
        let node = Arc::new(MatMulNode {
            a: a.saved_for(b),
            b: b.clone(),
        });
        Tensor::from_op(a.ctx.clone(), out_data, node)
    }
    /// Matrix product of `[M, K]` and the transpose of `[N, K]`: `[M, N]`,
    /// with `b` read in the order it is stored.
    ///
    /// A tied `lm_head` uses this to read the embedding table `[vocab,
    /// hidden]` directly, so the model keeps one copy of it. An f16 `b` is
    /// widened inside the kernel and must not require a gradient; the
    /// products and sums are f32. The input gradient is `grad @ b` and, for
    /// an f32 `b` that requires one, the weight gradient is `grad^T @ a`.
    ///
    /// # Panics
    ///
    /// If `b` is f16 and requires a gradient, or is 4-bit or 8-bit: the
    /// transposed read exists for f32 and f16 only.
    #[expect(
        clippy::panic,
        reason = "documented precondition of an op that returns Tensor"
    )]
    pub fn matmul_bt(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_shape = vec![a.data.shape[0], b.data.shape[0]];
        let out_data = UnifiedTensor::empty(&a.ctx, &out_shape);
        match b.data.dtype {
            DType::FP16 => {
                assert!(
                    !b.requires_grad,
                    "matmul_bt: an f16 right operand must not require a gradient"
                );
                engine.matmul_bt_f16b(&a.ctx, &a.data, &b.data, &out_data);
            }
            DType::FP32 => engine.matmul_bt(&a.ctx, &a.data, &b.data, &out_data),
            DType::Q4 | DType::Q8 => {
                panic!("matmul_bt: a 4-bit or 8-bit right operand is not supported")
            }
        }
        let node = Arc::new(MatMulBtNode {
            a: a.saved_for(b),
            b: b.clone(),
        });
        Tensor::from_op(a.ctx.clone(), out_data, node)
    }
    /// Matrix product of `[M, K]` and `[K, N]` that reads the f16 copy `half`
    /// of the f32 master weight `w`, and sends the weight gradient to `w`.
    ///
    /// The products and sums are f32, as in [`matmul`](Self::matmul) with an
    /// f16 right operand. Only the values of the weight are rounded to f16,
    /// in forward and in the input gradient; the weight gradient is an f32
    /// product of the f32 input and the output gradient.
    ///
    /// # Panics
    ///
    /// If `half` is not f16 or does not have the shape of `w`.
    pub fn matmul_half(
        a: &Tensor,
        w: &Tensor,
        half: &UnifiedTensor,
        engine: &ComputeEngine,
    ) -> Tensor {
        assert_eq!(
            half.shape, w.data.shape,
            "matmul_half: the f16 copy must have the shape of the weight"
        );
        let out_shape = vec![a.data.shape[0], w.data.shape[1]];
        let out_data = UnifiedTensor::empty(&a.ctx, &out_shape);
        engine.matmul_f16b(&a.ctx, &a.data, half, &out_data);
        let node = Arc::new(MatMulHalfNode {
            x: a.saved_for(w),
            w: w.clone(),
            half: half.clone(),
        });
        Tensor::from_op(a.ctx.clone(), out_data, node)
    }
    /// `x @ w + scale * (x @ a) @ b`: a linear layer with a low-rank adapter,
    /// in three matmuls. `x` is `[M, K]`, `w` `[K, N]` (f32, f16, 4-bit or 8-bit),
    /// and the adapter's `a` `[K, R]` and `b` `[R, N]` are f32.
    ///
    /// The values are those of [`matmul`](Self::matmul), [`scale`](Self::scale)
    /// and [`add`](Self::add) applied in that order: the scale is applied to
    /// the rounded `x @ a`, and the adapter's product is added to the rounded
    /// base product. Backward adds into the gradients in the same order. The
    /// gradients of `a` and `b` are sums over the rows that run in tiles with
    /// the tile sums added in a fixed order (the grouped LoRA kernels): the
    /// same bits on every run, and equal to the separate matmuls up to the
    /// rounding of the sum.
    pub fn lora_matmul(
        x: &Tensor,
        w: &Tensor,
        (a, b): (&Tensor, &Tensor),
        scale: f32,
        engine: &ComputeEngine,
    ) -> Tensor {
        let ctx = &x.ctx;
        let rows = x.data.shape[0];
        let out = UnifiedTensor::empty(ctx, &[rows, w.data.shape[1]]);
        engine.matmul_into(ctx, &x.data, &w.data, &out, Epilogue::STORE);
        let xa = UnifiedTensor::empty(ctx, &[rows, a.data.shape[1]]);
        engine.matmul_into(ctx, &x.data, &a.data, &xa, Epilogue::scaled(scale));
        engine.matmul_into(ctx, &xa, &b.data, &out, Epilogue::ACCUMULATE);
        let node = Arc::new(LoraMatMulNode {
            x: x.clone(),
            w: w.clone(),
            a: a.clone(),
            b: b.clone(),
            xa,
            scale,
        });
        Tensor::from_op(ctx.clone(), out, node)
    }
    /// Element-wise sum of equally shaped tensors.
    pub fn add(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&a.ctx, &a.data.shape);
        engine.add(&a.ctx, &a.data, &b.data, &out_data);
        let node = Arc::new(AddNode {
            a: a.without_values(),
            b: b.without_values(),
        });
        Tensor::from_op(a.ctx.clone(), out_data, node)
    }
    /// Element-wise product of equally shaped tensors.
    pub fn mul(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&a.ctx, &a.data.shape);
        engine.mul(&a.ctx, &a.data, &b.data, &out_data);
        let node = Arc::new(MulNode {
            a: a.clone(),
            b: b.clone(),
        });
        Tensor::from_op(a.ctx.clone(), out_data, node)
    }
    /// Element-wise product with a constant that gets no gradient.
    pub fn scale(input: &Tensor, factor: f32, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.copy_tensor(&input.ctx, &input.data, &out_data, 0);
        engine.gradient_scale(&input.ctx, &out_data, factor);
        let node = Arc::new(ScaleNode {
            input: input.without_values(),
            factor,
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }
    /// Element-wise difference of equally shaped tensors.
    pub fn sub(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&a.ctx, &a.data.shape);
        engine.sub(&a.ctx, &a.data, &b.data, &out_data);
        let node = Arc::new(SubNode {
            a: a.without_values(),
            b: b.without_values(),
        });
        Tensor::from_op(a.ctx.clone(), out_data, node)
    }
    /// SiLU activation `x * sigmoid(x)`.
    pub fn silu(input: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.silu(&input.ctx, &input.data, &out_data);
        let node = Arc::new(SiLUNode {
            input: input.clone(),
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }
    /// Squared-error loss `0.5 * sum((pred - target)^2)`, shape `[1]`.
    ///
    /// Its gradient is `pred - target` (the backward kernel's output).
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    pub fn mse_loss(pred: &Tensor, target: &Tensor, engine: &ComputeEngine) -> Tensor {
        // The kernel writes 0.5 * (p - t)^2 per element; sum on the host.
        let per_element = UnifiedTensor::empty(&pred.ctx, &pred.data.shape);
        engine.mse_loss(&pred.ctx, &pred.data, &target.data, &per_element);
        let total: f32 = pollster::block_on(per_element.to_vec(&pred.ctx))
            .expect("GPU device lost during readback")
            .iter()
            .sum();
        let out_data = UnifiedTensor::new(&pred.ctx, &[total], &[1]);
        let node = Arc::new(MSELossNode {
            pred: pred.clone(),
            target: target.clone(),
        });
        Tensor::from_op(pred.ctx.clone(), out_data, node)
    }

    /// ReLU activation `max(0, x)`.
    pub fn relu(input: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.relu(&input.ctx, &input.data, &out_data);
        let node = Arc::new(ReluNode {
            input: input.clone(),
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }

    /// GELU in the tanh form, `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`
    /// (GPT-2 `gelu_new`, BLOOM, Gemma).
    pub fn gelu_tanh(input: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.gelu_tanh(&input.ctx, &input.data, &out_data);
        let node = Arc::new(GeluTanhNode {
            input: input.clone(),
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }

    /// GELU in the exact form, `x * Phi(x)` with `Phi` the standard normal
    /// CDF (GPT-NeoX); the kernel approximates `erf` to 1.5e-7.
    pub fn gelu_erf(input: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.gelu_erf(&input.ctx, &input.data, &out_data);
        let node = Arc::new(GeluErfNode {
            input: input.clone(),
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }

    /// Softmax over the last dimension.
    pub fn softmax(input: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.softmax(&input.ctx, &input.data, &out_data);
        let out_tensor = Tensor::new(input.ctx.clone(), out_data);
        let node = Arc::new(SoftmaxNode {
            input: input.clone(),
            output: out_tensor.clone(),
        });
        Tensor::from_op(input.ctx.clone(), out_tensor.data.as_ref().clone(), node)
    }

    /// Rotary position embedding for tokens at positions `pos..pos + seq`
    /// (`[batch, seq, hidden]` or `[seq, hidden]`).
    pub fn rope(input: &Tensor, head_dim: usize, pos: usize, engine: &ComputeEngine) -> Tensor {
        Tensor::rope_theta(input, head_dim, pos, 10000.0, engine)
    }

    /// [`rope`](Tensor::rope) with base frequency `theta`.
    pub fn rope_theta(
        input: &Tensor,
        head_dim: usize,
        pos: usize,
        theta: f32,
        engine: &ComputeEngine,
    ) -> Tensor {
        Tensor::rope_freqs(input, head_dim, pos, (theta, None), engine)
    }

    /// [`rope_theta`](Tensor::rope_theta) with the inverse frequency of each
    /// rotation pair taken from `inv_freq` (`head_dim / 2` of them), as scaled
    /// RoPE needs; `None` derives them from `theta`.
    pub fn rope_freqs(
        input: &Tensor,
        head_dim: usize,
        pos: usize,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
        engine: &ComputeEngine,
    ) -> Tensor {
        Tensor::rope_freqs_partial(input, (head_dim, head_dim), pos, (theta, inv_freq), engine)
    }

    /// [`rope_freqs`](Tensor::rope_freqs) rotating only the first `rotary_dim`
    /// elements of each head, pairing `(d, d + rotary_dim / 2)` and passing
    /// `[rotary_dim, head_dim)` through unchanged. When `inv_freq` is `Some`,
    /// it holds `rotary_dim / 2` entries.
    pub fn rope_freqs_partial(
        input: &Tensor,
        (head_dim, rotary_dim): (usize, usize),
        pos: usize,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
        engine: &ComputeEngine,
    ) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        let io = (input.data.as_ref(), &out_data);
        engine.rope_freqs_partial_to(
            &input.ctx,
            io,
            (head_dim, rotary_dim),
            pos,
            (theta, inv_freq),
        );
        let node = Arc::new(RoPENode {
            input: input.without_values(),
            head_dim,
            rotary_dim,
            pos,
            theta,
            inv_freq: inv_freq.cloned(),
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }

    /// RMS normalization over the last dimension, scaled by `weight`.
    pub fn rms_norm(input: &Tensor, weight: &Tensor, eps: f32, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.rms_norm_eps(&input.ctx, &input.data, &weight.data, &out_data, eps);
        let node = Arc::new(RMSNormNode {
            input: input.clone(),
            weight: weight.clone(),
            eps,
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }

    /// A residual add followed by an RMS normalization, in one kernel:
    /// returns `(h, normed)` with `h = a + b` and
    /// `normed = rms_norm(h, weight, eps)`.
    ///
    /// The graph is the one [`Tensor::add`] and [`Tensor::rms_norm`] build
    /// (`h` has an [`AddNode`], `normed` an [`RMSNormNode`] on `h`), and both
    /// values have the bits those two ops give, so backward is unchanged.
    /// Only the dispatch count differs: one for the two ops.
    ///
    /// `a` and `b` must have one shape and be f32, and `weight` the length of
    /// the last dimension; when they do not, [`Tensor::add`] and
    /// [`Tensor::rms_norm`] run one after the other, with what they ask of
    /// their inputs.
    pub fn add_rms_norm(
        a: &Tensor,
        b: &Tensor,
        weight: &Tensor,
        eps: f32,
        engine: &ComputeEngine,
    ) -> (Tensor, Tensor) {
        let size = a.data.shape.last().copied().unwrap_or(0);
        let fits = a.data.shape == b.data.shape
            && size > 0
            && weight.data.shape.iter().product::<usize>() == size
            && [&a.data, &b.data, &weight.data]
                .iter()
                .all(|t| t.dtype == DType::FP32);
        if !fits {
            let h = Tensor::add(a, b, engine);
            let normed = Tensor::rms_norm(&h, weight, eps, engine);
            return (h, normed);
        }
        let sum = UnifiedTensor::empty(&a.ctx, &a.data.shape);
        let out = UnifiedTensor::empty(&a.ctx, &a.data.shape);
        engine.add_rms_norm(&a.ctx, &a.data, &b.data, &weight.data, &sum, &out, eps);
        let h = Tensor::from_op(
            a.ctx.clone(),
            sum,
            Arc::new(AddNode {
                a: a.without_values(),
                b: b.without_values(),
            }),
        );
        let normed = Tensor::from_op(
            a.ctx.clone(),
            out,
            Arc::new(RMSNormNode {
                input: h.clone(),
                weight: weight.clone(),
                eps,
            }),
        );
        (h, normed)
    }

    /// Layer normalization over the last dimension:
    /// `(x - mean) / sqrt(var + eps) * weight + bias`.
    ///
    /// `weight` and `bias` have the length of the last dimension. A frozen
    /// `weight` or `bias` gets no gradient.
    ///
    /// # Errors
    ///
    /// Returns a [`LayerNormError`] when `weight` or `bias` does not have as
    /// many elements as the last dimension of `input`.
    pub fn layer_norm(
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
        engine: &ComputeEngine,
    ) -> Result<Tensor, LayerNormError> {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        let size = input.data.shape.last().copied().unwrap_or(1).max(1);
        let rows = input.data.shape.iter().product::<usize>() / size;
        let stats = UnifiedTensor::empty(&input.ctx, &[rows, 2]);
        engine.layer_norm(
            &input.ctx,
            &input.data,
            &weight.data,
            &bias.data,
            &out_data,
            &stats,
            eps,
        )?;
        let node = Arc::new(LayerNormNode {
            input: input.clone(),
            weight: weight.clone(),
            bias: bias.clone(),
            stats,
        });
        Ok(Tensor::from_op(input.ctx.clone(), out_data, node))
    }

    /// Rows of `table` `[vocab, hidden]` for equally long `rows` of ids, as
    /// `[rows, seq, hidden]`, gathered on the host from `table_host`, the
    /// table's values; an id outside the table gives a row of zeros.
    ///
    /// The output records an [`EmbeddingNode`] only when `table` requires a
    /// gradient; otherwise it is a frozen constant.
    pub fn embedding(table: &Tensor, table_host: &[f32], rows: &[&[u32]]) -> Tensor {
        let hidden = table.data.shape[1];
        let seq_len = rows.first().map_or(0, |r| r.len());
        let mut gathered = Vec::with_capacity(rows.len() * seq_len * hidden);
        for &id in rows.iter().flat_map(|r| r.iter()) {
            let start = id as usize * hidden;
            match table_host.get(start..start + hidden) {
                Some(row) => gathered.extend_from_slice(row),
                None => gathered.extend(std::iter::repeat_n(0.0, hidden)),
            }
        }
        let out_data = UnifiedTensor::new(&table.ctx, &gathered, &[rows.len(), seq_len, hidden]);
        if !table.requires_grad {
            return Tensor::frozen(table.ctx.clone(), out_data);
        }
        let node = Arc::new(EmbeddingNode {
            table: table.clone(),
            ids: rows.iter().flat_map(|r| r.iter().copied()).collect(),
        });
        Tensor::from_op(table.ctx.clone(), out_data, node)
    }

    /// [`embedding`](Self::embedding) gathered on the GPU from `table`
    /// itself, for a table that trains: it needs no host copy, so no lookup
    /// waits for the GPU to read the table back, and the gradient is summed
    /// on the GPU too. Same values as [`embedding`](Self::embedding); a table
    /// that is not `f32` (an f16 one is widened) or an empty lookup takes the
    /// host path.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    pub fn embedding_gpu(table: &Tensor, rows: &[&[u32]], engine: &ComputeEngine) -> Tensor {
        let ids: Vec<u32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        let seq_len = rows.first().map_or(0, |r| r.len());
        let (vocab, hidden) = (table.data.shape[0], table.data.shape[1]);
        if table.data.dtype != DType::FP32 || ids.is_empty() || vocab * hidden == 0 {
            let host = pollster::block_on(table.data.to_vec_widened(&table.ctx))
                .expect("GPU device lost during readback");
            return Self::embedding(table, &host, rows);
        }
        let ctx = &table.ctx;
        let id_buf = UnifiedTensor::from_u32(ctx, &ids, &[ids.len()]);
        let out_data = UnifiedTensor::empty(ctx, &[rows.len(), seq_len, hidden]);
        engine.embedding_gather(ctx, &table.data, &id_buf, &out_data);
        if !table.requires_grad {
            return Tensor::frozen(ctx.clone(), out_data);
        }
        let node = Arc::new(GpuEmbeddingNode {
            table: table.clone(),
            ids,
        });
        Tensor::from_op(ctx.clone(), out_data, node)
    }

    /// The rows `rows` of `input` (`[.., hidden]`, its leading dimensions
    /// flattened) as `[rows.len(), hidden]`, gathered on the GPU. The
    /// gradient puts each output row's gradient back at its source row and
    /// leaves every other row at zero, so a loss on the gathered rows trains
    /// the model as the same loss with zero gradient on the other rows would.
    /// A row index past the end gives zeros and no gradient. `None` for an
    /// input that is not `f32` or an empty `rows`.
    pub fn gather_rows(input: &Tensor, rows: &[u32], engine: &ComputeEngine) -> Option<Tensor> {
        let hidden = *input.data.shape.last()?;
        let flat = input.data.shape.iter().product::<usize>() / hidden.max(1);
        if input.data.dtype != DType::FP32 || rows.is_empty() || flat * hidden == 0 {
            return None;
        }
        let table = Tensor::reshape(input, &[flat, hidden]);
        let ctx = &table.ctx;
        let id_buf = UnifiedTensor::from_u32(ctx, rows, &[rows.len()]);
        let out_data = UnifiedTensor::empty(ctx, &[rows.len(), hidden]);
        engine.embedding_gather(ctx, &table.data, &id_buf, &out_data);
        let node = Arc::new(GpuEmbeddingNode {
            table: table.clone(),
            ids: rows.to_vec(),
        });
        Some(Tensor::from_op(ctx.clone(), out_data, node))
    }

    /// `input` (`[rows.len(), hidden]`) written to the rows `rows` of a
    /// `[total, hidden]` tensor whose other rows are zero, on the GPU: the
    /// inverse of [`gather_rows`](Self::gather_rows) for distinct indices
    /// below `total`. Input rows sent to the same index add up, and an index
    /// past the end drops its row. The gradient of an input row is the
    /// gradient of the row it went to. `None` for an input that is not `f32`
    /// or not `[rows.len(), hidden]`, or an empty `rows`.
    pub fn scatter_rows(
        input: &Tensor,
        rows: &[u32],
        total: usize,
        engine: &ComputeEngine,
    ) -> Option<Tensor> {
        let [n, hidden] = input.data.shape[..] else {
            return None;
        };
        if input.data.dtype != DType::FP32 || rows.is_empty() || n != rows.len() || hidden == 0 {
            return None;
        }
        let ctx = &input.ctx;
        let (index, slots) = ComputeEngine::embedding_scatter_index(rows, total);
        let index_buf = UnifiedTensor::from_u32(ctx, &index, &[index.len()]);
        let out_data = UnifiedTensor::empty(ctx, &[total, hidden]);
        engine.embedding_scatter(ctx, &input.data, &index_buf, slots, &out_data);
        let node = Arc::new(ScatterRowsNode {
            input: input.clone(),
            rows: rows.to_vec(),
        });
        Some(Tensor::from_op(ctx.clone(), out_data, node))
    }

    /// Row `token_index` of `[seq, vocab]` logits, copied directly on the GPU.
    #[expect(
        clippy::expect_used,
        reason = "shape precondition: input has at least one dimension"
    )]
    pub fn select_token(input: &Tensor, token_index: usize) -> Tensor {
        let vocab_size = *input
            .data
            .shape
            .last()
            .expect("select_token requires a non-empty tensor");
        let total: usize = input.data.shape.iter().product();
        let start = token_index * vocab_size;
        assert!(
            start + vocab_size <= total,
            "select_token: token_index {token_index} out of range for shape {:?}",
            input.data.shape
        );
        let ctx = &input.ctx;
        let out_data = UnifiedTensor::empty(ctx, &[vocab_size]);
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        ctx.copy_buffer_range(
            input.data.buffer(),
            start as u64 * f32_bytes,
            out_data.buffer(),
            0,
            vocab_size as u64 * f32_bytes,
        );
        let node = Arc::new(SelectTokenNode {
            input: input.clone(),
            token_index,
            vocab_size,
        });
        Tensor::from_op(ctx.clone(), out_data, node)
    }

    /// Cross-entropy loss for language model training
    /// Computes `-log(softmax(logits)[target])`
    pub fn cross_entropy_loss(logits: &Tensor, target: u32, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&logits.ctx, &[1]);
        engine.cross_entropy_loss(&logits.ctx, &logits.data, target, &out_data);
        let node = Arc::new(CrossEntropyLossNode {
            logits: logits.clone(),
            target_idx: target,
        });
        Tensor::from_op(logits.ctx.clone(), out_data, node)
    }

    /// Fused SiLU-Gate: out = SiLU(up) * gate
    /// Used in Llama MLP, reduces memory bandwidth by 2x
    pub fn silu_gate_fused(up: &Tensor, gate: &Tensor, engine: &ComputeEngine) -> Tensor {
        let out_data = UnifiedTensor::empty(&up.ctx, &up.data.shape);
        engine.silu_gate_fused(&up.ctx, &up.data, &gate.data, &out_data);
        let node = Arc::new(SiLUGateNode {
            up: up.clone(),
            gate: gate.clone(),
        });
        Tensor::from_op(up.ctx.clone(), out_data, node)
    }

    /// Depthwise 1-D convolution with kernel size 3 and padding 1 (see
    /// [`ComputeEngine::conv1d`]): `input` `[dim, seq_len]`, `weight`
    /// `[dim, 3]`, `bias` `[dim]`.
    pub fn conv1d(
        input: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        engine: &ComputeEngine,
    ) -> Tensor {
        let out_data = UnifiedTensor::empty(&input.ctx, &input.data.shape);
        engine.conv1d(&input.ctx, &input.data, &weight.data, &bias.data, &out_data);
        let node = Arc::new(Conv1dNode {
            input: input.clone(),
            weight: weight.clone(),
            bias: bias.clone(),
        });
        Tensor::from_op(input.ctx.clone(), out_data, node)
    }

    /// Flash Attention V2 (fused) over `[batch, seq, heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        causal: bool,
        dropout_prob: f32,
        seed: u64,
        engine: &ComputeEngine,
    ) -> Tensor {
        Self::flash_attention_windowed(q, k, v, mask, (causal, 0), dropout_prob, seed, engine)
    }

    /// [`flash_attention`](Self::flash_attention) with a sliding window:
    /// `(causal, window)` where each query sees the last `window` positions,
    /// itself included (0 means all of them). The backward pass applies the
    /// same window.
    #[expect(
        clippy::too_many_arguments,
        reason = "the window is one more input of the fused attention call"
    )]
    pub fn flash_attention_windowed(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        (causal, window): (bool, u32),
        dropout_prob: f32,
        seed: u64,
        engine: &ComputeEngine,
    ) -> Tensor {
        Self::flash_attention_windowed_scaled(
            q,
            k,
            v,
            mask,
            (causal, window, None),
            dropout_prob,
            seed,
            engine,
        )
    }

    /// [`flash_attention_windowed`](Self::flash_attention_windowed) with an
    /// optional attention score `scale` (`None` keeps `1 / sqrt(head_dim)`).
    #[expect(
        clippy::too_many_arguments,
        reason = "the window and scale are extra inputs of the fused attention call"
    )]
    pub fn flash_attention_windowed_scaled(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        (causal, window, scale): (bool, u32, Option<f32>),
        dropout_prob: f32,
        seed: u64,
        engine: &ComputeEngine,
    ) -> Tensor {
        // Output shape same as Query
        let out_data = UnifiedTensor::empty(&q.ctx, &q.data.shape);
        let mask_data = mask.map(|m| &*m.data);
        let opts = AttentionOptions {
            causal,
            window,
            dropout_prob,
            seed,
            scale,
            ..Default::default()
        };

        // Backward reads the output and each query row's log-sum-exp
        // instead of running the forward again. Without a graph to record
        // into, nothing is kept.
        let stats = if GRAD_ENABLED.with(Cell::get) {
            let head_dim = q.data.shape.last().copied().unwrap_or(1).max(1);
            let rows = q.data.shape.iter().product::<usize>() / head_dim;
            let stats = UnifiedTensor::empty(&q.ctx, &[rows, 2]);
            engine.flash_attention_v2_with_stats(
                &q.ctx, &q.data, &k.data, &v.data, &out_data, &stats, &opts, mask_data,
            );
            Some(stats)
        } else {
            engine.flash_attention_v2_with(
                &q.ctx, &q.data, &k.data, &v.data, &out_data, &opts, mask_data,
            );
            None
        };

        let node = Arc::new(FlashAttentionNode {
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            mask: mask.cloned(),
            causal,
            window,
            scale,
            dropout_prob,
            seed,
            out: out_data.clone(),
            stats,
        });

        Tensor::from_op(q.ctx.clone(), out_data, node)
    }
}

/// Backward node of [`Tensor::flash_attention`].
pub struct FlashAttentionNode {
    /// Queries.
    pub q: Tensor,
    /// Keys.
    pub k: Tensor,
    /// Values.
    pub v: Tensor,
    /// Optional additive mask.
    pub mask: Option<Tensor>,
    /// Whether future positions are masked.
    pub causal: bool,
    /// Sliding-window size in tokens; 0 means unlimited.
    pub window: u32,
    /// Attention score scale; `None` uses `1 / sqrt(head_dim)`.
    pub scale: Option<f32>,
    /// Attention dropout probability.
    pub dropout_prob: f32,
    /// Dropout RNG seed.
    pub seed: u64,
    /// The forward output, shared with the tensor this node created.
    pub out: UnifiedTensor,
    /// Per query row `[scratch, log-sum-exp]` from the forward pass (see
    /// [`ComputeEngine::flash_attention_v2_with_stats`]); `None` when the
    /// forward ran without recording, so backward recomputes the
    /// log-sum-exp.
    pub stats: Option<UnifiedTensor>,
}

impl AutogradNode for FlashAttentionNode {
    fn inputs(&self) -> Vec<Tensor> {
        let mut inputs = vec![self.q.clone(), self.k.clone(), self.v.clone()];
        if let Some(m) = &self.mask {
            inputs.push(m.clone());
        }
        inputs
    }

    /// Gradients for each of [`inputs`](AutogradNode::inputs), in order.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let grad_q = UnifiedTensor::empty(&self.q.ctx, &self.q.data.shape);
        let grad_k = UnifiedTensor::empty(&self.k.ctx, &self.k.data.shape);
        let grad_v = UnifiedTensor::empty(&self.v.ctx, &self.v.data.shape);

        let mask_data = self.mask.as_ref().map(|m| &*m.data);
        let opts = AttentionOptions {
            causal: self.causal,
            window: self.window,
            dropout_prob: self.dropout_prob,
            seed: self.seed,
            scale: self.scale,
            ..Default::default()
        };
        let (q, k, v) = (&self.q.data, &self.k.data, &self.v.data);
        match &self.stats {
            Some(stats) => engine.flash_attention_v2_backward_with_stats(
                &self.q.ctx,
                q,
                k,
                v,
                &self.out,
                grad,
                &grad_q,
                &grad_k,
                &grad_v,
                stats,
                &opts,
                mask_data,
            ),
            None => engine.flash_attention_v2_backward_with(
                &self.q.ctx,
                q,
                k,
                v,
                &self.out,
                grad,
                &grad_q,
                &grad_k,
                &grad_v,
                &opts,
                mask_data,
            ),
        }

        let mut grads = vec![grad_q, grad_k, grad_v];
        if let Some(m) = &self.mask {
            // Mask gradient is usually not needed (if mask is constant/padding)
            // But if mask is learned (e.g. bias), we need it.
            // Current kernel doesn't support mask grad. Return zeros.
            grads.push(UnifiedTensor::zeros(&m.ctx, &m.data.shape));
        }
        grads
    }
}

/// An optimizer that updates parameters from their accumulated gradients.
pub trait Optimizer: Send + Sync {
    /// Update `params` from their gradients.
    fn step(&mut self, params: &[Tensor]);
    /// Like [`step`](Optimizer::step), but an optimizer that cannot update
    /// some parameter says so instead of reading it wrongly. The default
    /// calls `step`.
    ///
    /// # Errors
    /// When a parameter that holds a gradient has a type the optimizer
    /// cannot update.
    fn try_step(&mut self, params: &[Tensor]) -> Result<(), String> {
        self.step(params);
        Ok(())
    }
    /// Clear the gradients of `params`.
    fn zero_grad(&mut self, params: &[Tensor]);
    /// Whether [`step_flat`](Optimizer::step_flat) works for this optimizer.
    fn supports_flat_step(&self) -> bool {
        false
    }
    /// Update `params` from `grads`, their gradients packed into one buffer
    /// in the order of the parameters that hold a gradient. The step reads
    /// `grads`, not the gradients the parameters hold. The default says the
    /// optimizer has no flat step.
    fn step_flat(&mut self, _params: &[Tensor], _grads: &FlatGrads) -> Result<(), String> {
        Err("this optimizer has no flat step".to_string())
    }
    /// Whether every gradient this optimizer reads goes into one of its AdamW
    /// updates, so that a caller may run the step inside
    /// [`with_fused_adamw`](ferrotensor_backend::with_fused_adamw) and leave
    /// unscaling and clipping to that kernel. The default says no: the caller
    /// unscales and clips the gradients before the step. A wrapper that reads
    /// or changes `param.grad` must keep the default.
    fn supports_fused_step(&self) -> bool {
        false
    }
    /// Set the learning rate used by the next [`step`](Optimizer::step)
    /// (for schedules). The default ignores it.
    fn set_lr(&mut self, _lr: f32) {}
    /// Serialize optimizer state keyed by parameter name (`None` if unsupported).
    fn save_state(
        &self,
        _ctx: &Arc<WgpuContext>,
        _named_params: &HashMap<String, Tensor>,
    ) -> Option<OptimizerCheckpoint> {
        None
    }
    /// [`save_state`](Optimizer::save_state) without the wait for the GPU: it
    /// asks for the copies and returns, and
    /// [`finish`](PendingOptimizerState::finish) waits for them later, on this
    /// thread or another. The state is the one at this call, whatever trains
    /// the parameters afterwards. With a `pool`, the staging buffers of the
    /// copies come from it and go back to it (see [`StagingPool`]).
    ///
    /// The default calls `save_state`, which waits here and uses no `pool`.
    fn start_save_state(
        &self,
        ctx: &Arc<WgpuContext>,
        named_params: &HashMap<String, Tensor>,
        _pool: Option<&StagingPool>,
    ) -> Option<PendingOptimizerState> {
        self.save_state(ctx, named_params)
            .map(PendingOptimizerState::ready)
    }
    /// Restore state saved by [`save_state`](Optimizer::save_state) into the
    /// parameters of `named_params`.
    ///
    /// The result says how many parameters got their saved state back and
    /// how many saved entries went unused; an error means the state does not
    /// fit the parameters (a moment of the wrong shape) and nothing was
    /// changed. The default reports that the optimizer keeps no state.
    fn load_state(
        &mut self,
        _ctx: &Arc<WgpuContext>,
        _named_params: &HashMap<String, Tensor>,
        _state: &OptimizerCheckpoint,
    ) -> Result<OptimizerLoad, String> {
        Err("this optimizer cannot restore saved state".to_string())
    }
}

/// An optimizer state that [`Optimizer::start_save_state`] has asked the GPU
/// for.
#[must_use]
pub struct PendingOptimizerState {
    copies: Option<PendingReadbacks>,
    state: Box<dyn FnOnce(Vec<Vec<f32>>) -> OptimizerCheckpoint + Send>,
}

impl PendingOptimizerState {
    /// The state that `state` makes of the values of `copies`, one list for
    /// each of its parts.
    pub fn new(
        copies: PendingReadbacks,
        state: impl FnOnce(Vec<Vec<f32>>) -> OptimizerCheckpoint + Send + 'static,
    ) -> Self {
        Self {
            copies: Some(copies),
            state: Box::new(state),
        }
    }

    /// A state that is in host memory already.
    pub fn ready(state: OptimizerCheckpoint) -> Self {
        Self {
            copies: None,
            state: Box::new(move |_| state),
        }
    }

    /// Waits for the copies, as [`PendingReadbacks::finish`] does, and returns
    /// the state.
    ///
    /// # Errors
    /// A failed readback.
    pub fn finish(self, ctx: &WgpuContext) -> Result<OptimizerCheckpoint, ReadbackError> {
        let values = match self.copies {
            Some(copies) => copies.finish(ctx)?,
            None => Vec::new(),
        };
        Ok((self.state)(values))
    }
}

/// The gradients of a parameter list packed into one buffer, so the norm, the
/// clip and the optimizer step each run as one dispatch over all of them.
pub struct FlatGrads {
    /// Where each gradient starts in [`data`](Self::data).
    pub layout: FlatLayout,
    /// The packed gradients. The gaps between them stay zero.
    pub data: UnifiedTensor,
}

impl FlatGrads {
    /// A zeroed buffer for gradients of `sizes` elements, or `None` when they
    /// would not fit one buffer.
    pub fn new(ctx: &WgpuContext, sizes: &[usize]) -> Option<Self> {
        let layout = FlatLayout::new(sizes)?;
        let data = UnifiedTensor::zeros_on_gpu(ctx, &[layout.total()]);
        Some(Self { layout, data })
    }

    /// Copies `grads` into the buffer, one copy each.
    ///
    /// # Errors
    ///
    /// When `grads` do not have the sizes the buffer was made for.
    pub fn pack(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        grads: &[UnifiedTensor],
    ) -> Result<(), String> {
        let sizes: Vec<usize> = grads.iter().map(|g| g.shape.iter().product()).collect();
        if sizes != self.layout.sizes() {
            return Err("the gradients do not match the flat layout".to_string());
        }
        for (i, grad) in grads.iter().enumerate() {
            if grad.dtype != DType::FP32 {
                return Err("flat gradients must be f32".to_string());
            }
            if sizes[i] > 0 {
                engine.copy_into_flat(ctx, grad, &self.data, self.layout.offset(i));
            }
        }
        Ok(())
    }
}

/// What [`Optimizer::load_state`] did with a saved state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptimizerLoad {
    /// Parameters that got their saved state back.
    pub matched: usize,
    /// Parameters that had no saved state and start from zero.
    pub missing: usize,
    /// Saved entries (by parameter name) that no parameter took.
    pub unused: usize,
}

impl OptimizerLoad {
    /// Whether every parameter got its state and every saved entry was used.
    pub fn is_complete(&self) -> bool {
        self.missing == 0 && self.unused == 0
    }
}

/// One optimizer state tensor, serialized.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct OptimizerTensorState {
    /// Tensor shape.
    pub shape: Vec<usize>,
    /// Row-major values.
    pub data: Vec<f32>,
}

/// Serialized [`AdamW`] state for resuming training.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AdamWCheckpoint {
    /// Learning rate.
    pub lr: f32,
    /// First-moment decay.
    pub beta1: f32,
    /// Second-moment decay.
    pub beta2: f32,
    /// Denominator epsilon.
    pub eps: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// Steps taken.
    pub t: f32,
    /// First moments by parameter name.
    pub m_states: HashMap<String, OptimizerTensorState>,
    /// Second moments by parameter name.
    pub v_states: HashMap<String, OptimizerTensorState>,
}

/// Serialized optimizer state.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum OptimizerCheckpoint {
    /// State of an [`AdamW`] optimizer.
    AdamW(AdamWCheckpoint),
    /// State of a [`Muon`] optimizer.
    Muon(MuonCheckpoint),
}

impl OptimizerCheckpoint {
    /// The name of the optimizer that wrote the state: `"adamw"` or `"muon"`.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::AdamW(_) => "adamw",
            Self::Muon(_) => "muon",
        }
    }
}

/// Whether [`AdamW`] applies weight decay to a tensor of `shape`: weight
/// matrices, embedding tables and LoRA matrices have two or more dimensions
/// and decay; norm gains and biases have one and do not, as in nanoGPT and
/// llm.c.
fn decays(shape: &[usize]) -> bool {
    shape.len() >= 2
}

/// AdamW optimizer running its update as one GPU kernel per parameter.
// [`weight_decay`](Self::weight_decay) applies to the parameters of two or more dimensions only;
// the others (norm gains, biases) are not decayed.
pub struct AdamW {
    /// Engine that runs the update kernel.
    pub engine: Arc<ComputeEngine>,
    /// Learning rate.
    pub lr: f32,
    /// First-moment decay.
    pub beta1: f32,
    /// Second-moment decay.
    pub beta2: f32,
    /// Denominator epsilon.
    pub eps: f32,
    /// Decoupled weight decay, for the parameters of two or more dimensions.
    pub weight_decay: f32,
    /// Steps taken.
    pub t: f32,
    m_states: HashMap<usize, UnifiedTensor>,
    v_states: HashMap<usize, UnifiedTensor>,
    /// Learning-rate multiplier of the parameters that have one other than 1,
    /// keyed like the moments.
    lr_scales: HashMap<usize, f32>,
    /// While [`step_flat`](Optimizer::step_flat) is in use, the moments of
    /// the parameters it covers live here and not in the maps above.
    flat: Option<FlatState>,
}

/// The moments of a parameter list packed into flat buffers, and a flat
/// buffer for the weights the update runs on.
struct FlatState {
    ctx: Arc<WgpuContext>,
    /// Address of each parameter's data, in order.
    ptrs: Vec<usize>,
    shapes: Vec<Vec<usize>>,
    layout: FlatLayout,
    m: UnifiedTensor,
    v: UnifiedTensor,
}

impl AdamW {
    /// AdamW with betas (0.9, 0.999), eps 1e-8 and weight decay 0.01.
    pub fn new(engine: Arc<ComputeEngine>, lr: f32) -> Self {
        Self {
            engine,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            t: 0.0,
            m_states: HashMap::new(),
            v_states: HashMap::new(),
            lr_scales: HashMap::new(),
            flat: None,
        }
    }

    /// Gives `params` a learning rate of `scale` times [`lr`](Self::lr), as LoRA+ does for the `B` matrices.
    ///
    /// # Errors
    /// When `scale` is not finite and positive. Nothing is changed then.
    pub fn set_lr_scale(&mut self, params: &[Tensor], scale: f32) -> Result<(), String> {
        // A scale of 1 clears the entry. While any entry is left,
        // `supports_flat_step` is false and the trainer steps one tensor at a
        // time, because the flat step has one learning rate.
        if !scale.is_finite() || scale <= 0.0 {
            return Err(format!(
                "the learning-rate scale must be finite and positive, got {scale}"
            ));
        }
        for param in params {
            let key = Arc::as_ptr(&param.data) as usize;
            if scale == 1.0 {
                self.lr_scales.remove(&key);
            } else {
                self.lr_scales.insert(key, scale);
            }
        }
        Ok(())
    }

    /// Take one optimization step. Every parameter that holds a gradient
    /// must be [`DType::FP32`]; this call does not check it, so a caller that
    /// cannot rule out an f16 parameter uses [`try_step`](Self::try_step).
    pub fn step(&mut self, params: &[Tensor]) {
        self.apply_step(params);
    }

    /// Take one optimization step, after checking once that every parameter
    /// that holds a gradient is [`DType::FP32`].
    ///
    /// # Errors
    /// When one of them is not: the update kernel reads f32 words, so an f16
    /// parameter, such as a frozen table that a caller made trainable by hand,
    /// would be corrupted. Nothing is updated then.
    pub fn try_step(&mut self, params: &[Tensor]) -> Result<(), String> {
        if let Some(bad) = params
            .iter()
            .find(|p| p.data.dtype != DType::FP32 && p.grad.borrow().is_some())
        {
            return Err(format!(
                "AdamW needs f32 parameters, but a parameter of shape {:?} is {:?}",
                bad.data.shape, bad.data.dtype
            ));
        }
        self.apply_step(params);
        Ok(())
    }

    fn apply_step(&mut self, params: &[Tensor]) {
        self.spill_flat();
        self.t += 1.0;
        let p = AdamParams {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            t: self.t,
            _pad: [0.0; 2],
        };

        for param in params {
            let grad_borrow = param.grad.borrow();
            if let Some(grad) = grad_borrow.as_ref() {
                let key = Arc::as_ptr(&param.data) as usize;

                let m = self
                    .m_states
                    .entry(key)
                    .or_insert_with(|| UnifiedTensor::zeros(&param.ctx, &param.data.shape));
                let v = self
                    .v_states
                    .entry(key)
                    .or_insert_with(|| UnifiedTensor::zeros(&param.ctx, &param.data.shape));

                let mut own = p;
                if !decays(&param.data.shape) {
                    own.weight_decay = 0.0;
                }
                if let Some(&scale) = self.lr_scales.get(&key) {
                    own.lr = p.lr * scale;
                }
                self.engine
                    .adamw_update(&param.ctx, &param.data, grad, m, v, &own);
            }
        }
    }

    /// Moves the moments out of the flat buffers into one tensor per
    /// parameter, which is where the per-tensor step and the checkpoint
    /// code expect them.
    fn spill_flat(&mut self) {
        let Some(flat) = self.flat.take() else {
            return;
        };
        for (i, key) in flat.ptrs.iter().enumerate() {
            let offset = flat.layout.offset(i);
            let Some(shape) = flat.shapes.get(i) else {
                continue;
            };
            let m = UnifiedTensor::empty(&flat.ctx, shape);
            let v = UnifiedTensor::empty(&flat.ctx, shape);
            self.engine.copy_from_flat(&flat.ctx, &flat.m, offset, &m);
            self.engine.copy_from_flat(&flat.ctx, &flat.v, offset, &v);
            self.m_states.insert(*key, m);
            self.v_states.insert(*key, v);
        }
    }

    /// Makes `self.flat` cover `ts` in `layout`, moving in the moments the
    /// per-tensor maps hold for them.
    fn ensure_flat(&mut self, ts: &[&Tensor], layout: &FlatLayout, ctx: &Arc<WgpuContext>) {
        let ptrs: Vec<usize> = ts.iter().map(|p| Arc::as_ptr(&p.data) as usize).collect();
        if self
            .flat
            .as_ref()
            .is_some_and(|f| f.ptrs == ptrs && f.layout == *layout)
        {
            return;
        }
        self.spill_flat();
        let total = [layout.total()];
        let m = UnifiedTensor::zeros_on_gpu(ctx, &total);
        let v = UnifiedTensor::zeros_on_gpu(ctx, &total);
        for (i, key) in ptrs.iter().enumerate() {
            if let Some(old) = self.m_states.remove(key) {
                self.engine.copy_into_flat(ctx, &old, &m, layout.offset(i));
            }
            if let Some(old) = self.v_states.remove(key) {
                self.engine.copy_into_flat(ctx, &old, &v, layout.offset(i));
            }
        }
        self.flat = Some(FlatState {
            ctx: Arc::clone(ctx),
            ptrs,
            shapes: ts.iter().map(|p| p.data.shape.clone()).collect(),
            layout: layout.clone(),
            m,
            v,
        });
    }

    /// One AdamW step over every parameter at once: the weights are copied
    /// into a temporary buffer, updated by one dispatch against `grads` and the
    /// flat moments, and copied back.
    fn apply_flat_step(&mut self, params: &[Tensor], grads: &FlatGrads) -> Result<(), String> {
        if !self.lr_scales.is_empty() {
            return Err(
                "a flat step uses one learning rate, but some parameters have a scale".to_string(),
            );
        }
        let ts: Vec<&Tensor> = params
            .iter()
            .filter(|p| p.grad.borrow().is_some())
            .collect();
        let sizes: Vec<usize> = ts.iter().map(|p| p.data.shape.iter().product()).collect();
        if sizes != grads.layout.sizes() {
            return Err("the flat gradients do not match the parameters".to_string());
        }
        if ts.iter().any(|p| p.data.dtype != DType::FP32) {
            return Err("a flat step needs f32 parameters".to_string());
        }
        let Some(first) = ts.first() else {
            return Ok(());
        };
        let ctx = Arc::clone(&first.ctx);
        self.t += 1.0;
        let p = AdamParams {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            t: self.t,
            _pad: [0.0; 2],
        };
        self.ensure_flat(&ts, &grads.layout, &ctx);
        let Some(flat) = self.flat.as_ref() else {
            return Err("the flat optimizer state is missing".to_string());
        };
        // The weights only need the buffer for this step, so it is made
        // here and freed after, and does not stay live between steps.
        let weights = UnifiedTensor::zeros_on_gpu(&ctx, &[grads.layout.total()]);
        for (i, param) in ts.iter().enumerate() {
            self.engine
                .copy_into_flat(&ctx, &param.data, &weights, grads.layout.offset(i));
        }
        // One dispatch per run of tensors that share a decay; one in all when
        // there is no decay or every tensor decays.
        let class =
            |i: usize| self.weight_decay == 0.0 || ts.get(i).is_none_or(|t| decays(&t.data.shape));
        let mut first = 0;
        while first < ts.len() {
            let mut next = first + 1;
            while next < ts.len() && class(next) == class(first) {
                next += 1;
            }
            let end = if next < ts.len() {
                grads.layout.offset(next)
            } else {
                grads.layout.total()
            };
            let run = AdamParams {
                weight_decay: if class(first) { p.weight_decay } else { 0.0 },
                ..p
            };
            self.engine.adamw_update_range(
                &ctx,
                &weights,
                &grads.data,
                &flat.m,
                &flat.v,
                &run,
                grads.layout.offset(first)..end,
            )?;
            first = next;
        }
        for (i, param) in ts.iter().enumerate() {
            self.engine
                .copy_from_flat(&ctx, &weights, grads.layout.offset(i), &param.data);
        }
        Ok(())
    }

    /// Clear the gradients of `params`.
    pub fn zero_grad(&mut self, params: &[Tensor]) {
        self.clear_grads(params);
    }

    /// Adds to `parts` the parts of the moment buffers that the saved state
    /// of `named_params` holds, and returns what makes the state of their
    /// values.
    fn state_parts<'a>(
        &'a self,
        named_params: &HashMap<String, Tensor>,
        parts: &mut Vec<(&'a UnifiedTensor, Range<usize>)>,
    ) -> impl FnOnce(Vec<Vec<f32>>) -> AdamWCheckpoint + Send + 'static {
        let names_by_ptr: HashMap<usize, String> = named_params
            .iter()
            .map(|(name, tensor)| (Arc::as_ptr(&tensor.data) as usize, name.clone()))
            .collect();
        let words = |t: &UnifiedTensor| 0..(t.size_in_bytes() / 4) as usize;
        // What each part is: a second or a first moment, whose, of what shape.
        let mut entries: Vec<(bool, String, Vec<usize>)> = Vec::new();
        for (second, moments) in [(false, &self.m_states), (true, &self.v_states)] {
            for (ptr, moment) in moments {
                if let Some(name) = names_by_ptr.get(ptr) {
                    parts.push((moment, words(moment)));
                    entries.push((second, name.clone(), moment.shape.clone()));
                }
            }
        }
        // The flat buffers come last, so their moments win over older ones of
        // the same parameter.
        if let Some(flat) = &self.flat {
            let sizes = flat.layout.sizes();
            for (i, ptr) in flat.ptrs.iter().enumerate() {
                let (Some(name), Some(shape), Some(&size)) =
                    (names_by_ptr.get(ptr), flat.shapes.get(i), sizes.get(i))
                else {
                    continue;
                };
                let start = flat.layout.offset(i);
                for (second, buffer) in [(false, &flat.m), (true, &flat.v)] {
                    parts.push((buffer, start..start + size));
                    entries.push((second, name.clone(), shape.clone()));
                }
            }
        }
        let mut state = AdamWCheckpoint {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            t: self.t,
            m_states: HashMap::new(),
            v_states: HashMap::new(),
        };
        move |values: Vec<Vec<f32>>| {
            for ((second, name, shape), data) in entries.into_iter().zip(values) {
                let moments = if second {
                    &mut state.v_states
                } else {
                    &mut state.m_states
                };
                moments.insert(name, OptimizerTensorState { shape, data });
            }
            state
        }
    }

    fn clear_grads(&mut self, params: &[Tensor]) {
        for param in params {
            *param.grad.borrow_mut() = None;
        }
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &[Tensor]) {
        self.apply_step(params);
    }
    fn try_step(&mut self, params: &[Tensor]) -> Result<(), String> {
        AdamW::try_step(self, params)
    }
    fn supports_flat_step(&self) -> bool {
        // One dispatch over all parameters uses one learning rate.
        self.lr_scales.is_empty()
    }
    fn supports_fused_step(&self) -> bool {
        true
    }
    fn step_flat(&mut self, params: &[Tensor], grads: &FlatGrads) -> Result<(), String> {
        self.apply_flat_step(params, grads)
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn zero_grad(&mut self, params: &[Tensor]) {
        self.clear_grads(params);
    }
    /// Serialize optimizer state keyed by parameter name (`None` if unsupported).
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn save_state(
        &self,
        ctx: &Arc<WgpuContext>,
        named_params: &HashMap<String, Tensor>,
    ) -> Option<OptimizerCheckpoint> {
        let pending = self.start_save_state(ctx, named_params, None)?;
        Some(
            pending
                .finish(ctx)
                .expect("GPU device lost during readback"),
        )
    }
    fn start_save_state(
        &self,
        ctx: &Arc<WgpuContext>,
        named_params: &HashMap<String, Tensor>,
        pool: Option<&StagingPool>,
    ) -> Option<PendingOptimizerState> {
        let mut parts = Vec::new();
        let state = self.state_parts(named_params, &mut parts);
        let copies = UnifiedTensor::start_readback_parts(ctx, &parts, pool);
        Some(PendingOptimizerState::new(copies, |values| {
            OptimizerCheckpoint::AdamW(state(values))
        }))
    }
    /// Restore state saved by [`save_state`](Optimizer::save_state).
    ///
    /// A parameter takes its saved state when `state` has both moments under
    /// its name; a moment whose shape differs from the parameter's is an
    /// error and nothing is changed. When no parameter matches, the
    /// optimizer is left as it was and the result says so; otherwise the
    /// hyperparameters and step count of the checkpoint are restored too.
    fn load_state(
        &mut self,
        ctx: &Arc<WgpuContext>,
        named_params: &HashMap<String, Tensor>,
        state: &OptimizerCheckpoint,
    ) -> Result<OptimizerLoad, String> {
        let OptimizerCheckpoint::AdamW(state) = state else {
            return Err(format!(
                "the saved state is {}'s, and this run uses AdamW",
                state.kind()
            ));
        };
        let shapes: HashMap<&str, &[usize]> = named_params
            .iter()
            .map(|(name, p)| (name.as_str(), p.data.shape.as_slice()))
            .collect();
        let (matched, report) = match_moments(&shapes, state)?;
        if matched.is_empty() {
            return Ok(report);
        }
        self.lr = state.lr;
        self.beta1 = state.beta1;
        self.beta2 = state.beta2;
        self.eps = state.eps;
        self.weight_decay = state.weight_decay;
        self.t = state.t;
        self.m_states.clear();
        self.v_states.clear();
        self.flat = None;
        for name in matched {
            let key = Arc::as_ptr(&named_params[name].data) as usize;
            let (m, v) = (&state.m_states[name], &state.v_states[name]);
            self.m_states
                .insert(key, UnifiedTensor::new(ctx, &m.data, &m.shape));
            self.v_states
                .insert(key, UnifiedTensor::new(ctx, &v.data, &v.shape));
        }
        Ok(report)
    }
}

/// Which saved moments belong to which parameters, without touching a
/// device. `shapes` maps parameter names to their shapes. Returns the names
/// that take both saved moments, and the counts; fails when a saved moment
/// does not fit its parameter.
fn match_moments<'a>(
    shapes: &HashMap<&str, &[usize]>,
    state: &'a AdamWCheckpoint,
) -> Result<(Vec<&'a str>, OptimizerLoad), String> {
    let mut saved: Vec<&String> = state.m_states.keys().chain(state.v_states.keys()).collect();
    saved.sort();
    saved.dedup();
    let mut matched = Vec::new();
    for &name in &saved {
        let (Some(shape), Some(m), Some(v)) = (
            shapes.get(name.as_str()),
            state.m_states.get(name),
            state.v_states.get(name),
        ) else {
            continue;
        };
        for (kind, moment) in [("first", m), ("second", v)] {
            if moment.shape != *shape || moment.data.len() != shape.iter().product::<usize>() {
                return Err(format!(
                    "saved {kind} moment of {name} has shape {:?} ({} values), the parameter has shape {:?}",
                    moment.shape,
                    moment.data.len(),
                    shape
                ));
            }
        }
        matched.push(name.as_str());
    }
    let report = OptimizerLoad {
        matched: matched.len(),
        missing: shapes.len() - matched.len(),
        unused: saved.len() - matched.len(),
    };
    Ok((matched, report))
}

// --- Learning Rate Schedulers ---

/// Trait for learning rate schedulers
pub trait LRScheduler {
    /// Get current learning rate
    fn get_lr(&self) -> f32;
    /// Advance the scheduler by one step
    fn step(&mut self);
    /// Get current step number
    fn current_step(&self) -> usize;
}

/// Cosine Annealing Learning Rate Scheduler
/// LR decays from initial_lr to min_lr following a cosine curve
pub struct CosineAnnealingLR {
    /// Starting rate.
    pub initial_lr: f32,
    /// Final rate.
    pub min_lr: f32,
    /// Length of the decay.
    pub total_steps: usize,
    /// Steps taken.
    pub current: usize,
}

impl CosineAnnealingLR {
    /// Decay from `initial_lr` to `min_lr` over `total_steps`.
    pub fn new(initial_lr: f32, min_lr: f32, total_steps: usize) -> Self {
        Self {
            initial_lr,
            min_lr,
            total_steps,
            current: 0,
        }
    }
}

impl LRScheduler for CosineAnnealingLR {
    fn get_lr(&self) -> f32 {
        if self.current >= self.total_steps {
            return self.min_lr;
        }
        let progress = self.current as f32 / self.total_steps as f32;
        let cosine = (1.0 + (std::f32::consts::PI * progress).cos()) / 2.0;
        self.min_lr + (self.initial_lr - self.min_lr) * cosine
    }

    fn step(&mut self) {
        self.current += 1;
    }

    fn current_step(&self) -> usize {
        self.current
    }
}

/// Linear Warmup + Cosine Annealing Scheduler
/// Warmups linearly from 0 to peak_lr, then decays using cosine schedule
pub struct WarmupCosineScheduler {
    /// Rate at the end of warmup.
    pub peak_lr: f32,
    /// Final rate.
    pub min_lr: f32,
    /// Warmup length (linear from 0).
    pub warmup_steps: usize,
    /// Total length including warmup.
    pub total_steps: usize,
    /// Steps taken.
    pub current: usize,
}

impl WarmupCosineScheduler {
    /// Warm up to `peak_lr` over `warmup_steps`, then decay to `min_lr` at `total_steps`.
    pub fn new(peak_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            peak_lr,
            min_lr,
            warmup_steps,
            total_steps,
            current: 0,
        }
    }
}

impl LRScheduler for WarmupCosineScheduler {
    fn get_lr(&self) -> f32 {
        if self.current < self.warmup_steps {
            // Linear warmup
            let progress = self.current as f32 / self.warmup_steps as f32;
            self.peak_lr * progress
        } else if self.current >= self.total_steps {
            self.min_lr
        } else {
            // Cosine decay
            let decay_steps = self.total_steps - self.warmup_steps;
            let decay_current = self.current - self.warmup_steps;
            let progress = decay_current as f32 / decay_steps as f32;
            let cosine = (1.0 + (std::f32::consts::PI * progress).cos()) / 2.0;
            self.min_lr + (self.peak_lr - self.min_lr) * cosine
        }
    }

    fn step(&mut self) {
        self.current += 1;
    }

    fn current_step(&self) -> usize {
        self.current
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Reference RMSNorm forward on the CPU.
    fn rms_norm_cpu(x: &[f32], w: &[f32], eps: f32, hidden: usize) -> Vec<f32> {
        x.chunks(hidden)
            .flat_map(|row| {
                let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
                let inv = 1.0 / (mean_sq + eps).sqrt();
                row.iter().zip(w).map(move |(v, wi)| v * inv * wi)
            })
            .collect()
    }

    fn pseudo_random(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                (((i as u32 + 1).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 500.0 - 1.0
            })
            .collect()
    }

    /// Central-difference gradient of `f` at `x`.
    fn numeric_grad(x: &[f32], f: impl Fn(&[f32]) -> f64) -> Vec<f64> {
        let h = 1e-3f32;
        (0..x.len())
            .map(|i| {
                let mut plus = x.to_vec();
                plus[i] += h;
                let mut minus = x.to_vec();
                minus[i] -= h;
                (f(&plus) - f(&minus)) / (2.0 * h as f64)
            })
            .collect()
    }

    fn assert_close(analytic: &[f32], numeric: &[f64], what: &str) {
        for (i, (a, n)) in analytic.iter().zip(numeric).enumerate() {
            let tol = 2e-3 + 1e-2 * n.abs();
            assert!(
                (*a as f64 - n).abs() <= tol,
                "{what}[{i}]: analytic {a} vs numeric {n}"
            );
        }
    }

    #[test]
    fn rms_norm_backward_matches_finite_differences() {
        let (hidden, eps) = (5, 1e-5);
        let x = pseudo_random(3 * hidden, 1);
        let w = pseudo_random(hidden, 2);
        let g = pseudo_random(3 * hidden, 3);
        let loss = |x: &[f32], w: &[f32]| -> f64 {
            rms_norm_cpu(x, w, eps, hidden)
                .iter()
                .zip(&g)
                .map(|(y, gi)| (*y * *gi) as f64)
                .sum()
        };
        let (grad_x, grad_w) = rms_norm_backward_cpu(&x, &g, &w, eps, hidden);
        assert_close(&grad_x, &numeric_grad(&x, |x| loss(x, &w)), "grad_x");
        assert_close(&grad_w, &numeric_grad(&w, |w| loss(&x, w)), "grad_w");
    }

    #[test]
    fn rope_backward_is_the_transposed_rotation() {
        // For loss = sum(g * rope(x)), dloss/dx = rope^T(g) = inverse rope of g.
        let shape = [2, 3, 8]; // batch 2, seq 3, two heads of 4
        let (head_dim, pos) = (4, 5);
        let x = pseudo_random(48, 4);
        let g = pseudo_random(48, 5);
        let loss = |x: &[f32]| -> f64 {
            let mut y = x.to_vec();
            apply_rope_in_place(&mut y, &shape, head_dim, pos, false);
            y.iter().zip(&g).map(|(a, b)| (*a * *b) as f64).sum()
        };
        let mut analytic = g.clone();
        apply_rope_in_place(&mut analytic, &shape, head_dim, pos, true);
        assert_close(&analytic, &numeric_grad(&x, loss), "rope grad");
    }

    #[test]
    fn rope_positions_depend_on_token_not_head() {
        // Two identical heads of one token must be rotated identically.
        let shape = [1, 2, 8];
        let mut data: Vec<f32> = [1.0, 2.0, 3.0, 4.0].repeat(4);
        apply_rope_in_place(&mut data, &shape, 4, 3, false);
        assert_eq!(data[0..4], data[4..8]);
        assert_eq!(data[8..12], data[12..16]);
        assert_ne!(data[0..4], data[8..12]);
        // Position 0 is the identity.
        let mut first = vec![1.0, 2.0, 3.0, 4.0];
        apply_rope_in_place(&mut first, &[1, 4], 4, 0, false);
        assert_eq!(first, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn partial_rope_pairs_rotary_half_and_preserves_tail() {
        let shape = [1, 2, 16]; // two heads of head_dim 8, rotary_dim 4
        let original: Vec<f32> = (0..32).map(|i| i as f32 + 0.25).collect();
        let mut partial = original.clone();
        apply_rope_partial_in_place(&mut partial, &shape, 8, 4, 3, 10_000.0, false);

        // The tail [4..8] of every head stays unchanged bit for bit.
        for head in 0..4 {
            let base = head * 8;
            assert_eq!(partial[base + 4..base + 8], original[base + 4..base + 8]);
        }

        // The first 4 elements rotate identically to a full RoPE with head_dim 4.
        let mut prefix_only: Vec<f32> = (0..4)
            .flat_map(|head| original[head * 8..head * 8 + 4].iter().copied())
            .collect();
        apply_rope_theta_in_place(&mut prefix_only, &[1, 2, 8], 4, 3, 10_000.0, false);
        for head in 0..4 {
            assert_eq!(
                partial[head * 8..head * 8 + 4],
                prefix_only[head * 4..head * 4 + 4]
            );
        }

        // rotary_dim == head_dim matches apply_rope_theta_in_place bit for bit.
        let mut full_partial = original.clone();
        let mut full_plain = original;
        apply_rope_partial_in_place(&mut full_partial, &shape, 8, 8, 3, 10_000.0, false);
        apply_rope_theta_in_place(&mut full_plain, &shape, 8, 3, 10_000.0, false);
        assert_eq!(full_partial, full_plain);
    }

    #[test]
    fn partial_rope_backward_matches_finite_differences() {
        let shape = [2, 3, 16]; // batch 2, seq 3, two heads of 8 with rotary_dim 4
        let (head_dim, rotary_dim, pos, theta) = (8, 4, 5, 10_000.0);
        let x = pseudo_random(96, 11);
        let g = pseudo_random(96, 13);
        let loss = |x: &[f32]| -> f64 {
            let mut y = x.to_vec();
            apply_rope_partial_in_place(&mut y, &shape, head_dim, rotary_dim, pos, theta, false);
            y.iter().zip(&g).map(|(a, b)| (*a * *b) as f64).sum()
        };
        let mut analytic = g.clone();
        apply_rope_partial_in_place(
            &mut analytic,
            &shape,
            head_dim,
            rotary_dim,
            pos,
            theta,
            true,
        );
        assert_close(&analytic, &numeric_grad(&x, loss), "partial rope grad");
    }

    #[test]
    fn schedulers_follow_their_curves() {
        let mut cosine = CosineAnnealingLR::new(1.0, 0.0, 10);
        assert_eq!(cosine.get_lr(), 1.0);
        for _ in 0..5 {
            cosine.step();
        }
        assert!((cosine.get_lr() - 0.5).abs() < 1e-6);
        for _ in 0..5 {
            cosine.step();
        }
        assert_eq!(cosine.get_lr(), 0.0);
        assert_eq!(cosine.current_step(), 10);

        let mut warm = WarmupCosineScheduler::new(1.0, 0.1, 4, 14);
        let lrs: Vec<f32> = (0..15)
            .map(|_| {
                let lr = warm.get_lr();
                warm.step();
                lr
            })
            .collect();
        assert_eq!(&lrs[..5], &[0.0, 0.25, 0.5, 0.75, 1.0]);
        assert!((lrs[9] - 0.55).abs() < 1e-6);
        assert_eq!(lrs[14], 0.1);
    }

    fn moment(shape: &[usize]) -> OptimizerTensorState {
        OptimizerTensorState {
            shape: shape.to_vec(),
            data: vec![0.5; shape.iter().product()],
        }
    }

    /// Parameter shapes by name, as `load_state` sees them.
    fn param_shapes(list: &[(&str, Vec<usize>)]) -> HashMap<String, Vec<usize>> {
        list.iter()
            .map(|(n, s)| (n.to_string(), s.clone()))
            .collect()
    }

    fn borrowed(shapes: &HashMap<String, Vec<usize>>) -> HashMap<&str, &[usize]> {
        shapes
            .iter()
            .map(|(n, s)| (n.as_str(), s.as_slice()))
            .collect()
    }

    fn saved_state(params: &[(&str, Vec<usize>)]) -> AdamWCheckpoint {
        let states = || {
            params
                .iter()
                .map(|(n, s)| (n.to_string(), moment(s)))
                .collect::<HashMap<_, _>>()
        };
        AdamWCheckpoint {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            t: 3.0,
            m_states: states(),
            v_states: states(),
        }
    }

    #[test]
    fn saved_moments_match_the_same_parameters() {
        let owned = param_shapes(&[("a.weight", vec![2, 3]), ("b.weight", vec![4])]);
        let params = borrowed(&owned);
        let state = saved_state(&[("a.weight", vec![2, 3]), ("b.weight", vec![4])]);
        let (matched, report) = match_moments(&params, &state).expect("fits");
        assert_eq!(matched, vec!["a.weight", "b.weight"]);
        assert_eq!(
            report,
            OptimizerLoad {
                matched: 2,
                missing: 0,
                unused: 0
            }
        );
        assert!(report.is_complete());
    }

    #[test]
    fn saved_moments_of_other_parameters_match_none() {
        let owned = param_shapes(&[("x.weight", vec![2, 3]), ("y.weight", vec![4])]);
        let params = borrowed(&owned);
        let state = saved_state(&[("a.weight", vec![2, 3]), ("b.weight", vec![4])]);
        let (matched, report) = match_moments(&params, &state).expect("no shape clash");
        assert!(matched.is_empty());
        assert_eq!(
            report,
            OptimizerLoad {
                matched: 0,
                missing: 2,
                unused: 2
            }
        );
        assert!(!report.is_complete());
    }

    #[test]
    fn partial_overlap_reports_both_sides() {
        let owned = param_shapes(&[
            ("a.weight", vec![2]),
            ("b.weight", vec![2]),
            ("c.weight", vec![2]),
        ]);
        let params = borrowed(&owned);
        let state = saved_state(&[("a.weight", vec![2]), ("old.weight", vec![2])]);
        let (matched, report) = match_moments(&params, &state).expect("fits");
        assert_eq!(matched, vec!["a.weight"]);
        assert_eq!(
            report,
            OptimizerLoad {
                matched: 1,
                missing: 2,
                unused: 1
            }
        );
    }

    #[test]
    fn a_moment_with_only_one_half_is_not_applied() {
        let owned = param_shapes(&[("a.weight", vec![2])]);
        let params = borrowed(&owned);
        let mut state = saved_state(&[("a.weight", vec![2])]);
        state.v_states.clear();
        let (matched, report) = match_moments(&params, &state).expect("fits");
        assert!(matched.is_empty());
        assert_eq!((report.missing, report.unused), (1, 1));
    }

    #[test]
    fn a_moment_of_the_wrong_shape_is_an_error() {
        let owned = param_shapes(&[("a.weight", vec![2, 3])]);
        let params = borrowed(&owned);
        let state = saved_state(&[("a.weight", vec![3, 2])]);
        let err = match_moments(&params, &state).unwrap_err();
        assert!(err.contains("a.weight") && err.contains("shape"), "{err}");

        // A shape that agrees with a value count that does not.
        let mut state = saved_state(&[("a.weight", vec![2, 3])]);
        state.v_states.get_mut("a.weight").unwrap().data.pop();
        assert!(match_moments(&params, &state).is_err());
    }
}
