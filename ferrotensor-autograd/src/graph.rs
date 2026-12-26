//! The recorded graph and the backward walk over it.
//!
//! An op's node owns the tensors its backward reads. A releasing walk drops a
//! node as soon as its backward has run, so the buffers it saved return to the
//! pool while the walk goes on. What stays is a [`RecordedNode`] that still
//! knows the op's inputs (shape, gradient slot, creator) but no values: a
//! released op never looks like a leaf.

use crate::{AutogradNode, CheckpointFn, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

thread_local! {
    static NEXT_SERIAL: Cell<u64> = const { Cell::new(0) };
}

/// The serial the next op recorded on this thread gets. Every op recorded
/// from here on has this serial or a later one.
pub(crate) fn next_serial() -> u64 {
    NEXT_SERIAL.with(Cell::get)
}

/// A gradient slot, shared by the clones of a tensor.
type GradSlot = Arc<RefCell<Option<UnifiedTensor>>>;

/// Address of a slot or a node, which identifies it while the graph lives.
type Id = *const ();

/// A tensor as the walk needs it: where its gradient goes and which op made
/// it, without its values.
#[derive(Clone)]
pub(crate) struct Edge {
    shape: Vec<usize>,
    grad: GradSlot,
    ctx: Arc<WgpuContext>,
    creator: Option<Arc<dyn AutogradNode>>,
    requires_grad: bool,
    /// The values of a trainable leaf, which are no activation: the leaf
    /// belongs to whoever made it.
    leaf: Option<Arc<UnifiedTensor>>,
}

impl Edge {
    pub(crate) fn of(tensor: &Tensor) -> Self {
        let trainable_leaf = tensor.creator.is_none() && tensor.requires_grad;
        Self {
            shape: tensor.data.shape.clone(),
            grad: tensor.grad.clone(),
            ctx: tensor.ctx.clone(),
            creator: tensor.creator.clone(),
            requires_grad: tensor.requires_grad,
            leaf: trainable_leaf.then(|| tensor.data.clone()),
        }
    }

    /// This edge as a [`Tensor`]. Without values to give, its buffer is one
    /// uninitialised element while it still reports the tensor's shape.
    pub(crate) fn tensor(&self) -> Tensor {
        let data = self.leaf.clone().unwrap_or_else(|| {
            let mut stub = UnifiedTensor::empty(&self.ctx, &[1]);
            stub.shape.clone_from(&self.shape);
            Arc::new(stub)
        });
        Tensor {
            data,
            grad: self.grad.clone(),
            ctx: self.ctx.clone(),
            creator: self.creator.clone(),
            requires_grad: self.requires_grad,
        }
    }

    pub(crate) fn zero_grad(&self) {
        *self.grad.borrow_mut() = None;
    }

    /// See [`Tensor::accumulate_grad`].
    pub(crate) fn accumulate_grad(&self, engine: &ComputeEngine, new_grad: &UnifiedTensor) {
        accumulate_grad(&self.grad, &self.ctx, &self.shape, engine, new_grad);
    }

    fn slot_id(&self) -> Id {
        Arc::as_ptr(&self.grad).cast()
    }
}

/// Adds `new_grad` to the gradient in `slot`, of a tensor of `shape`.
pub(crate) fn accumulate_grad(
    slot: &RefCell<Option<UnifiedTensor>>,
    ctx: &WgpuContext,
    shape: &[usize],
    engine: &ComputeEngine,
    new_grad: &UnifiedTensor,
) {
    let mut grad_ref = slot.borrow_mut();
    if let Some(existing) = grad_ref.as_ref() {
        let res = UnifiedTensor::empty(ctx, shape);
        engine.add(ctx, existing, new_grad, &res);
        *grad_ref = Some(res);
    } else if new_grad.shape == shape {
        *grad_ref = Some(new_grad.clone());
    } else {
        // Defensive: every node returns its input's shape today.
        *grad_ref = Some(new_grad.reshaped(shape));
    }
}

/// An op in the graph: its node until the walk releases it, the edges to its
/// inputs from then on.
pub struct RecordedNode {
    serial: u64,
    state: RefCell<State>,
    /// Set when a checkpointed computation captured the op's output: a replay
    /// walks through the op at a point the outer walk cannot see.
    keep: Cell<bool>,
    /// The computation of a checkpointed op. It lives as long as the graph,
    /// released or not, as do the tensors it captured.
    replay: Option<Arc<dyn CheckpointFn>>,
}

enum State {
    Live(Arc<dyn AutogradNode>),
    Released(Vec<Edge>),
}

/// The error of a backward pass over an op whose saved values an earlier
/// [`Tensor::backward_release`] released.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphReleased;

impl std::fmt::Display for GraphReleased {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "backward reached an op whose saved values an earlier backward_release released; \
             use Tensor::backward for every pass over a graph but the last",
        )
    }
}

impl std::error::Error for GraphReleased {}

impl RecordedNode {
    pub(crate) fn new(node: Arc<dyn AutogradNode>, replay: Option<Arc<dyn CheckpointFn>>) -> Self {
        let serial = NEXT_SERIAL.with(|next| next.replace(next.get() + 1));
        Self {
            serial,
            state: RefCell::new(State::Live(node)),
            keep: Cell::new(false),
            replay,
        }
    }

    /// The op's node, unless it was released. A clone, so that nothing stays
    /// borrowed while the node runs.
    fn live(&self) -> Option<Arc<dyn AutogradNode>> {
        match &*self.state.borrow() {
            State::Live(node) => Some(node.clone()),
            State::Released(_) => None,
        }
    }

    /// Whether the op was released and none of its inputs requires a gradient,
    /// so that running it backward would compute nothing. Never true for a
    /// checkpointed op: it may train tensors its inputs do not show.
    fn saved_nothing(&self) -> bool {
        match &*self.state.borrow() {
            State::Live(_) => false,
            State::Released(inputs) => {
                self.replay.is_none() && !inputs.iter().any(|input| input.requires_grad)
            }
        }
    }

    fn edges(&self) -> Vec<Edge> {
        match &*self.state.borrow() {
            State::Live(node) => node.inputs().iter().map(Edge::of).collect(),
            State::Released(edges) => edges.clone(),
        }
    }

    /// Drops the node with everything it saved, unless the op is kept.
    pub(crate) fn release(&self) {
        if self.keep.get() || self.live().is_none() {
            return;
        }
        let released = State::Released(self.edges());
        // The edges hold the inputs' creators, so dropping the node frees
        // buffers but no other part of the graph.
        drop(self.state.replace(released));
    }
}

impl AutogradNode for RecordedNode {
    /// # Panics
    ///
    /// Panics when the op was released.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let node = self.live();
        assert!(node.is_some(), "{GraphReleased}");
        node.map_or_else(Vec::new, |node| node.backward(grad, engine))
    }

    /// The op's inputs. Once the op is released, only its trainable leaves
    /// still have values.
    fn inputs(&self) -> Vec<Tensor> {
        match &*self.state.borrow() {
            State::Live(node) => node.inputs(),
            State::Released(edges) => edges.iter().map(Edge::tensor).collect(),
        }
    }

    /// # Panics
    ///
    /// Panics when the op was released.
    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        let node = self.live();
        assert!(node.is_some(), "{GraphReleased}");
        node.is_some_and(|node| node.backward_accumulate(grad, engine))
    }

    fn recorded(&self) -> Option<&RecordedNode> {
        Some(self)
    }
}

fn node_id(node: &Arc<dyn AutogradNode>) -> Id {
    Arc::as_ptr(node).cast()
}

fn input_edges(node: &Arc<dyn AutogradNode>) -> Vec<Edge> {
    match node.recorded() {
        Some(op) => op.edges(),
        None => node.inputs().iter().map(Edge::of).collect(),
    }
}

/// Every tensor `root` was computed from, itself included, inputs before
/// outputs.
pub(crate) fn topological_order(root: Edge) -> Vec<Edge> {
    fn visit(edge: Edge, sorted: &mut Vec<Edge>, visited: &mut HashSet<Id>) {
        if !visited.insert(edge.slot_id()) {
            return;
        }
        if let Some(creator) = &edge.creator {
            for input in input_edges(creator) {
                visit(input, sorted, visited);
            }
        }
        sorted.push(edge);
    }
    let mut sorted = Vec::new();
    visit(root, &mut sorted, &mut HashSet::new());
    sorted
}

/// Backpropagates from `root`; see [`Tensor::backward`]. With `release_from`,
/// every op recorded at that serial or later is released once the walk is
/// done with it; with `None` the graph keeps its values.
///
/// # Errors
///
/// Returns [`GraphReleased`], before it adds any gradient, when the graph
/// holds a released op that requires a gradient.
pub(crate) fn backward(
    root: &Edge,
    release_from: Option<u64>,
    engine: &ComputeEngine,
) -> Result<(), GraphReleased> {
    let sorted = topological_order(root.clone());
    let is_released = |edge: &Edge| {
        let op = edge.creator.as_ref().and_then(|node| node.recorded());
        op.is_some_and(|op| op.live().is_none() && !op.saved_nothing())
    };
    if sorted.iter().any(|e| e.requires_grad && is_released(e)) {
        return Err(GraphReleased);
    }

    // Tensors the walk has yet to pass per op: more than one only when a
    // caller gave the creator of one tensor to another.
    let mut waiting: HashMap<Id, usize> = HashMap::new();
    for creator in sorted.iter().filter_map(|edge| edge.creator.as_ref()) {
        *waiting.entry(node_id(creator)).or_default() += 1;
    }
    let mut done = |creator: &Arc<dyn AutogradNode>| {
        let left = waiting.entry(node_id(creator)).or_default();
        *left = left.saturating_sub(1);
        if let (0, Some(from), Some(op)) = (*left, release_from, creator.recorded()) {
            if op.serial >= from {
                op.release();
            }
        }
    };

    // An op reached only through a tensor whose `requires_grad` the caller
    // turned off never runs backward, so what it saved is free before the
    // first gradient is allocated. Ops that never needed one saved nothing.
    for edge in sorted.iter().filter(|edge| !edge.requires_grad) {
        if let Some(creator) = &edge.creator {
            done(creator);
        }
    }

    // Initial gradient = 1.0 if not already set
    if root.grad.borrow().is_none() {
        let ones = vec![1.0f32; root.shape.iter().product::<usize>()];
        *root.grad.borrow_mut() = Some(UnifiedTensor::new(&root.ctx, &ones, &root.shape));
    }

    // Iterate backwards. A non-leaf's gradient is complete when it is
    // reached (every consumer came earlier), and is needed only here, so
    // it is taken out of its slot: its buffer returns to the pool as soon
    // as this iteration ends instead of living until the graph is dropped.
    // Leaves keep their gradients for the optimizer.
    for edge in sorted.into_iter().rev().filter(|edge| edge.requires_grad) {
        let Some(creator) = &edge.creator else {
            continue;
        };
        let Some(grad) = edge.grad.borrow_mut().take() else {
            done(creator);
            continue;
        };
        if creator.recorded().is_some_and(RecordedNode::saved_nothing) {
            continue;
        }
        if creator.backward_accumulate(&grad, engine) {
            done(creator);
            continue;
        }
        let input_grads = creator.backward(&grad, engine);
        // Before the sums below allocate, so they can reuse what is freed.
        drop(grad);
        done(creator);
        for (input, input_grad) in input_edges(creator).iter().zip(input_grads) {
            if input.requires_grad {
                input.accumulate_grad(engine, &input_grad);
            }
        }
    }
    Ok(())
}

/// Keeps the values of every op that a checkpointed computation reached
/// through a tensor it captured instead of taking it as an input.
///
/// `outputs` are the tensors the computation returned and `first` the
/// [`next_serial`] before it ran. A replay sends the gradient of a captured
/// tensor through the ops that made it. The outer walk does not know that
/// and may pass, and release, those ops before the replay runs.
pub(crate) fn keep_captured(outputs: &[Tensor], inputs: &[Tensor], first: u64) {
    let inputs: HashSet<Id> = inputs.iter().map(|t| Edge::of(t).slot_id()).collect();
    let mut captured = Vec::new();
    let mut visited = HashSet::new();
    let mut stack: Vec<Edge> = outputs.iter().map(Edge::of).collect();
    while let Some(edge) = stack.pop() {
        let Some(creator) = &edge.creator else {
            continue;
        };
        if !visited.insert(node_id(creator)) {
            continue;
        }
        if creator.recorded().is_none_or(|op| op.serial >= first) {
            stack.extend(input_edges(creator));
        } else if !inputs.contains(&edge.slot_id()) {
            captured.push(edge);
        }
    }
    visited.clear();
    while let Some(edge) = captured.pop() {
        let Some(creator) = &edge.creator else {
            continue;
        };
        let kept = creator.recorded().is_some_and(|op| op.keep.replace(true));
        if !kept && visited.insert(node_id(creator)) {
            captured.extend(input_edges(creator));
        }
    }
}
