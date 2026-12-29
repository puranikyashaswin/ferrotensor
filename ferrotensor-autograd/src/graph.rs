//! The recorded graph and the backward walk over it.
//!
//! An op's node owns the tensors its backward reads. A releasing walk drops a
//! node as soon as its backward has run, so the buffers it saved return to the
//! pool while the walk goes on. What stays is a [`RecordedNode`] that still
//! knows the op's inputs (shape, gradient slot, creator) but no values: a
//! released op never looks like a leaf.

use crate::{AutogradNode, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

thread_local! {
    static NEXT_SERIAL: Cell<u64> = const { Cell::new(0) };
}

/// The serial the next op recorded on this thread gets. Every op recorded
/// from here on has this serial or a later one.
pub(crate) fn next_serial() -> u64 {
    NEXT_SERIAL.with(Cell::get)
}

/// Fast non-cryptographic hasher for pointer-keyed graph maps and sets.
#[derive(Default)]
struct PtrHasher(u64);

impl Hasher for PtrHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type PtrHashMap<K, V> = HashMap<K, V, BuildHasherDefault<PtrHasher>>;
type PtrHashSet<K> = HashSet<K, BuildHasherDefault<PtrHasher>>;

/// A gradient slot, shared by the clones of a tensor.
type GradSlot = Arc<RefCell<Option<UnifiedTensor>>>;

/// Address of a slot or a node, which identifies it while the graph lives.
type Id = *const ();

/// Compact inline storage for tensor shapes up to 4 dimensions, avoiding a
/// per-edge heap allocation on every autograd op.
#[derive(Clone)]
enum EdgeShape {
    Inline { dims: [usize; 4], len: u8 },
    Heap(Vec<usize>),
}

impl EdgeShape {
    #[inline]
    fn from_slice(shape: &[usize]) -> Self {
        if shape.len() <= 4 {
            let mut dims = [0usize; 4];
            dims[..shape.len()].copy_from_slice(shape);
            Self::Inline {
                dims,
                len: shape.len() as u8,
            }
        } else {
            Self::Heap(shape.to_vec())
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { dims, len } => &dims[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// A tensor as the walk needs it: where its gradient goes and which op made
/// it, without its values.
#[derive(Clone)]
pub(crate) struct Edge {
    shape: EdgeShape,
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
            shape: EdgeShape::from_slice(&tensor.data.shape),
            grad: tensor.grad.clone(),
            ctx: tensor.ctx.clone(),
            creator: tensor.creator.clone(),
            requires_grad: tensor.requires_grad,
            leaf: trainable_leaf.then(|| tensor.data.clone()),
        }
    }

    /// This edge as a [`Tensor`]. Without values to give, its buffer is a
    /// shared one-element stub while it still reports the tensor's shape.
    pub(crate) fn tensor(&self) -> Tensor {
        let data = self.leaf.clone().unwrap_or_else(|| {
            Arc::new(UnifiedTensor::unread_stub(&self.ctx, self.shape.as_slice()))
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
        accumulate_grad(
            &self.grad,
            &self.ctx,
            self.shape.as_slice(),
            engine,
            new_grad,
        );
    }

    #[inline]
    fn slot_id(&self) -> Id {
        Arc::as_ptr(&self.grad).cast()
    }

    /// Whether an earlier walk released the op that made this tensor.
    fn is_released(&self) -> bool {
        let op = self.creator.as_ref().and_then(|node| node.recorded());
        op.is_some_and(RecordedNode::is_released)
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

/// An op in the graph: its node until the node is dropped, the edges to its
/// inputs from then on.
pub struct RecordedNode {
    serial: u64,
    state: RefCell<State>,
    /// Set when a checkpointed computation captured the op's output: a replay
    /// walks through the op at a point the outer walk cannot see.
    keep: Cell<bool>,
}

enum State {
    Live(Arc<dyn AutogradNode>),
    /// What the op saved is gone, so no walk can run it any more.
    Released(Arc<[Edge]>),
    /// None of the op's inputs requires a gradient and it trains nothing
    /// else, so no walk has to run it.
    Unneeded(Arc<[Edge]>),
}

/// Why a backward pass stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackwardError {
    /// The pass needs an op whose saved values an earlier
    /// [`Tensor::backward_release`] released.
    GraphReleased,
    /// An op returned more gradients than it has inputs, or none for an input
    /// that requires one (see [`AutogradNode::backward`]).
    GradientCount {
        /// How many gradients the op returned.
        gradients: usize,
        /// How many inputs the op has.
        inputs: usize,
    },
}

impl std::fmt::Display for BackwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GraphReleased => f.write_str(
                "backward reached an op whose saved values an earlier backward_release released; \
                 use Tensor::backward for every pass over a graph but the last",
            ),
            Self::GradientCount { gradients, inputs } => write!(
                f,
                "an op returned {gradients} gradient(s) for {inputs} input(s): \
                 AutogradNode::backward has to return one for each input that requires a \
                 gradient (Tensor::frozen makes one that does not), and AutogradNode::inputs \
                 has to list every tensor the op trains"
            ),
        }
    }
}

impl std::error::Error for BackwardError {}

fn edges_of_node(node: &dyn AutogradNode) -> Arc<[Edge]> {
    let mut edges = Vec::new();
    node.visit_inputs(&mut |input| edges.push(Edge::of(input)));
    Arc::from(edges)
}

impl RecordedNode {
    pub(crate) fn new(node: Arc<dyn AutogradNode>) -> Self {
        let serial = NEXT_SERIAL.with(|next| next.replace(next.get() + 1));
        Self {
            serial,
            state: RefCell::new(State::Live(node)),
            keep: Cell::new(false),
        }
    }

    /// The op's node, unless it was dropped. A clone, so that nothing stays
    /// borrowed while the node runs.
    fn live(&self) -> Option<Arc<dyn AutogradNode>> {
        match &*self.state.borrow() {
            State::Live(node) => Some(node.clone()),
            State::Released(_) | State::Unneeded(_) => None,
        }
    }

    fn is_live(&self) -> bool {
        matches!(&*self.state.borrow(), State::Live(_))
    }

    fn is_released(&self) -> bool {
        matches!(&*self.state.borrow(), State::Released(_))
    }

    fn is_unneeded(&self) -> bool {
        matches!(&*self.state.borrow(), State::Unneeded(_))
    }

    fn edges_arc(&self) -> Arc<[Edge]> {
        match &*self.state.borrow() {
            State::Live(node) => edges_of_node(node.as_ref()),
            State::Released(edges) | State::Unneeded(edges) => Arc::clone(edges),
        }
    }

    /// Drops the node with everything it saved, unless the op is kept, using
    /// pre-built `edges` when the caller already collected them.
    fn release_with_edges(&self, edges: Arc<[Edge]>) {
        if self.keep.get() || !self.is_live() {
            return;
        }
        drop(self.state.replace(State::Released(edges)));
    }

    /// Drops the node with everything it saved, unless the op is kept. A walk
    /// that needs the op from now on is an error.
    pub(crate) fn release(&self) {
        self.drop_node(State::Released);
    }

    /// Drops the node of an op that trains nothing.
    pub(crate) fn set_unneeded(&self) {
        self.drop_node(State::Unneeded);
    }

    fn drop_node(&self, without_node: fn(Arc<[Edge]>) -> State) {
        if self.keep.get() || !self.is_live() {
            return;
        }
        let state = without_node(self.edges_arc());
        // The edges hold the inputs' creators, so dropping the node frees
        // buffers but no other part of the graph.
        drop(self.state.replace(state));
    }
}

/// The panic of a call that runs an op by hand after its node was dropped.
const NODE_DROPPED: &str = "the op has nothing saved for backward: \
     backward_release released it, or none of its inputs requires a gradient";

impl AutogradNode for RecordedNode {
    /// # Panics
    ///
    /// Panics when the node was dropped.
    #[expect(
        clippy::panic,
        reason = "documented panic; a pass over the graph calls try_backward"
    )]
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let Some(node) = self.live() else {
            panic!("{NODE_DROPPED}");
        };
        node.backward(grad, engine)
    }

    fn try_backward(
        &self,
        grad: &UnifiedTensor,
        strict: bool,
        engine: &ComputeEngine,
    ) -> Result<Vec<UnifiedTensor>, BackwardError> {
        let node = self.live().ok_or(BackwardError::GraphReleased)?;
        node.try_backward(grad, strict, engine)
    }

    /// The op's inputs. Once the node is dropped, only the trainable leaves
    /// among them still have values.
    fn inputs(&self) -> Vec<Tensor> {
        match &*self.state.borrow() {
            State::Live(node) => node.inputs(),
            State::Released(edges) | State::Unneeded(edges) => {
                edges.iter().map(Edge::tensor).collect()
            }
        }
    }

    fn visit_inputs(&self, f: &mut dyn FnMut(&Tensor)) {
        match &*self.state.borrow() {
            State::Live(node) => node.visit_inputs(f),
            State::Released(edges) | State::Unneeded(edges) => {
                for edge in edges.iter() {
                    let tensor = edge.tensor();
                    f(&tensor);
                }
            }
        }
    }

    fn any_input_requires_grad(&self) -> bool {
        match &*self.state.borrow() {
            State::Live(node) => node.any_input_requires_grad(),
            State::Released(edges) | State::Unneeded(edges) => {
                edges.iter().any(|edge| edge.requires_grad)
            }
        }
    }

    /// `false` once the node is dropped, which
    /// [`try_backward`](Self::try_backward) then reports.
    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        self.live()
            .is_some_and(|node| node.backward_accumulate(grad, engine))
    }

    fn recorded(&self) -> Option<&RecordedNode> {
        Some(self)
    }
}

#[inline]
fn node_id(node: &Arc<dyn AutogradNode>) -> Id {
    Arc::as_ptr(node).cast()
}

fn input_edges(node: &Arc<dyn AutogradNode>) -> Arc<[Edge]> {
    match node.recorded() {
        Some(op) => op.edges_arc(),
        None => edges_of_node(node.as_ref()),
    }
}

/// Every tensor `root` was computed from, itself included, inputs before
/// outputs.
pub(crate) fn topological_order(root: Edge) -> Vec<Edge> {
    fn visit(edge: &Edge, sorted: &mut Vec<Edge>, visited: &mut PtrHashSet<Id>) {
        if !visited.insert(edge.slot_id()) {
            return;
        }
        if let Some(creator) = &edge.creator {
            let edges = input_edges(creator);
            for input in edges.iter() {
                visit(input, sorted, visited);
            }
        }
        sorted.push(edge.clone());
    }
    let mut sorted = Vec::new();
    let mut visited = PtrHashSet::default();
    visit(&root, &mut sorted, &mut visited);
    sorted
}

/// Topological order together with cached input edges per unique creator so
/// backward walks and releases each op without re-collecting its inputs.
fn topological_order_with_edges(root: &Edge) -> (Vec<Edge>, PtrHashMap<Id, Arc<[Edge]>>) {
    fn visit(
        edge: &Edge,
        sorted: &mut Vec<Edge>,
        visited: &mut PtrHashSet<Id>,
        node_edges: &mut PtrHashMap<Id, Arc<[Edge]>>,
    ) {
        if !visited.insert(edge.slot_id()) {
            return;
        }
        if let Some(creator) = &edge.creator {
            let id = node_id(creator);
            let edges = match node_edges.get(&id) {
                Some(cached) => Arc::clone(cached),
                None => {
                    let collected = input_edges(creator);
                    node_edges.insert(id, Arc::clone(&collected));
                    collected
                }
            };
            for input in edges.iter() {
                visit(input, sorted, visited, node_edges);
            }
        }
        sorted.push(edge.clone());
    }
    let mut sorted = Vec::new();
    let mut visited = PtrHashSet::default();
    let mut node_edges = PtrHashMap::default();
    visit(root, &mut sorted, &mut visited, &mut node_edges);
    (sorted, node_edges)
}

/// Whether a gradient that starts at the tensors of `from` has to pass an op
/// that was released.
///
/// It goes on through the inputs that require one. Each edge counts by its own
/// flag: a tensor can be read as it is and through a copy that had
/// `requires_grad` turned off.
fn needs_released(mut from: Vec<Edge>, node_edges: &PtrHashMap<Id, Arc<[Edge]>>) -> bool {
    let mut visited = PtrHashSet::default();
    while let Some(edge) = from.pop() {
        let Some(creator) = edge.creator.as_ref().filter(|_| edge.requires_grad) else {
            continue;
        };
        if edge.is_released() {
            return true;
        }
        let id = node_id(creator);
        if visited.insert(id) {
            if let Some(edges) = node_edges.get(&id) {
                from.extend(edges.iter().cloned());
            } else {
                from.extend(input_edges(creator).iter().cloned());
            }
        }
    }
    false
}

/// Backpropagates from `root`; see [`Tensor::backward`]. With `release_from`,
/// every op recorded at that serial or later is released once the walk is
/// done with it; with `None` the graph keeps its values.
///
/// # Errors
///
/// Returns [`BackwardError::GraphReleased`], before it adds any gradient, when
/// a gradient has to pass a released op. When only a replay finds one (see
/// [`keep_captured`]), or an op adds a gradient to one itself, gradients may
/// have been added already.
///
/// Returns [`BackwardError::GradientCount`] when an op returns no gradient for
/// an input that requires one and the input has none from elsewhere either.
/// With `strict` it has to return each of them itself, and no more gradients
/// than it has inputs.
pub(crate) fn backward(
    root: &Edge,
    release_from: Option<u64>,
    strict: bool,
    engine: &ComputeEngine,
) -> Result<(), BackwardError> {
    let (sorted, mut node_edges) = topological_order_with_edges(root);
    if sorted.iter().any(Edge::is_released) {
        // A walk starts at the root and wherever a gradient was set before.
        let has_grad = |edge: &&Edge| edge.grad.borrow().is_some();
        let starts = sorted.iter().filter(has_grad).chain([root]).cloned();
        if needs_released(starts.collect(), &node_edges) {
            return Err(BackwardError::GraphReleased);
        }
    }

    // Tensors the walk has yet to pass per op: more than one only when a
    // caller gave the creator of one tensor to another.
    let mut waiting: PtrHashMap<Id, usize> =
        PtrHashMap::with_capacity_and_hasher(node_edges.len(), BuildHasherDefault::default());
    for creator in sorted.iter().filter_map(|edge| edge.creator.as_ref()) {
        *waiting.entry(node_id(creator)).or_default() += 1;
    }
    let mut done = |creator: &Arc<dyn AutogradNode>,
                    edges_map: &mut PtrHashMap<Id, Arc<[Edge]>>| {
        let id = node_id(creator);
        let left = waiting.entry(id).or_default();
        *left = left.saturating_sub(1);
        if let (0, Some(from), Some(op)) = (*left, release_from, creator.recorded()) {
            if op.serial >= from {
                match edges_map.remove(&id) {
                    Some(edges) => op.release_with_edges(edges),
                    None => op.release(),
                }
            }
        }
    };

    // An op reached only through a tensor whose `requires_grad` the caller
    // turned off never runs backward, so what it saved is free before the
    // first gradient is allocated. Ops that never needed one saved nothing.
    for edge in sorted.iter().filter(|edge| !edge.requires_grad) {
        if let Some(creator) = &edge.creator {
            done(creator, &mut node_edges);
        }
    }

    // Initial gradient = 1.0 if not already set
    if root.grad.borrow().is_none() {
        let shape = root.shape.as_slice();
        let ones = vec![1.0f32; shape.iter().product::<usize>()];
        *root.grad.borrow_mut() = Some(UnifiedTensor::new(&root.ctx, &ones, shape));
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
            done(creator, &mut node_edges);
            continue;
        };
        if creator.recorded().is_some_and(RecordedNode::is_unneeded) {
            continue;
        }
        if creator.backward_accumulate(&grad, engine) {
            done(creator, &mut node_edges);
            continue;
        }
        let input_grads = creator.try_backward(&grad, strict, engine)?;
        // Before the sums below allocate, so they can reuse what is freed.
        drop(grad);
        let inputs = node_edges
            .get(&node_id(creator))
            .cloned()
            .unwrap_or_else(|| input_edges(creator));
        done(creator, &mut node_edges);
        let gradients = input_grads.len();
        let miscount = BackwardError::GradientCount {
            gradients,
            inputs: inputs.len(),
        };
        if strict
            && (gradients > inputs.len()
                || inputs
                    .iter()
                    .skip(gradients)
                    .any(|input| input.requires_grad))
        {
            return Err(miscount);
        }
        for (input, input_grad) in inputs.iter().zip(input_grads) {
            if input.requires_grad {
                input.accumulate_grad(engine, &input_grad);
            }
        }
        // An op may have added such a gradient itself: only the slot shows it.
        if inputs
            .iter()
            .skip(gradients)
            .any(|input| input.requires_grad && input.grad.borrow().is_none())
        {
            return Err(miscount);
        }
    }
    Ok(())
}

/// Makes the graph ready for replays of the checkpointed computation that
/// returned `output`, and tells whether one can run.
///
/// `inputs` are the computation's inputs and `first` the [`next_serial`]
/// before it ran. A replay sends the gradient of a tensor that the computation
/// captured, instead of taking it as an input, through the ops that made it.
/// The outer walk does not know that and may pass those ops before the replay
/// runs, so they are kept: no walk releases them from here on. If a walk has
/// released one already, no replay can run, and nothing is kept. Ops behind a
/// tensor that requires no gradient get none from a replay either.
pub(crate) fn keep_captured(output: &Tensor, inputs: &[Tensor], first: u64) -> bool {
    // One that requires no gradient can be a detached copy of a captured tensor.
    let trained = inputs.iter().filter(|t| t.requires_grad);
    let inputs: PtrHashSet<Id> = trained.map(|t| Edge::of(t).slot_id()).collect();
    let mut captured = Vec::new();
    let mut visited = PtrHashSet::default();
    // Each tensor, and whether the computation itself reads it.
    let mut stack = vec![(Edge::of(output), true)];
    while let Some((edge, inside)) = stack.pop() {
        let Some(creator) = edge.creator.as_ref().filter(|_| edge.requires_grad) else {
            continue;
        };
        // A replay reads a fresh leaf in place of an input.
        if inside && inputs.contains(&edge.slot_id()) {
            continue;
        }
        if edge.is_released() {
            return false;
        }
        let op = creator.recorded();
        // What is behind a kept op was looked at when the op was kept.
        if op.is_some_and(|op| op.keep.get()) || !visited.insert(node_id(creator)) {
            continue;
        }
        let inside = inside && op.is_none_or(|op| op.serial >= first);
        if !inside {
            captured.push(creator.clone());
        }
        stack.extend(
            input_edges(creator)
                .iter()
                .cloned()
                .map(|edge| (edge, inside)),
        );
    }
    for op in captured.iter().filter_map(|node| node.recorded()) {
        op.keep.set(true);
    }
    true
}
