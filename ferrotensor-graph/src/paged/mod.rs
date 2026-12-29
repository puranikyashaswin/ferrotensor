//! A key-value cache in pages, for a server that answers many conversations at
//! once and keeps their prompts.
//!
//! [`Conversations`] is the whole of it: [`begin`](Conversations::begin) starts a
//! sequence with whatever part of its prompt is in the cache already,
//! [`run`](Conversations::run) puts tokens of any number of sequences through the
//! model in one step, [`advance`](Conversations::advance) takes them into the
//! sequences, [`draft`](Conversations::draft) lets a draft head propose the next
//! tokens of each, and [`keep`](Conversations::keep) leaves the state of a
//! sequence for the prompts to come. It works for every model that is a
//! [`PagedModel`].
//!
//! A layer whose output depends on one state of the whole sequence, which every token
//! changes, has such a state for each sequence beside the pages ([`StateShape`]). The
//! tokens of a step over such layers have to be taken all or not at all.

mod book;
mod layout;

pub use book::{Begin, Group, PageBook, PageCopy, Refused, Sequence, SpanAt, StateCopy};

use layout::Layout;

use crate::KVCacheLayer;
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    ComputeEngine, DType, PagedRows, StateRows, StateSpan, UnifiedTensor, WgpuContext, PAGE,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Monotonic identifier assigned to each [`Conversations`] instance so shared models
/// never collide on transient verification scratch.
static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// The states of whole sequences that a conversation keeps beside its running one, when
/// the memory is divided: those at the ends of its last prompts and of its last reply.
const USUAL_STATES: usize = 3;

/// What the attention of a layer needs from its cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerShape {
    /// Query heads.
    pub heads: usize,
    /// Key and value heads.
    pub kv_heads: usize,
    /// Values of a head.
    pub head_dim: usize,
    /// How many positions a token sees, itself included; `None` for all.
    pub window: Option<u32>,
    /// Which of the model's devices ([`PagedModel::places`]) the layer is on; 0 for a
    /// model on one.
    pub device: usize,
    /// Whether this layer belongs to an autoregressive draft head whose KV positions lag
    /// the main sequence by 1 (`0..T.saturating_sub(1)`).
    pub draft: bool,
    /// Optional auxiliary `f32` values stored per 128-token page alongside K and V; `0`
    /// when unused.
    pub page_aux_f32: usize,
    /// Number of tokens represented by one auxiliary group inside a page; `0` when
    /// `page_aux_f32 == 0`.
    pub aux_group_tokens: usize,
}

/// A device and the engine on it.
#[derive(Clone)]
pub struct Place {
    /// The device.
    pub ctx: Arc<WgpuContext>,
    /// Its engine.
    pub engine: Arc<ComputeEngine>,
}

impl LayerShape {
    /// Bytes of keys and values for one page of this layer.
    fn kv_page_bytes(&self, dtype: DType) -> u64 {
        2 * (PAGE * self.kv_heads * self.head_dim * dtype.size_bytes()) as u64
    }

    /// Bytes of auxiliary per-page `f32` data for one page of this layer.
    fn aux_page_bytes(&self) -> u64 {
        4 * self.page_aux_f32 as u64
    }

    /// Total bytes of one page of this layer (keys, values, and optional auxiliary data).
    fn page_bytes(&self, dtype: DType) -> u64 {
        self.kv_page_bytes(dtype) + self.aux_page_bytes()
    }
}

/// What a layer keeps of a sequence as a whole: two tensors that every token changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateShape {
    /// The f32 values of each.
    pub values: [usize; 2],
}

/// A model that can run rows of many sequences in one step.
pub trait PagedModel {
    /// The device its layers are on, or the one that gives the logits when there are
    /// several.
    fn device(&self) -> &Arc<WgpuContext>;

    /// The devices of a model that is divided over several, in the order that a step goes
    /// through them; none for a model on one device. The last is that of the logits.
    fn places(&self) -> Vec<Place> {
        Vec::new()
    }

    /// The attention of each layer, in order, or why the model cannot run this way.
    ///
    /// # Errors
    /// A sentence about what the model has that such a step does not support.
    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String>;

    /// The layers that keep a state of a sequence as a whole, in order. They are none of
    /// those of [`layer_shapes`](Self::layer_shapes), and both are counted from 0.
    fn state_shapes(&self) -> Vec<StateShape> {
        Vec::new()
    }

    /// The logits (`[outputs.len(), vocab]`) of the rows `outputs` of a step whose
    /// tokens are `ids`. The keys and values of every row join the cache.
    ///
    /// # Errors
    /// When a device is lost between two parts of the model.
    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String>;

    /// The softcap `cap * tanh(x / cap)` that the logits of
    /// [`forward_step`](Self::forward_step) still have to go through, if any. It does
    /// not change their order.
    fn logit_cap(&self) -> Option<f32> {
        None
    }

    /// Maximum supported sequence length (e.g. learned position table size), or
    /// `None` if unbounded by position tables.
    fn max_positions(&self) -> Option<usize> {
        None
    }

    /// Vocabulary width of the logits [`forward_step`](Self::forward_step) returns
    /// in one storage buffer, if unsplit.
    fn vocab_size(&self) -> Option<usize> {
        None
    }

    /// A draft head that proposes tokens for [`Conversations::draft`], if this model has
    /// one.
    fn drafter(&self) -> Option<&dyn Drafter> {
        None
    }

    /// Token ID used to pad [`StateSpan::prev_tokens`] before the start of a sequence.
    fn state_pad_token(&self) -> u32 {
        0
    }

    /// Replays state updates for `commit.accepted` accepted tokens from `from_place` into
    /// `to_place` when a speculative verification step accepts only a prefix of its rows.
    ///
    /// # Errors
    /// When the device refuses a kernel or verification scratch is missing.
    fn commit_partial_states(
        &self,
        _engine: &ComputeEngine,
        _commit: PartialStateCommit<'_>,
    ) -> Result<(), String> {
        Err("this model does not support partial state commits".to_string())
    }

    /// Drops any transient verification scratch stashed by the most recent step.
    fn clear_verification_scratch(&self) {}
    /// Optional callback run when a [`Conversations`] with `cache_id` drops, freeing
    /// model-held scratch scoped to that cache without disturbing sibling caches.
    fn verification_scratch_cleanup(&self, _cache_id: u64) -> Option<Box<dyn FnOnce() + Send>> {
        None
    }

    /// Optional callback run when a sequence in `cache_id` finishes or advances past its
    /// verification step, freeing scratch keyed by its target state place `to_place`.
    fn state_scratch_cleanup(&self, _cache_id: u64) -> Option<Box<dyn Fn(u32) + Send>> {
        None
    }
}

/// Context passed to [`PagedModel::commit_partial_states`] when speculative verification
/// accepts `1 <= accepted < ran` tokens.
pub struct PartialStateCommit<'a> {
    /// Owning [`Conversations`] identifier used to isolate verification scratch.
    pub cache_id: u64,
    /// Monotonic generation token saved by the verification `run()` call.
    pub verify_gen: u64,
    /// State place holding the sequence's state before the verification step (`places[0]`).
    pub from_place: Option<u32>,
    /// State place to overwrite with the state after `accepted` tokens (`places[1]`).
    pub to_place: u32,
    /// Logical sequence length before the verification step.
    pub start_pos: usize,
    /// Number of accepted tokens (`1 <= accepted < ran`).
    pub accepted: usize,
    /// Last two tokens before `start_pos`, padded with [`PagedModel::state_pad_token`].
    pub prev_tokens: [u32; 2],
    /// State tensors `[places, values]` for each [`StateShape`] layer.
    pub states: &'a [[UnifiedTensor; 2]],
}

/// A head that proposes the next tokens of a sequence in one pass over a block: the
/// last token and a place for each token to propose. The model then checks them all
/// in one step.
pub trait Drafter {
    /// The rows of a block.
    fn block(&self) -> usize;

    /// The layers of the head among those of
    /// [`layer_shapes`](PagedModel::layer_shapes).
    fn layers(&self) -> std::ops::Range<usize>;

    /// Whether this draft head can run beside [`StateShape`] layers via
    /// [`PagedModel::commit_partial_states`].
    fn supports_states(&self) -> bool {
        false
    }

    /// Whether [`draft_step`](Self::draft_step) chains `block() - 1` sequential `B`-row
    /// causal passes (`Step::draft_layer(layer, depth)`) instead of a single `B * block()`
    /// parallel block.
    fn autoregressive(&self) -> bool {
        false
    }

    /// The pass over a block for each of the tokens `last`, whose sequences hold every
    /// token before them: what [`choose`](Self::choose) needs, to be read back.
    ///
    /// # Errors
    /// What the device refuses.
    fn draft_step(
        &self,
        engine: &ComputeEngine,
        last: &[u32],
        step: Step<'_>,
    ) -> Result<Vec<UnifiedTensor>, String>;

    /// The proposals of each block, at most `block() - 1`, from the values read back.
    fn choose(&self, last: &[u32], read: &[Vec<f32>]) -> Vec<Vec<Proposal>>;

    /// Minimum concurrent active replies required before proposing draft tokens.
    fn min_active_replies(&self) -> usize {
        1
    }
}

/// A token that a draft head proposes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proposal {
    /// The token.
    pub id: u32,
    /// How sure the head is of it, from 0 to 1: its share among the candidates that the
    /// head chose from, given that the tokens before it are right.
    pub sure: f32,
}

/// The result of [`Conversations::draft`]: the device tensors for the conversations that
/// had room for a draft block, and which indices of `blocks` ran.
pub struct DraftPass {
    /// Device tensors returned by [`Drafter::draft_step`] for the included sequences
    /// (empty when no sequence had room for a draft block).
    pub tensors: Vec<UnifiedTensor>,
    /// Indices into the `blocks` slice that ran in this draft pass, in order.
    pub included: Vec<usize>,
}

impl DraftPass {
    /// Maps `drafter.choose` over the included sequences back to one `Vec<Proposal>` per
    /// entry in `blocks_last` (empty for any sequence skipped due to full pages).
    #[must_use]
    pub fn choose(
        &self,
        drafter: &dyn Drafter,
        blocks_last: &[u32],
        read: &[Vec<f32>],
    ) -> Vec<Vec<Proposal>> {
        let mut out = vec![Vec::new(); blocks_last.len()];
        if self.included.is_empty() || read.is_empty() {
            return out;
        }
        let active_last: Vec<u32> = self.included.iter().map(|&i| blocks_last[i]).collect();
        for (&idx, props) in self.included.iter().zip(drafter.choose(&active_last, read)) {
            out[idx] = props;
        }
        out
    }
}

/// The rows of a step and the cache they run against.
#[derive(Clone, Copy)]
pub struct Step<'a> {
    cache: &'a PagedCache,
    /// The rows as the layers of each group see them, for the groups that run.
    groups: &'a [Option<PagedRows>],
    /// Per-depth `B`-row causal groups for an autoregressive [`Drafter`].
    draft_depths: &'a [Vec<Option<PagedRows>>],
    /// Which rows belong to which state, for a model whose layers keep one.
    states: Option<&'a StateRows>,
    /// Whether each sequence span in this step is a multi-token `Wanted::All` verification.
    verify_mask: &'a [bool],
    /// Owning [`Conversations`] identifier for verification scratch isolation.
    cache_id: u64,
    /// Monotonic generation token assigned to this step when `verify_mask` has any true entry.
    verify_gen: u64,
    /// The position of every row in its sequence.
    pub positions: &'a [u32],
}

/// The rows of a step for one layer, and that layer's cache.
#[derive(Clone, Copy)]
pub struct LayerStep<'a> {
    /// The rows and the pages they see.
    pub rows: &'a PagedRows,
    /// The keys and values, `[pages, kv_heads, PAGE, head_dim]`.
    pub cache: &'a KVCacheLayer,
    /// Optional auxiliary per-page `f32` tensor, `[pages, page_aux_f32]`.
    pub aux: Option<&'a UnifiedTensor>,
}

/// The rows of a step for a layer that keeps a state of every sequence as a whole.
#[derive(Clone, Copy)]
pub struct StateStep<'a> {
    /// Which rows belong to which sequence, and the places of their states.
    pub rows: &'a StateRows,
    /// The two tensors of the layer, each with the values of every place.
    pub state: &'a [UnifiedTensor; 2],
}

impl<'a> Step<'a> {
    /// What layer `layer` of those that keep a state sees of the step.
    ///
    /// # Errors
    /// When the step is a pass of a draft head without states.
    pub fn state(&self, layer: usize) -> Result<StateStep<'a>, String> {
        let state = self.cache.states.tensors.get(layer);
        let (Some(rows), Some(state)) = (self.states, state) else {
            return Err(format!("the step has no states for layer {layer}"));
        };
        Ok(StateStep { rows, state })
    }

    /// What layer `layer` sees of the step, or `None` when `layer` is out of range or
    /// its group has zero rows in this step (such as a draft group on a 1-token prompt).
    #[must_use]
    pub fn try_layer(&self, layer: usize) -> Option<LayerStep<'a>> {
        let &(group, column) = self.cache.layout.layers.get(layer)?;
        let rows = self.groups.get(group)?.as_ref()?;
        let pool = self.cache.layout.groups[group].pool;
        Some(LayerStep {
            rows,
            cache: &self.cache.pools[pool][column],
            aux: self.cache.aux_pools[pool][column].as_ref(),
        })
    }

    /// What layer `layer` sees of the step.
    ///
    /// # Errors
    /// Returns an error if the step has no rows for `layer`.
    pub fn layer(&self, layer: usize) -> Result<LayerStep<'a>, String> {
        self.try_layer(layer)
            .ok_or_else(|| format!("the step has no rows for layer {layer}"))
    }

    /// Number of sequential causal depths prepared for an autoregressive [`Drafter`].
    #[must_use]
    pub fn draft_depths(&self) -> usize {
        self.draft_depths.len()
    }

    /// Owning [`Conversations`] identifier for verification scratch isolation.
    #[must_use]
    pub fn cache_id(&self) -> u64 {
        self.cache_id
    }

    /// Verification scratch generation assigned to this step.
    #[must_use]
    pub fn verify_gen(&self) -> u64 {
        self.verify_gen
    }

    /// What `layer` sees at `depth` (`0..draft_depths()`) of an autoregressive draft pass.
    ///
    /// # Errors
    /// When `depth` or `layer` has no prepared [`PagedRows`].
    pub fn draft_layer(&self, layer: usize, depth: usize) -> Result<LayerStep<'a>, String> {
        let &(group, column) = self
            .cache
            .layout
            .layers
            .get(layer)
            .ok_or_else(|| format!("draft layer {layer} is out of range"))?;
        let rows = self
            .draft_depths
            .get(depth)
            .and_then(|groups| groups.get(group))
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("draft step has no rows for layer {layer} at depth {depth}"))?;
        let pool = self.cache.layout.groups[group].pool;
        Ok(LayerStep {
            rows,
            cache: &self.cache.pools[pool][column],
            aux: self.cache.aux_pools[pool][column].as_ref(),
        })
    }

    /// One flag per sequence span in the step: `true` for multi-token `Wanted::All` spans.
    #[must_use]
    pub fn verify_mask(&self) -> &[bool] {
        self.verify_mask
    }
}

/// A device that holds a part of a cache, with its engine unless that is the caller's.
struct Home {
    ctx: Arc<WgpuContext>,
    engine: Option<Arc<ComputeEngine>>,
}

impl Home {
    /// The devices of `model`.
    fn of(model: &dyn PagedModel) -> Vec<Self> {
        let places = model.places();
        if places.is_empty() {
            return vec![Self {
                ctx: model.device().clone(),
                engine: None,
            }];
        }
        let home = |place: Place| Self {
            ctx: place.ctx,
            engine: Some(place.engine),
        };
        places.into_iter().map(home).collect()
    }

    /// The device and its engine, given the caller's.
    fn on<'a>(&'a self, engine: &'a ComputeEngine) -> (&'a Arc<WgpuContext>, &'a ComputeEngine) {
        (&self.ctx, self.engine.as_deref().unwrap_or(engine))
    }
}

/// The states of whole sequences, for the layers that keep them.
struct States {
    shapes: Vec<StateShape>,
    /// The two tensors of each layer, `[places, values]`.
    tensors: Vec<[UnifiedTensor; 2]>,
    places: usize,
}

impl States {
    /// Bytes of a place, in all layers.
    fn place_bytes(&self) -> u64 {
        let values = self.shapes.iter().flat_map(|shape| shape.values);
        4 * values.sum::<usize>() as u64
    }

    /// The most places that one binding of `limit` bytes holds of a layer's tensor.
    fn most(&self, limit: u64) -> usize {
        let values = self.shapes.iter().flat_map(|shape| shape.values);
        let largest = 4 * values.max().unwrap_or(1).max(1) as u64;
        usize::try_from(limit / largest).unwrap_or(usize::MAX)
    }

    /// Makes `places` places where that is more than there are, with what those hold.
    fn grow(&mut self, ctx: &Arc<WgpuContext>, engine: &ComputeEngine, places: usize) {
        if places <= self.places {
            return;
        }
        for (layer, shape) in self.shapes.iter().enumerate() {
            let new = shape
                .values
                .map(|values| UnifiedTensor::empty_unpooled(ctx, &[places, values], DType::FP32));
            match self.tensors.get_mut(layer) {
                Some(old) => {
                    for (old, new) in old.iter().zip(&new) {
                        engine.copy_tensor(ctx, old, new, 0);
                    }
                    *old = new;
                    ctx.synchronize();
                }
                None => self.tensors.push(new),
            }
        }
        self.places = places;
    }

    fn copy(&self, ctx: &WgpuContext, engine: &ComputeEngine, copy: StateCopy) {
        for (tensors, shape) in self.tensors.iter().zip(&self.shapes) {
            for (tensor, values) in tensors.iter().zip(shape.values) {
                let bytes = 4 * values;
                // A buffer cannot be copied into itself.
                let state = UnifiedTensor::empty(ctx, &[values]);
                let (from, to) = (copy.from as usize * bytes, copy.to as usize * bytes);
                engine.copy_tensor_slice(ctx, tensor, from, &state, 0, bytes);
                engine.copy_tensor_slice(ctx, &state, 0, tensor, to, bytes);
            }
        }
    }
}

/// The keys and values of every layer of a model, in pages, and the states of the layers
/// that keep one. Every pool is on one device, that of its layers.
struct PagedCache {
    homes: Vec<Home>,
    dtype: DType,
    layout: Layout,
    /// The tensors of each pool, by column.
    pools: Vec<Vec<KVCacheLayer>>,
    /// Optional auxiliary per-page `f32` tensor for each pool, by column.
    aux_pools: Vec<Vec<Option<UnifiedTensor>>>,
    states: States,
    pad_token: u32,
}

impl PagedCache {
    /// A cache without pages for layers of `shapes` on the devices `homes`, and layers with
    /// the states `states` on the first.
    fn new(
        homes: Vec<Home>,
        shapes: &[LayerShape],
        states: Vec<StateShape>,
        dtype: DType,
        pad_token: u32,
    ) -> Self {
        let layout = Layout::new(shapes);
        Self {
            homes,
            dtype,
            pools: layout.pools.iter().map(|_| Vec::new()).collect(),
            aux_pools: layout.pools.iter().map(|_| Vec::new()).collect(),
            layout,
            states: States {
                shapes: states,
                tensors: Vec::new(),
                places: 0,
            },
            pad_token,
        }
    }

    /// Whether the model has layers that keep a state: then the numbers for each pool have
    /// one more at their end, for the places of the states.
    fn has_states(&self) -> bool {
        !self.states.shapes.is_empty()
    }

    /// Bytes of a page of each pool, in all its columns.
    fn page_bytes(&self) -> Vec<u64> {
        let of =
            |(shape, columns): &(LayerShape, usize)| shape.page_bytes(self.dtype) * *columns as u64;
        let states = self.has_states().then(|| self.states.place_bytes());
        self.layout.pools.iter().map(of).chain(states).collect()
    }

    /// The most pages of each pool that one binding of the keys or values of a layer holds.
    fn most_pages(&self) -> Vec<usize> {
        let most = self.homes.iter().map(|home| {
            let limits = home.ctx.device.limits();
            let binding = limits.max_storage_buffer_binding_size;
            binding.min(limits.max_buffer_size)
        });
        let most = most.min().unwrap_or(0);
        let of = |(shape, _): &(LayerShape, usize)| {
            let kv_one = shape.kv_page_bytes(self.dtype) / 2;
            let page = kv_one.max(shape.aux_page_bytes()).max(1);
            usize::try_from(most / page).unwrap_or(usize::MAX)
        };
        let states = self.has_states().then(|| self.states.most(most));
        self.layout.pools.iter().map(of).chain(states).collect()
    }

    /// Gives every pool `pages` pages where that is more than it has, with those it has as
    /// they are.
    fn grow(&mut self, engine: &ComputeEngine, pages: &[usize]) {
        if let Some(&places) = pages.last().filter(|_| self.has_states()) {
            let (ctx, engine) = self.homes[0].on(engine);
            self.states.grow(ctx, engine, places);
        }
        for (((pool, aux_pool), (shape, columns)), &pages) in self
            .pools
            .iter_mut()
            .zip(&mut self.aux_pools)
            .zip(&self.layout.pools)
            .zip(pages)
        {
            let has = pool.first().map_or(0, |layer| layer.key.shape[0]);
            if pages <= has {
                continue;
            }
            let (ctx, engine) = self.homes[shape.device].on(engine);
            let make = || {
                // A new buffer reads as zeros. The attention kernels guard loads to the
                // visible range, so unseen slots are not read.
                let shape = [pages, shape.kv_heads, PAGE, shape.head_dim];
                UnifiedTensor::empty_unpooled(ctx, &shape, self.dtype)
            };
            let make_aux = || {
                (shape.page_aux_f32 > 0).then(|| {
                    UnifiedTensor::empty_unpooled(ctx, &[pages, shape.page_aux_f32], DType::FP32)
                })
            };
            for column in 0..*columns {
                let new = KVCacheLayer {
                    key: make(),
                    value: make(),
                };
                let new_aux = make_aux();
                let Some(old) = pool.get_mut(column) else {
                    pool.push(new);
                    aux_pool.push(new_aux);
                    continue;
                };
                engine.copy_tensor(ctx, &old.key, &new.key, 0);
                engine.copy_tensor(ctx, &old.value, &new.value, 0);
                *old = new;
                if let Some(old_aux_slot) = aux_pool.get_mut(column) {
                    if let (Some(old_aux), Some(next_aux)) = (old_aux_slot.as_ref(), &new_aux) {
                        engine.copy_tensor(ctx, old_aux, next_aux, 0);
                    }
                    *old_aux_slot = new_aux;
                }
                // The memory of the old tensors comes back before the next ones are made, so
                // that the cache never takes twice its size.
                ctx.synchronize();
            }
        }
    }

    /// Copies pages, in order.
    fn copy(&self, engine: &ComputeEngine, copies: &[PageCopy]) {
        for copy in copies {
            let pool = self.layout.groups[copy.group].pool;
            let shape = &self.layout.pools[pool].0;
            let (ctx, engine) = self.homes[shape.device].on(engine);
            let bytes = (shape.kv_page_bytes(self.dtype) / 2) as usize;
            let (from, to) = (copy.from as usize * bytes, copy.to as usize * bytes);
            for layer in &self.pools[pool] {
                for t in [&layer.key, &layer.value] {
                    // A buffer cannot be copied into itself.
                    let page = UnifiedTensor::empty(ctx, &[bytes / 4]);
                    engine.copy_tensor_slice(ctx, t, from, &page, 0, bytes);
                    engine.copy_tensor_slice(ctx, &page, 0, t, to, bytes);
                }
            }
            let aux_bytes = shape.aux_page_bytes() as usize;
            if aux_bytes > 0 {
                let (a_from, a_to) = (copy.from as usize * aux_bytes, copy.to as usize * aux_bytes);
                for aux in self.aux_pools[pool].iter().flatten() {
                    let page = UnifiedTensor::empty(ctx, &[aux_bytes / 4]);
                    engine.copy_tensor_slice(ctx, aux, a_from, &page, 0, aux_bytes);
                    engine.copy_tensor_slice(ctx, &page, 0, aux, a_to, aux_bytes);
                }
            }
        }
    }
}

/// The next tokens of a sequence in a step.
pub struct Part<'a> {
    /// The sequence.
    pub sequence: &'a mut Sequence,
    /// Its tokens, which follow those in the cache.
    pub ids: &'a [u32],
    /// The tokens whose logits are wanted.
    pub logits: Wanted,
}

/// The tokens of a [`Part`] whose logits are wanted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wanted {
    /// None of them, in the middle of a prompt.
    None,
    /// The last one.
    Last,
    /// All, to check tokens that a draft head proposed.
    All,
}

/// Limits of [`Conversations`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheLimits {
    /// The most bytes the cache may take.
    pub bytes: u64,
    /// The most positions of one sequence.
    pub context: usize,
    /// The most tokens of a sequence in one step.
    pub chunk: usize,
    /// How keys and values are stored.
    pub dtype: DType,
    /// Optional cap on total state places for stateful models; when set, reserves up to
    /// this many state places first and assigns the remaining budget to KV page pools.
    pub max_states: Option<usize>,
}

/// Many conversations with one model, whose keys and values share a cache.
pub struct Conversations {
    cache_id: u64,
    next_verify_gen: u64,
    cache: PagedCache,
    book: PageBook,
    limits: CacheLimits,
    /// The most pages of each pool.
    caps: Vec<usize>,
    /// Model's maximum position count when bounded.
    max_positions: Option<usize>,
    /// Last observed cooperative f16 overflow count per device home.
    last_coop_overflows: Vec<Option<u64>>,
    on_drop: Option<Box<dyn FnOnce() + Send>>,
    on_state_release: Option<Box<dyn Fn(u32) + Send>>,
}

impl Drop for Conversations {
    fn drop(&mut self) {
        if let Some(cleanup) = self.on_drop.take() {
            cleanup();
        }
    }
}

/// Resolves the paged KV cache dtype, falling back from `FP16` to `FP32` when
/// the device cannot run f16 paged attention but can run f32 paged attention.
fn coop_dispatches_snapshot(
    homes: &[Home],
    last_overflows: &mut [Option<u64>],
    engine: &ComputeEngine,
) -> Result<Vec<u64>, String> {
    let mut dispatches_before = Vec::with_capacity(homes.len());
    for (h_idx, home) in homes.iter().enumerate() {
        let (ctx, eng) = home.on(engine);
        let count = eng.coop_dispatches();
        if last_overflows[h_idx].is_none() {
            let initial = if count == 0 {
                0
            } else {
                pollster::block_on(eng.coop_f16_overflows(ctx))
                    .map_err(|e| format!("reading cooperative overflow counter: {e}"))?
            };
            last_overflows[h_idx] = Some(initial);
        }
        dispatches_before.push(count);
    }
    Ok(dispatches_before)
}

fn check_coop_overflows(
    homes: &[Home],
    last_overflows: &mut [Option<u64>],
    engine: &ComputeEngine,
    dispatches_before: &[u64],
    what: &str,
    action: &str,
) -> Result<bool, String> {
    let mut overflowed = false;
    for (h_idx, &before_dispatches) in dispatches_before.iter().enumerate() {
        let (ctx, eng) = homes[h_idx].on(engine);
        if eng.coop_dispatches() > before_dispatches {
            let after = pollster::block_on(eng.coop_f16_overflows(ctx))
                .map_err(|e| format!("reading cooperative overflow counter: {e}"))?;
            let before = last_overflows[h_idx].unwrap_or(0);
            last_overflows[h_idx] = Some(after);
            if after > before {
                log::warn!(
                    "f16 overflow in cooperative-matrix kernel during {what} ({} event(s)); \
                     disabling cooperative-matrix kernels and {action}",
                    after - before
                );
                eng.disable_coop();
                overflowed = true;
            }
        }
    }
    Ok(overflowed)
}

fn resolve_paged_cache_dtype(
    requested: DType,
    f16_ready: impl FnOnce() -> bool,
    f32_ready: impl FnOnce() -> bool,
) -> Result<DType, String> {
    match requested {
        DType::FP32 => Ok(DType::FP32),
        DType::FP16 => {
            if f16_ready() {
                Ok(DType::FP16)
            } else if f32_ready() {
                log::warn!(
                    "this device cannot run f16 paged attention; falling back to an f32 paged cache"
                );
                Ok(DType::FP32)
            } else {
                Ok(DType::FP16)
            }
        }
        other => Err(format!("a cache cannot be stored as {other:?}")),
    }
}

/// Checks that `[rows, width]` f32 values fit in a single `max_binding`-byte
/// storage binding, naming how many rows fit when exceeded.
fn check_row_binding(
    what: &str,
    rows: usize,
    width: usize,
    max_binding: u64,
) -> Result<(), String> {
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let row_bytes = (width as u64)
        .checked_mul(4)
        .ok_or_else(|| format!("{what} width {width} overflows byte count"))?;
    let max_rows = max_binding / row_bytes;
    let need = (rows as u64).checked_mul(row_bytes);
    if need.is_none_or(|bytes| bytes > max_binding) {
        return Err(format!(
            "step asks for {rows} rows of {what} ({width} f32 values per row, {} bytes), \
             exceeding the {max_binding}-byte storage binding limit; at most {max_rows} rows fit in one step",
            need.map_or_else(|| "overflow".to_string(), |bytes| bytes.to_string())
        ));
    }
    Ok(())
}

impl Conversations {
    /// An empty cache for `model`, which grows as it is used, up to `limits.bytes`.
    /// Where one sequence of `limits.context` positions does not fit in that, the
    /// context is as long as does ([`limits`](Self::limits)).
    ///
    /// # Errors
    /// A sentence when the model or this device cannot run rows of many sequences,
    /// or when the limits leave no room for a sequence of some length.
    pub fn new(
        model: &dyn PagedModel,
        engine: &ComputeEngine,
        limits: CacheLimits,
    ) -> Result<Self, String> {
        Self::new_with_ready(model, engine, limits, |cache, shape, is_half| {
            let (ctx, eng) = cache.homes[shape.device].on(engine);
            eng.paged_attention_ready(ctx, (shape.heads, shape.kv_heads, shape.head_dim), is_half)
        })
    }

    fn new_with_ready(
        model: &dyn PagedModel,
        _engine: &ComputeEngine,
        mut limits: CacheLimits,
        is_ready: impl Fn(&PagedCache, &LayerShape, bool) -> bool,
    ) -> Result<Self, String> {
        let (homes, shapes) = (Home::of(model), model.layer_shapes()?);
        let states = model.state_shapes();
        if !states.is_empty() && homes.len() > 1 {
            return Err("layers that keep a state run on one device only".to_string());
        }
        if shapes.iter().any(|shape| shape.device >= homes.len()) {
            return Err(format!(
                "a layer is on a device past the {} of the model",
                homes.len()
            ));
        }
        let max_positions = model.max_positions();
        if let Some(max_pos) = max_positions {
            if limits.context > max_pos {
                return Err(format!(
                    "cache context {} exceeds the model limit of {max_pos} positions",
                    limits.context
                ));
            }
        }
        let mut cache = PagedCache::new(
            homes,
            &shapes,
            states,
            limits.dtype,
            model.state_pad_token(),
        );
        let resolved = resolve_paged_cache_dtype(
            limits.dtype,
            || {
                cache
                    .layout
                    .shapes
                    .iter()
                    .all(|g| is_ready(&cache, g, true))
            },
            || {
                cache
                    .layout
                    .shapes
                    .iter()
                    .all(|g| is_ready(&cache, g, false))
            },
        )?;
        limits.dtype = resolved;
        cache.dtype = resolved;
        let half = resolved == DType::FP16;
        for g in &cache.layout.shapes {
            if !is_ready(&cache, g, half) {
                return Err(format!(
                    "this device cannot run attention over pages for {} heads of {} values",
                    g.heads, g.head_dim
                ));
            }
        }
        let (bytes, most) = (cache.page_bytes(), cache.most_pages());
        let none = vec![0; bytes.len()];
        let mut book = PageBook::new(&cache.layout.groups, &none, limits.chunk);
        let mut kept = none;
        let has_states = cache.has_states();
        if has_states {
            if let Some(max_states) = limits.max_states.filter(|&n| n < 2) {
                return Err(format!(
                    "max_states must be at least 2 for stateful models, got {max_states}"
                ));
            }
        }
        if let Some(states) = kept.last_mut().filter(|_| has_states) {
            *states = USUAL_STATES;
            book = book.with_states();
        }
        let divided = Layout::divide(&limits, (&bytes, &most), &kept, has_states, |context| {
            book.need(context)
        });
        let Some((caps, context)) = divided else {
            return Err(format!(
                "a cache of {} bytes does not hold a page of {PAGE} positions of every layer",
                limits.bytes
            ));
        };
        let limits = CacheLimits { context, ..limits };
        let homes_len = cache.homes.len();
        let cache_id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
        let on_drop = model.verification_scratch_cleanup(cache_id);
        let on_state_release = model.state_scratch_cleanup(cache_id);
        Ok(Self {
            cache_id,
            next_verify_gen: 1,
            cache,
            book,
            limits,
            caps,
            max_positions,
            last_coop_overflows: vec![None; homes_len],
            on_drop,
            on_state_release,
        })
    }

    /// Unique identifier of this cache instance.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.cache_id
    }

    /// The limits it was made with.
    #[must_use]
    pub fn limits(&self) -> &CacheLimits {
        &self.limits
    }

    /// The pages and what they hold.
    #[must_use]
    pub fn book(&self) -> &PageBook {
        &self.book
    }

    /// Maximum whole-sequence state places allocated within the cache budget.
    #[must_use]
    pub fn state_places(&self) -> Option<usize> {
        self.book.state_pool().map(|p| self.caps[p])
    }

    /// Bytes the cache takes now.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let pages = self.book.pages();
        pages
            .iter()
            .zip(self.cache.page_bytes())
            .map(|(&n, b)| n as u64 * b)
            .sum()
    }

    /// The pages each pool should have to take in `need` more: twice as many as now
    /// where they are not enough, up to its part of the memory.
    fn grown(&self, need: &[usize]) -> Vec<usize> {
        let (pages, held, reserved) = (self.book.pages(), self.book.held(), self.book.reserved());
        let grown = |p: usize| {
            let used = held[p].max(reserved[p]) + need[p];
            if used <= pages[p] {
                return pages[p];
            }
            used.max(2 * pages[p]).min(self.caps[p]).max(pages[p])
        };
        (0..need.len()).map(grown).collect()
    }

    /// Starts a sequence for `prompt` that may grow to `total` positions, with the
    /// part of the prompt that the cache has. The cache grows before a kept state is
    /// dropped for it.
    ///
    /// # Errors
    /// [`Refused`] when the pages are not there.
    pub fn begin(
        &mut self,
        engine: &ComputeEngine,
        prompt: &[u32],
        total: usize,
    ) -> Result<Begin, Refused> {
        let total = total.max(prompt.len());
        let need = self.book.need(total);
        if total > self.limits.context || need.iter().zip(&self.caps).any(|(&n, &cap)| n > cap) {
            return Err(Refused::TooLong(need));
        }
        if need
            .iter()
            .zip(self.book.reserved())
            .zip(&self.caps)
            .any(|((&n, r), &cap)| r.saturating_add(n) > cap)
        {
            return Err(Refused::Later);
        }
        let want = self.grown(&need);
        if want != self.book.pages() {
            self.cache.grow(engine, &want);
            self.book.grow(&want);
        }
        let begin = self.book.begin(prompt, total)?;
        self.cache.copy(engine, &begin.copies);
        self.copy_state(engine, begin.state);
        Ok(begin)
    }

    fn copy_state(&self, engine: &ComputeEngine, copy: Option<StateCopy>) {
        if let Some(copy) = copy {
            let (ctx, engine) = self.cache.homes[0].on(engine);
            self.cache.states.copy(ctx, engine, copy);
        }
    }

    fn prev_tokens_of(&self, sequence: &Sequence) -> [u32; 2] {
        let pad = self.cache.pad_token;
        match sequence.ids() {
            [] => [pad, pad],
            [last] => [pad, *last],
            [.., second_last, last] => [*second_last, *last],
        }
    }

    /// Which rows of a step belong to which state, for a model whose layers keep one.
    fn state_rows(&self, parts: &[(&Sequence, usize)]) -> Result<Option<StateRows>, String> {
        if !self.cache.has_states() {
            return Ok(None);
        }
        let span = |&(sequence, rows): &(&Sequence, usize)| {
            if !sequence.in_step() {
                return Err(
                    "the state of a sequence is behind its tokens: a step of this model cannot be taken in part"
                        .to_string(),
                );
            }
            let [from, to] = sequence
                .states()
                .ok_or_else(|| "a sequence was not begun in this cache".to_string())?;
            Ok(StateSpan {
                rows,
                from: (!sequence.is_empty()).then_some(from),
                to,
                prev_tokens: self.prev_tokens_of(sequence),
            })
        };
        let spans = parts.iter().map(span).collect::<Result<Vec<_>, _>>()?;
        StateRows::new(&self.cache.homes[0].ctx, &spans).map(Some)
    }

    /// Builds [`PagedRows`] per layer group matching `runs`, using `make_spans` to collect
    /// each group's [`SpanAt`] entries.
    fn group_rows(
        &self,
        runs: impl Fn(usize) -> bool,
        make_spans: impl Fn(usize, &mut Vec<u32>) -> Vec<SpanAt>,
    ) -> Result<Vec<Option<PagedRows>>, String> {
        self.cache
            .layout
            .shapes
            .iter()
            .enumerate()
            .map(|(g, shape)| {
                if !runs(g) {
                    return Ok(None);
                }
                let mut pages = Vec::new();
                let spans = make_spans(g, &mut pages);
                if spans.is_empty() {
                    return Ok(None);
                }
                let spans: Vec<_> = spans.iter().map(|s| s.span(&pages)).collect();
                let ctx = &self.cache.homes[shape.device].ctx;
                PagedRows::new(ctx, &spans, shape.window, (shape.heads, shape.head_dim)).map(Some)
            })
            .collect()
    }

    /// The rows of the next tokens of `parts`, as many of each as its number says, for the
    /// groups of layers that `runs` names.
    fn rows(
        &self,
        parts: &[(&Sequence, usize)],
        block: bool,
        runs: impl Fn(usize) -> bool,
    ) -> Result<Vec<Option<PagedRows>>, String> {
        self.group_rows(runs, |g, pages| {
            parts
                .iter()
                .map(|&(seq, rows)| self.book.rows(seq, (g, rows, block), pages))
                .filter(|s| !s.is_empty())
                .collect()
        })
    }

    /// Per-depth `B`-row causal [`PagedRows`] for an autoregressive [`Drafter`].
    fn draft_depth_rows(
        &self,
        sequences: &[&Sequence],
        depths: usize,
        runs: impl Fn(usize) -> bool,
    ) -> Result<Vec<Vec<Option<PagedRows>>>, String> {
        (0..depths)
            .map(|depth| {
                self.group_rows(&runs, |g, pages| {
                    let lag = usize::from(self.cache.layout.groups[g].draft);
                    sequences
                        .iter()
                        .map(|seq| {
                            self.book
                                .rows_at(seq, (g, seq.len() - lag + depth, 1, false), pages)
                        })
                        .collect()
                })
            })
            .collect()
    }

    /// Puts the tokens of `parts` through `model` in one step, and returns the logits
    /// that the parts ask for, a row each, in order; `None` when none does. The
    /// sequences go on with [`advance`](Self::advance); without it the same step can
    /// run again, over the same places.
    ///
    /// # Errors
    /// A sentence when a sequence of `parts` was not begun here, or cannot go on.
    pub fn run(
        &mut self,
        model: &dyn PagedModel,
        engine: &ComputeEngine,
        parts: &mut [Part<'_>],
    ) -> Result<Option<Tensor>, String> {
        let mut total_rows = 0usize;
        let mut total_outputs = 0usize;
        for part in parts.iter() {
            total_rows = total_rows
                .checked_add(part.ids.len())
                .ok_or_else(|| "step row count overflows".to_string())?;
            if !part.ids.is_empty() {
                let add = match part.logits {
                    Wanted::None => 0,
                    Wanted::Last => 1,
                    Wanted::All => part.ids.len(),
                };
                total_outputs = total_outputs
                    .checked_add(add)
                    .ok_or_else(|| "step output row count overflows".to_string())?;
            }
        }
        if total_rows > 0 {
            for shape in &self.cache.layout.shapes {
                let width = shape
                    .heads
                    .checked_mul(shape.head_dim)
                    .ok_or_else(|| "attention width overflows".to_string())?;
                let limit =
                    ComputeEngine::storage_binding_limit(&self.cache.homes[shape.device].ctx);
                check_row_binding("attention activations", total_rows, width, limit)?;
            }
            if total_outputs > 0 {
                if let Some(vocab) = model.vocab_size() {
                    let limit = ComputeEngine::storage_binding_limit(model.device());
                    check_row_binding("logits", total_outputs, vocab, limit)?;
                }
            }
        }
        for (i, part) in parts.iter_mut().enumerate() {
            if let Err(err) = self.book.extend(part.sequence, part.ids.len()) {
                for prev in &mut parts[..i] {
                    self.book.discard_uncommitted(prev.sequence);
                }
                return Err(err);
            }
        }
        if total_rows == 0 {
            return Ok(None);
        }
        let rows: Vec<(&Sequence, usize)> = parts
            .iter()
            .filter(|p| !p.ids.is_empty())
            .map(|p| (&*p.sequence, p.ids.len()))
            .collect();
        let verify_mask: Vec<bool> = parts
            .iter()
            .filter(|p| !p.ids.is_empty())
            .map(|p| p.logits == Wanted::All && p.ids.len() > 1)
            .collect();
        let has_verify = verify_mask.iter().any(|&v| v);
        let verify_gen = if has_verify {
            let gen = self.next_verify_gen;
            self.next_verify_gen = self
                .next_verify_gen
                .checked_add(1)
                .ok_or_else(|| "verification generation counter overflowed".to_string())?;
            gen
        } else {
            0
        };
        let groups = match self.rows(&rows, false, |_| true) {
            Ok(groups) => groups,
            Err(err) => {
                for part in parts.iter_mut() {
                    self.book.discard_uncommitted(part.sequence);
                }
                return Err(err);
            }
        };
        let states = match self.state_rows(&rows) {
            Ok(states) => states,
            Err(err) => {
                for part in parts.iter_mut() {
                    self.book.discard_uncommitted(part.sequence);
                }
                return Err(err);
            }
        };
        let (mut ids, mut positions, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        for part in parts.iter() {
            if part.ids.is_empty() {
                continue;
            }
            let first = part.sequence.len();
            let row = ids.len() as u32;
            ids.extend_from_slice(part.ids);
            positions.extend((first..first + part.ids.len()).map(|p| p as u32));
            let end = ids.len() as u32;
            match part.logits {
                Wanted::None => {}
                Wanted::Last => outputs.push(end - 1),
                Wanted::All => outputs.extend(row..end),
            }
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let step = Step {
            cache: &self.cache,
            groups: &groups,
            draft_depths: &[],
            states: states.as_ref(),
            verify_mask: &verify_mask,
            cache_id: self.cache_id,
            verify_gen,
            positions: &positions,
        };
        // Track cooperative kernel dispatches on CPU (0 GPU waits when no cooperative
        // kernel runs, 1 wait per step after forward_step, including the output head,
        // when one does). On an overflow, permanently disable cooperative kernels on the
        // overflowing engine(s) with a warning and rerun forward_step once on f32.
        let run_result: Result<Tensor, String> = (|| {
            let dispatches_before =
                coop_dispatches_snapshot(&self.cache.homes, &mut self.last_coop_overflows, engine)?;
            let first_res = no_grad(|| model.forward_step(engine, &ids, step, &outputs));
            let overflowed = check_coop_overflows(
                &self.cache.homes,
                &mut self.last_coop_overflows,
                engine,
                &dispatches_before,
                "paged step",
                "repeating on the f32 kernels",
            )?;
            if overflowed {
                no_grad(|| model.forward_step(engine, &ids, step, &outputs))
            } else {
                first_res
            }
        })();
        let logits = match run_result {
            Ok(logits) => logits,
            Err(err) => {
                for part in parts.iter_mut() {
                    self.book.discard_uncommitted(part.sequence);
                }
                return Err(err);
            }
        };
        for (part, &is_verify) in parts
            .iter_mut()
            .filter(|p| !p.ids.is_empty())
            .zip(&verify_mask)
        {
            part.sequence.ran_tokens(part.ids);
            part.sequence
                .set_verify_gen(is_verify.then_some(verify_gen));
        }
        Ok((!outputs.is_empty()).then_some(logits))
    }

    /// Runs `drafter` over one block for each `(sequence, last_token)` in `blocks` that
    /// can obtain temporary pages (taking free physical pages or growing within memory
    /// caps). A sequence that cannot get a page goes without a draft while sibling
    /// sequences still draft.
    ///
    /// # Errors
    /// A sentence when a sequence does not belong to this cache, the drafter's layers do
    /// not match this cache, the block size is invalid, or the device refuses a kernel.
    pub fn draft(
        &mut self,
        drafter: &dyn Drafter,
        engine: &ComputeEngine,
        blocks: &mut [(&mut Sequence, u32)],
    ) -> Result<DraftPass, String> {
        if self.cache.has_states() && !drafter.supports_states() {
            return Err("a draft head cannot run beside layers that keep a state".to_string());
        }
        if blocks.is_empty() {
            return Ok(DraftPass {
                tensors: Vec::new(),
                included: Vec::new(),
            });
        }
        let layers = drafter.layers();
        let of = self
            .cache
            .layout
            .layers
            .get(layers.clone())
            .ok_or_else(|| {
                format!(
                    "the drafter reads layers {layers:?} of a cache with {} layers",
                    self.cache.layout.layers.len()
                )
            })?
            .to_vec();
        let rows = drafter.block();
        if rows == 0 {
            return Err("the drafter block size must be at least 1".into());
        }
        for (sequence, _) in blocks.iter() {
            self.book.check_owner(sequence)?;
        }
        let runs = |g| of.iter().any(|(group, _)| *group == g);
        if drafter.autoregressive() {
            let depths = rows.saturating_sub(1);
            if depths == 0 {
                return Ok(DraftPass {
                    tensors: Vec::new(),
                    included: Vec::new(),
                });
            }
            let mut included = Vec::with_capacity(blocks.len());
            let mut extend_err = None;
            for (i, (sequence, _)) in blocks.iter_mut().enumerate() {
                if sequence.is_empty() {
                    continue;
                }
                if let Some(max_pos) = self.max_positions {
                    if sequence.len().saturating_add(depths.saturating_sub(1)) > max_pos {
                        continue;
                    }
                }
                let mut fit = match self.book.extend_draft(sequence, depths, runs) {
                    Ok(fit) => fit,
                    Err(err) => {
                        extend_err = Some(err);
                        break;
                    }
                };
                if !fit && self.book.pages() != self.caps {
                    let shortage = match self.book.draft_shortage(sequence, depths, runs) {
                        Ok(shortage) => shortage,
                        Err(err) => {
                            extend_err = Some(err);
                            break;
                        }
                    };
                    let want: Vec<usize> = self
                        .book
                        .pages()
                        .iter()
                        .zip(&self.caps)
                        .zip(&shortage)
                        .map(|((&cur, &cap), &need)| {
                            if need == 0 {
                                cur
                            } else {
                                (cur + need).max(cur * 2).min(cap)
                            }
                        })
                        .collect();
                    if want != self.book.pages() {
                        self.cache.grow(engine, &want);
                        self.book.grow(&want);
                        fit = match self.book.extend_draft(sequence, depths, runs) {
                            Ok(fit) => fit,
                            Err(err) => {
                                extend_err = Some(err);
                                break;
                            }
                        };
                    }
                }
                if fit {
                    included.push(i);
                }
            }
            if let Some(err) = extend_err {
                for &j in &included {
                    self.book.discard_uncommitted(blocks[j].0);
                }
                return Err(err);
            }
            if included.is_empty() {
                return Ok(DraftPass {
                    tensors: Vec::new(),
                    included,
                });
            }
            let active_last: Vec<u32> = included.iter().map(|&i| blocks[i].1).collect();
            let seqs: Vec<&Sequence> = included.iter().map(|&i| &*blocks[i].0).collect();
            let state_parts: Vec<(&Sequence, usize)> = seqs.iter().map(|&s| (s, 1)).collect();
            let states = match self.state_rows(&state_parts) {
                Ok(states) => states,
                Err(err) => {
                    for &i in &included {
                        self.book.discard_uncommitted(blocks[i].0);
                    }
                    return Err(err);
                }
            };
            let draft_depths = match self.draft_depth_rows(&seqs, depths, runs) {
                Ok(draft_depths) => draft_depths,
                Err(err) => {
                    for &i in &included {
                        self.book.discard_uncommitted(blocks[i].0);
                    }
                    return Err(err);
                }
            };
            let positions: Vec<u32> = (0..depths)
                .flat_map(|d| seqs.iter().map(move |s| (s.len() - 1 + d) as u32))
                .collect();
            let dispatches_before =
                coop_dispatches_snapshot(&self.cache.homes, &mut self.last_coop_overflows, engine)?;
            let step = Step {
                cache: &self.cache,
                groups: &[],
                draft_depths: &draft_depths,
                states: states.as_ref(),
                verify_mask: &[],
                cache_id: self.cache_id,
                verify_gen: 0,
                positions: &positions,
            };
            let draft_res = no_grad(|| drafter.draft_step(engine, &active_last, step));
            let overflow_res = check_coop_overflows(
                &self.cache.homes,
                &mut self.last_coop_overflows,
                engine,
                &dispatches_before,
                "draft pass",
                "discarding the draft pass",
            );
            for &i in &included {
                self.book.discard_uncommitted(blocks[i].0);
            }
            if overflow_res? {
                return Ok(DraftPass {
                    tensors: Vec::new(),
                    included: Vec::new(),
                });
            }
            let tensors = draft_res?;
            return Ok(DraftPass { tensors, included });
        }
        let mut included = Vec::with_capacity(blocks.len());
        let mut extend_err = None;
        for (i, (sequence, _)) in blocks.iter_mut().enumerate() {
            if let Some(max_pos) = self.max_positions {
                if sequence.len().saturating_add(rows) > max_pos {
                    continue;
                }
            }
            let mut fit = match self.book.extend_draft(sequence, rows, runs) {
                Ok(fit) => fit,
                Err(err) => {
                    extend_err = Some(err);
                    break;
                }
            };
            if !fit && self.book.pages() != self.caps {
                let shortage = match self.book.draft_shortage(sequence, rows, runs) {
                    Ok(shortage) => shortage,
                    Err(err) => {
                        extend_err = Some(err);
                        break;
                    }
                };
                let want: Vec<usize> = self
                    .book
                    .pages()
                    .iter()
                    .zip(&self.caps)
                    .zip(&shortage)
                    .map(|((&cur, &cap), &need)| {
                        if need == 0 {
                            cur
                        } else {
                            (cur + need).max(cur * 2).min(cap)
                        }
                    })
                    .collect();
                if want != self.book.pages() {
                    self.cache.grow(engine, &want);
                    self.book.grow(&want);
                    fit = match self.book.extend_draft(sequence, rows, runs) {
                        Ok(fit) => fit,
                        Err(err) => {
                            extend_err = Some(err);
                            break;
                        }
                    };
                }
            }
            if fit {
                included.push(i);
            }
        }
        if let Some(err) = extend_err {
            for &j in &included {
                self.book.discard_uncommitted(blocks[j].0);
            }
            return Err(err);
        }
        if included.is_empty() {
            return Ok(DraftPass {
                tensors: Vec::new(),
                included,
            });
        }
        let last: Vec<u32> = included.iter().map(|&i| blocks[i].1).collect();
        let parts: Vec<(&Sequence, usize)> =
            included.iter().map(|&i| (&*blocks[i].0, rows)).collect();
        let groups = match self.rows(&parts, true, runs) {
            Ok(groups) => groups,
            Err(err) => {
                for &i in &included {
                    self.book.discard_uncommitted(blocks[i].0);
                }
                return Err(err);
            }
        };
        let positions: Vec<u32> = parts
            .iter()
            .flat_map(|(s, _)| (s.len()..s.len() + rows).map(|p| p as u32))
            .collect();
        let dispatches_before =
            coop_dispatches_snapshot(&self.cache.homes, &mut self.last_coop_overflows, engine)?;
        let step = Step {
            cache: &self.cache,
            groups: &groups,
            draft_depths: &[],
            states: None,
            verify_mask: &[],
            cache_id: self.cache_id,
            verify_gen: 0,
            positions: &positions,
        };
        let draft_res = no_grad(|| drafter.draft_step(engine, &last, step));
        let overflow_res = check_coop_overflows(
            &self.cache.homes,
            &mut self.last_coop_overflows,
            engine,
            &dispatches_before,
            "draft pass",
            "discarding the draft pass",
        );
        // Release temporary draft pages unconditionally so borrowed free pages return
        // to the pool immediately for sibling conversations and never get pinned by `keep`.
        for &i in &included {
            self.book.discard_uncommitted(blocks[i].0);
        }
        if overflow_res? {
            return Ok(DraftPass {
                tensors: Vec::new(),
                included: Vec::new(),
            });
        }
        let tensors = draft_res?;
        Ok(DraftPass { tensors, included })
    }

    /// Takes `ids`, the first tokens of a part that [`run`](Self::run) has run, into their
    /// sequence. What the step wrote for the others is written over by the next.
    ///
    /// # Errors
    /// Returns an error if `sequence` was not begun in this cache or if `ids` did not run
    /// in the preceding [`run`](Self::run) call.
    pub fn advance(&mut self, sequence: &mut Sequence, ids: &[u32]) -> Result<(), String> {
        let state_to = sequence.states().map(|[_, to]| to);
        self.book.advance(sequence, ids)?;
        if let (Some(cb), Some(to)) = (self.on_state_release.as_ref(), state_to) {
            cb(to);
        }
        sequence.set_verify_gen(None);
        Ok(())
    }

    /// As [`advance`](Self::advance), replaying partial state updates via
    /// [`PagedModel::commit_partial_states`] when `sequence` is stateful and `ids` is a
    /// strict non-empty prefix of the rows that [`run`](Self::run) just executed.
    ///
    /// # Errors
    /// When `sequence` does not belong to this cache, `ids` did not run in the preceding
    /// step, the preceding step did not save replay scratch, or partial state replay fails
    /// on the device.
    pub fn advance_model(
        &mut self,
        model: &dyn PagedModel,
        engine: &ComputeEngine,
        sequence: &mut Sequence,
        ids: &[u32],
    ) -> Result<(), String> {
        self.advance_model_with(
            |commit| no_grad(|| model.commit_partial_states(engine, commit)),
            sequence,
            ids,
        )
    }

    fn advance_model_with(
        &mut self,
        commit_partial: impl FnOnce(PartialStateCommit<'_>) -> Result<(), String>,
        sequence: &mut Sequence,
        ids: &[u32],
    ) -> Result<(), String> {
        self.book.validate_advance(sequence, ids)?;
        let start_pos = sequence.len();
        let accepted = ids.len();
        let state_to = sequence.states().map(|[_, to]| to);
        if self.cache.has_states() && accepted > 0 && start_pos + accepted < sequence.ran_end() {
            let verify_gen = sequence.verify_gen().ok_or_else(|| {
                "cannot commit partial state: preceding run() did not save verification scratch (requires Wanted::All with more than one token)".to_string()
            })?;
            let [from, to] = sequence
                .states()
                .ok_or_else(|| "a sequence was not begun in this cache".to_string())?;
            let commit = PartialStateCommit {
                cache_id: self.cache_id,
                verify_gen,
                from_place: (start_pos > 0).then_some(from),
                to_place: to,
                start_pos,
                accepted,
                prev_tokens: self.prev_tokens_of(sequence),
                states: &self.cache.states.tensors,
            };
            commit_partial(commit)?;
            sequence.ran(accepted);
        }
        self.book.advance(sequence, ids)?;
        if let (Some(cb), Some(to)) = (self.on_state_release.as_ref(), state_to) {
            cb(to);
        }
        sequence.set_verify_gen(None);
        Ok(())
    }
    /// Takes `ids` into `sequence` without running them, so that a benchmark has a long
    /// sequence at once: their keys and values are whatever the pages held.
    ///
    /// # Errors
    /// Returns an error if `sequence` cannot be extended through all of `ids`.
    #[doc(hidden)]
    pub fn pretend(&mut self, sequence: &mut Sequence, ids: &[u32]) -> Result<(), String> {
        for ids in ids.chunks(self.limits.chunk) {
            self.book.extend(sequence, ids.len())?;
            self.book.advance(sequence, ids)?;
        }
        sequence.pretend();
        Ok(())
    }

    /// Makes places for the state of a whole sequence that is to be kept, up to the part of
    /// the memory that they may take. Without a free one an older state goes for it.
    fn place_for_state(&mut self, engine: &ComputeEngine) {
        let mut pages = self.book.pages();
        let held = self.book.held().last().copied();
        let last = pages.last_mut().zip(held.zip(self.caps.last().copied()));
        if let Some((has, (held, cap))) = last.filter(|_| self.cache.has_states()) {
            if held >= *has && *has < cap {
                *has = (2 * *has).clamp(1, cap);
                self.cache.grow(engine, &pages);
                self.book.grow(&pages);
            }
        }
    }

    /// Keeps the state of `sequence` for the next turn of its conversation.
    pub fn keep(&mut self, engine: &ComputeEngine, sequence: &Sequence) {
        if self.book.check_owner(sequence).is_err() {
            return;
        }
        self.place_for_state(engine);
        let copy = self.book.keep(sequence);
        self.copy_state(engine, copy);
    }

    /// Keeps the state of `sequence` for other conversations with the same start.
    pub fn keep_branch(&mut self, engine: &ComputeEngine, sequence: &Sequence) {
        if self.book.check_owner(sequence).is_err() {
            return;
        }
        self.place_for_state(engine);
        let copy = self.book.keep_branch(sequence);
        self.copy_state(engine, copy);
    }

    /// Whether the model has layers that keep a state of the whole sequence. A prompt then
    /// goes on only from a state whose tokens it has all of, so it is worth keeping one
    /// where the next prompt will part from this one.
    #[must_use]
    pub fn has_states(&self) -> bool {
        self.cache.has_states()
    }

    /// Ends `sequence`.
    pub fn finish(&mut self, sequence: Sequence) {
        if self.book.check_owner(&sequence).is_ok() {
            if let (Some(cb), Some([_, to])) = (self.on_state_release.as_ref(), sequence.states()) {
                cb(to);
            }
        }
        self.book.finish(sequence);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::{
        check_row_binding, resolve_paged_cache_dtype, CacheLimits, Conversations, LayerShape,
        PageBook, PagedCache, PagedModel, Part, StateShape, Step, Wanted,
    };
    use ferrotensor_autograd::Tensor;
    use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext, PAGE};
    use std::sync::{Arc, Mutex};

    #[test]
    fn f16_paged_cache_falls_back_to_f32_when_only_f32_is_ready() {
        assert_eq!(
            resolve_paged_cache_dtype(DType::FP16, || false, || true),
            Ok(DType::FP32)
        );
        assert_eq!(
            resolve_paged_cache_dtype(DType::FP16, || true, || true),
            Ok(DType::FP16)
        );
        assert_eq!(
            resolve_paged_cache_dtype(DType::FP16, || false, || false),
            Ok(DType::FP16)
        );
        assert_eq!(
            resolve_paged_cache_dtype(DType::FP32, || false, || true),
            Ok(DType::FP32)
        );
        assert!(resolve_paged_cache_dtype(DType::Q4, || true, || true).is_err());
    }

    #[test]
    fn advance_errors_preserve_verify_gen_and_state_without_releasing() {
        let shapes = [LayerShape {
            heads: 2,
            kv_heads: 1,
            head_dim: 16,
            window: None,
            device: 0,
            draft: false,
            page_aux_f32: 0,
            aux_group_tokens: 0,
        }];
        let cache = PagedCache::new(
            Vec::new(),
            &shapes,
            vec![StateShape { values: [4, 4] }],
            DType::FP32,
            0,
        );
        let book = PageBook::new(&cache.layout.groups, &[4, 4], 16).with_states();
        let released: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let released_cb = released.clone();
        let mut convs = Conversations {
            cache_id: 1,
            next_verify_gen: 1,
            cache,
            book,
            limits: CacheLimits {
                bytes: 1 << 20,
                context: PAGE,
                chunk: 16,
                dtype: DType::FP32,
                max_states: Some(4),
            },
            caps: vec![4, 4],
            max_positions: Some(PAGE),
            last_coop_overflows: Vec::new(),
            on_drop: None,
            on_state_release: Some(Box::new(move |to| {
                released_cb.lock().unwrap().push(to);
            })),
        };

        let mut seq = convs.book.begin(&[10, 20, 30], 16).expect("begin").sequence;
        let orig_states = seq.states().expect("stateful sequence");
        convs.book.extend(&mut seq, 3).expect("extend");
        seq.ran_tokens(&[10, 20, 30]);
        seq.set_verify_gen(Some(7));

        // Mismatched ids in advance(): must fail without releasing state or clearing verify_gen.
        assert!(convs.advance(&mut seq, &[10, 99]).is_err());
        assert_eq!(seq.verify_gen(), Some(7));
        assert_eq!(seq.states(), Some(orig_states));
        assert_eq!(seq.ran_end(), 3);
        assert!(released.lock().unwrap().is_empty());

        // Mismatched ids in advance_model(): must fail BEFORE partial state commit or release.
        let mut commits = 0usize;
        assert!(convs
            .advance_model_with(
                |_| {
                    commits += 1;
                    Ok(())
                },
                &mut seq,
                &[10, 99],
            )
            .is_err());
        assert_eq!(commits, 0, "mismatched ids must not invoke partial commit");
        assert_eq!(seq.verify_gen(), Some(7));
        assert_eq!(seq.states(), Some(orig_states));
        assert_eq!(seq.ran_end(), 3);
        assert!(released.lock().unwrap().is_empty());

        // Failing partial state commit: must not mutate ran_end, release state, or clear verify_gen.
        assert!(convs
            .advance_model_with(
                |_| {
                    commits += 1;
                    Err("simulated device failure".to_string())
                },
                &mut seq,
                &[10, 20],
            )
            .is_err());
        assert_eq!(commits, 1);
        assert_eq!(seq.len(), 0);
        assert_eq!(seq.verify_gen(), Some(7));
        assert_eq!(seq.states(), Some(orig_states));
        assert_eq!(seq.ran_end(), 3);
        assert!(released.lock().unwrap().is_empty());

        // Valid partial advance_model(): commits partial state, swaps states, releases pre-swap
        // target place, and clears verify_gen.
        convs
            .advance_model_with(
                |commit| {
                    commits += 1;
                    assert_eq!(commit.verify_gen, 7);
                    assert_eq!(commit.to_place, orig_states[1]);
                    assert_eq!(commit.accepted, 2);
                    Ok(())
                },
                &mut seq,
                &[10, 20],
            )
            .expect("valid partial advance_model");
        assert_eq!(commits, 2);
        assert_eq!(seq.len(), 2);
        assert_eq!(seq.verify_gen(), None);
        assert_eq!(seq.states(), Some([orig_states[1], orig_states[0]]));
        assert_eq!(*released.lock().unwrap(), vec![orig_states[1]]);

        // After discard_uncommitted: both advance() and advance_model() fail without side effects.
        convs.book.extend(&mut seq, 2).expect("extend 2");
        seq.ran_tokens(&[40, 50]);
        seq.set_verify_gen(Some(11));
        convs.book.discard_uncommitted(&mut seq);
        assert!(convs.advance(&mut seq, &[40]).is_err());
        assert_eq!(seq.verify_gen(), Some(11));
        assert_eq!(*released.lock().unwrap(), vec![orig_states[1]]);
        assert!(convs
            .advance_model_with(
                |_| {
                    commits += 1;
                    Ok(())
                },
                &mut seq,
                &[40],
            )
            .is_err());
        assert_eq!(commits, 2);
        assert_eq!(seq.verify_gen(), Some(11));
        assert_eq!(*released.lock().unwrap(), vec![orig_states[1]]);
    }

    #[test]
    fn step_binding_check_reports_how_many_rows_fit() {
        // 49,152-vocab logits under a 128 MiB storage binding limit: 682 rows fit, 683 fail.
        let limit = 128u64 << 20;
        assert!(check_row_binding("logits", 682, 49_152, limit).is_ok());
        let err = check_row_binding("logits", 683, 49_152, limit)
            .expect_err("683 rows of 49,152 f32 logits must exceed 128 MiB");
        assert!(
            err.contains("at most 682 rows fit"),
            "error must state how many rows fit: {err}"
        );
    }

    struct SingleLayerPagedModel {
        ctx: Arc<WgpuContext>,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        vocab: usize,
    }

    impl PagedModel for SingleLayerPagedModel {
        fn device(&self) -> &Arc<WgpuContext> {
            &self.ctx
        }

        fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
            Ok(vec![LayerShape {
                heads: self.heads,
                kv_heads: self.kv_heads,
                head_dim: self.head_dim,
                window: None,
                device: 0,
                draft: false,
                page_aux_f32: 0,
                aux_group_tokens: 0,
            }])
        }

        fn vocab_size(&self) -> Option<usize> {
            Some(self.vocab)
        }

        fn forward_step(
            &self,
            engine: &ComputeEngine,
            ids: &[u32],
            step: Step<'_>,
            outputs: &[u32],
        ) -> Result<Tensor, String> {
            let layer = step.layer(0)?;
            let rows = ids.len();
            let width = self.heads * self.head_dim;
            let kv_width = self.kv_heads * self.head_dim;
            let q_data: Vec<f32> = (0..rows * width)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                .collect();
            let kv_data: Vec<f32> = (0..rows * kv_width)
                .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
                .collect();
            let q = UnifiedTensor::new(&self.ctx, &q_data, &[rows, width]);
            let k = UnifiedTensor::new(&self.ctx, &kv_data, &[rows, kv_width]);
            let v = UnifiedTensor::new(&self.ctx, &kv_data, &[rows, kv_width]);
            engine.paged_store(
                &self.ctx,
                layer.rows,
                (&k, &v),
                (&layer.cache.key, &layer.cache.value, self.kv_heads),
            )?;
            let out = UnifiedTensor::empty(&self.ctx, &[rows, width]);
            engine.paged_attention(
                &self.ctx,
                layer.rows,
                &q,
                (&layer.cache.key, &layer.cache.value, self.kv_heads),
                &out,
            )?;
            if outputs.is_empty() {
                Ok(Tensor::frozen(self.ctx.clone(), out))
            } else {
                let logits = UnifiedTensor::zeros(&self.ctx, &[outputs.len(), self.vocab]);
                Ok(Tensor::frozen(self.ctx.clone(), logits))
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn runtime_f16_cache_fallback_to_f32_and_wanted_all_binding_limit_on_gpu() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let model = SingleLayerPagedModel {
            ctx: ctx.clone(),
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            vocab: 256,
        };
        let limits = CacheLimits {
            bytes: 4 << 20,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP16,
            max_states: None,
        };
        // Simulate an adapter where f16 paged attention is unavailable while f32 works:
        // Conversations must fall back to an actual f32 GPU cache and run cleanly.
        let mut fallback =
            Conversations::new_with_ready(&model, &engine, limits, |cache, shape, half| {
                if half {
                    false
                } else {
                    let (c, e) = cache.homes[shape.device].on(&engine);
                    e.paged_attention_ready(c, (shape.heads, shape.kv_heads, shape.head_dim), false)
                }
            })
            .expect("f16 cache must fall back to f32 at runtime");
        assert_eq!(fallback.limits().dtype, DType::FP32);
        assert_eq!(fallback.cache.dtype, DType::FP32);

        let mut seq = fallback
            .begin(&engine, &[1, 2, 3, 4], 16)
            .expect("begin")
            .sequence;
        let out = fallback
            .run(
                &model,
                &engine,
                &mut [Part {
                    sequence: &mut seq,
                    ids: &[1, 2, 3, 4],
                    logits: Wanted::Last,
                }],
            )
            .expect("f32 fallback cache must run cleanly")
            .expect("logits returned");
        assert_eq!(out.data.shape, [1, 256]);
        assert_eq!(fallback.cache.pools[0][0].key.dtype, DType::FP32);
        fallback.advance(&mut seq, &[1, 2, 3, 4]).expect("advance");
        fallback.finish(seq);

        // Oversized Wanted::All logits must return Err naming how many rows fit before wgpu panics.
        let limit = ComputeEngine::storage_binding_limit(&ctx);
        // Choose a large vocab so 4 rows exceed the storage binding limit.
        let huge_vocab = (limit / 12 + 1) as usize;
        let big_model = SingleLayerPagedModel {
            ctx: ctx.clone(),
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            vocab: huge_vocab,
        };
        let mut big_cache = Conversations::new(
            &big_model,
            &engine,
            CacheLimits {
                bytes: 4 << 20,
                context: PAGE,
                chunk: PAGE,
                dtype: DType::FP32,
                max_states: None,
            },
        )
        .expect("cache");
        let mut big_seq = big_cache
            .begin(&engine, &[1, 2, 3, 4], 16)
            .expect("begin")
            .sequence;
        let err = big_cache
            .run(
                &big_model,
                &engine,
                &mut [Part {
                    sequence: &mut big_seq,
                    ids: &[1, 2, 3, 4],
                    logits: Wanted::All,
                }],
            )
            .expect_err("Wanted::All above storage binding limit must fail cleanly");
        assert!(
            err.contains("at most") && err.contains("rows fit"),
            "expected row limit guidance, got: {err}"
        );
        // Failed run must leave zero uncommitted tokens so advance also fails cleanly.
        assert!(big_cache.advance(&mut big_seq, &[1, 2, 3, 4]).is_err());
        big_cache.finish(big_seq);
    }
}
