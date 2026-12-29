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
    /// Optional auxiliary `f32` values stored per 128-token page alongside K and V (such
    /// as QSA completed group keys `[32, 128]` = `4096` `f32`s); `0` when unused.
    pub page_aux_f32: usize,
    /// Number of tokens represented by one auxiliary group inside a page (for example
    /// `config.indexer.group` for QSA); `0` when `page_aux_f32 == 0`.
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

    /// The draft head of the model, when it has one.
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

    /// What layer `layer` sees of the step, or `None` when the layer's group has zero
    /// rows in this step (such as a draft group on a 1-token initial prompt).
    #[must_use]
    pub fn try_layer(&self, layer: usize) -> Option<LayerStep<'a>> {
        let (group, column) = self.cache.layout.layers[layer];
        let rows = self.groups.get(group)?.as_ref()?;
        let pool = self.cache.layout.groups[group].pool;
        Some(LayerStep {
            rows,
            cache: &self.cache.pools[pool][column],
            aux: self.cache.aux_pools[pool][column].as_ref(),
        })
    }

    /// What layer `layer` sees of the step.
    #[expect(
        clippy::panic,
        reason = "a step has the groups of every layer that its pass runs"
    )]
    #[must_use]
    pub fn layer(&self, layer: usize) -> LayerStep<'a> {
        let Some(step) = self.try_layer(layer) else {
            panic!("the step has no rows for layer {layer}");
        };
        step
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
                // A new buffer reads as zeros. The kernels multiply what lies past a
                // sequence by a weight of zero, so it must never be an infinity.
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
        let cache = PagedCache::new(
            homes,
            &shapes,
            states,
            limits.dtype,
            model.state_pad_token(),
        );
        let half = match limits.dtype {
            DType::FP32 => false,
            DType::FP16 => true,
            other => return Err(format!("a cache cannot be stored as {other:?}")),
        };
        for g in &cache.layout.shapes {
            let shape = (g.heads, g.kv_heads, g.head_dim);
            let (ctx, engine) = cache.homes[g.device].on(engine);
            if !engine.paged_attention_ready(ctx, shape, half) {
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
        Ok(Self {
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            next_verify_gen: 1,
            cache,
            book,
            limits,
            caps,
        })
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
        let need = self.book.need(total.max(prompt.len()));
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
    /// sequences go on with [`advance`](Self::advance) or
    /// [`advance_model`](Self::advance_model); without it the same step can run again,
    /// over the same places.
    ///
    /// # Errors
    /// A sentence when a sequence of `parts` was not begun here, or cannot go on.
    pub fn run(
        &mut self,
        model: &dyn PagedModel,
        engine: &ComputeEngine,
        parts: &mut [Part<'_>],
    ) -> Result<Option<Tensor>, String> {
        let mut non_empty = false;
        for part in parts.iter_mut() {
            if part.ids.is_empty() {
                continue;
            }
            non_empty = true;
            self.book.extend(part.sequence, part.ids.len());
        }
        if !non_empty {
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
        let groups = self.rows(&rows, false, |_| true)?;
        let states = self.state_rows(&rows)?;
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
        let logits = no_grad(|| model.forward_step(engine, &ids, step, &outputs))?;
        for (part, &is_verify) in parts
            .iter_mut()
            .filter(|p| !p.ids.is_empty())
            .zip(&verify_mask)
        {
            part.sequence.ran(part.ids.len());
            part.sequence
                .set_verify_gen(is_verify.then_some(verify_gen));
        }
        Ok((!outputs.is_empty()).then_some(logits))
    }

    /// The pass of a draft head after the token of each of `blocks`, whose sequences hold
    /// every token before it: the tensors that [`Drafter::choose`] makes the proposals
    /// from once they are read back. Nothing joins the sequences: a step with the token
    /// and its proposals does that.
    ///
    /// # Errors
    /// What the device refuses.
    pub fn draft(
        &mut self,
        drafter: &dyn Drafter,
        engine: &ComputeEngine,
        blocks: &mut [(&mut Sequence, u32)],
    ) -> Result<Vec<UnifiedTensor>, String> {
        if self.cache.has_states() && !drafter.supports_states() {
            return Err("a draft head cannot run beside layers that keep a state".to_string());
        }
        if blocks.is_empty() {
            return Ok(Vec::new());
        }
        let layers = drafter.layers();
        let of = &self.cache.layout.layers[layers];
        let runs = |g| of.iter().any(|(group, _)| *group == g);
        if drafter.autoregressive() {
            let depths = drafter.block().saturating_sub(1);
            if depths == 0 {
                return Ok(Vec::new());
            }
            let active: Vec<usize> = blocks
                .iter()
                .enumerate()
                .filter_map(|(i, (s, _))| (!s.is_empty()).then_some(i))
                .collect();
            if active.is_empty() {
                return Ok(Vec::new());
            }
            for &idx in &active {
                self.book.extend(blocks[idx].0, depths);
            }
            let active_last: Vec<u32> = active.iter().map(|&i| blocks[i].1).collect();
            let seqs: Vec<&Sequence> = active.iter().map(|&i| &*blocks[i].0).collect();
            let state_parts: Vec<(&Sequence, usize)> = seqs.iter().map(|&s| (s, 1)).collect();
            let states = self.state_rows(&state_parts)?;
            let draft_depths = self.draft_depth_rows(&seqs, depths, runs)?;
            let positions: Vec<u32> = (0..depths)
                .flat_map(|d| seqs.iter().map(move |s| (s.len() - 1 + d) as u32))
                .collect();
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
            let active_out = no_grad(|| drafter.draft_step(engine, &active_last, step))?;
            if active.len() == blocks.len() {
                return Ok(active_out);
            }
            let ctx = &self.cache.homes[0].ctx;
            return active_out
                .into_iter()
                .map(|tensor| {
                    if tensor.shape.len() != 2
                        || tensor.shape[0] != active.len()
                        || tensor.dtype != DType::FP32
                    {
                        return Err(format!(
                            "unexpected drafter shape {:?} ({:?}) for {} active sequences",
                            tensor.shape,
                            tensor.dtype,
                            active.len()
                        ));
                    }
                    let row_elems = tensor.shape[1];
                    let row_bytes = row_elems
                        .checked_mul(4)
                        .ok_or_else(|| "drafter output row bytes overflow".to_string())?;
                    let full = UnifiedTensor::zeros(ctx, &[blocks.len(), row_elems]);
                    for (src_row, &dst_row) in active.iter().enumerate() {
                        engine.copy_tensor_slice(
                            ctx,
                            &tensor,
                            src_row * row_bytes,
                            &full,
                            dst_row * row_bytes,
                            row_bytes,
                        );
                    }
                    Ok(full)
                })
                .collect();
        }
        let last: Vec<u32> = blocks.iter().map(|(_, id)| *id).collect();
        let rows = drafter.block();
        for (sequence, _) in blocks.iter_mut() {
            self.book.extend(sequence, rows);
        }
        let parts: Vec<(&Sequence, usize)> = blocks.iter().map(|(s, _)| (&**s, rows)).collect();
        let groups = self.rows(&parts, true, runs)?;
        let positions: Vec<u32> = parts
            .iter()
            .flat_map(|(s, _)| (s.len()..s.len() + rows).map(|p| p as u32))
            .collect();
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
        no_grad(|| drafter.draft_step(engine, &last, step))
    }

    /// Discards pages extended for an aborted draft pass and clears any uncommitted
    /// tail slots written on the current partial draft page of each sequence in `blocks`.
    pub fn discard_draft(&mut self, drafter: &dyn Drafter, blocks: &mut [(&mut Sequence, u32)]) {
        let of = &self.cache.layout.layers[drafter.layers()];
        let elem_bytes = match self.cache.dtype {
            DType::FP16 => 2usize,
            _ => 4usize,
        };
        let mut encoders: Vec<Option<ferrotensor_backend::wgpu::CommandEncoder>> =
            (0..self.cache.homes.len()).map(|_| None).collect();
        for (sequence, _) in blocks.iter_mut() {
            self.book.discard_uncommitted(sequence);
            for &(group, column) in of {
                let filled = self.book.group_filled_len(group, sequence.len());
                let in_page = filled % PAGE;
                if in_page == 0 {
                    continue;
                }
                let Some(place) = self.book.page_at(sequence, group, filled / PAGE) else {
                    continue;
                };
                let pool = self.cache.layout.groups[group].pool;
                let shape = &self.cache.layout.pools[pool].0;
                let ctx = &self.cache.homes[shape.device].ctx;
                let enc = encoders[shape.device].get_or_insert_with(|| {
                    ctx.flush();
                    ctx.device.create_command_encoder(
                        &ferrotensor_backend::wgpu::CommandEncoderDescriptor {
                            label: Some("discard_draft"),
                        },
                    )
                });
                let row_bytes = shape.head_dim * elem_bytes;
                let head_page_bytes = PAGE * row_bytes;
                let page_bytes = shape.kv_heads * head_page_bytes;
                let tail_bytes = ((PAGE - in_page) * row_bytes) as u64;
                if let Some(layer) = self.cache.pools[pool].get(column) {
                    for h in 0..shape.kv_heads {
                        let off = (place as usize * page_bytes
                            + h * head_page_bytes
                            + in_page * row_bytes) as u64;
                        enc.clear_buffer(layer.key.buffer(), off, Some(tail_bytes));
                        enc.clear_buffer(layer.value.buffer(), off, Some(tail_bytes));
                    }
                }
                if let Some(Some(aux)) = self.cache.aux_pools[pool].get(column) {
                    let group_tokens = shape.aux_group_tokens;
                    if group_tokens > 0 && PAGE.is_multiple_of(group_tokens) {
                        let qsa_groups = PAGE / group_tokens;
                        if shape.page_aux_f32 > 0 && shape.page_aux_f32.is_multiple_of(qsa_groups) {
                            let group_bytes = (shape.page_aux_f32 / qsa_groups) * 4;
                            let start_group = in_page / group_tokens;
                            let off = (place as usize * shape.page_aux_f32 * 4
                                + start_group * group_bytes)
                                as u64;
                            let len = ((qsa_groups - start_group) * group_bytes) as u64;
                            enc.clear_buffer(aux.buffer(), off, Some(len));
                        }
                    }
                }
            }
        }
        for (home, enc) in self.cache.homes.iter().zip(encoders) {
            if let Some(enc) = enc {
                home.ctx.queue.submit([enc.finish()]);
            }
        }
    }

    /// Takes `ids`, the first tokens of a part that [`run`](Self::run) has run, into their
    /// sequence. What the step wrote for the others is written over by the next.
    pub fn advance(&mut self, sequence: &mut Sequence, ids: &[u32]) {
        sequence.set_verify_gen(None);
        self.book.advance(sequence, ids);
    }

    /// As [`advance`](Self::advance), replaying partial state updates via
    /// [`PagedModel::commit_partial_states`] when `sequence` is stateful and `ids` is a
    /// strict non-empty prefix of the rows that [`run`](Self::run) just executed.
    ///
    /// # Errors
    /// When the preceding step did not save replay scratch, or partial state replay fails
    /// on the device.
    pub fn advance_model(
        &mut self,
        model: &dyn PagedModel,
        engine: &ComputeEngine,
        sequence: &mut Sequence,
        ids: &[u32],
    ) -> Result<(), String> {
        let start_pos = sequence.len();
        let accepted = ids.len();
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
            no_grad(|| model.commit_partial_states(engine, commit))?;
            sequence.ran(accepted);
        }
        sequence.set_verify_gen(None);
        self.book.advance(sequence, ids);
        Ok(())
    }

    /// Takes `ids` into `sequence` without running them, so that a benchmark has a long
    /// sequence at once: their keys and values are whatever the pages held.
    #[doc(hidden)]
    pub fn pretend(&mut self, sequence: &mut Sequence, ids: &[u32]) {
        for ids in ids.chunks(self.limits.chunk) {
            self.book.extend(sequence, ids.len());
            self.book.advance(sequence, ids);
        }
        sequence.pretend();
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
        self.place_for_state(engine);
        let copy = self.book.keep(sequence);
        self.copy_state(engine, copy);
    }

    /// Keeps the state of `sequence` for other conversations with the same start.
    pub fn keep_branch(&mut self, engine: &ComputeEngine, sequence: &Sequence) {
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
        self.book.finish(sequence);
    }
}
