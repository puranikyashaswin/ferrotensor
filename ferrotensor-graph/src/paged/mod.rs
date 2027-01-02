//! A key-value cache in pages, for a server that answers many conversations at
//! once and keeps their prompts.
//!
//! [`Conversations`] is the whole of it: [`begin`](Conversations::begin) starts a
//! sequence with whatever part of its prompt is in the cache already,
//! [`run`](Conversations::run) puts tokens of any number of sequences through the
//! model in one step, [`advance`](Conversations::advance) takes them into the
//! sequences, and [`keep`](Conversations::keep) leaves the state of a
//! sequence for the prompts to come. It works for every model that is a
//! [`PagedModel`].
//!
//! A layer whose output depends on one state of the whole sequence, which every token
//! changes, has such a state for each sequence beside the pages ([`StateShape`]). The
//! tokens of a step over such layers have to be taken all or not at all.

mod book;
mod draft;
mod layout;

pub use book::{Begin, Group, PageBook, PageCopy, Refused, Sequence, SpanAt, StateCopy};
pub use draft::{DraftPass, Drafter};

use layout::Layout;

use crate::KVCacheLayer;
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    ComputeEngine, DType, PagedRows, StateRows, StateSpan, UnifiedTensor, WgpuContext, PAGE,
};
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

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
    /// Device index for this layer; 0 for a single-device model.
    pub device: usize,
    /// Whether this layer belongs to a draft head whose KV positions lag
    /// the main sequence by 1 (`0..T.saturating_sub(1)`).
    pub draft: bool,
    /// Optional auxiliary `f32` values stored per 128-token page alongside K and V;
    /// `0` when unused.
    pub page_aux_f32: usize,
}

impl LayerShape {
    /// Bytes of keys and values for one page of this layer.
    pub fn kv_page_bytes(&self, dtype: DType) -> u64 {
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
    /// The device the model's layers and logits run on.
    fn device(&self) -> &Arc<WgpuContext>;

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

    /// The logits of the rows `outputs` of a step whose tokens are `ids`
    /// (`[outputs.len(), vocab]` or `[1, outputs.len(), vocab]`; ignored when
    /// `outputs` is empty). The keys and values of every row join the cache.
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

    /// Number of input token rows in the model's embedding table, used by
    /// [`Conversations::run`] to refuse out-of-range token ids (and as the
    /// default logits width when [`logits_width`](Self::logits_width) is not
    /// overridden). Returning `None` disables input token-id bounds checking.
    fn vocab_size(&self) -> Option<usize> {
        None
    }

    /// Vocabulary width of the logits [`forward_step`](Self::forward_step) returns
    /// in one storage buffer, if unsplit. Defaults to [`vocab_size`](Self::vocab_size).
    fn logits_width(&self) -> Option<usize> {
        self.vocab_size()
    }

    /// Widest per-row `f32` activation tensor bound in one storage buffer during
    /// [`forward_step`](Self::forward_step) (for example hidden size or feed-forward
    /// intermediate width), excluding logits.
    fn widest_row(&self) -> Option<usize> {
        None
    }
}

/// The rows of a step and the cache they run against.
#[derive(Clone, Copy)]
pub struct Step<'a> {
    cache: &'a PagedCache,
    /// The rows as the layers of each group see them, for the groups that run.
    groups: &'a [Option<PagedRows>],
    /// Which rows belong to which state, for a model whose layers keep one.
    states: Option<&'a StateRows>,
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
    /// When the step is a pass of a draft head, which has no states.
    pub fn state(&self, layer: usize) -> Result<StateStep<'a>, String> {
        let state = self.cache.states.tensors.get(layer);
        let (Some(rows), Some(state)) = (self.states, state) else {
            return Err(format!("the step has no states for layer {layer}"));
        };
        Ok(StateStep { rows, state })
    }

    /// What layer `layer` sees of the step, or `None` when the layer's group has zero
    /// rows in this step.
    #[must_use]
    pub(crate) fn try_layer(&self, layer: usize) -> Option<LayerStep<'a>> {
        let (group, column) = *self.cache.layout.layers.get(layer)?;
        let rows = self.groups.get(group)?.as_ref()?;
        let pool = self.cache.layout.groups[group].pool;
        Some(LayerStep {
            rows,
            cache: self.cache.pools[pool].get(column)?,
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

    /// Makes `places` places where that is more than there are, with what those hold. An
    /// error leaves the states in use, with some layers grown.
    fn grow(
        &mut self,
        ctx: &Arc<WgpuContext>,
        engine: &ComputeEngine,
        places: usize,
    ) -> Result<(), String> {
        if places <= self.places {
            return Ok(());
        }
        for (layer, shape) in self.shapes.iter().enumerate() {
            let old = self.tensors.get(layer);
            if old.is_some_and(|[one, _]| one.shape[0] >= places) {
                continue;
            }
            let make = |n| UnifiedTensor::empty_unpooled(ctx, &[places, n], DType::FP32);
            let new = ctx.catch_errors(|| shape.values.map(make))?;
            // The copies are lost with any work that was lost before them, also when a
            // watch of the caller is the one to report that.
            let copied = ctx.catch_errors(|| {
                for (old, new) in old.into_iter().flatten().zip(&new) {
                    engine.copy_tensor(ctx, old, new, 0);
                }
                ctx.try_synchronize()
            })?;
            copied.map_err(|e| e.to_string())?;
            match self.tensors.get_mut(layer) {
                Some(old) => *old = new,
                None => self.tensors.push(new),
            }
        }
        self.places = places;
        Ok(())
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
/// that keep one.
struct PagedCache {
    ctx: Arc<WgpuContext>,
    dtype: DType,
    layout: Layout,
    /// The tensors of each pool, by column.
    pools: Vec<Vec<KVCacheLayer>>,
    /// Optional auxiliary per-page `f32` tensor for each pool, by column.
    aux_pools: Vec<Vec<Option<UnifiedTensor>>>,
    states: States,
    #[cfg(test)]
    fail_copy: AtomicBool,
    #[cfg(test)]
    fail_growth: AtomicBool,
    /// Makes the next step one with a value past the f16 range.
    #[cfg(test)]
    overflow: AtomicBool,
}

impl PagedCache {
    /// A cache without pages for layers of `shapes` and layers that keep `states`, on `ctx`.
    fn new(
        ctx: Arc<WgpuContext>,
        shapes: &[LayerShape],
        states: Vec<StateShape>,
        dtype: DType,
    ) -> Self {
        let layout = Layout::new(shapes);
        Self {
            ctx,
            dtype,
            pools: layout.pools.iter().map(|_| Vec::new()).collect(),
            aux_pools: layout.pools.iter().map(|_| Vec::new()).collect(),
            #[cfg(test)]
            fail_copy: AtomicBool::new(false),
            #[cfg(test)]
            fail_growth: AtomicBool::new(false),
            #[cfg(test)]
            overflow: AtomicBool::new(false),
            layout,
            states: States {
                shapes: states,
                tensors: Vec::new(),
                places: 0,
            },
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
        let limits = self.ctx.device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let of = |(shape, _): &(LayerShape, usize)| {
            let kv_one = shape.kv_page_bytes(self.dtype) / 2;
            let page = kv_one.max(shape.aux_page_bytes()).max(1);
            usize::try_from(most / page).unwrap_or(usize::MAX)
        };
        let states = self.has_states().then(|| self.states.most(most));
        self.layout.pools.iter().map(of).chain(states).collect()
    }

    /// Gives every pool `pages` pages where that is more than it has. A refused allocation
    /// leaves the pages in use, with some columns grown; an error in a copy loses them all.
    fn grow(&mut self, engine: &ComputeEngine, pages: &[usize]) -> Result<(), Refused> {
        let was_empty: Vec<bool> = self.pools.iter().map(Vec::is_empty).collect();
        let ctx = Arc::clone(&self.ctx);
        let (err, pages_lost) = match ctx.catch_errors(|| self.grow_pools(engine, pages)) {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(failed)) => failed,
            Err(e) => (e, true),
        };
        for (i, empty) in was_empty.into_iter().enumerate() {
            if pages_lost || empty {
                self.pools[i].clear();
                self.aux_pools[i].clear();
            }
        }
        Err(Refused::Failed { err, pages_lost })
    }

    /// The error of [`grow`](Self::grow) comes with whether the pages are lost.
    fn grow_pools(
        &mut self,
        engine: &ComputeEngine,
        pages: &[usize],
    ) -> Result<(), (String, bool)> {
        let ctx = &self.ctx;
        if let Some(&places) = pages.last().filter(|_| self.has_states()) {
            let grown = self.states.grow(ctx, engine, places);
            grown.map_err(|err| (err, false))?;
        }
        for (((pool, aux_pool), (shape, columns)), &pages) in self
            .pools
            .iter_mut()
            .zip(&mut self.aux_pools)
            .zip(&self.layout.pools)
            .zip(pages)
        {
            let has = pool.iter().map(|l| l.key.shape[0]).min().unwrap_or(0);
            if pages <= has {
                continue;
            }
            let make = || {
                // A new buffer reads as zeros. Value loads are guarded to the visible
                // range `low..len`, and key loads stop at `len` (keys before a sliding
                // window are read and masked out to `PA_NEG`).
                let shape = [pages, shape.kv_heads, PAGE, shape.head_dim];
                UnifiedTensor::empty_unpooled(ctx, &shape, self.dtype)
            };
            let make_aux = || {
                (shape.page_aux_f32 > 0).then(|| {
                    UnifiedTensor::empty_unpooled(ctx, &[pages, shape.page_aux_f32], DType::FP32)
                })
            };
            for column in 0..*columns {
                if pool.get(column).is_some_and(|l| l.key.shape[0] >= pages) {
                    continue;
                }
                // A scope of its own tells of a refusal before a column in use is replaced.
                let made = ctx.catch_errors(|| {
                    #[cfg(test)]
                    if self.fail_growth.swap(false, Relaxed) {
                        let n = (ctx.device.limits().max_buffer_size / 4 + 1024) as usize;
                        drop(UnifiedTensor::empty(ctx, &[n]));
                    }
                    (make(), make(), make_aux())
                });
                let (key, value, new_aux) = made.map_err(|e| (e, false))?;
                let new = KVCacheLayer { key, value };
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
                ctx.try_synchronize().map_err(|e| (e.to_string(), true))?;
            }
        }
        Ok(())
    }

    /// Copies pages, in order.
    fn copy(&self, engine: &ComputeEngine, copies: &[PageCopy]) {
        let ctx = &self.ctx;
        #[cfg(test)]
        if self.fail_copy.swap(false, Relaxed) {
            let n = (ctx.device.limits().max_buffer_size / 4 + 1024) as usize;
            drop(UnifiedTensor::empty(ctx, &[n]));
            return;
        }
        for copy in copies {
            let pool = self.layout.groups[copy.group].pool;
            let shape = &self.layout.pools[pool].0;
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
    /// All rows of the part.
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
    /// Optional cap on total state places for stateful models.
    pub max_states: Option<usize>,
}

/// Many conversations with one model, whose keys and values share a cache.
pub struct Conversations {
    cache: PagedCache,
    book: PageBook,
    limits: CacheLimits,
    /// The most pages of each pool, lowered when the device refuses memory for more.
    caps: Vec<usize>,
    /// The caps that the memory limit was planned for.
    planned_caps: Vec<usize>,
}

/// Resolves the paged KV cache dtype, falling back from `FP16` to `FP32` when
/// the device cannot run f16 paged attention but can run f32 paged attention.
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
    /// A sentence when `limits.chunk == 0`, when `limits.dtype` is unsupported,
    /// when the model or this device cannot run rows of many sequences, or when
    /// the limits leave no room for a sequence of some length.
    pub fn new(
        model: &dyn PagedModel,
        engine: &ComputeEngine,
        limits: CacheLimits,
    ) -> Result<Self, String> {
        Self::new_with_ready(model, limits, |cache, shape, is_half| {
            engine.paged_attention_ready(
                &cache.ctx,
                (shape.heads, shape.kv_heads, shape.head_dim),
                is_half,
            )
        })
    }

    fn new_with_ready(
        model: &dyn PagedModel,
        mut limits: CacheLimits,
        is_ready: impl Fn(&PagedCache, &LayerShape, bool) -> bool,
    ) -> Result<Self, String> {
        if limits.chunk == 0 {
            return Err("cache chunk size must be at least 1".to_string());
        }
        let shapes = model.layer_shapes()?;
        if shapes.iter().any(|shape| shape.device != 0) {
            return Err("a layer is on a device past the 1 of the model".to_string());
        }
        if let Some(max_pos) = model.max_positions() {
            limits.context = limits.context.min(max_pos);
        }
        let states = model.state_shapes();
        let mut cache = PagedCache::new(model.device().clone(), &shapes, states, limits.dtype);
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
        let mut kept = vec![0; bytes.len()];
        let mut book = PageBook::new(&cache.layout.groups, &kept, limits.chunk);
        let has_states = cache.has_states();
        if let Some(states) = kept.last_mut().filter(|_| has_states) {
            if let Some(max_states) = limits.max_states.filter(|&n| n < 2) {
                return Err(format!(
                    "max_states is {max_states}, and a running sequence of this model takes 2"
                ));
            }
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
            cache,
            book,
            limits,
            planned_caps: caps.clone(),
            caps,
        })
    }

    /// The active cache limits (`context` may be shorter than requested to fit the
    /// model or memory budget, and `dtype` may have fallen back from `FP16` to `FP32`).
    #[must_use]
    pub fn limits(&self) -> &CacheLimits {
        &self.limits
    }

    /// The pages and what they hold.
    #[must_use]
    pub fn book(&self) -> &PageBook {
        &self.book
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

    /// Clamps caps to allocated pages for non-empty pools; 0-page pools keep their planned cap.
    pub fn clamp_caps(&mut self) {
        for (cap, has) in self.caps.iter_mut().zip(self.book.pages()) {
            if has > 0 {
                *cap = has;
            }
        }
    }

    /// Whether the caps are those of the start.
    #[must_use]
    pub fn has_planned_caps(&self) -> bool {
        self.caps == self.planned_caps
    }

    /// Lets the pools grow to the caps of the start again after a refusal lowered them. The
    /// next growth finds out whether the memory is there.
    pub fn restore_caps(&mut self) {
        self.caps.clone_from(&self.planned_caps);
    }

    /// Releases all GPU page buffers when no sequence is running; later calls reallocate lazily.
    pub fn release_pages(&mut self) -> bool {
        if !self.book.clear_unused() {
            return false;
        }
        self.cache.pools.iter_mut().for_each(Vec::clear);
        self.cache.aux_pools.iter_mut().for_each(Vec::clear);
        self.cache.states.tensors.clear();
        self.cache.states.places = 0;
        self.cache.ctx.synchronize();
        true
    }

    fn fail_begin(&mut self, what: &str, err: String, pages_lost: bool) -> Refused {
        log::warn!("{what} failed: {err}");
        self.cache.ctx.pool.clear();
        Refused::Failed { err, pages_lost }
    }

    /// Starts a sequence for `prompt` that may grow to `total` positions. When the device refuses
    /// memory for more pages, the caps come down to the pages there are, and the sequence gets
    /// those if they are enough.
    ///
    /// # Errors
    /// [`Refused`] when the pages are not there.
    pub fn begin(
        &mut self,
        engine: &ComputeEngine,
        prompt: &[u32],
        total: usize,
    ) -> Result<Begin, Refused> {
        self.book.reclaim_dropped();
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
            match self.cache.grow(engine, &want) {
                Ok(()) => self.book.grow(&want),
                Err(Refused::Failed { err, pages_lost }) => {
                    let what = format!("paged cache growth to {want:?}");
                    let refused = self.fail_begin(&what, err, pages_lost);
                    self.clamp_caps();
                    let (has, reserved) = (self.book.pages(), self.book.reserved());
                    let enough = (0..need.len()).all(|p| reserved[p] + need[p] <= has[p]);
                    if pages_lost || !enough {
                        return Err(refused);
                    }
                }
                Err(refused) => return Err(refused),
            }
        }
        let begin = self.book.begin(prompt, total)?;
        #[cfg(test)]
        let run_copy = !begin.copies.is_empty() || self.cache.fail_copy.load(Relaxed);
        #[cfg(not(test))]
        let run_copy = !begin.copies.is_empty();
        if run_copy || begin.state.is_some() {
            let ctx = &self.cache.ctx;
            let copy = || {
                self.cache.copy(engine, &begin.copies);
                self.copy_state(engine, begin.state);
                // Not left to the next step: if that one fails, its submission takes along
                // whatever waits in front of it.
                ctx.flush();
            };
            if let Err(err) = ctx.catch_errors(copy) {
                self.book.finish(begin.sequence);
                return Err(self.fail_begin("paged cache page copy", err, false));
            }
        }
        Ok(begin)
    }

    /// Makes the copy of a state that the book keeps for a later prompt, and has the book
    /// forget it when the copy did not arrive: that prompt would go on from rubbish.
    fn keep_state(&mut self, engine: &ComputeEngine, copy: Option<StateCopy>) {
        let Some(to) = copy.map(|copy| copy.to) else {
            return;
        };
        let ctx = Arc::clone(&self.cache.ctx);
        let copied = ctx.catch_errors(|| {
            self.copy_state(engine, copy);
            ctx.flush();
        });
        if let Err(err) = copied {
            log::warn!("the state of a prompt is not kept: {err}");
            self.book.forget_state(to);
            ctx.pool.clear();
        }
    }

    fn copy_state(&self, engine: &ComputeEngine, copy: Option<StateCopy>) {
        if let Some(copy) = copy {
            self.cache.states.copy(&self.cache.ctx, engine, copy);
        }
    }

    /// Which rows of a step belong to which state, for a model whose layers keep one;
    /// `None` also for a step without rows.
    fn state_rows(&self, parts: &[(&Sequence, usize)]) -> Result<Option<StateRows>, String> {
        if !self.cache.has_states() || parts.iter().all(|(_, rows)| *rows == 0) {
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
            let before = |n: usize| sequence.len().checked_sub(n).map(|at| sequence.ids()[at]);
            Ok(StateSpan {
                rows,
                from: (!sequence.is_empty()).then_some(from),
                to,
                prev_tokens: [before(2), before(1)],
            })
        };
        let spans = parts.iter().map(span).collect::<Result<Vec<_>, _>>()?;
        StateRows::new(&self.cache.ctx, &spans).map(Some)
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
                PagedRows::new(
                    &self.cache.ctx,
                    &spans,
                    shape.window,
                    (shape.heads, shape.head_dim),
                )
                .map(Some)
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

    /// Puts the tokens of `parts` through `model` in one step, and returns the logits
    /// that the parts ask for, a row each, in order; `None` when none does. The
    /// sequences go on with [`advance`](Self::advance); without it the same step can
    /// run again, over the same places.
    ///
    /// # Errors
    /// A sentence when a sequence of `parts` was not begun here or cannot go on,
    /// when a token id lies outside `model.vocab_size()`, when the step's
    /// attention, activation, or logits rows exceed the device storage-binding
    /// limit, or when the model or GPU fails during the step.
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
        if let Some(vocab) = model.vocab_size() {
            for (part_idx, part) in parts.iter().enumerate() {
                let base_pos = part.sequence.len();
                for (tok_idx, &id) in part.ids.iter().enumerate() {
                    if (id as usize) >= vocab {
                        return Err(format!(
                            "token id {id} at part {part_idx} index {tok_idx} (position {}) \
                             is outside vocabulary size {vocab}",
                            base_pos + tok_idx
                        ));
                    }
                }
            }
        }
        if total_rows > 0 {
            let limit = ComputeEngine::storage_binding_limit(&self.cache.ctx)
                .min(ComputeEngine::storage_binding_limit(model.device()));
            for shape in &self.cache.layout.shapes {
                let width = shape
                    .heads
                    .checked_mul(shape.head_dim)
                    .ok_or_else(|| "attention width overflows".to_string())?;
                check_row_binding("attention activations", total_rows, width, limit)?;
            }
            if let Some(width) = model.widest_row() {
                check_row_binding("step activations", total_rows, width, limit)?;
            }
            if total_outputs > 0 {
                if let Some(logits_width) = model.logits_width() {
                    check_row_binding("logits", total_outputs, logits_width, limit)?;
                }
            }
        }
        for part in parts.iter() {
            self.book.goes_on(part.sequence, part.ids.len())?;
        }
        for (i, part) in parts.iter_mut().enumerate() {
            if let Err(err) = self.book.extend(part.sequence, part.ids.len()) {
                for prev in &mut parts[..i] {
                    self.book.discard_uncommitted(prev.sequence);
                }
                return Err(err);
            }
        }
        let rows: Vec<(&Sequence, usize)> =
            parts.iter().map(|p| (&*p.sequence, p.ids.len())).collect();
        let prepared = self
            .rows(&rows, false, |_| true)
            .and_then(|groups| Ok((groups, self.state_rows(&rows)?)));
        let (groups, states) = match prepared {
            Ok(prepared) => prepared,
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
            states: states.as_ref(),
            positions: &positions,
        };
        // Scope cooperative f16 overflow detection to this step via a GPU-side counter
        // snapshot (0 GPU waits when no cooperative kernel runs, 1 wait per step when
        // one does). On an overflow in this step, permanently disable cooperative
        // kernels with a warning and rerun forward_step once over the same uncommitted
        // KV slots on f32.
        let forward = || no_grad(|| model.forward_step(engine, &ids, step, &outputs));
        let scope = engine.begin_coop_overflow_scope(&self.cache.ctx);
        let ran = forward();
        let grown = pollster::block_on(engine.finish_coop_overflow_scope(&self.cache.ctx, scope));
        #[cfg(test)]
        let grown = grown.map(|n| n + u64::from(self.cache.overflow.swap(false, Relaxed)));
        // A value that became NaN can end the step with an error, which hides no overflow.
        let run_result = match (grown, ran) {
            // After lost work the counter says nothing, and the step fails anyway.
            (Ok(delta), _) if delta > 0 && !self.cache.ctx.lost_work() => {
                log::warn!(
                    "f16 overflow in cooperative-matrix kernel during paged step ({delta} event(s)); \
                     disabling cooperative-matrix kernels and repeating the step on the f32 kernels"
                );
                engine.disable_coop();
                forward()
            }
            (Err(e), Ok(_)) => Err(format!("reading cooperative overflow counter: {e}")),
            (_, ran) => ran,
        };
        let logits = match run_result {
            Ok(logits) => logits,
            Err(err) => {
                for part in parts.iter_mut() {
                    self.book.discard_uncommitted(part.sequence);
                }
                return Err(err);
            }
        };
        for part in parts.iter_mut() {
            part.sequence.ran_tokens(part.ids);
        }
        Ok((!outputs.is_empty()).then_some(logits))
    }

    /// Takes `ids`, the first tokens of a part that [`run`](Self::run) has run, into their
    /// sequence. What the step wrote for the others is written over by the next.
    ///
    /// # Errors
    /// Returns an error if `sequence` was not begun in this cache or if `ids` did not run
    /// in the preceding [`run`](Self::run) call.
    pub fn advance(&mut self, sequence: &mut Sequence, ids: &[u32]) -> Result<(), String> {
        self.book.advance(sequence, ids)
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
                match self.cache.states.grow(&self.cache.ctx, engine, *has) {
                    Ok(()) => self.book.grow(&pages),
                    Err(err) => drop(self.fail_begin("growth of the kept states", err, false)),
                }
            }
        }
    }

    /// Keeps the pages and the state of `sequence` for the next turn of its conversation.
    pub fn keep(&mut self, engine: &ComputeEngine, sequence: &Sequence) {
        self.place_for_state(engine);
        let copy = self.book.keep(sequence);
        self.keep_state(engine, copy);
    }

    /// Keeps the pages and the state of `sequence` for other conversations with the same
    /// start, at the place that [`Begin::branch`] names.
    pub fn keep_branch(&mut self, engine: &ComputeEngine, sequence: &Sequence) {
        self.place_for_state(engine);
        let copy = self.book.keep_branch(sequence);
        self.keep_state(engine, copy);
    }

    /// Ends `sequence`.
    pub fn finish(&mut self, sequence: Sequence) {
        self.book.finish(sequence);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::{
        check_row_binding, resolve_paged_cache_dtype, CacheLimits, Conversations, LayerShape,
        PagedCache, PagedModel, Part, Refused, Sequence, StateShape, Step, Wanted,
    };
    use ferrotensor_autograd::Tensor;
    use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext, PAGE};
    use std::sync::Arc;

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
        head_proj: Vec<f32>,
        /// Ends the next step with an error.
        fails: super::AtomicBool,
    }

    impl SingleLayerPagedModel {
        fn new(
            ctx: Arc<WgpuContext>,
            heads: usize,
            kv_heads: usize,
            head_dim: usize,
            vocab: usize,
        ) -> Self {
            let width = heads * head_dim;
            let head_proj = (0..width * vocab)
                .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
                .collect();
            Self {
                ctx,
                heads,
                kv_heads,
                head_dim,
                vocab,
                head_proj,
                fails: super::AtomicBool::new(false),
            }
        }

        fn row_qkv(&self, ids: &[u32], positions: &[u32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let width = self.heads * self.head_dim;
            let kv_width = self.kv_heads * self.head_dim;
            let mut q = Vec::with_capacity(ids.len() * width);
            let mut k = Vec::with_capacity(ids.len() * kv_width);
            let mut v = Vec::with_capacity(ids.len() * kv_width);
            for (&id, &pos) in ids.iter().zip(positions) {
                let base = (id as usize) * 31 + (pos as usize) * 13;
                for c in 0..width {
                    q.push((((base + c * 5) % 17) as f32 - 8.0) * 0.1);
                }
                for c in 0..kv_width {
                    k.push((((base + c * 3 + 1) % 15) as f32 - 7.0) * 0.1);
                    v.push((((base + c * 7 + 2) % 13) as f32 - 6.0) * 0.15);
                }
            }
            (q, k, v)
        }

        fn cpu_reference(&self, ids: &[u32], positions: &[u32], outputs: &[u32]) -> Vec<f32> {
            let (q, k, v) = self.row_qkv(ids, positions);
            let width = self.heads * self.head_dim;
            let kv_width = self.kv_heads * self.head_dim;
            let group = self.heads / self.kv_heads;
            let scale = (self.head_dim as f64).sqrt().recip();
            let mut attn = vec![0.0f64; ids.len() * width];
            for r in 0..ids.len() {
                for h in 0..self.heads {
                    let kvh = h / group;
                    let qh = &q[r * width + h * self.head_dim..][..self.head_dim];
                    let mut scores = Vec::with_capacity(r + 1);
                    let mut top = f64::NEG_INFINITY;
                    for t in 0..=r {
                        let kt = &k[t * kv_width + kvh * self.head_dim..][..self.head_dim];
                        let s: f64 = qh
                            .iter()
                            .zip(kt)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>()
                            * scale;
                        top = top.max(s);
                        scores.push(s);
                    }
                    let mut denom = 0.0f64;
                    let dst = &mut attn[r * width + h * self.head_dim..][..self.head_dim];
                    for (t, &s) in scores.iter().enumerate() {
                        let w = (s - top).exp();
                        denom += w;
                        let vt = &v[t * kv_width + kvh * self.head_dim..][..self.head_dim];
                        for d in 0..self.head_dim {
                            dst[d] += w * f64::from(vt[d]);
                        }
                    }
                    for val in dst.iter_mut() {
                        *val /= denom;
                    }
                }
            }
            let mut logits = vec![0.0f32; outputs.len() * self.vocab];
            for (o_idx, &row) in outputs.iter().enumerate() {
                let row_attn = &attn[row as usize * width..][..width];
                for col in 0..self.vocab {
                    let mut acc = 0.0f64;
                    for c in 0..width {
                        acc += row_attn[c] * f64::from(self.head_proj[c * self.vocab + col]);
                    }
                    logits[o_idx * self.vocab + col] = acc as f32;
                }
            }
            logits
        }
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
            if self.fails.swap(false, super::Relaxed) {
                return Err("a router logit is NaN".to_owned());
            }
            let layer = step.layer(0)?;
            let rows = ids.len();
            let width = self.heads * self.head_dim;
            let kv_width = self.kv_heads * self.head_dim;
            let (q_data, k_data, v_data) = self.row_qkv(ids, step.positions);
            let q = UnifiedTensor::new(&self.ctx, &q_data, &[rows, width]);
            let k = UnifiedTensor::new(&self.ctx, &k_data, &[rows, kv_width]);
            let v = UnifiedTensor::new(&self.ctx, &v_data, &[rows, kv_width]);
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
                let out_tensor = Tensor::frozen(self.ctx.clone(), out);
                let gathered =
                    Tensor::gather_rows(&out_tensor, outputs, engine).unwrap_or(out_tensor);
                let proj = UnifiedTensor::new(&self.ctx, &self.head_proj, &[width, self.vocab]);
                let logits = UnifiedTensor::empty(&self.ctx, &[outputs.len(), self.vocab]);
                engine.matmul(&self.ctx, &gathered.data, &proj, &logits);
                Ok(Tensor::frozen(self.ctx.clone(), logits))
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn runtime_f16_cache_fallback_to_f32_and_wanted_all_binding_limit_on_gpu() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let model = SingleLayerPagedModel::new(ctx.clone(), 4, 2, 16, 256);
        let limits = CacheLimits {
            bytes: 4 << 20,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP16,
            max_states: None,
        };
        // Simulate an adapter where f16 paged attention is unavailable while f32 works:
        // Conversations must fall back to an actual f32 GPU cache and produce exact non-zero logits.
        let mut fallback = Conversations::new_with_ready(&model, limits, |cache, shape, half| {
            if half {
                false
            } else {
                engine.paged_attention_ready(
                    &cache.ctx,
                    (shape.heads, shape.kv_heads, shape.head_dim),
                    false,
                )
            }
        })
        .expect("f16 cache must fall back to f32 at runtime");
        assert_eq!(fallback.limits().dtype, DType::FP32);
        assert_eq!(fallback.cache.dtype, DType::FP32);

        let prompt = [1u32, 2, 3, 4];
        let mut seq = fallback
            .begin(&engine, &prompt, 16)
            .expect("begin")
            .sequence;
        let out = fallback
            .run(
                &model,
                &engine,
                &mut [Part {
                    sequence: &mut seq,
                    ids: &prompt,
                    logits: Wanted::Last,
                }],
            )
            .expect("f32 fallback cache must run cleanly")
            .expect("logits returned");
        assert_eq!(out.data.shape, [1, 256]);
        assert_eq!(fallback.cache.pools[0][0].key.dtype, DType::FP32);
        let got = pollster::block_on(out.data.to_vec(&ctx)).expect("readback");
        let want = model.cpu_reference(&prompt, &[0, 1, 2, 3], &[3]);
        let max_mag = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_mag > 1e-2,
            "fallback model must produce non-zero logits (max_mag={max_mag})"
        );
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst.is_finite() && worst < 2e-5,
            "f32 fallback output drifted from CPU reference: max abs diff {worst}"
        );
        fallback.advance(&mut seq, &prompt).expect("advance");
        fallback.finish(seq);

        // Oversized Wanted::All logits must return Err naming how many rows fit before wgpu panics.
        let limit = ComputeEngine::storage_binding_limit(&ctx);
        let huge_vocab = (limit / 12 + 1) as usize;
        let big_model = SingleLayerPagedModel {
            ctx: ctx.clone(),
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            vocab: huge_vocab,
            head_proj: Vec::new(),
            fails: super::AtomicBool::new(false),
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
            .begin(&engine, &prompt, 16)
            .expect("begin")
            .sequence;
        let err = big_cache
            .run(
                &big_model,
                &engine,
                &mut [Part {
                    sequence: &mut big_seq,
                    ids: &prompt,
                    logits: Wanted::All,
                }],
            )
            .expect_err("Wanted::All above storage binding limit must fail cleanly");
        assert!(
            err.contains("at most") && err.contains("rows fit"),
            "expected row limit guidance, got: {err}"
        );
        assert!(big_cache.advance(&mut big_seq, &prompt).is_err());
        big_cache.finish(big_seq);
    }

    /// Keeps a state and notes what each step says of the tokens before its rows.
    struct HashingModel {
        ctx: Arc<WgpuContext>,
        seen: std::sync::Mutex<Vec<[Option<u32>; 2]>>,
    }

    impl PagedModel for HashingModel {
        fn device(&self) -> &Arc<WgpuContext> {
            &self.ctx
        }

        fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
            Ok(vec![LayerShape {
                heads: 1,
                kv_heads: 1,
                head_dim: 8,
                window: None,
                device: 0,
                draft: false,
                page_aux_f32: 0,
            }])
        }

        fn state_shapes(&self) -> Vec<StateShape> {
            vec![StateShape { values: [4, 4] }]
        }

        fn forward_step(
            &self,
            _: &ComputeEngine,
            ids: &[u32],
            step: Step<'_>,
            _: &[u32],
        ) -> Result<Tensor, String> {
            let spans = step.state(0)?.rows.spans();
            let mut seen = self.seen.lock().unwrap();
            seen.extend(spans.iter().map(|span| span.prev_tokens));
            let out = UnifiedTensor::zeros(&self.ctx, &[ids.len(), 1]);
            Ok(Tensor::frozen(self.ctx.clone(), out))
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_step_names_the_two_tokens_before_the_rows_of_each_sequence() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let model = HashingModel {
            ctx,
            seen: std::sync::Mutex::default(),
        };
        let limits = CacheLimits {
            bytes: 1 << 20,
            context: 64,
            chunk: 64,
            dtype: DType::FP32,
            max_states: None,
        };
        let mut cache = Conversations::new(&model, &engine, limits).unwrap();
        let prompts = [[1, 2, 3, 4, 5], [11, 12, 13, 14, 15]];
        let [mut a, mut b] = prompts.map(|p| cache.begin(&engine, &p, 8).unwrap().sequence);
        let step = |cache: &mut Conversations, parts: &mut [(&mut Sequence, &[u32])]| {
            let mut run: Vec<Part<'_>> = parts
                .iter_mut()
                .map(|(sequence, ids)| Part {
                    sequence,
                    ids,
                    logits: Wanted::Last,
                })
                .collect();
            cache.run(&model, &engine, &mut run).unwrap();
            for (sequence, ids) in parts {
                cache.advance(sequence, ids).unwrap();
            }
            std::mem::take(&mut *model.seen.lock().unwrap())
        };
        // Before the first token, after one, and after more, in either order.
        assert_eq!(
            step(&mut cache, &mut [(&mut a, &[1]), (&mut b, &[11, 12, 13])]),
            [[None; 2]; 2]
        );
        assert_eq!(
            step(&mut cache, &mut [(&mut b, &[14]), (&mut a, &[2, 3])]),
            [[Some(12), Some(13)], [None, Some(1)]]
        );
        // The next turn of a kept sequence goes on after the tokens that it has.
        cache.keep(&engine, &a);
        cache.finish(a);
        let mut a = cache.begin(&engine, &prompts[0], 8).unwrap().sequence;
        assert_eq!(a.len(), 3);
        assert_eq!(
            step(&mut cache, &mut [(&mut a, &[4, 5]), (&mut b, &[15])]),
            [[2, 3], [13, 14]].map(|two| two.map(Some))
        );
    }

    /// A model, a cache for four pages, and how many pages no buffer of the device holds.
    fn small_cache() -> (SingleLayerPagedModel, ComputeEngine, Conversations, usize) {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let model = SingleLayerPagedModel::new(ctx, 4, 2, 16, 256);
        let limits = CacheLimits {
            bytes: 4 << 20,
            context: PAGE * 4,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        };
        let cache = Conversations::new(&model, &engine, limits).expect("cache");
        let over = model.ctx.device.limits().max_buffer_size / cache.cache.page_bytes()[0] * 2 + 2;
        (model, engine, cache, over as usize)
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_overflow_is_seen_in_a_step_that_ends_with_an_error() {
        let (model, engine, mut cache, _) = small_cache();
        let ids = [1, 2, 3];
        let mut sequence = cache.begin(&engine, &ids, PAGE).expect("begin").sequence;
        let mut step = |fails, overflow| {
            model.fails.store(fails, super::Relaxed);
            cache.cache.overflow.store(overflow, super::Relaxed);
            let mut parts = [Part {
                sequence: &mut sequence,
                ids: &ids,
                logits: Wanted::All,
            }];
            let logits = cache.run(&model, &engine, &mut parts)?.expect("logits");
            Ok::<_, String>(pollster::block_on(logits.data.to_vec(&model.ctx)).expect("read"))
        };
        let calm = step(false, false);
        assert!(calm.is_ok() && step(true, true) == calm);
        assert_eq!(step(true, false).unwrap_err(), "a router logit is NaN");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_growth_gives_the_pages_in_hand() {
        let (_model, engine, mut cache, _) = small_cache();
        let ids: Vec<u32> = (0..PAGE as u32).collect();
        let mut first = cache
            .begin(&engine, &ids, 2 * PAGE)
            .expect("first")
            .sequence;
        cache.pretend(&mut first, &ids).expect("pretend");
        cache.keep(&engine, &first);
        cache.finish(first);
        let has = cache.book().pages();
        assert!(cache.book().held()[0] > 0 && cache.caps[0] > has[0]);
        cache.cache.fail_growth.store(true, super::Relaxed);
        let second = cache.begin(&engine, &[7, 8, 9], 2 * PAGE).expect("second");
        assert_eq!((cache.book().pages(), &cache.caps), (has.clone(), &has));
        cache.finish(second.sequence);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_failed_page_copy_leaves_the_caps() {
        let (model, engine, mut cache, _) = small_cache();
        let first = cache.begin(&engine, &[1, 2, 3], PAGE).expect("first");
        cache.finish(first.sequence);
        drop(UnifiedTensor::empty(&model.ctx, &[64]));
        cache.cache.fail_copy.store(true, super::Relaxed);
        assert!(cache.begin(&engine, &[1, 2, 3], PAGE).is_err());
        assert_eq!(model.ctx.pool.pooled_bytes(), 0);
        assert!(cache.has_planned_caps() && cache.caps != cache.book().pages());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_failed_growth_clamps_nonempty_caps() {
        let fail = |r| matches!(r, Err(Refused::Failed { pages_lost, .. }) if !pages_lost);
        let (m, eng, mut gc, over) = small_cache();
        let (p, q, ctx) = ([1, 2, 3, 4], [5, 6, 7, 8], &m.ctx);
        let fill = || drop(UnifiedTensor::empty(ctx, &[64]));
        (gc.caps, gc.limits.context) = (vec![over], over * PAGE);
        fill();
        let r0 = gc.begin(&eng, &p, over * PAGE);
        assert!(fail(r0) && gc.caps[0] == over && ctx.pool.pooled_bytes() == 0);
        (gc.caps, gc.limits.context) = (vec![4], 4 * PAGE);
        let s1 = gc.begin(&eng, &p, PAGE).expect("b1").sequence;
        (gc.caps, gc.limits.context) = (vec![over], over * PAGE);
        fill();
        assert!(fail(gc.begin(&eng, &q, (over - 1) * PAGE)));
        assert_eq!((gc.caps[0], ctx.pool.pooled_bytes()), (1, 0));
        gc.finish(s1);
        let s2 = gc.begin(&eng, &q, PAGE).expect("b2").sequence;
        assert!(!gc.release_pages());
        gc.finish(s2);
        assert!(gc.bytes() > 0 && gc.release_pages() && gc.bytes() == 0);
        let s3 = gc.begin(&eng, &p, PAGE).expect("b3").sequence;
        assert!(gc.book().pages() == [1] && gc.bytes() > 0);
        gc.finish(s3);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_growth_leaves_the_running_conversation_its_pages() {
        let (model, engine, mut cache, over) = small_cache();
        let mut running = cache.begin(&engine, &[1, 2], PAGE).expect("begin").sequence;
        let mut got = Vec::new();
        for ids in [&[1, 2][..], &[3]] {
            let part = Part {
                sequence: &mut running,
                ids,
                logits: Wanted::Last,
            };
            let logits = cache.run(&model, &engine, &mut [part]).unwrap().unwrap();
            got = pollster::block_on(logits.data.to_vec(&model.ctx)).unwrap();
            cache.advance(&mut running, ids).expect("advance");
            (cache.caps, cache.limits.context) = (vec![over], over * PAGE);
            let refused = cache.begin(&engine, &[6, 7], (over - 1) * PAGE);
            assert!(matches!(refused, Err(Refused::Failed { .. })));
        }
        let want = model.cpu_reference(&[1, 2, 3], &[0, 1, 2], &[2]);
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 2e-5));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_growth_of_the_states_leaves_those_in_use() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let shapes = vec![StateShape { values: [4, 2] }; 2];
        let mut cache = PagedCache::new(Arc::clone(&ctx), &[], shapes, DType::FP32);
        let over = (ctx.device.limits().max_buffer_size / 16 + 1) as usize;
        for places in [0, 2, 3] {
            if places > 0 {
                cache.grow(&engine, &[places]).expect("a few places");
            }
            let refused = cache.grow(&engine, &[over]);
            assert!(matches!(refused, Err(Refused::Failed { pages_lost, .. }) if !pages_lost));
            let tensors = cache.states.tensors.iter().flatten();
            let rows: Vec<usize> = tensors.map(|t| t.shape[0]).collect();
            let layers = if places == 0 { 0 } else { 4 };
            assert_eq!((cache.states.places, rows), (places, vec![places; layers]));
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_growth_whose_copies_are_lost_leaves_the_states_in_use() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let shapes = vec![StateShape { values: [4, 2] }; 2];
        let mut cache = PagedCache::new(Arc::clone(&ctx), &[], shapes, DType::FP32);
        cache.grow(&engine, &[2]).expect("two places");
        for tensor in cache.states.tensors.iter().flatten() {
            let values: Vec<f32> = (1..=2 * tensor.shape[1]).map(|v| v as f32).collect();
            let values = UnifiedTensor::new(&ctx, &values, &tensor.shape);
            engine.copy_tensor(&ctx, &values, tensor, 0);
        }
        let first = |cache: &PagedCache, places: usize| {
            for tensor in cache.states.tensors.iter().flatten() {
                assert_eq!(tensor.shape[0], places);
                let got = pollster::block_on(tensor.to_vec(&ctx)).expect("values");
                let want = (1..=2 * tensor.shape[1]).map(|v| v as f32);
                assert!(
                    got.iter().copied().zip(want).all(|(a, b)| a == b),
                    "{got:?}"
                );
            }
        };
        let errors = ctx.watch_errors();
        // wgpu drops the copies with what waits in front of them.
        let too_large = ctx.device.limits().max_buffer_size as usize / 4 + 1024;
        let refused = UnifiedTensor::empty_unpooled(&ctx, &[too_large], DType::FP32);
        let out = UnifiedTensor::empty(&ctx, &[1]);
        ctx.copy_buffer_range(refused.buffer(), 0, out.buffer(), 0, 4);
        let grown = cache.states.grow(&ctx, &engine, 4);
        assert!(errors.finish().is_err());
        first(&cache, 2);
        assert!(grown.is_err());
        cache.states.grow(&ctx, &engine, 4).expect("four places");
        first(&cache, 4);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_failed_copy_during_a_growth_loses_the_pages() {
        let (model, engine, mut cache, _) = small_cache();
        let _running = cache.begin(&engine, &[1, 2], PAGE).expect("begin");
        // More bytes than the grown column has cannot be copied into it.
        let wide = UnifiedTensor::empty_unpooled(&model.ctx, &[1, 2, PAGE, 256], DType::FP32);
        cache.cache.pools[0][0].key = wide;
        let lost = cache.begin(&engine, &[6, 7], 2 * PAGE);
        assert!(matches!(lost, Err(Refused::Failed { pages_lost, .. }) if pages_lost));
        assert!(cache.cache.pools[0].is_empty());
    }
}
