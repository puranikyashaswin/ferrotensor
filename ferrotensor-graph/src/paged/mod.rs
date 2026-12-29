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

mod book;
mod layout;

pub use book::{Begin, Group, PageBook, PageCopy, Refused, Sequence, SpanAt, StateCopy};

use layout::Layout;

use crate::KVCacheLayer;
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{ComputeEngine, DType, PagedRows, UnifiedTensor, WgpuContext, PAGE};
use std::sync::Arc;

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
    /// Whether this layer belongs to a draft head whose KV positions lag
    /// the main sequence by 1 (`0..T.saturating_sub(1)`).
    pub draft: bool,
    /// Optional auxiliary `f32` values stored per 128-token page alongside K and V;
    /// `0` when unused.
    pub page_aux_f32: usize,
    /// Number of tokens represented by one auxiliary group inside a page;
    /// `0` when `page_aux_f32 == 0`.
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
}

/// A draft head that proposes the next tokens of a batch of sequences in one pass over
/// their blocks (see [`Conversations::draft`]).
pub trait Drafter {
    /// The rows of a block.
    fn block(&self) -> usize;

    /// The layers of the head among those of
    /// [`layer_shapes`](PagedModel::layer_shapes).
    fn layers(&self) -> std::ops::Range<usize>;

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

impl<'a> Step<'a> {
    /// What layer `layer` sees of the step, or `None` when `layer` is out of range or
    /// its group has zero rows in this step.
    #[must_use]
    pub(crate) fn try_layer(&self, layer: usize) -> Option<LayerStep<'a>> {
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

/// The keys and values of every layer of a model, in pages. Every pool is on one device,
/// that of its layers.
struct PagedCache {
    homes: Vec<Home>,
    dtype: DType,
    layout: Layout,
    /// The tensors of each pool, by column.
    pools: Vec<Vec<KVCacheLayer>>,
    /// Optional auxiliary per-page `f32` tensor for each pool, by column.
    aux_pools: Vec<Vec<Option<UnifiedTensor>>>,
}

impl PagedCache {
    /// A cache without pages for layers of `shapes` on the devices `homes`.
    fn new(homes: Vec<Home>, shapes: &[LayerShape], dtype: DType) -> Self {
        let layout = Layout::new(shapes);
        Self {
            homes,
            dtype,
            pools: layout.pools.iter().map(|_| Vec::new()).collect(),
            aux_pools: layout.pools.iter().map(|_| Vec::new()).collect(),
            layout,
        }
    }

    /// Bytes of a page of each pool, in all its columns.
    fn page_bytes(&self) -> Vec<u64> {
        let of =
            |(shape, columns): &(LayerShape, usize)| shape.page_bytes(self.dtype) * *columns as u64;
        self.layout.pools.iter().map(of).collect()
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
        self.layout.pools.iter().map(of).collect()
    }

    /// Gives every pool `pages` pages where that is more than it has, with those it has as
    /// they are.
    fn grow(&mut self, engine: &ComputeEngine, pages: &[usize]) {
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
    /// The most pages of each pool.
    caps: Vec<usize>,
    /// Last observed cooperative f16 overflow count per device home.
    last_coop_overflows: Vec<Option<u64>>,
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
        if shapes.iter().any(|shape| shape.device >= homes.len()) {
            return Err(format!(
                "a layer is on a device past the {} of the model",
                homes.len()
            ));
        }
        if let Some(max_pos) = model.max_positions() {
            limits.context = limits.context.min(max_pos);
        }
        let mut cache = PagedCache::new(homes, &shapes, limits.dtype);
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
        let book = PageBook::new(&cache.layout.groups, &none, limits.chunk);
        let divided = Layout::divide(&limits, (&bytes, &most), &none, false, |context| {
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
        Ok(Self {
            cache,
            book,
            limits,
            caps,
            last_coop_overflows: vec![None; homes_len],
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
        Ok(begin)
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
        let rows: Vec<(&Sequence, usize)> =
            parts.iter().map(|p| (&*p.sequence, p.ids.len())).collect();
        let groups = match self.rows(&rows, false, |_| true) {
            Ok(groups) => groups,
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
            positions: &positions,
        };
        // Track cooperative kernel dispatches on CPU (0 GPU waits when no cooperative
        // kernel runs, 1 wait per step when one does). On an overflow, permanently
        // disable cooperative kernels on the overflowing engine(s) with a warning and
        // rerun forward_step once over the exact same uncommitted KV slots on f32.
        let run_result: Result<Tensor, String> = (|| {
            let mut dispatches_before = Vec::with_capacity(self.cache.homes.len());
            for (h_idx, home) in self.cache.homes.iter().enumerate() {
                let (ctx, eng) = home.on(engine);
                let count = eng.coop_dispatches();
                if self.last_coop_overflows[h_idx].is_none() {
                    let initial = if count == 0 {
                        0
                    } else {
                        pollster::block_on(eng.coop_f16_overflows(ctx))
                            .map_err(|e| format!("reading cooperative overflow counter: {e}"))?
                    };
                    self.last_coop_overflows[h_idx] = Some(initial);
                }
                dispatches_before.push(count);
            }
            let mut logits = no_grad(|| model.forward_step(engine, &ids, step, &outputs))?;
            let mut overflowed = false;
            for (h_idx, &before_dispatches) in dispatches_before.iter().enumerate() {
                let (ctx, eng) = self.cache.homes[h_idx].on(engine);
                if eng.coop_dispatches() > before_dispatches {
                    let after = pollster::block_on(eng.coop_f16_overflows(ctx))
                        .map_err(|e| format!("reading cooperative overflow counter: {e}"))?;
                    let before = self.last_coop_overflows[h_idx].unwrap_or(0);
                    self.last_coop_overflows[h_idx] = Some(after);
                    if after > before {
                        log::warn!(
                            "f16 overflow in cooperative-matrix kernel during paged step ({} event(s)); \
                             disabling cooperative-matrix kernels and repeating the step on the f32 kernels",
                            after - before
                        );
                        eng.disable_coop();
                        overflowed = true;
                    }
                }
            }
            if overflowed {
                logits = no_grad(|| model.forward_step(engine, &ids, step, &outputs))?;
            }
            Ok(logits)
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
        for part in parts.iter_mut() {
            part.sequence.ran_tokens(part.ids);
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
        let mut included = Vec::with_capacity(blocks.len());
        let mut extend_err = None;
        for (i, (sequence, _)) in blocks.iter_mut().enumerate() {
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
        let step = Step {
            cache: &self.cache,
            groups: &groups,
            positions: &positions,
        };
        let result = no_grad(|| drafter.draft_step(engine, &last, step));
        // Release temporary draft pages unconditionally so borrowed free pages return
        // to the pool immediately for sibling conversations and never get pinned by `keep`.
        for &i in &included {
            self.book.discard_uncommitted(blocks[i].0);
        }
        let tensors = result?;
        Ok(DraftPass { tensors, included })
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

    /// Keeps the pages of `sequence` for the next turn of its conversation.
    pub fn keep(&mut self, _engine: &ComputeEngine, sequence: &Sequence) {
        let _ = self.book.keep(sequence);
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
        PagedModel, Part, Step, Wanted,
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
