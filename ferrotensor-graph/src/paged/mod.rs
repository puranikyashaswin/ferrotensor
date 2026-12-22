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

mod book;
mod layout;

pub use book::{Begin, Group, PageBook, PageCopy, Refused, Sequence, SpanAt};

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
    /// Bytes of a page of this layer, keys and values.
    fn page_bytes(&self, dtype: DType) -> u64 {
        2 * (PAGE * self.kv_heads * self.head_dim * dtype.size_bytes()) as u64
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

    /// The draft head of the model, when it has one.
    fn drafter(&self) -> Option<&dyn Drafter> {
        None
    }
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
}

impl<'a> Step<'a> {
    /// What layer `layer` sees of the step.
    #[expect(
        clippy::panic,
        reason = "a step has the groups of every layer that its pass runs"
    )]
    #[must_use]
    pub fn layer(&self, layer: usize) -> LayerStep<'a> {
        let (group, column) = self.cache.layout.layers[layer];
        let Some(rows) = &self.groups[group] else {
            panic!("the step has no rows for layer {layer}");
        };
        let pool = self.cache.layout.groups[group].pool;
        LayerStep {
            rows,
            cache: &self.cache.pools[pool][column],
        }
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
}

impl PagedCache {
    /// A cache without pages for layers of `shapes` on the devices `homes`.
    fn new(homes: Vec<Home>, shapes: &[LayerShape], dtype: DType) -> Self {
        let layout = Layout::new(shapes);
        Self {
            homes,
            dtype,
            pools: layout.pools.iter().map(|_| Vec::new()).collect(),
            layout,
        }
    }

    /// Bytes of a page of each pool, in all its columns.
    fn page_bytes(&self) -> Vec<u64> {
        let of =
            |(shape, columns): &(LayerShape, usize)| shape.page_bytes(self.dtype) * *columns as u64;
        self.layout.pools.iter().map(of).collect()
    }

    /// The most pages one binding of the keys or values of a layer holds.
    fn most_pages(&self) -> usize {
        let most = self.homes.iter().map(|home| {
            let limits = home.ctx.device.limits();
            let binding = limits.max_storage_buffer_binding_size;
            binding.min(limits.max_buffer_size)
        });
        let most = most.min().unwrap_or(0);
        let pools = self.layout.pools.iter();
        let page = pools.map(|(shape, _)| shape.page_bytes(self.dtype) / 2);
        usize::try_from(most / page.max().unwrap_or(1).max(1)).unwrap_or(usize::MAX)
    }

    /// Gives every pool `pages` pages where that is more than it has, with those it has as
    /// they are.
    fn grow(&mut self, engine: &ComputeEngine, pages: &[usize]) {
        for ((pool, (shape, columns)), &pages) in
            self.pools.iter_mut().zip(&self.layout.pools).zip(pages)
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
            for column in 0..*columns {
                let new = KVCacheLayer {
                    key: make(),
                    value: make(),
                };
                let Some(old) = pool.get_mut(column) else {
                    pool.push(new);
                    continue;
                };
                engine.copy_tensor(ctx, &old.key, &new.key, 0);
                engine.copy_tensor(ctx, &old.value, &new.value, 0);
                *old = new;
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
            let bytes = (shape.page_bytes(self.dtype) / 2) as usize;
            let (from, to) = (copy.from as usize * bytes, copy.to as usize * bytes);
            for layer in &self.pools[pool] {
                for t in [&layer.key, &layer.value] {
                    // A buffer cannot be copied into itself.
                    let page = UnifiedTensor::empty(ctx, &[bytes / 4]);
                    engine.copy_tensor_slice(ctx, t, from, &page, 0, bytes);
                    engine.copy_tensor_slice(ctx, &page, 0, t, to, bytes);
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
}

/// Many conversations with one model, whose keys and values share a cache.
pub struct Conversations {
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
        if shapes.iter().any(|shape| shape.device >= homes.len()) {
            return Err(format!(
                "a layer is on a device past the {} of the model",
                homes.len()
            ));
        }
        let cache = PagedCache::new(homes, &shapes, limits.dtype);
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
        let none = vec![0; cache.pools.len()];
        let book = PageBook::new(&cache.layout.groups, &none, limits.chunk);
        let (bytes, most) = (cache.page_bytes(), cache.most_pages());
        let divided = Layout::divide(&limits, (&bytes, most), |context| book.need(context));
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
        Ok(begin)
    }

    /// The rows of the next tokens of `parts`, as many of each as its number says, for the
    /// groups of layers that `runs` names.
    fn rows(
        &self,
        parts: &[(&Sequence, usize)],
        block: bool,
        runs: impl Fn(usize) -> bool,
    ) -> Result<Vec<Option<PagedRows>>, String> {
        let one = |(g, shape): (usize, &LayerShape)| {
            if !runs(g) {
                return Ok(None);
            }
            let mut pages = Vec::new();
            let spans: Vec<SpanAt> = parts
                .iter()
                .map(|&(sequence, rows)| self.book.rows(sequence, (g, rows, block), &mut pages))
                .collect();
            let spans: Vec<_> = spans.iter().map(|s| s.span(&pages)).collect();
            let heads = (shape.heads, shape.head_dim);
            let ctx = &self.cache.homes[shape.device].ctx;
            PagedRows::new(ctx, &spans, shape.window, heads).map(Some)
        };
        self.cache
            .layout
            .shapes
            .iter()
            .enumerate()
            .map(one)
            .collect()
    }

    /// Puts the tokens of `parts` through `model` in one step, and returns the logits
    /// that the parts ask for, a row each, in order; `None` when none does. The
    /// sequences go on with [`advance`](Self::advance); without it the same step can run
    /// again, over the same places.
    ///
    /// # Errors
    /// A sentence when a sequence of `parts` was not begun here.
    pub fn run(
        &mut self,
        model: &dyn PagedModel,
        engine: &ComputeEngine,
        parts: &mut [Part<'_>],
    ) -> Result<Option<Tensor>, String> {
        for part in parts.iter_mut() {
            self.book.extend(part.sequence, part.ids.len());
        }
        let rows: Vec<(&Sequence, usize)> =
            parts.iter().map(|p| (&*p.sequence, p.ids.len())).collect();
        let groups = self.rows(&rows, false, |_| true)?;
        let (mut ids, mut positions, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        for part in parts.iter() {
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
            positions: &positions,
        };
        let logits = no_grad(|| model.forward_step(engine, &ids, step, &outputs))?;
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
        let rows = drafter.block();
        for (sequence, _) in blocks.iter_mut() {
            self.book.extend(sequence, rows);
        }
        let parts: Vec<(&Sequence, usize)> = blocks.iter().map(|(s, _)| (&**s, rows)).collect();
        let layers = drafter.layers();
        let of = &self.cache.layout.layers[layers];
        let runs = |g| of.iter().any(|(group, _)| *group == g);
        let groups = self.rows(&parts, true, runs)?;
        let positions: Vec<u32> = parts
            .iter()
            .flat_map(|(s, _)| (s.len()..s.len() + rows).map(|p| p as u32))
            .collect();
        let step = Step {
            cache: &self.cache,
            groups: &groups,
            positions: &positions,
        };
        let last: Vec<u32> = blocks.iter().map(|(_, id)| *id).collect();
        no_grad(|| drafter.draft_step(engine, &last, step))
    }

    /// Takes `ids`, the first tokens of a part that [`run`](Self::run) has run, into their
    /// sequence. What the step wrote for the others is written over by the next.
    pub fn advance(&mut self, sequence: &mut Sequence, ids: &[u32]) {
        self.book.advance(sequence, ids);
    }

    /// Takes `ids` into `sequence` without running them, so that a benchmark has a long
    /// sequence at once: their keys and values are whatever the pages held.
    #[doc(hidden)]
    pub fn pretend(&mut self, sequence: &mut Sequence, ids: &[u32]) {
        for ids in ids.chunks(self.limits.chunk) {
            self.book.extend(sequence, ids.len());
            self.book.advance(sequence, ids);
        }
    }

    /// Keeps the state of `sequence` for the next turn of its conversation.
    pub fn keep(&mut self, sequence: &Sequence) {
        self.book.keep(sequence);
    }

    /// Keeps the state of `sequence` for other conversations with the same start.
    pub fn keep_branch(&mut self, sequence: &Sequence) {
        self.book.keep_branch(sequence);
    }

    /// Ends `sequence`.
    pub fn finish(&mut self, sequence: Sequence) {
        self.book.finish(sequence);
    }
}
