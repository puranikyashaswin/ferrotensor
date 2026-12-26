//! Banked streaming weight store: serves fixed-size weight pages to the GPU
//! from a bounded, elastic pool of per-bank slots.
//!
//! Any model whose weights exceed GPU memory (MoE experts per layer, or dense
//! weight slabs per block) can implement [`PageSource`] and stream pages on
//! demand through [`PageStore`]. [`ExpertStore`] is the [`Q4Pack`]
//! specialization (`PageStore<Q4Pack>`).
//!
//! The Qwen4 model does not use the store yet: `ferrotensor-graph` keeps its
//! own slot table and its own GPU buffers.
//!
//! Each bank owns `slots_per_bank` slots of one page each. [`PageStore::fetch`]
//! takes the page ids requested for a bank and returns the slot of each: a
//! resident page is a hit; a missing page is read from the [`PageSource`] into
//! a 16 KiB-aligned staging buffer and written into the least recently used
//! unpinned slot. Hot pages at the head of [`PageSource::hot_order`] are
//! pinned on creation and stay resident until shrunk.
//!
//! The pool is split by bank (for example, by transformer layer) because layers
//! are visited in a cycle: one global LRU would evict early layers before the
//! next token reached them again.
//!
//! The slots of a bank live in one GPU buffer; slot `s` occupies byte range
//! `s * page_bytes .. (s + 1) * page_bytes` of [`PageStore::buffer`]. Pools
//! resize in either direction via [`PageStore::shrink_to`],
//! [`PageStore::grow_to`], and [`PageStore::resize_to`] while preserving
//! resident GPU contents. Growth passes the memory check of
//! [`admission`] first.

use crate::admission::{self, AdmissionError, MemoryProbe, Policy};
use crate::nocache::StagingBuf;
use crate::q4pack::{bad, Q4Pack};
use crate::LoaderError;
use ferrotensor_backend::wgpu::{self, Buffer, BufferDescriptor, BufferUsages};
use ferrotensor_backend::WgpuContext;
use std::collections::HashMap;
use std::sync::Arc;

/// Geometry of a banked streaming weight source (such as layers of MoE experts
/// or blocks of dense weight slabs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageGeometry {
    /// Independent slot banks (typically one per transformer layer).
    pub banks: usize,
    /// Total addressable pages in each bank (for example, experts per layer).
    pub pages_per_bank: usize,
    /// Fixed byte size of one page.
    pub page_bytes: usize,
}

/// Source of fixed-size weight pages streamed into GPU slots by [`PageStore`].
pub trait PageSource: Send + Sync {
    /// Geometry of the banked page table.
    fn page_geometry(&self) -> PageGeometry;

    /// Hotness-ordered page ids for `bank`, used to choose pinned pages.
    /// Returns `None` if `bank` is out of range.
    fn hot_order(&self, bank: usize) -> Option<&[u32]>;

    /// Reads the raw bytes of `(bank, page)` into `dst` (whose length equals
    /// [`PageGeometry::page_bytes`]).
    ///
    /// # Errors
    /// Returns a [`LoaderError`] when the page is out of range or I/O fails.
    fn read_page(&self, bank: usize, page: usize, dst: &mut [u8]) -> Result<(), LoaderError>;
}

impl PageSource for Q4Pack {
    fn page_geometry(&self) -> PageGeometry {
        let g = *self.geometry();
        PageGeometry {
            banks: g.layers,
            pages_per_bank: g.experts,
            page_bytes: g.entry_bytes,
        }
    }

    fn hot_order(&self, bank: usize) -> Option<&[u32]> {
        self.expert_order(bank)
    }

    fn read_page(&self, bank: usize, page: usize, dst: &mut [u8]) -> Result<(), LoaderError> {
        self.read_expert(bank, page, dst)
    }
}

/// Why the slot table refused a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotError {
    /// The table was asked for no layers, no experts or no slots.
    Empty,
    /// More pinned experts than slots, or a pinned list with an id that is
    /// out of range or repeated.
    BadPinned {
        /// The layer of the list.
        layer: usize,
    },
    /// A layer the table does not have.
    NoLayer(usize),
    /// An expert id the layer does not have.
    NoExpert {
        /// The layer asked about.
        layer: usize,
        /// The id.
        expert: u32,
    },
    /// A request that names more distinct experts than the layer has slots
    /// that are free to take them.
    NoRoom {
        /// The layer asked about.
        layer: usize,
        /// Distinct experts the request names.
        wanted: usize,
        /// Slots the layer has.
        slots: usize,
        /// Slots that hold a pinned expert.
        pinned: usize,
    },
}

impl std::fmt::Display for SlotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "the expert store needs layers, experts and slots"),
            Self::BadPinned { layer } => write!(
                f,
                "layer {layer}: the pinned experts do not fit its slots or are not distinct ids of its experts"
            ),
            Self::NoLayer(layer) => write!(f, "layer {layer} has no experts in this pack"),
            Self::NoExpert { layer, expert } => {
                write!(f, "layer {layer} has no expert {expert}")
            }
            Self::NoRoom {
                layer,
                wanted,
                slots,
                pinned,
            } => write!(
                f,
                "layer {layer}: {wanted} distinct experts asked for, but only {} of {slots} slots can take an expert ({pinned} are pinned)",
                slots - pinned
            ),
        }
    }
}

impl std::error::Error for SlotError {}

/// Where one requested expert is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The expert id.
    pub expert: u32,
    /// Its slot in the layer.
    pub slot: usize,
    /// Whether the expert was in the slot already.
    pub hit: bool,
    /// The expert that left the slot, when this one took the place of another.
    pub evicted: Option<u32>,
}

#[derive(Clone, Debug)]
struct LayerSlots {
    experts: usize,
    owner: Vec<Option<u32>>,
    stamp: Vec<u64>,
    index: HashMap<u32, usize>,
}

/// Which expert is in which slot of each layer: the pure part of the store,
/// with no GPU and no file.
///
/// Slots `0..pinned` of a layer hold its pinned experts in the order given.
/// The other slots are LRU: a miss takes a free slot, else the slot used
/// least recently, but never one that an expert of the same request needs.
#[derive(Clone, Debug)]
pub struct SlotTable {
    layers: Vec<LayerSlots>,
    slots: usize,
    pinned: Vec<usize>,
    clock: u64,
}

impl SlotTable {
    /// A table of `layers` layers with `experts` experts and `slots` slots
    /// each. `pinned[layer]` lists the experts that never leave; a layer
    /// with no list pins none.
    ///
    /// # Errors
    ///
    /// [`SlotError::Empty`] for a zero size, and [`SlotError::BadPinned`]
    /// when a list is longer than `slots` or holds an id that is out of
    /// range or repeated.
    pub fn new(
        layers: usize,
        experts: usize,
        slots: usize,
        pinned: &[Vec<u32>],
    ) -> Result<Self, SlotError> {
        if layers == 0 || experts == 0 || slots == 0 {
            return Err(SlotError::Empty);
        }
        let mut table = Self {
            layers: Vec::with_capacity(layers),
            slots,
            pinned: Vec::with_capacity(layers),
            clock: 0,
        };
        for layer in 0..layers {
            let list = pinned.get(layer).map_or(&[][..], Vec::as_slice);
            let mut state = LayerSlots {
                experts,
                owner: vec![None; slots],
                stamp: vec![0; slots],
                index: HashMap::new(),
            };
            if list.len() > slots {
                return Err(SlotError::BadPinned { layer });
            }
            for (slot, id) in list.iter().enumerate() {
                if (*id as usize) >= experts || state.index.insert(*id, slot).is_some() {
                    return Err(SlotError::BadPinned { layer });
                }
                state.owner[slot] = Some(*id);
            }
            table.pinned.push(list.len());
            table.layers.push(state);
        }
        Ok(table)
    }

    /// Slots per layer.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The pinned experts of `layer` with their slots.
    pub fn pinned(&self, layer: usize) -> Vec<(u32, usize)> {
        self.layers.get(layer).map_or_else(Vec::new, |l| {
            l.owner[..self.pinned[layer]]
                .iter()
                .enumerate()
                .filter_map(|(slot, id)| id.map(|id| (id, slot)))
                .collect()
        })
    }

    /// The slot that holds `expert` of `layer`, if any.
    pub fn slot_of(&self, layer: usize, expert: u32) -> Option<usize> {
        self.layers.get(layer)?.index.get(&expert).copied()
    }

    /// Slots of `layer` that hold an expert.
    pub fn occupied(&self, layer: usize) -> usize {
        self.layers
            .get(layer)
            .map_or(0, |l| l.owner.iter().flatten().count())
    }

    /// Places `experts`, the ids the router picked in `layer`, and returns
    /// one [`Placement`] per id, in the order asked. An id that repeats gets
    /// the same slot again, as a hit. Every expert of the request keeps its
    /// slot until the request is served.
    ///
    /// # Errors
    ///
    /// [`SlotError::NoLayer`], [`SlotError::NoExpert`] or
    /// [`SlotError::NoRoom`]. The table is not changed by a refused request.
    pub fn assign(&mut self, layer: usize, experts: &[u32]) -> Result<Vec<Placement>, SlotError> {
        let pinned = *self.pinned.get(layer).ok_or(SlotError::NoLayer(layer))?;
        let state = &self.layers[layer];
        for id in experts {
            if (*id as usize) >= state.experts {
                return Err(SlotError::NoExpert { layer, expert: *id });
            }
        }
        let mut distinct: Vec<u32> = Vec::new();
        for id in experts {
            if !distinct.contains(id) {
                distinct.push(*id);
            }
        }
        let missing = distinct
            .iter()
            .filter(|id| !state.index.contains_key(id))
            .count();
        let free = state
            .owner
            .iter()
            .enumerate()
            .filter(|(slot, owner)| {
                *slot >= pinned && (owner.is_none() || !self.needed(state, *slot, &distinct))
            })
            .count();
        if missing > free {
            return Err(SlotError::NoRoom {
                layer,
                wanted: distinct.len(),
                slots: self.slots,
                pinned,
            });
        }
        self.clock += 1;
        let tick = self.clock;
        let state = &mut self.layers[layer];
        for id in &distinct {
            if let Some(slot) = state.index.get(id) {
                state.stamp[*slot] = tick;
            }
        }
        let mut out = Vec::with_capacity(experts.len());
        for id in experts {
            if let Some(slot) = state.index.get(id) {
                out.push(Placement {
                    expert: *id,
                    slot: *slot,
                    hit: true,
                    evicted: None,
                });
                continue;
            }
            // The room check above counted a slot for every miss, so one is
            // free or stale here.
            let victim = (pinned..self.slots)
                .filter(|s| state.owner[*s].is_none() || state.stamp[*s] != tick)
                .min_by_key(|s| {
                    let held = state.owner[*s].is_some();
                    (held, if held { state.stamp[*s] } else { 0 }, *s)
                })
                .ok_or(SlotError::NoRoom {
                    layer,
                    wanted: distinct.len(),
                    slots: self.slots,
                    pinned,
                })?;
            let evicted = state.owner[victim].take();
            if let Some(old) = evicted {
                state.index.remove(&old);
            }
            state.owner[victim] = Some(*id);
            state.stamp[victim] = tick;
            state.index.insert(*id, victim);
            out.push(Placement {
                expert: *id,
                slot: victim,
                hit: false,
                evicted,
            });
        }
        Ok(out)
    }

    /// Whether the expert in `slot` is one of `distinct`.
    fn needed(&self, state: &LayerSlots, slot: usize, distinct: &[u32]) -> bool {
        state.owner[slot].is_some_and(|id| distinct.contains(&id))
    }

    /// Empties `slot` of `layer`, for a slot whose fill failed.
    pub fn invalidate(&mut self, layer: usize, slot: usize) {
        let pinned = self.pinned.get(layer).copied().unwrap_or(0);
        if let Some(state) = self.layers.get_mut(layer) {
            if slot >= pinned {
                if let Some(old) = state.owner.get_mut(slot).and_then(Option::take) {
                    state.index.remove(&old);
                }
            }
        }
    }

    /// Cuts every layer to `slots` slots and returns the experts that lost
    /// their slot, as (layer, expert). The slots that stay keep their
    /// experts and their numbers. At most `max_pinned` experts of a layer
    /// stay pinned: the later ones in the pinned order are left in their
    /// slots but can be evicted from now on, so a small pool still has room
    /// for the experts of a request.
    ///
    /// # Errors
    ///
    /// [`SlotError::Empty`] for zero slots.
    pub fn shrink(
        &mut self,
        slots: usize,
        max_pinned: usize,
    ) -> Result<Vec<(usize, u32)>, SlotError> {
        if slots == 0 {
            return Err(SlotError::Empty);
        }
        let mut lost = Vec::new();
        if slots >= self.slots {
            return Ok(lost);
        }
        for (layer, state) in self.layers.iter_mut().enumerate() {
            for slot in slots..self.slots {
                if let Some(id) = state.owner[slot] {
                    state.index.remove(&id);
                    lost.push((layer, id));
                }
            }
            state.owner.truncate(slots);
            state.stamp.truncate(slots);
            self.pinned[layer] = self.pinned[layer].min(max_pinned).min(slots);
        }
        self.slots = slots;
        Ok(lost)
    }

    /// Expands every layer to `slots` slots, keeping all resident and pinned
    /// experts in their existing slots and adding empty slots at the end.
    ///
    /// # Errors
    ///
    /// [`SlotError::Empty`] for zero slots.
    pub fn grow(&mut self, slots: usize) -> Result<(), SlotError> {
        if slots == 0 {
            return Err(SlotError::Empty);
        }
        if slots <= self.slots {
            return Ok(());
        }
        for state in &mut self.layers {
            state.owner.resize(slots, None);
            state.stamp.resize(slots, 0);
        }
        self.slots = slots;
        Ok(())
    }
}

/// What the store has done since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    /// Requested experts that were in a slot.
    pub hits: u64,
    /// Requested experts that were read from the pack.
    pub misses: u64,
    /// Bytes of expert entries served from slots.
    pub hit_bytes: u64,
    /// Bytes read from the pack and written to slots (the pinned experts
    /// loaded at the start are counted here too).
    pub miss_bytes: u64,
    /// Misses that took the slot of another expert.
    pub evictions: u64,
}

impl StoreStats {
    /// The share of requested experts that were hits, 0 when none were asked.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// Banked GPU slot pool backed by any [`PageSource`]. See the module
/// documentation. The Qwen4 model does not use it yet.
#[derive(Debug)]
pub struct PageStore<S: PageSource> {
    ctx: Arc<WgpuContext>,
    source: Arc<S>,
    table: SlotTable,
    buffers: Vec<Buffer>,
    staging: StagingBuf,
    entry_bytes: usize,
    pages_per_bank: usize,
    stats: StoreStats,
}

/// The experts of a [`Q4Pack`] served through [`PageStore`].
pub type ExpertStore = PageStore<Q4Pack>;

impl<S: PageSource> PageStore<S> {
    /// Makes the buffers and loads the pinned pages: the first
    /// `pinned_per_layer` pages of [`PageSource::hot_order`] in each bank.
    ///
    /// # Errors
    ///
    /// An error when the sizes are zero, the pinned pages do not fit the
    /// slots, a bank buffer is larger than the GPU allows, or the source
    /// cannot be read.
    pub fn new(
        ctx: Arc<WgpuContext>,
        source: Arc<S>,
        slots_per_layer: usize,
        pinned_per_layer: usize,
    ) -> Result<Self, LoaderError> {
        let geometry = source.page_geometry();
        let slots = slots_per_layer.min(geometry.pages_per_bank);
        // Refuse impossible sizes before anything of that size is allocated.
        let (layer_bytes, _) =
            Self::checked_bytes(&ctx, geometry.banks, slots, geometry.page_bytes)?;
        let pinned_per_layer = pinned_per_layer.min(slots);
        let mut pinned = Vec::with_capacity(geometry.banks);
        for layer in 0..geometry.banks {
            let order = source
                .hot_order(layer)
                .ok_or_else(|| bad(format!("the pack has no experts in layer {layer}")))?;
            pinned.push(order[..pinned_per_layer.min(order.len())].to_vec());
        }
        let table = SlotTable::new(geometry.banks, geometry.pages_per_bank, slots, &pinned)
            .map_err(|e| bad(e.to_string()))?;
        let buffers = (0..geometry.banks)
            .map(|layer| Self::new_buffer(&ctx, layer, layer_bytes))
            .collect();
        let mut store = Self {
            ctx,
            source,
            table,
            buffers,
            staging: StagingBuf::new(geometry.page_bytes),
            entry_bytes: geometry.page_bytes,
            pages_per_bank: geometry.pages_per_bank,
            stats: StoreStats::default(),
        };
        for layer in 0..geometry.banks {
            for (expert, slot) in store.table.pinned(layer) {
                store.fill(layer, expert, slot)?;
            }
        }
        store.ctx.flush();
        Ok(store)
    }

    /// The bytes of the buffer of one bank and of all `banks` of them.
    fn checked_bytes(
        ctx: &WgpuContext,
        banks: usize,
        slots: usize,
        page_bytes: usize,
    ) -> Result<(usize, u64), LoaderError> {
        if page_bytes == 0 {
            return Err(bad("a page of the source has no bytes".into()));
        }
        // The GPU takes writes in whole words only and panics on others.
        if !(page_bytes as u64).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(bad(format!(
                "a page of {page_bytes} bytes is not a multiple of {} bytes",
                wgpu::COPY_BUFFER_ALIGNMENT
            )));
        }
        let layer_bytes = slots
            .checked_mul(page_bytes)
            .ok_or_else(|| bad("the slots of a layer are too big".into()))?;
        let limits = ctx.device.limits();
        let allowed = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if layer_bytes as u64 > allowed {
            return Err(bad(format!(
                "{slots} slots of {page_bytes} bytes are {layer_bytes} bytes per layer, above the {allowed} bytes this GPU allows for one buffer; use fewer slots per layer"
            )));
        }
        let pool_bytes = (layer_bytes as u64)
            .checked_mul(banks as u64)
            .ok_or_else(|| bad("the slots of all layers are too big".into()))?;
        Ok((layer_bytes, pool_bytes))
    }

    fn new_buffer(ctx: &WgpuContext, layer: usize, bytes: usize) -> Buffer {
        ctx.device.create_buffer(&BufferDescriptor {
            label: Some(&format!("expert slots, layer {layer}")),
            size: bytes as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Reads the page from the source into the aligned staging buffer and
    /// writes it into `slot` of the bank.
    fn fill(&mut self, layer: usize, expert: u32, slot: usize) -> Result<(), LoaderError> {
        self.source
            .read_page(layer, expert as usize, self.staging.entry_mut())?;
        self.ctx.queue.write_buffer(
            &self.buffers[layer],
            (slot * self.entry_bytes) as u64,
            self.staging.entry(),
        );
        self.ctx.note_upload(self.entry_bytes as u64);
        self.stats.miss_bytes += self.entry_bytes as u64;
        Ok(())
    }

    /// The slots of the pages `experts` in `layer`, one per id in the
    /// order given, with every page that was not in a slot read from the
    /// source first. The slots hold the pages until the next call for the
    /// same bank.
    ///
    /// # Errors
    ///
    /// An error for a bank or a page the source does not have, a request
    /// that names more distinct pages than the bank has free slots, or a
    /// read that fails. After a failed read the slots that were not filled
    /// are empty again.
    pub fn fetch(&mut self, layer: usize, experts: &[u32]) -> Result<Vec<usize>, LoaderError> {
        let placements = self
            .table
            .assign(layer, experts)
            .map_err(|e| bad(e.to_string()))?;
        let mut seen: Vec<u32> = Vec::new();
        let mut fresh: Vec<Placement> = Vec::new();
        for p in &placements {
            if seen.contains(&p.expert) {
                self.stats.hits += 1;
                self.stats.hit_bytes += self.entry_bytes as u64;
                continue;
            }
            seen.push(p.expert);
            if p.hit {
                self.stats.hits += 1;
                self.stats.hit_bytes += self.entry_bytes as u64;
            } else {
                fresh.push(*p);
            }
        }
        // Dispatches already recorded may read the slots about to be
        // overwritten: submit them first so the writes come after them.
        if fresh.iter().any(|p| p.evicted.is_some()) {
            self.ctx.flush();
        }
        for (done, p) in fresh.iter().enumerate() {
            if let Err(e) = self.fill(layer, p.expert, p.slot) {
                for rest in &fresh[done..] {
                    self.table.invalidate(layer, rest.slot);
                }
                return Err(e);
            }
            self.stats.misses += 1;
            if p.evicted.is_some() {
                self.stats.evictions += 1;
            }
        }
        Ok(placements.iter().map(|p| p.slot).collect())
    }

    /// The underlying page source.
    pub fn source(&self) -> &Arc<S> {
        &self.source
    }

    /// Geometry of the backing source (banks, pages per bank, page bytes).
    pub fn geometry(&self) -> PageGeometry {
        self.source.page_geometry()
    }

    /// The buffer that holds the slots of `layer`.
    pub fn buffer(&self, layer: usize) -> Option<&Buffer> {
        self.buffers.get(layer)
    }

    /// Bytes of one page entry, the size of a slot.
    pub fn entry_bytes(&self) -> usize {
        self.entry_bytes
    }

    /// The byte range of `slot` in the buffer of a bank.
    pub fn slot_range(&self, slot: usize) -> std::ops::Range<u64> {
        let start = (slot * self.entry_bytes) as u64;
        start..start + self.entry_bytes as u64
    }

    /// Slots per bank now.
    pub fn slots_per_layer(&self) -> usize {
        self.table.slots()
    }

    /// GPU bytes the slots take now.
    pub fn resident_bytes(&self) -> u64 {
        (self.buffers.len() * self.table.slots() * self.entry_bytes) as u64
    }

    /// The slot table, to see what is resident.
    pub fn table(&self) -> &SlotTable {
        &self.table
    }

    /// What the store has done so far.
    pub fn stats(&self) -> StoreStats {
        self.stats
    }

    /// Cuts the pool to `slots` slots per bank to give GPU memory back, as
    /// when the machine reports memory pressure. The pages in the slots
    /// that stay keep their place and their contents.
    ///
    /// `keep_free` slots of each bank stay open to misses: pinned pages
    /// beyond `slots - keep_free` are unpinned, so a request of `keep_free`
    /// pages always fits.
    ///
    /// # Errors
    ///
    /// An error for zero slots.
    pub fn shrink_to(&mut self, slots: usize, keep_free: usize) -> Result<(), LoaderError> {
        let before = self.table.slots();
        self.table
            .shrink(slots, slots.saturating_sub(keep_free))
            .map_err(|e| bad(e.to_string()))?;
        if slots >= before {
            return Ok(());
        }
        self.reallocate_buffers(
            slots,
            (slots * self.entry_bytes) as u64,
            "shrink page slots",
        );
        Ok(())
    }

    /// Expands the pool to `slots` slots per bank (capped at `pages_per_bank`)
    /// while preserving all resident pages in their existing GPU slots.
    ///
    /// `probe` is the machine as it is now
    /// ([`admission::probe`]). For a card with its
    /// own memory `gpu_budget` has to be what this pool alone may hold: the
    /// check does not know the other buffers on the card.
    ///
    /// # Errors
    ///
    /// An error for zero slots, when the expanded bank buffer exceeds the
    /// GPU's buffer size limit, or when the memory admission check refuses
    /// the new buffers. The pool is then as it was.
    pub fn grow_to(
        &mut self,
        slots: usize,
        probe: &MemoryProbe,
        policy: &Policy,
    ) -> Result<(), LoaderError> {
        let target = slots.min(self.pages_per_bank);
        let before = self.table.slots();
        if target == 0 {
            return Err(bad(SlotError::Empty.to_string()));
        }
        if target <= before {
            return Ok(());
        }
        let (_, wanted) =
            Self::checked_bytes(&self.ctx, self.buffers.len(), target, self.entry_bytes)?;
        admission::admit_growth(probe, policy, self.resident_bytes(), wanted, target).map_err(
            |e| {
                // The text of `TooLittleMemory` is about the start of a run.
                let why = match e {
                    AdmissionError::TooLittleMemory {
                        needed, available, ..
                    } => format!(
                        "{target} slots per bank need {needed} bytes and {available} may be taken"
                    ),
                    e => e.to_string(),
                };
                bad(format!("the pool stays at {before} slots per bank: {why}"))
            },
        )?;
        self.table.grow(target).map_err(|e| bad(e.to_string()))?;
        self.reallocate_buffers(
            target,
            (before * self.entry_bytes) as u64,
            "grow page slots",
        );
        Ok(())
    }

    /// Resizes the pool in either direction (`shrink_to` when smaller,
    /// `grow_to` when larger). Only a growth looks at `probe`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`shrink_to`](Self::shrink_to) or
    /// [`grow_to`](Self::grow_to).
    pub fn resize_to(
        &mut self,
        slots: usize,
        keep_free: usize,
        probe: &MemoryProbe,
        policy: &Policy,
    ) -> Result<(), LoaderError> {
        let current = self.table.slots();
        if slots < current {
            self.shrink_to(slots, keep_free)
        } else if slots > current {
            self.grow_to(slots, probe, policy)
        } else {
            Ok(())
        }
    }

    fn reallocate_buffers(&mut self, new_slots: usize, copy_bytes: u64, label: &str) {
        // Work already recorded may read the old buffers.
        self.ctx.flush();
        let new_bytes = new_slots * self.entry_bytes;
        for layer in 0..self.buffers.len() {
            let new = Self::new_buffer(&self.ctx, layer, new_bytes);
            let mut encoder = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            encoder.copy_buffer_to_buffer(&self.buffers[layer], 0, &new, 0, copy_bytes);
            self.ctx.queue.submit(Some(encoder.finish()));
            let old = std::mem::replace(&mut self.buffers[layer], new);
            old.destroy();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::admission::Pressure;

    fn slots(p: &[Placement]) -> Vec<usize> {
        p.iter().map(|p| p.slot).collect()
    }

    #[test]
    fn a_miss_fills_a_free_slot_and_a_second_ask_is_a_hit() {
        let mut t = SlotTable::new(2, 16, 4, &[]).unwrap();
        let first = t.assign(0, &[5, 9]).unwrap();
        assert_eq!(slots(&first), [0, 1]);
        assert!(first.iter().all(|p| !p.hit && p.evicted.is_none()));
        let again = t.assign(0, &[9, 5, 2]).unwrap();
        assert_eq!(slots(&again), [1, 0, 2]);
        assert_eq!(
            again.iter().map(|p| p.hit).collect::<Vec<_>>(),
            [true, true, false]
        );
        // The other layer has its own slots.
        assert_eq!(t.slot_of(1, 5), None);
        assert_eq!(slots(&t.assign(1, &[5]).unwrap()), [0]);
        assert_eq!(t.occupied(0), 3);
    }

    #[test]
    fn the_least_recently_used_expert_leaves_first() {
        let mut t = SlotTable::new(1, 16, 3, &[]).unwrap();
        t.assign(0, &[1, 2, 3]).unwrap();
        t.assign(0, &[1]).unwrap();
        // 2 was used longest ago, then 3, then 1.
        let p = t.assign(0, &[7]).unwrap();
        assert_eq!((p[0].slot, p[0].evicted), (1, Some(2)));
        let p = t.assign(0, &[8]).unwrap();
        assert_eq!((p[0].slot, p[0].evicted), (2, Some(3)));
        let p = t.assign(0, &[9]).unwrap();
        assert_eq!((p[0].slot, p[0].evicted), (0, Some(1)));
        assert_eq!(t.slot_of(0, 2), None);
    }

    #[test]
    fn a_request_never_evicts_its_own_experts() {
        let mut t = SlotTable::new(1, 16, 3, &[]).unwrap();
        t.assign(0, &[1, 2, 3]).unwrap();
        // 3 is the newest but 1 and 2 are asked for again: only 3 can go.
        let p = t.assign(0, &[1, 2, 4]).unwrap();
        assert_eq!(slots(&p), [0, 1, 2]);
        assert_eq!(p[2].evicted, Some(3));
        // Three new experts replace all three, none twice.
        let p = t.assign(0, &[10, 11, 12]).unwrap();
        let mut got = slots(&p);
        got.sort_unstable();
        assert_eq!(got, [0, 1, 2]);
    }

    #[test]
    fn pinned_experts_keep_their_slots() {
        let mut t = SlotTable::new(1, 16, 4, &[vec![8, 3]]).unwrap();
        assert_eq!(t.pinned(0), [(8, 0), (3, 1)]);
        for round in 0..20u32 {
            let p = t.assign(0, &[10 + round % 6, 4]).unwrap();
            assert!(p.iter().all(|p| p.slot >= 2));
        }
        let p = t.assign(0, &[3, 8]).unwrap();
        assert_eq!(slots(&p), [1, 0]);
        assert!(p.iter().all(|p| p.hit));
    }

    #[test]
    fn a_request_that_does_not_fit_is_refused_and_changes_nothing() {
        let mut t = SlotTable::new(1, 16, 3, &[vec![0]]).unwrap();
        t.assign(0, &[5]).unwrap();
        let before = t.clone();
        // Three distinct misses, two slots free to take them.
        let err = t.assign(0, &[1, 2, 3]).unwrap_err();
        assert_eq!(
            err,
            SlotError::NoRoom {
                layer: 0,
                wanted: 3,
                slots: 3,
                pinned: 1
            }
        );
        assert!(err.to_string().contains("only 2 of 3 slots"));
        assert_eq!(t.slot_of(0, 5), before.slot_of(0, 5));
        assert_eq!(t.occupied(0), before.occupied(0));
        assert_eq!(
            t.assign(0, &[16]).unwrap_err(),
            SlotError::NoExpert {
                layer: 0,
                expert: 16
            }
        );
        assert_eq!(t.assign(1, &[0]).unwrap_err(), SlotError::NoLayer(1));
        // A duplicate id counts once.
        assert!(t.assign(0, &[1, 1, 1, 2]).is_ok());
    }

    #[test]
    fn bad_sizes_and_pinned_lists_are_refused() {
        assert_eq!(SlotTable::new(0, 4, 4, &[]).unwrap_err(), SlotError::Empty);
        assert_eq!(SlotTable::new(1, 4, 0, &[]).unwrap_err(), SlotError::Empty);
        for pinned in [vec![0, 1, 2], vec![1, 1], vec![4]] {
            assert_eq!(
                SlotTable::new(1, 4, 2, &[pinned]).unwrap_err(),
                SlotError::BadPinned { layer: 0 }
            );
        }
    }

    #[test]
    fn a_failed_fill_empties_its_slot_but_never_a_pinned_one() {
        let mut t = SlotTable::new(1, 16, 3, &[vec![6]]).unwrap();
        let p = t.assign(0, &[2]).unwrap();
        t.invalidate(0, p[0].slot);
        assert_eq!(t.slot_of(0, 2), None);
        t.invalidate(0, 0);
        assert_eq!(t.slot_of(0, 6), Some(0));
        // The emptied slot is the first one taken again.
        assert_eq!(t.assign(0, &[9]).unwrap()[0].slot, p[0].slot);
    }

    #[test]
    fn shrinking_drops_the_high_slots_and_keeps_the_rest() {
        let mut t = SlotTable::new(2, 16, 5, &[vec![9], vec![9]]).unwrap();
        for layer in 0..2 {
            t.assign(layer, &[1, 2, 3, 4]).unwrap();
        }
        assert_eq!(t.shrink(5, 1).unwrap(), []);
        let lost = t.shrink(3, 1).unwrap();
        assert_eq!(lost, [(0, 3), (0, 4), (1, 3), (1, 4)]);
        assert_eq!(t.slots(), 3);
        assert_eq!(t.slot_of(0, 2), Some(2));
        assert_eq!(t.slot_of(0, 4), None);
        // The smaller table still serves requests within its slots.
        let p = t.assign(1, &[7, 8]).unwrap();
        assert!(p.iter().all(|p| p.slot < 3 && p.slot >= 1));
        assert_eq!(t.shrink(0, 0).unwrap_err(), SlotError::Empty);
    }

    #[test]
    fn a_shrink_unpins_the_experts_a_request_needs_room_for() {
        let mut t = SlotTable::new(1, 16, 6, &[vec![10, 11, 12, 13]]).unwrap();
        t.assign(0, &[1, 2]).unwrap();
        // Four slots, four pinned: nothing can be evicted.
        let mut full = t.clone();
        full.shrink(4, 4).unwrap();
        assert!(matches!(
            full.assign(0, &[3]),
            Err(SlotError::NoRoom { .. })
        ));
        // Keeping one pinned leaves three slots for a request of three.
        let lost = t.shrink(4, 1).unwrap();
        assert_eq!(lost, [(0, 1), (0, 2)]);
        assert_eq!(t.pinned(0), [(10, 0)]);
        let p = t.assign(0, &[3, 4, 5]).unwrap();
        assert!(p.iter().all(|p| p.slot >= 1 && !p.hit));
        assert_eq!(t.slot_of(0, 10), Some(0));
        assert_eq!(t.slot_of(0, 13), None);
    }

    #[test]
    fn the_hit_rate_counts_experts() {
        let mut stats = StoreStats::default();
        assert_eq!(stats.hit_rate(), 0.0);
        stats.hits = 3;
        stats.misses = 1;
        assert_eq!(stats.hit_rate(), 0.75);
    }

    #[test]
    fn growing_adds_empty_slots_and_preserves_resident_and_pinned() {
        let mut t = SlotTable::new(2, 16, 3, &[vec![7], vec![4]]).unwrap();
        t.assign(0, &[1, 2]).unwrap();
        t.assign(1, &[5]).unwrap();
        t.grow(5).unwrap();
        assert_eq!(t.slots(), 5);
        assert_eq!(t.pinned(0), [(7, 0)]);
        assert_eq!(t.slot_of(0, 1), Some(1));
        assert_eq!(t.slot_of(0, 2), Some(2));
        assert_eq!(t.slot_of(1, 5), Some(1));
        // New pages take the freshly added empty slots without evicting 1 or 2.
        let p = t.assign(0, &[10, 11]).unwrap();
        assert_eq!(slots(&p), [3, 4]);
        assert!(p.iter().all(|p| !p.hit && p.evicted.is_none()));
        assert_eq!(t.slot_of(0, 1), Some(1));
        assert_eq!(t.slot_of(0, 2), Some(2));
        // Growing to the same or smaller size is a no-op; zero is rejected.
        t.grow(3).unwrap();
        assert_eq!(t.slots(), 5);
        assert_eq!(t.grow(0).unwrap_err(), SlotError::Empty);
    }

    /// Synthetic in-memory [`PageSource`] for model-agnostic GPU tests.
    #[derive(Debug)]
    struct SyntheticSource {
        geometry: PageGeometry,
        orders: Vec<Vec<u32>>,
    }

    impl SyntheticSource {
        fn new(banks: usize, pages_per_bank: usize, page_bytes: usize) -> Self {
            let orders = (0..banks)
                .map(|b| {
                    (0..pages_per_bank as u32)
                        .rev()
                        .map(|p| (p + b as u32) % pages_per_bank as u32)
                        .collect()
                })
                .collect();
            Self {
                geometry: PageGeometry {
                    banks,
                    pages_per_bank,
                    page_bytes,
                },
                orders,
            }
        }

        fn expected_bytes(&self, bank: usize, page: usize) -> Vec<u8> {
            (0..self.geometry.page_bytes)
                .map(|i| ((bank * 37 + page * 13 + i) & 0xff) as u8)
                .collect()
        }
    }

    impl PageSource for SyntheticSource {
        fn page_geometry(&self) -> PageGeometry {
            self.geometry
        }

        fn hot_order(&self, bank: usize) -> Option<&[u32]> {
            self.orders.get(bank).map(Vec::as_slice)
        }

        fn read_page(&self, bank: usize, page: usize, dst: &mut [u8]) -> Result<(), LoaderError> {
            if bank >= self.geometry.banks || page >= self.geometry.pages_per_bank {
                return Err(bad(format!("page ({bank}, {page}) out of range")));
            }
            let data = self.expected_bytes(bank, page);
            dst.copy_from_slice(&data);
            Ok(())
        }
    }

    fn read_gpu_slot(ctx: &WgpuContext, buf: &Buffer, slot: usize, entry_bytes: usize) -> Vec<u8> {
        let staging = ctx.device.create_buffer(&BufferDescriptor {
            label: Some("readback page slot"),
            size: entry_bytes as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("copy page slot"),
            });
        encoder.copy_buffer_to_buffer(
            buf,
            (slot * entry_bytes) as u64,
            &staging,
            0,
            entry_bytes as u64,
        );
        ctx.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let bytes = slice.get_mapped_range().unwrap().to_vec();
        staging.unmap();
        bytes
    }

    /// A machine whose card may hold `card` bytes.
    fn machine(card: u64, pressure: Pressure) -> MemoryProbe {
        MemoryProbe {
            total_ram: 1 << 33,
            available_ram: 1 << 32,
            swap_used: 0,
            pressure,
            unified: false,
            gpu_budget: Some(card),
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_growth_leaves_the_pool_as_it_was() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let source = Arc::new(SyntheticSource::new(2, 8, 256));
        let mut store = PageStore::new(ctx.clone(), source.clone(), 3, 1).unwrap();
        assert_eq!(store.fetch(0, &[1, 2]).unwrap(), [1, 2]);
        let stats = store.stats();
        let pinned = source.hot_order(0).unwrap()[0];
        let as_it_was = |store: &PageStore<SyntheticSource>| {
            assert_eq!(store.slots_per_layer(), 3);
            assert_eq!(store.table().pinned(0), [(pinned, 0)]);
            assert_eq!(store.table().slot_of(0, 1), Some(1));
            assert_eq!(store.table().slot_of(0, 2), Some(2));
            assert_eq!(store.table().occupied(0), 3);
            assert_eq!(store.stats(), stats);
            for bank in 0..2 {
                assert_eq!(store.buffer(bank).unwrap().size(), 3 * 256);
            }
            for (slot, page) in [(0, pinned as usize), (1, 1), (2, 2)] {
                assert_eq!(
                    read_gpu_slot(&ctx, store.buffer(0).unwrap(), slot, 256),
                    source.expected_bytes(0, page)
                );
            }
        };
        let policy = Policy::default();

        // The pool holds 1,536 bytes and 6 slots would need 3,072 beside it,
        // more than a card of 4,096 bytes has left.
        let small = machine(4096, Pressure::Normal);
        let e = store.grow_to(6, &small, &policy).unwrap_err().to_string();
        assert_eq!(
            e,
            "the pool stays at 3 slots per bank: 6 slots per bank need 3072 bytes and 2560 may be taken"
        );
        as_it_was(&store);
        assert!(store.resize_to(6, 1, &small, &policy).is_err());
        as_it_was(&store);

        let critical = machine(1 << 30, Pressure::Critical);
        let e = store
            .grow_to(4, &critical, &policy)
            .unwrap_err()
            .to_string();
        assert!(e.contains("critical memory pressure"), "{e}");
        as_it_was(&store);

        // Zero slots.
        assert!(store.grow_to(0, &small, &policy).is_err());
        assert!(store.resize_to(0, 1, &small, &policy).is_err());
        as_it_was(&store);
        assert!(PageStore::new(ctx.clone(), source.clone(), 0, 0).is_err());

        // The same card admits 5 slots, 2,560 bytes.
        store.grow_to(5, &small, &policy).unwrap();
        assert_eq!(store.slots_per_layer(), 5);
        assert_eq!(store.buffer(1).unwrap().size(), 5 * 256);
    }

    /// A source with more pages than any GPU holds.
    #[derive(Debug)]
    struct Endless {
        banks: usize,
    }

    impl PageSource for Endless {
        fn page_geometry(&self) -> PageGeometry {
            PageGeometry {
                banks: self.banks,
                pages_per_bank: usize::MAX,
                page_bytes: 256,
            }
        }

        fn hot_order(&self, _bank: usize) -> Option<&[u32]> {
            Some(&[])
        }

        fn read_page(&self, _: usize, _: usize, _: &mut [u8]) -> Result<(), LoaderError> {
            Ok(())
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn sizes_that_do_not_fit_are_errors() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let one = Arc::new(Endless { banks: 1 });
        // Slots times page bytes overflows, and 2^40 slots do not fit a buffer.
        for (slots, why) in [(usize::MAX, "too big"), (1 << 40, "this GPU allows")] {
            let e = PageStore::new(ctx.clone(), one.clone(), slots, 0).unwrap_err();
            assert!(e.to_string().contains(why), "{e}");
        }
        let empty = Arc::new(SyntheticSource::new(1, 8, 0));
        assert!(PageStore::new(ctx.clone(), empty, 1, 0).is_err());
        let odd = Arc::new(SyntheticSource::new(1, 8, 6));
        let e = PageStore::new(ctx.clone(), odd, 1, 0).unwrap_err();
        assert!(e.to_string().contains("multiple of 4"), "{e}");
        let many = Arc::new(Endless { banks: usize::MAX });
        let e = PageStore::new(ctx.clone(), many, 1, 0).unwrap_err();
        assert!(e.to_string().contains("all layers are too big"), "{e}");

        let mut store = PageStore::new(ctx, one, 1, 0).unwrap();
        let policy = Policy::default();
        let room = machine(u64::MAX, Pressure::Normal);
        for (slots, why) in [(usize::MAX, "too big"), (1 << 40, "this GPU allows")] {
            let e = store.grow_to(slots, &room, &policy).unwrap_err();
            assert!(e.to_string().contains(why), "{e}");
            let e = store.resize_to(slots, 0, &room, &policy).unwrap_err();
            assert!(e.to_string().contains(why), "{e}");
            assert_eq!(store.slots_per_layer(), 1);
            assert_eq!(store.resident_bytes(), 256);
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn page_store_streams_grows_and_shrinks_any_page_source_on_gpu() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let source = Arc::new(SyntheticSource::new(2, 8, 256));
        let mut store = PageStore::new(ctx.clone(), source.clone(), 3, 1).unwrap();
        assert_eq!(store.geometry(), source.page_geometry());
        assert!(Arc::ptr_eq(store.source(), &source));
        assert_eq!(store.slots_per_layer(), 3);
        assert_eq!(store.resident_bytes(), 2 * 3 * 256);

        // Pinned page of bank 0 is hot_order(0)[0] in slot 0.
        let pinned0 = source.hot_order(0).unwrap()[0];
        let got = read_gpu_slot(&ctx, store.buffer(0).unwrap(), 0, 256);
        assert_eq!(got, source.expected_bytes(0, pinned0 as usize));

        // Fetch two unpinned pages into slots 1 and 2.
        let s = store.fetch(0, &[1, 2]).unwrap();
        assert_eq!(s, [1, 2]);
        assert_eq!(
            read_gpu_slot(&ctx, store.buffer(0).unwrap(), 1, 256),
            source.expected_bytes(0, 1)
        );
        assert_eq!(
            read_gpu_slot(&ctx, store.buffer(0).unwrap(), 2, 256),
            source.expected_bytes(0, 2)
        );

        // Grow to 5 slots: existing pages stay intact in slots 0..3 and new pages take 3..5.
        let room = machine(1 << 30, Pressure::Normal);
        let policy = Policy::default();
        store.resize_to(5, 1, &room, &policy).unwrap();
        assert_eq!(store.slots_per_layer(), 5);
        assert_eq!(store.resident_bytes(), 2 * 5 * 256);
        assert_eq!(
            read_gpu_slot(&ctx, store.buffer(0).unwrap(), 0, 256),
            source.expected_bytes(0, pinned0 as usize)
        );
        assert_eq!(
            read_gpu_slot(&ctx, store.buffer(0).unwrap(), 1, 256),
            source.expected_bytes(0, 1)
        );
        let more = store.fetch(0, &[3, 4]).unwrap();
        assert_eq!(more, [3, 4]);
        assert_eq!(
            read_gpu_slot(&ctx, store.buffer(0).unwrap(), 4, 256),
            source.expected_bytes(0, 4)
        );

        // Shrink back to 2 slots: slots 0 and 1 retain exact GPU contents.
        store.resize_to(2, 1, &room, &policy).unwrap();
        assert_eq!(store.slots_per_layer(), 2);
        assert_eq!(
            read_gpu_slot(&ctx, store.buffer(0).unwrap(), 0, 256),
            source.expected_bytes(0, pinned0 as usize)
        );
        assert_eq!(
            read_gpu_slot(&ctx, store.buffer(0).unwrap(), 1, 256),
            source.expected_bytes(0, 1)
        );
    }
}
