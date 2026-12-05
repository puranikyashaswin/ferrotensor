//! The experts of a Qwen4 pack, served to the GPU from a fixed pool of slots.
//!
//! A layer routes each token to a few of its experts. The pack holds every
//! expert, far more than the GPU memory, so each layer owns `slots_per_layer`
//! slots of one expert entry each. [`ExpertStore::fetch`] takes the expert ids
//! the router picked and returns the slot of each: an expert that is in a slot
//! is a hit, an expert that is not is read from the pack with one `pread` into
//! a staging buffer and written into the slot of the least recently used
//! expert that is not pinned. The experts at the head of the hot order of each
//! layer are pinned: they are loaded at the start and never leave their slot.
//!
//! The pool is split by layer because the layers are visited in a cycle. One
//! LRU over all layers would evict the experts of the first layers before the
//! next token reached them again.
//!
//! The slots of a layer are one GPU buffer; slot `s` is the byte range
//! `s * entry_bytes ..` of [`ExpertStore::buffer`], and each of the gate, up
//! and down matrices inside it starts on a multiple of
//! [`SECTION_ALIGN`](crate::q4pack::SECTION_ALIGN), so a kernel can bind them
//! as ranges of the buffer. Nothing keeps a copy of the pack in memory.

use crate::q4pack::{bad, Q4Pack};
use crate::LoaderError;
use ferrotensor_backend::wgpu::{self, Buffer, BufferDescriptor, BufferUsages};
use ferrotensor_backend::WgpuContext;
use std::collections::HashMap;
use std::sync::Arc;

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

/// The slots of one pack on the GPU. See the module documentation.
#[derive(Debug)]
pub struct ExpertStore {
    ctx: Arc<WgpuContext>,
    pack: Arc<Q4Pack>,
    table: SlotTable,
    buffers: Vec<Buffer>,
    staging: Vec<u8>,
    entry_bytes: usize,
    stats: StoreStats,
}

impl ExpertStore {
    /// Makes the buffers and loads the pinned experts: the first
    /// `pinned_per_layer` experts of the order of each layer in the pack, so
    /// a pack written with a hot map pins the hottest.
    ///
    /// # Errors
    ///
    /// An error when the sizes are zero, the pinned experts do not fit the
    /// slots, a layer buffer is larger than the GPU allows, or the pack
    /// cannot be read.
    pub fn new(
        ctx: Arc<WgpuContext>,
        pack: Arc<Q4Pack>,
        slots_per_layer: usize,
        pinned_per_layer: usize,
    ) -> Result<Self, LoaderError> {
        let geometry = *pack.geometry();
        let slots = slots_per_layer.min(geometry.experts);
        let pinned_per_layer = pinned_per_layer.min(slots);
        let mut pinned = Vec::with_capacity(geometry.layers);
        for layer in 0..geometry.layers {
            let order = pack
                .expert_order(layer)
                .ok_or_else(|| bad(format!("the pack has no experts in layer {layer}")))?;
            pinned.push(order[..pinned_per_layer.min(order.len())].to_vec());
        }
        let table = SlotTable::new(geometry.layers, geometry.experts, slots, &pinned)
            .map_err(|e| bad(e.to_string()))?;
        let layer_bytes = slots
            .checked_mul(geometry.entry_bytes)
            .ok_or_else(|| bad("the slots of a layer are too big".into()))?;
        let limits = ctx.device.limits();
        let allowed = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if layer_bytes as u64 > allowed {
            return Err(bad(format!(
                "{slots} slots of {} bytes are {layer_bytes} bytes per layer, above the {allowed} bytes this GPU allows for one buffer; use fewer slots per layer",
                geometry.entry_bytes
            )));
        }
        let buffers = (0..geometry.layers)
            .map(|layer| Self::new_buffer(&ctx, layer, layer_bytes))
            .collect();
        let mut store = Self {
            ctx,
            pack,
            table,
            buffers,
            staging: vec![0; geometry.entry_bytes],
            entry_bytes: geometry.entry_bytes,
            stats: StoreStats::default(),
        };
        for layer in 0..geometry.layers {
            for (expert, slot) in store.table.pinned(layer) {
                store.fill(layer, expert, slot)?;
            }
        }
        store.ctx.flush();
        Ok(store)
    }

    fn new_buffer(ctx: &WgpuContext, layer: usize, bytes: usize) -> Buffer {
        ctx.device.create_buffer(&BufferDescriptor {
            label: Some(&format!("expert slots, layer {layer}")),
            size: bytes as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Reads the expert from the pack into the staging buffer and writes it
    /// into `slot` of the layer.
    fn fill(&mut self, layer: usize, expert: u32, slot: usize) -> Result<(), LoaderError> {
        self.pack
            .read_expert(layer, expert as usize, &mut self.staging)?;
        self.ctx.queue.write_buffer(
            &self.buffers[layer],
            (slot * self.entry_bytes) as u64,
            &self.staging,
        );
        self.ctx.note_upload(self.entry_bytes as u64);
        self.stats.miss_bytes += self.entry_bytes as u64;
        Ok(())
    }

    /// The slots of the experts `experts` in `layer`, one per id in the
    /// order given, with every expert that was not in a slot read from the
    /// pack first. The slots hold the experts until the next call for the
    /// same layer.
    ///
    /// # Errors
    ///
    /// An error for a layer or an expert the pack does not have, a request
    /// that names more distinct experts than the layer has free slots, or a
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

    /// The buffer that holds the slots of `layer`.
    pub fn buffer(&self, layer: usize) -> Option<&Buffer> {
        self.buffers.get(layer)
    }

    /// Bytes of one expert entry, the size of a slot.
    pub fn entry_bytes(&self) -> usize {
        self.entry_bytes
    }

    /// The byte range of `slot` in the buffer of a layer.
    pub fn slot_range(&self, slot: usize) -> std::ops::Range<u64> {
        let start = (slot * self.entry_bytes) as u64;
        start..start + self.entry_bytes as u64
    }

    /// Slots per layer now.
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

    /// Cuts the pool to `slots` slots per layer to give GPU memory back, as
    /// when the machine reports memory pressure. The experts in the slots
    /// that stay keep their place and their contents.
    ///
    /// `keep_free` slots of each layer stay open to misses: pinned experts
    /// beyond `slots - keep_free` are unpinned, so a request of `keep_free`
    /// experts always fits.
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
        // Work already recorded may read the old buffers.
        self.ctx.flush();
        let bytes = (slots * self.entry_bytes) as u64;
        for layer in 0..self.buffers.len() {
            let new = Self::new_buffer(&self.ctx, layer, slots * self.entry_bytes);
            let mut encoder =
                self.ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("shrink expert slots"),
                    });
            encoder.copy_buffer_to_buffer(&self.buffers[layer], 0, &new, 0, bytes);
            self.ctx.queue.submit(Some(encoder.finish()));
            let old = std::mem::replace(&mut self.buffers[layer], new);
            old.destroy();
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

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
}
