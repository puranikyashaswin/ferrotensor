//! Serving the temporaries of a training step from planned slabs.
//!
//! A step is a window. [`WgpuContext::arena_resume`] opens it (or takes it up
//! again), [`WgpuContext::arena_pause`] sets it aside and
//! [`WgpuContext::arena_close`] ends it and returns a [`StepTrace`]: every
//! tensor made while it ran, where the code asked for it, its size, when it was
//! born and dropped, and which pairs may not share a buffer. From a trace a
//! caller makes an [`ArenaLayout`] and hands it to
//! [`WgpuContext::arena_install`]. In the steps after that the context serves
//! the planned temporaries from the slabs.
//!
//! A served tensor holds a 4-byte stand-in buffer of its own, one per planned
//! place. Bind groups, copies, clears and writes turn the stand-in into its
//! range of a slab; the stand-in cannot be bound or copied, so a use that
//! missed this would fail wgpu's validation and not read other bytes.
//!
//! Temporaries are matched by the line of code that asked for them, the element
//! type and the rank, the `n`th of a kind in this step to the `n`th planned.
//! One that does not fit its place, or whose place is still in use, comes from
//! the buffer pool instead, so a step that differs from the planned one stays
//! correct. A caller that knows beforehand that work is larger than planned
//! opens the step with [`WgpuContext::arena_retrace`], which frees the slabs
//! and traces the rest of the step for a new layout.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::{discriminant, Discriminant};
use std::panic::Location;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder, ComputePipeline};

use crate::bind_cache::BindGroupCache;
use crate::memory::{wgpu_buffer_size, Allocation, MemoryTracker};
use crate::{DType, MemoryCategory, WgpuContext};

/// A step traced while no plan is installed (the first one, and the rest of one
/// that outgrew its plan) keeps no idle buffer in the pool and waits for the
/// GPU once the buffers it has dropped come to this much or to a 64th of what
/// is live, whichever is more: wgpu frees one only after the GPU is done with
/// it, so they would pile up to the sum of every temporary of the step. A step
/// served from a plan gives dropped buffers back to the pool and does not wait.
const LEAN_SYNC_BYTES: u64 = 1 << 20;

/// Bytes of each of the two ranges of the buffer a probe binds twice: the
/// largest uniform binding every device allows.
const PROBE_BYTES: u64 = 16384;

/// Where the code asked for a temporary; temporaries are matched by it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AllocSite {
    file: &'static str,
    line: u32,
    column: u32,
    dtype: Discriminant<DType>,
    rank: usize,
}

impl AllocSite {
    /// The site of the caller, for a tensor of `dtype` with `rank` dimensions.
    #[must_use]
    #[track_caller]
    pub fn here(dtype: DType, rank: usize) -> Self {
        let at = Location::caller();
        Self {
            file: at.file(),
            line: at.line(),
            column: at.column(),
            dtype: discriminant(&dtype),
            rank,
        }
    }

    /// `file:line:column` and the rank, as fields of a memory log line.
    fn logged(&self) -> String {
        format!("{}:{}:{}\t{}", self.file, self.line, self.column, self.rank)
    }
}

/// One temporary of a traced step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceNode {
    /// Where the code asked for it.
    pub site: AllocSite,
    /// Its size in bytes, rounded up to whole 32-bit words.
    pub bytes: u64,
    /// Position on the step's clock at which it was made.
    pub birth_op: u64,
    /// Position at which its last holder dropped it; `None` when it was still
    /// held as the step ended.
    pub death_op: Option<u64>,
    /// Whether the arena served it.
    pub in_arena: bool,
}

/// What one step asked for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepTrace {
    /// Every temporary, in the order they were made.
    pub nodes: Vec<TraceNode>,
    /// Pairs of positions in `nodes` that may not share a GPU buffer: a kernel
    /// reads one while it writes the other, or one is copied into the other.
    pub apart: Vec<(usize, usize)>,
    /// Temporaries the installed layout had no free place for.
    pub misfits: u64,
    /// Ranges bound or copied through a temporary because the installed layout
    /// has two places that may not share a buffer in one slab.
    pub moved: u64,
    /// Whether the step gave the installed layout up, see
    /// [`WgpuContext::arena_retrace`].
    pub retraced: bool,
}

/// A range of one slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlabRange {
    /// The slab, a position in [`ArenaLayout::slab_bytes`].
    pub slab: usize,
    /// Bytes from the start of the slab.
    pub offset: u64,
    /// Bytes of the range: the largest temporary it holds.
    pub bytes: u64,
}

/// One temporary a step is expected to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutSlot {
    /// Where the code asks for it.
    pub site: AllocSite,
    /// Its range; `None` leaves it in the buffer pool.
    pub place: Option<SlabRange>,
}

/// The plan of a step, for [`WgpuContext::arena_install`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArenaLayout {
    /// Bytes of each slab.
    pub slab_bytes: Vec<u64>,
    /// The temporaries in the order the step makes them. No two ranges of
    /// temporaries that are alive together may overlap.
    pub slots: Vec<LayoutSlot>,
}

/// What the arena has done since the context was made.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ArenaCounters {
    /// Temporaries served from the slabs.
    pub served: u64,
    /// GPU buffers taken outside the slabs by a step that had a layout: pool or
    /// new buffers for tensors, temporaries for a moved range, and slabs made
    /// for a new layout or after a step outgrew one. Slabs made again after
    /// [`WgpuContext::arena_release`] are not counted.
    pub allocated: u64,
    /// Bindings and copies that went through a temporary because both ends lay
    /// in one slab.
    pub moved: u64,
}

/// What a stand-in buffer stands for now.
#[derive(Debug, Clone)]
pub(crate) struct Target {
    pub(crate) buffer: Buffer,
    pub(crate) offset: u64,
    /// Bytes of the place.
    pub(crate) capacity: u64,
    /// Bytes of the tensor in it.
    pub(crate) bytes: u64,
}

/// How the arena changes the bindings of one dispatch.
pub(crate) struct Rebound {
    /// For each bound buffer, the range to bind in its place.
    pub(crate) targets: Vec<Option<Target>>,
    /// Ranges bound through a temporary, to copy back after the dispatch.
    back: Vec<(Target, Buffer)>,
}

impl Rebound {
    /// Whether a temporary made for this dispatch alone is bound.
    pub(crate) fn moved(&self) -> bool {
        !self.back.is_empty()
    }
}

#[derive(Debug)]
struct Slab {
    buffer: Buffer,
    bytes: u64,
    /// Counts the slab in the memory tracker while it lives.
    _counted: Allocation,
}

#[derive(Debug)]
struct Slot {
    place: Option<SlabRange>,
    stand_in: Option<Arc<Buffer>>,
}

#[derive(Debug, Default)]
struct Window {
    id: u64,
    clock: u64,
    nodes: Vec<TraceNode>,
    /// Live temporaries by the buffer their tensor holds.
    by_buffer: HashMap<Buffer, usize>,
    /// How many temporaries of each site the step has asked for.
    asked: HashMap<AllocSite, usize>,
    /// Places in use: (slab, offset) to the end of the range.
    taken: BTreeMap<(usize, u64), u64>,
    apart: HashSet<(usize, usize)>,
    misfits: u64,
    moved: u64,
    retraced: bool,
    /// Bytes of pool buffers dropped since the last wait, in a traced step.
    dropped: u64,
}

impl Window {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn push(&mut self, buffer: &Buffer, site: AllocSite, bytes: u64, in_arena: bool) -> usize {
        let birth_op = self.tick();
        let node = self.nodes.len();
        self.nodes.push(TraceNode {
            site,
            bytes,
            birth_op,
            death_op: None,
            in_arena,
        });
        self.by_buffer.insert(buffer.clone(), node);
        node
    }

    fn part(&mut self, a: usize, b: usize) {
        if a != b {
            self.apart.insert((a.min(b), a.max(b)));
        }
    }

    /// The served temporaries that are still held, each with what `target`
    /// says its stand-in stands for.
    fn still_held(&self, target: impl Fn(&Buffer) -> Option<Target>) -> Vec<(Buffer, Target)> {
        self.by_buffer
            .iter()
            .filter(|&(_, &node)| self.nodes.get(node).is_some_and(|n| n.in_arena))
            .filter_map(|(buffer, _)| Some((buffer.clone(), target(buffer)?)))
            .collect()
    }
}

#[derive(Debug, Default)]
struct Inner {
    slabs: Vec<Slab>,
    slots: Vec<Slot>,
    /// Per site, the positions of its slots in order.
    queues: HashMap<AllocSite, Vec<usize>>,
    /// What each stand-in stands for.
    targets: HashMap<Buffer, Target>,
    /// Stand-ins of tensors that outlived their step; forgotten on drop.
    moved_out: HashSet<Buffer>,
    window: Option<Window>,
    windows: u64,
    counters: ArenaCounters,
    /// Whether slabs given up for a traced step are still to be made again,
    /// which counts them.
    regrow: bool,
    /// The pool's cap and overflow setting, to put back after a traced step.
    pool_settings: Option<(u64, bool)>,
    bind_groups: Option<Arc<BindGroupCache>>,
    probes: Probes,
}

/// The arena of one context. Idle, and next to free, until a step is opened.
#[derive(Debug, Default)]
pub(crate) struct Arena {
    /// Set while tensors made are temporaries of the open step.
    capturing: AtomicBool,
    /// Set while a step is open or any stand-in has a target.
    engaged: AtomicBool,
    inner: Mutex<Inner>,
    /// The context's tracker, when it writes a memory log.
    log: OnceLock<Arc<MemoryTracker>>,
}

/// Held by a traced or served tensor; its drop ends the lifetime.
#[derive(Debug)]
pub(crate) struct ArenaTicket {
    arena: Arc<Arena>,
    window: u64,
    node: usize,
    /// The buffer the tensor holds.
    buffer: Buffer,
    served: bool,
}

impl ArenaTicket {
    /// Whether the tensor holds a stand-in and not a buffer of its own.
    pub(crate) fn served(&self) -> bool {
        self.served
    }
}

impl Drop for ArenaTicket {
    fn drop(&mut self) {
        let mut inner = self.arena.lock();
        let inner = &mut *inner;
        if let Some(window) = inner.window.as_mut().filter(|w| w.id == self.window) {
            let now = window.tick();
            if let Some(node) = window.nodes.get_mut(self.node) {
                node.death_op = Some(now);
                if !node.in_arena {
                    window.dropped = window.dropped.saturating_add(node.bytes);
                }
            }
            if window.by_buffer.get(&self.buffer) == Some(&self.node) {
                window.by_buffer.remove(&self.buffer);
            }
            if self.served {
                if let Some(target) = inner.targets.get(&self.buffer) {
                    if let Some(slab) = inner.slabs.iter().position(|s| s.buffer == target.buffer) {
                        window.taken.remove(&(slab, target.offset));
                    }
                }
            }
        }
        if self.served && inner.moved_out.remove(&self.buffer) {
            inner.targets.remove(&self.buffer);
            if let Some(cache) = &inner.bind_groups {
                cache.evict(&self.buffer);
            }
        }
    }
}

/// Whether `range` meets a place in use.
fn in_use(taken: &BTreeMap<(usize, u64), u64>, range: SlabRange) -> bool {
    let end = range.offset.saturating_add(range.bytes);
    // Places in use never overlap, so only the last one that starts before the
    // end of the range can reach into it.
    taken
        .range((range.slab, 0)..(range.slab, end))
        .next_back()
        .is_some_and(|(_, &taken_end)| taken_end > range.offset)
}

impl Arena {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn settle(&self, inner: &Inner) {
        let engaged = inner.window.is_some() || !inner.targets.is_empty();
        self.engaged.store(engaged, Ordering::Release);
    }

    /// Whether tensors made now belong to the open step.
    pub(crate) fn capturing(&self) -> bool {
        self.capturing.load(Ordering::Acquire)
    }

    fn engaged(&self) -> bool {
        self.engaged.load(Ordering::Acquire)
    }

    /// Has the arena write what it does to the memory log of `tracker`.
    pub(crate) fn log_into(&self, tracker: Arc<MemoryTracker>) {
        self.log.get_or_init(|| tracker);
    }

    fn log_line(&self, line: impl FnOnce() -> String) {
        if let Some(tracker) = self.log.get() {
            tracker.log_line(line);
        }
    }

    /// A stand-in for the planned place of the next temporary of `site`, or
    /// `None` when the caller is to make the buffer itself.
    pub(crate) fn serve(
        self: &Arc<Self>,
        site: AllocSite,
        bytes: u64,
    ) -> Option<(Arc<Buffer>, ArenaTicket)> {
        if !self.capturing() {
            return None;
        }
        let mut inner = self.lock();
        let inner = &mut *inner;
        let window = inner.window.as_mut()?;
        if inner.slots.is_empty() {
            return None;
        }
        let asked = window.asked.entry(site).or_insert(0);
        let nth = *asked;
        *asked += 1;
        let Some(slot) = inner
            .queues
            .get(&site)
            .and_then(|queue| queue.get(nth))
            .and_then(|&index| inner.slots.get(index))
        else {
            window.misfits += 1;
            self.log_line(|| format!("misfit\t{}\t{bytes}\tno-slot", site.logged()));
            return None;
        };
        let (place, stand_in) = (slot.place?, Arc::clone(slot.stand_in.as_ref()?));
        let size = wgpu_buffer_size(bytes);
        let slab = inner.slabs.get(place.slab)?;
        if size > place.bytes || in_use(&window.taken, place) {
            window.misfits += 1;
            self.log_line(|| {
                let why = if size > place.bytes {
                    "too-small"
                } else {
                    "in-use"
                };
                format!("misfit\t{}\t{size}\t{why}", site.logged())
            });
            return None;
        }
        window
            .taken
            .insert((place.slab, place.offset), place.offset + place.bytes);
        let node = window.push(&stand_in, site, size, true);
        inner.targets.insert(
            (*stand_in).clone(),
            Target {
                buffer: slab.buffer.clone(),
                offset: place.offset,
                capacity: place.bytes,
                bytes: size,
            },
        );
        inner.counters.served += 1;
        let ticket = ArenaTicket {
            arena: Arc::clone(self),
            window: window.id,
            node,
            buffer: (*stand_in).clone(),
            served: true,
        };
        Some((stand_in, ticket))
    }

    /// Notes a temporary of the open step that lives in a buffer of its own.
    pub(crate) fn trace(
        self: &Arc<Self>,
        buffer: &Buffer,
        site: AllocSite,
        bytes: u64,
    ) -> Option<ArenaTicket> {
        if !self.capturing() {
            return None;
        }
        let mut inner = self.lock();
        let inner = &mut *inner;
        let window = inner.window.as_mut()?;
        if !inner.slots.is_empty() || window.retraced {
            inner.counters.allocated += 1;
            let retraced = u8::from(window.retraced);
            self.log_line(|| {
                format!(
                    "outside\t{}\t{}\t{retraced}",
                    site.logged(),
                    wgpu_buffer_size(bytes)
                )
            });
        }
        let node = window.push(buffer, site, wgpu_buffer_size(bytes), false);
        Some(ArenaTicket {
            arena: Arc::clone(self),
            window: window.id,
            node,
            buffer: buffer.clone(),
            served: false,
        })
    }

    /// The range `buffer` stands for, when it is a stand-in.
    pub(crate) fn target(&self, buffer: &Buffer) -> Option<Target> {
        if !self.engaged() {
            return None;
        }
        self.lock().targets.get(buffer).cloned()
    }

    /// The bytes of the tensor behind `buffer`, when it is a stand-in.
    pub(crate) fn tensor_bytes(&self, buffer: &Buffer) -> Option<u64> {
        self.target(buffer).map(|target| target.bytes)
    }

    /// Looks at the buffers one dispatch binds. Notes the pairs that may not
    /// share a buffer, and returns the positions in `bound` that have to move
    /// to a buffer of their own for this dispatch because their pair lies in
    /// the same slab.
    pub(crate) fn before_dispatch(
        &self,
        ctx: &WgpuContext,
        pipeline: &ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bound: &[(u32, &Buffer, u64)],
        immediates: Option<&[u8]>,
    ) -> Vec<usize> {
        if !self.engaged() {
            return Vec::new();
        }
        let lean = (ctx.memory().live_bytes() / 64).max(LEAN_SYNC_BYTES);
        let wait = {
            let mut inner = self.lock();
            let first_step = inner.slots.is_empty();
            inner.window.as_mut().is_some_and(|window| {
                let due = first_step && window.dropped >= lean;
                if due {
                    window.dropped = 0;
                }
                due
            })
        };
        if wait && !ctx.is_held() {
            ctx.synchronize();
        }

        let capturing = self.capturing();
        let mut inner = self.lock();
        let inner = &mut *inner;
        let probes_before = self.log.get().map(|_| inner.probes.bytes());
        let seen: Vec<(Option<usize>, Option<Buffer>)> = bound
            .iter()
            .map(|&(_, buffer, _)| {
                let node = inner
                    .window
                    .as_ref()
                    .filter(|_| capturing)
                    .and_then(|w| w.by_buffer.get(buffer).copied());
                let slab = inner.targets.get(buffer).map(|t| t.buffer.clone());
                (node, slab)
            })
            .collect();
        let mut moved = Vec::new();
        for (i, (node_a, slab_a)) in seen.iter().enumerate() {
            for (j, (node_b, slab_b)) in seen.iter().enumerate().skip(i + 1) {
                let traced = node_a.zip(*node_b).filter(|(a, b)| a != b);
                let one_slab = slab_a.is_some() && slab_a == slab_b;
                if traced.is_none() && !one_slab {
                    continue;
                }
                if !inner
                    .probes
                    .conflict(&ctx.device, pipeline, layout, bound, (i, j), immediates)
                {
                    continue;
                }
                if let (Some((a, b)), Some(window)) = (traced, inner.window.as_mut()) {
                    window.part(a, b);
                }
                if one_slab && !moved.contains(&i) && !moved.contains(&j) {
                    moved.push(j);
                }
            }
        }
        if let Some(before) = probes_before {
            let made = inner.probes.bytes() - before;
            if made > 0 {
                self.log_line(|| format!("untracked\t{made}\tarena-probe"));
            }
        }
        inner.counters.moved += moved.len() as u64;
        inner.counters.allocated += moved.len() as u64;
        if let Some(window) = inner.window.as_mut().filter(|_| capturing) {
            window.moved += moved.len() as u64;
        }
        moved
    }
}

/// Which pairs of bindings of a pipeline may not be ranges of one buffer,
/// asked of wgpu and remembered.
#[derive(Debug, Default)]
struct Probes {
    known: HashMap<(ComputePipeline, u32, u32), bool>,
    shared: Option<Buffer>,
    /// One buffer for each other binding of a probe.
    spare: HashMap<u32, Buffer>,
}

impl Probes {
    /// Bytes of the buffers the probes made.
    fn bytes(&self) -> u64 {
        let made = self.shared.iter().chain(self.spare.values());
        made.map(Buffer::size).sum()
    }

    /// Records, without submitting, a dispatch that binds two ranges of one
    /// buffer at the bindings `bound[pair.0]` and `bound[pair.1]`, and reports
    /// whether wgpu refused it.
    fn conflict(
        &mut self,
        device: &wgpu::Device,
        pipeline: &ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bound: &[(u32, &Buffer, u64)],
        pair: (usize, usize),
        immediates: Option<&[u8]>,
    ) -> bool {
        let (Some(&(a, ..)), Some(&(b, ..))) = (bound.get(pair.0), bound.get(pair.1)) else {
            return false;
        };
        if let Some(&known) = self.known.get(&(pipeline.clone(), a, b)) {
            return known;
        }
        let buffer = |label, size| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::UNIFORM,
                mapped_at_creation: false,
            })
        };
        let shared = self
            .shared
            .get_or_insert_with(|| buffer("Arena Probe", 2 * PROBE_BYTES))
            .clone();
        for &(binding, ..) in bound {
            self.spare
                .entry(binding)
                .or_insert_with(|| buffer("Arena Probe Spare", PROBE_BYTES));
        }
        let range = |offset| {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &shared,
                offset,
                size: wgpu::BufferSize::new(PROBE_BYTES),
            })
        };
        let entries: Vec<wgpu::BindGroupEntry<'_>> = bound
            .iter()
            .filter_map(|&(binding, ..)| {
                let resource = if binding == a {
                    range(0)
                } else if binding == b {
                    range(PROBE_BYTES)
                } else {
                    self.spare.get(&binding)?.as_entire_binding()
                };
                Some(wgpu::BindGroupEntry { binding, resource })
            })
            .collect();

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Arena Probe"),
            layout,
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            if let Some(data) = immediates {
                pass.set_immediates(0, data);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        let commands = encoder.finish();
        let refused = pollster::block_on(scope.pop());
        drop(commands);
        if let Some(error) = &refused {
            log::debug!("arena: bindings {a} and {b} may not share a buffer: {error}");
        }
        self.known
            .insert((pipeline.clone(), a, b), refused.is_some());
        refused.is_some()
    }
}

/// For each of `need`, one of `old` to keep for it: the smallest that holds it
/// with at most a 64th to spare, the largest needs choosing first.
fn keep_fitting<T>(old: Vec<T>, size: impl Fn(&T) -> u64, need: &[u64]) -> Vec<Option<T>> {
    let mut old: Vec<Option<T>> = old.into_iter().map(Some).collect();
    let mut kept: Vec<Option<T>> = need.iter().map(|_| None).collect();
    let mut largest_first: Vec<(usize, u64)> = need.iter().copied().enumerate().collect();
    largest_first.sort_by_key(|&(_, bytes)| std::cmp::Reverse(bytes));
    for (i, bytes) in largest_first {
        let fit = old
            .iter()
            .enumerate()
            .filter_map(|(at, one)| Some((size(one.as_ref()?), at)))
            .filter(|&(held, _)| held >= bytes && held - bytes <= bytes / 64)
            .min();
        if let (Some((_, at)), Some(place)) = (fit, kept.get_mut(i)) {
            *place = old.get_mut(at).and_then(Option::take);
        }
    }
    kept
}

/// The memory log's line for a new layout: its slabs, those made and their
/// bytes, those kept, those of the last layout that were dropped and their
/// bytes, the stand-ins, and the microseconds spent waiting for the GPU.
fn install_line(
    layout: &ArenaLayout,
    (old, old_bytes): (usize, u64),
    kept: &[Option<Slab>],
    waited: u128,
) -> String {
    let slabs = layout.slab_bytes.len();
    let kept_slabs = kept.iter().flatten().count();
    let kept_bytes: u64 = kept.iter().flatten().map(|slab| slab.bytes).sum();
    let made_bytes: u64 = layout
        .slab_bytes
        .iter()
        .enumerate()
        .filter(|&(i, _)| kept.get(i).is_none_or(Option::is_none))
        .map(|(_, &bytes)| wgpu_buffer_size(bytes))
        .sum();
    format!(
        "install\t{slabs}\t{}\t{made_bytes}\t{kept_slabs}\t{}\t{}\t{}\t{waited}",
        slabs - kept_slabs,
        old - kept_slabs,
        old_bytes - kept_bytes,
        layout
            .slots
            .iter()
            .filter(|slot| slot.place.is_some())
            .count()
    )
}

/// A 4-byte buffer that stands for a place. Its usage lets it be neither bound
/// nor copied.
fn stand_in(device: &wgpu::Device) -> Arc<Buffer> {
    Arc::new(device.create_buffer(&BufferDescriptor {
        label: Some("Arena Stand-in"),
        size: 4,
        usage: BufferUsages::VERTEX,
        mapped_at_creation: false,
    }))
}

/// A buffer that tensors can live in, outside the pool.
fn storage(device: &wgpu::Device, label: &str, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl WgpuContext {
    /// Called before a dispatch that binds `bound`: what to bind in place of
    /// its stand-ins, after recording the copies a moved one needs. `None`
    /// when nothing is to change.
    pub(crate) fn arena_bind(
        &self,
        pipeline: &ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bound: &[(u32, &Buffer, u64)],
        immediates: Option<&[u8]>,
    ) -> Option<Rebound> {
        if !self.arena.engaged() {
            return None;
        }
        let moved = self
            .arena
            .before_dispatch(self, pipeline, layout, bound, immediates);
        let mut targets: Vec<Option<Target>> = {
            let inner = self.arena.lock();
            let target = |&(_, buffer, _): &(u32, &Buffer, u64)| inner.targets.get(buffer).cloned();
            bound.iter().map(target).collect()
        };
        if targets.iter().all(Option::is_none) {
            return None;
        }
        let mut back = Vec::with_capacity(moved.len());
        for at in moved {
            let Some(place) = targets.get_mut(at) else {
                continue;
            };
            let Some(target) = place.take() else {
                continue;
            };
            let own = storage(&self.device, "Arena Moved", target.capacity);
            self.memory()
                .log_line(|| format!("moved\t{}\t{}\trebound", target.capacity, target.bytes));
            self.record(|encoder| {
                encoder.copy_buffer_to_buffer(&target.buffer, target.offset, &own, 0, target.bytes);
            });
            *place = Some(Target {
                buffer: own.clone(),
                offset: 0,
                ..target
            });
            back.push((target, own));
        }
        Some(Rebound { targets, back })
    }

    /// Records, after that dispatch, the copies back into the arena.
    pub(crate) fn arena_unbind(&self, rebound: Rebound) {
        for (target, own) in rebound.back {
            self.record(|encoder| {
                encoder.copy_buffer_to_buffer(&own, 0, &target.buffer, target.offset, target.bytes);
            });
        }
    }

    /// Opens a step, or takes up the one [`arena_pause`](Self::arena_pause) set
    /// aside: until the next pause the tensors made on this context are
    /// temporaries of the step.
    ///
    /// A step without a layout is only traced. It runs with the pool keeping
    /// nothing, so that it leaves no idle buffers behind.
    pub fn arena_resume(&self) {
        let mut inner = self.arena.lock();
        if inner.window.is_none() {
            inner.windows += 1;
            inner.window = Some(Window {
                id: inner.windows,
                ..Window::default()
            });
            inner.bind_groups = Some(Arc::clone(self.pool.bind_groups()));
            if inner.slots.is_empty() {
                self.keep_no_idle_buffers(&mut inner);
            }
        }
        self.arena.capturing.store(true, Ordering::Release);
        self.arena.settle(&inner);
    }

    /// Opens a step, or takes up the paused one, that the installed layout is
    /// too small for. The slabs are freed first, so that they are not held
    /// next to buffers for the same work, and served tensors still held move
    /// to buffers of their own. The rest of the step comes from the pool and
    /// is traced as a first step is, for a new layout. Call it between two
    /// pieces of work, not between binding a tensor and dispatching.
    pub fn arena_retrace(&self) {
        self.arena_pause();
        let held = {
            let mut inner = self.arena.lock();
            let inner = &mut *inner;
            match inner.window.as_mut() {
                Some(window) => {
                    let held = window.still_held(|stand| inner.targets.get(stand).cloned());
                    for (stand, _) in &held {
                        if let Some(&node) = window.by_buffer.get(stand) {
                            if let Some(node) = window.nodes.get_mut(node) {
                                node.in_arena = false;
                            }
                        }
                    }
                    window.taken.clear();
                    held
                }
                None => Vec::new(),
            }
        };
        self.memory()
            .log_line(|| format!("retrace\t{}", held.len()));
        self.move_out(held);
        // Frees the slabs and the pool's idle buffers.
        self.arena_install(&ArenaLayout::default());
        self.arena_resume();
        let mut inner = self.arena.lock();
        inner.regrow = true;
        if let Some(window) = &mut inner.window {
            window.retraced = true;
        }
        if inner.pool_settings.is_none() {
            self.keep_no_idle_buffers(&mut inner);
        }
    }

    /// Has the pool keep nothing and round nothing up while a step is traced,
    /// so that the step leaves no idle buffers behind and holds no more than
    /// a planned step does.
    fn keep_no_idle_buffers(&self, inner: &mut Inner) {
        inner.pool_settings = Some((self.pool.max_pooled_bytes(), self.pool.overflow()));
        self.pool.set_overflow(false);
        self.pool.set_max_pooled_bytes(0);
        self.pool.set_exact_sizes(true);
    }

    /// Moves served tensors that are still held out of the slabs: each gets a
    /// buffer of its own with its value, and its place a new stand-in.
    fn move_out(&self, held: Vec<(Buffer, Target)>) {
        for (stand, target) in held {
            let own = storage(&self.device, "Arena Outlived", target.capacity);
            self.memory()
                .log_line(|| format!("moved\t{}\t{}\toutlived", target.capacity, target.bytes));
            self.record(|encoder| {
                encoder.copy_buffer_to_buffer(&target.buffer, target.offset, &own, 0, target.bytes);
            });
            let mut inner = self.arena.lock();
            let inner = &mut *inner;
            inner.targets.insert(
                stand.clone(),
                Target {
                    buffer: own,
                    offset: 0,
                    ..target
                },
            );
            self.pool.bind_groups().evict(&stand);
            // The place gets a new stand-in; the old one stays with the tensor.
            for slot in &mut inner.slots {
                if slot.stand_in.as_deref() == Some(&stand) {
                    slot.stand_in = Some(stand_in(&self.device));
                }
            }
            inner.moved_out.insert(stand);
            inner.counters.allocated += 1;
        }
    }

    /// Sets the open step aside: tensors made from now on are not its
    /// temporaries. Drops of its temporaries still count.
    pub fn arena_pause(&self) {
        self.arena.capturing.store(false, Ordering::Release);
    }

    /// Ends the open step and returns what it did; an empty trace when none is
    /// open. A served tensor that is still held is moved to a buffer of its
    /// own, so that the next step cannot write over it.
    pub fn arena_close(&self) -> StepTrace {
        self.arena_pause();
        let (window, held, settings) = {
            let mut inner = self.arena.lock();
            let inner = &mut *inner;
            let settings = inner.pool_settings.take();
            let Some(window) = inner.window.take() else {
                return StepTrace::default();
            };
            let held = window.still_held(|stand| inner.targets.get(stand).cloned());
            (window, held, settings)
        };
        if let Some((max, overflow)) = settings {
            self.pool.set_max_pooled_bytes(max);
            self.pool.set_overflow(overflow);
            self.pool.set_exact_sizes(false);
        }
        self.move_out(held);
        self.arena.settle(&self.arena.lock());
        let mut apart: Vec<(usize, usize)> = window.apart.into_iter().collect();
        apart.sort_unstable();
        StepTrace {
            nodes: window.nodes,
            apart,
            misfits: window.misfits,
            moved: window.moved,
            retraced: window.retraced,
        }
    }

    /// Makes the slabs of `layout` and serves the steps opened from now on from
    /// them. A slab of the last layout is kept when a new one needs as much or
    /// nearly as much. Call it between steps.
    pub fn arena_install(&self, layout: &ArenaLayout) {
        let started = self.memory().log().map(|_| Instant::now());
        self.synchronize();
        let (kept, again, old_slabs) = {
            let mut inner = self.arena.lock();
            let inner = &mut *inner;
            let again = !inner.slabs.is_empty() || std::mem::take(&mut inner.regrow);
            for slot in inner.slots.drain(..) {
                if let Some(stand) = slot.stand_in {
                    inner.targets.remove(&*stand);
                    self.pool.bind_groups().evict(&stand);
                }
            }
            inner.queues.clear();
            let old = std::mem::take(&mut inner.slabs);
            let old_slabs = (old.len(), old.iter().map(|slab| slab.bytes).sum::<u64>());
            (
                keep_fitting(old, |slab| slab.bytes, &layout.slab_bytes),
                again,
                old_slabs,
            )
        };
        // The slabs not kept and the idle pool buffers are freed before the new
        // slabs are made, so that both are not held at once.
        self.pool.clear();
        self.synchronize();
        if let Some(started) = started {
            let waited = started.elapsed().as_micros();
            self.memory()
                .log_line(|| install_line(layout, old_slabs, &kept, waited));
        }
        {
            let mut inner = self.arena.lock();
            let inner = &mut *inner;
            for (slab, &bytes) in kept.into_iter().zip(&layout.slab_bytes) {
                let slab = slab.unwrap_or_else(|| {
                    inner.counters.allocated += u64::from(again);
                    let size = wgpu_buffer_size(bytes);
                    Slab {
                        buffer: storage(&self.device, "Arena Slab", size),
                        bytes: size,
                        _counted: self
                            .memory()
                            .allocate_raw(MemoryCategory::Activations, size),
                    }
                });
                inner.slabs.push(slab);
            }
            for (index, slot) in layout.slots.iter().enumerate() {
                inner.queues.entry(slot.site).or_default().push(index);
                inner.slots.push(Slot {
                    place: slot.place,
                    stand_in: slot.place.map(|_| stand_in(&self.device)),
                });
            }
            self.arena.settle(inner);
        }
    }

    /// Bytes of each slab of the installed layout.
    #[must_use]
    pub fn arena_slab_bytes(&self) -> Vec<u64> {
        self.arena
            .lock()
            .slabs
            .iter()
            .map(|slab| slab.bytes)
            .collect()
    }

    /// Ends the open step, forgets the layout and frees the slabs.
    pub fn arena_release(&self) {
        self.arena_close();
        let installed = {
            let inner = self.arena.lock();
            !inner.slots.is_empty() || !inner.slabs.is_empty()
        };
        if installed {
            self.arena_install(&ArenaLayout::default());
        }
    }

    /// What the arena has done since the context was made.
    #[must_use]
    pub fn arena_counters(&self) -> ArenaCounters {
        self.arena.lock().counters
    }

    /// Fills every slab with `byte`, so that a test can show that no kernel
    /// reads a temporary before writing it.
    #[doc(hidden)]
    pub fn arena_fill(&self, byte: u8) {
        let slabs: Vec<(Buffer, u64)> = self
            .arena
            .lock()
            .slabs
            .iter()
            .map(|slab| (slab.buffer.clone(), slab.bytes))
            .collect();
        for (buffer, bytes) in slabs {
            self.flush();
            let chunk = vec![byte; bytes.min(1 << 22) as usize];
            let mut at = 0;
            while at < bytes {
                let size = (bytes - at).min(chunk.len() as u64);
                self.queue
                    .write_buffer(&buffer, at, &chunk[..size as usize]);
                at += size;
            }
            self.flush();
        }
    }

    /// Records a copy between two tensors' buffers. A stand-in is read or
    /// written where its place is, and a copy whose ends lie in one slab goes
    /// through a temporary.
    pub(crate) fn encode_copy(
        &self,
        encoder: &mut CommandEncoder,
        source: &Buffer,
        source_offset: u64,
        destination: &Buffer,
        destination_offset: u64,
        size: u64,
    ) {
        if !self.arena.engaged() {
            encoder.copy_buffer_to_buffer(
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            );
            return;
        }
        let (from, to) = {
            let mut inner = self.arena.lock();
            let inner = &mut *inner;
            if let Some(window) = inner.window.as_mut().filter(|_| self.arena.capturing()) {
                let node = |buffer| window.by_buffer.get(buffer).copied();
                if let (Some(a), Some(b)) = (node(source), node(destination)) {
                    window.part(a, b);
                }
            }
            (
                inner.targets.get(source).cloned(),
                inner.targets.get(destination).cloned(),
            )
        };
        let (source, source_offset) = match &from {
            Some(t) => (&t.buffer, t.offset + source_offset),
            None => (source, source_offset),
        };
        let (destination, destination_offset) = match &to {
            Some(t) => (&t.buffer, t.offset + destination_offset),
            None => (destination, destination_offset),
        };
        if source != destination {
            encoder.copy_buffer_to_buffer(
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            );
            return;
        }
        let between = storage(&self.device, "Arena Moved Copy", size);
        encoder.copy_buffer_to_buffer(source, source_offset, &between, 0, size);
        encoder.copy_buffer_to_buffer(&between, 0, destination, destination_offset, size);
        let mut inner = self.arena.lock();
        inner.counters.moved += 1;
        inner.counters.allocated += 1;
        if let Some(window) = inner.window.as_mut().filter(|_| self.arena.capturing()) {
            window.moved += 1;
        }
    }

    /// Records a clear of `size` bytes of a tensor's buffer.
    pub(crate) fn encode_clear(
        &self,
        encoder: &mut CommandEncoder,
        buffer: &Buffer,
        offset: u64,
        size: u64,
    ) {
        match self.arena.target(buffer) {
            Some(t) => encoder.clear_buffer(&t.buffer, t.offset + offset, Some(size)),
            None => encoder.clear_buffer(buffer, offset, Some(size)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_in_use_is_seen_from_every_side() {
        let range = |offset, bytes| SlabRange {
            slab: 1,
            offset,
            bytes,
        };
        let taken = BTreeMap::from([((1, 512), 768), ((1, 1024), 1280)]);
        for (offset, bytes, used) in [
            (0, 512, false),
            (0, 513, true),
            (512, 256, true),
            (700, 4, true),
            (768, 256, false),
            (768, 257, true),
            (1280, 256, false),
            (0, 4096, true),
        ] {
            assert_eq!(
                in_use(&taken, range(offset, bytes)),
                used,
                "{offset} {bytes}"
            );
        }
        assert!(!in_use(
            &taken,
            SlabRange {
                slab: 0,
                offset: 512,
                bytes: 256
            }
        ));
    }

    #[test]
    fn a_new_plan_keeps_only_the_slabs_it_fills() {
        let keep = |old: &[u64], need: &[u64]| keep_fitting(old.to_vec(), |&b| b, need);
        // The order of the slabs may change from plan to plan.
        assert_eq!(keep(&[640, 320, 64], &[320, 640]), [Some(320), Some(640)]);
        // A much larger one would sit half empty; a smaller one does not do.
        assert_eq!(keep(&[1000, 100], &[500, 101]), [None, None]);
        // Next to nothing to spare is kept, and each only once.
        assert_eq!(
            keep(&[648, 640], &[640, 640, 640]),
            [Some(640), Some(648), None]
        );
        assert_eq!(keep(&[], &[64]), [None]);
    }
}
