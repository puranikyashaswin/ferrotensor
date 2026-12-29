use crate::bind_cache::{BindGroupCache, FastBuildHasher};
use crate::memory::{wgpu_buffer_size, MemoryTracker};
use crate::metal::Pins;
use crate::profile::GpuCounters;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device};

/// Default cap on the bytes a pool keeps idle across explicit synchronisations
/// or after unused cycles (128 MiB). [`BufferPool::set_max_pooled_bytes`] gives
/// a pool an explicit cap that applies at every trim; no environment variable
/// or command-line flag does.
pub const DEFAULT_MAX_POOLED_BYTES: u64 = 128 * 1024 * 1024;

/// Environment variable read when a [`WgpuContext`](crate::WgpuContext) is
/// created: `0`, `false`, `off` or `no` turn pool overflow off (see
/// [`BufferPool::set_overflow`]); unset or any other value leaves it on.
pub const POOL_OVERFLOW_ENV: &str = "FERROTENSOR_POOL_OVERFLOW";

/// Whether pool overflow is on for a [`POOL_OVERFLOW_ENV`] value
/// (`None` when the variable is unset).
pub fn pool_overflow_from_env_value(value: Option<&str>) -> bool {
    let value = value.map(|v| v.trim().to_ascii_lowercase());
    !matches!(value.as_deref(), Some("0" | "false" | "off" | "no"))
}

/// Smallest request, in bytes, that is rounded up to a size class; smaller
/// ones keep their exact size, which is at most 64 distinct values.
const MIN_CLASSED_BYTES: u64 = 256;

/// log2 of the classes per power of two: 8, so a class is at most 12.5%
/// above the sizes it serves.
const CLASS_STEPS_LOG2: u32 = 3;

/// The most a reused idle buffer may be larger than the class of the request
/// it serves, as a ratio: 2 means an idle buffer of up to twice the class
/// is taken when none of the class itself is idle. The bytes a larger buffer
/// has beyond its tensor are live for as long as the tensor is. In a SmolLM2-135M
/// fine-tune on an Apple M2 with 8x8 cooperative matrices, a ratio of 4 held
/// 563 MiB of such slack at the peak, against 75 MiB with a ratio of 2 (the
/// tracked peak fell from 1,940 to 1,697 MiB at the same step time); a ratio
/// of 1, which reuses only the class itself, raised the peak to 2,113 MiB
/// because the idle pool then grew.
const MAX_REUSE_RATIO: u64 = 2;

/// Buffers at or above this size class (4 MiB) cap reuse slack at +25%
/// (two size classes above `class`) so a long batch's activation or logit
/// buffer is not pinned to a much smaller tensor under length grouping.
const TIGHT_REUSE_BYTES: u64 = 4 * 1024 * 1024;

/// Minimum buffer size (256 KiB) that triggers on-miss eviction of completed
/// previous-cycle buffers so small metadata or scalar misses never evict
/// multi-megabyte activations from the active working set.
const STALE_EVICT_MIN_BYTES: u64 = 256 * 1024;

/// The largest idle buffer, in bytes, that may serve a request of size class
/// `class` when none of the class itself is idle.
fn max_reuse_size(class: u64) -> u64 {
    if class >= TIGHT_REUSE_BYTES {
        class.saturating_add(class / 4)
    } else {
        class.saturating_mul(MAX_REUSE_RATIO)
    }
}

/// The size in bytes of the buffer a request of `requested` bytes is served
/// from.
///
/// The request is rounded as wgpu does, then up to the next of 8 evenly
/// spaced classes between two powers of two, so a class is at most 12.5%
/// above the requests it serves. Below 256 bytes it stays exact. A sequence
/// length that changes from one micro-batch to the next then lands on a few
/// classes, not on a new size every time.
pub fn size_class(requested: u64) -> u64 {
    let size = wgpu_buffer_size(requested);
    if size < MIN_CLASSED_BYTES {
        return size;
    }
    let power = 1u64 << (63 - size.leading_zeros());
    size.next_multiple_of(power >> CLASS_STEPS_LOG2)
}

/// Free lists of GPU buffers keyed by their size in bytes.
///
/// A tensor's buffer is returned when its last reference drops. A request is
/// rounded up to its [`size_class`] and served by an idle buffer of exactly
/// that size, else by the smallest idle buffer within its reuse window,
/// serving lowest creation rank first so recurring steps reuse the same
/// buffers and hit cached bind groups.
/// Kernels still see the tensor's own size: the engine binds only the tensor's
/// bytes of such a buffer, not the whole of it, since kernels bound their
/// loops by `arrayLength`.
///
/// Reusing a buffer that recorded or submitted GPU work still reads is safe:
/// every op is recorded into one queue in program order, so the work of the
/// new owner runs after the old owner's, and wgpu inserts the barriers
/// between them.
///
/// # Cap, working-set retention and overflow
///
/// With the default cap (`DEFAULT_MAX_POOLED_BYTES`), buffers returned during
/// the most recent readback or micro-batch cycle stay pooled for the next
/// cycle so steady-state training steps do not destroy and recreate working-set
/// buffers on every step. When a new cycle misses on a large buffer
/// (`>= 256 KiB`), completed buffers from older cycles are evicted to cover
/// the new allocation so shape changes do not stack old and new working sets;
/// buffers untouched for a full cycle are trimmed down to `max_pooled_bytes`,
/// and explicit [`WgpuContext::synchronize`](crate::WgpuContext::synchronize)
/// or caller-set caps ([`set_max_pooled_bytes`](Self::set_max_pooled_bytes))
/// trim immediately to `max_pooled_bytes`.
///
/// With *overflow* on (the default), buffers returned beyond the cap stay
/// reusable until the GPU finishes the work recorded before they were
/// returned. With overflow off, buffers beyond `max_pooled_bytes` are dropped
/// as they are returned.
pub struct BufferPool {
    buffers: Mutex<PoolState>,
    usage: BufferUsages,
    tracker: Arc<MemoryTracker>,
    /// Shared with [`WgpuContext`](crate::WgpuContext) so non-blocking polls
    /// during pool eviction increment `device_polls` and `poll_nanos`.
    counters: Arc<GpuCounters>,
    /// Cached `device.limits().max_buffer_size` to avoid querying wgpu limits
    /// on every miss.
    max_buffer_size: OnceLock<u64>,
    /// Bind groups of the context's dispatches; the pool evicts the buffers
    /// it lets go.
    bind_groups: Arc<BindGroupCache>,
    /// Makes the large buffers when the context pins them.
    pins: OnceLock<Arc<Pins>>,
    created: AtomicU64,
    reused: AtomicU64,
    /// Whether `create_nanos` runs (host timing for `--profile`).
    time_creates: AtomicBool,
    /// Wall time spent in `create_buffer` for requests no idle buffer served.
    create_nanos: AtomicU64,
    /// Buffers in use that are larger than the tensor they hold, with the
    /// tensor's bytes after wgpu's rounding.
    bound: Mutex<HashMap<Buffer, u64, FastBuildHasher>>,
    /// Number of entries in `bound`; lets `bound_size` and `forget_bound`
    /// avoid locking when no oversized buffer is live.
    bound_count: AtomicUsize,
}

struct PoolState {
    lists: FreeLists<Arc<Buffer>>,
    next_rank: u64,
    /// Readback / micro-batch cycle counter; incremented at cycle boundaries.
    cycle: u64,
    /// Large (`>= STALE_EVICT_MIN_BYTES`) bytes created during the current
    /// cycle; reset when `cycle` advances or the pool is cleared.
    cycle_created_bytes: u64,
    max_pooled_bytes: u64,
    /// Set once [`BufferPool::set_max_pooled_bytes`] is called so explicit
    /// caller caps always override cycle working-set retention.
    explicit_cap: bool,
    overflow: bool,
}

impl PoolState {
    fn next_rank(&mut self) -> u64 {
        let rank = self.next_rank;
        self.next_rank = self.next_rank.wrapping_add(1);
        rank
    }
}

struct IdleEntry<B> {
    serial: u64,
    last_cycle: u64,
    rank: u64,
    buffer: B,
}

/// Idle buffers by size; each list stays sorted in descending `rank` order so
/// the lowest-rank buffer is at the back and pops in O(1).
struct FreeLists<B> {
    free: BTreeMap<u64, Vec<IdleEntry<B>>>,
    pooled_bytes: u64,
}

impl<B> Default for FreeLists<B> {
    fn default() -> Self {
        Self {
            free: BTreeMap::new(),
            pooled_bytes: 0,
        }
    }
}

impl<B> FreeLists<B> {
    /// The lowest-rank idle buffer of exactly `size` bytes, with its rank.
    fn take(&mut self, size: u64) -> Option<(u64, B)> {
        let list = self.free.get_mut(&size)?;
        let entry = list.pop()?;
        if list.is_empty() {
            self.free.remove(&size);
        }
        self.pooled_bytes -= size;
        Some((entry.rank, entry.buffer))
    }

    /// The lowest-rank idle buffer of the smallest size from `size` to `max`
    /// bytes that has one, with that size and its rank.
    fn take_up_to(&mut self, size: u64, max: u64) -> Option<(u64, u64, B)> {
        if size > max {
            return None;
        }
        let found = *self.free.range(size..=max).next()?.0;
        self.take(found).map(|(rank, buffer)| (found, rank, buffer))
    }

    fn put(&mut self, size: u64, serial: u64, last_cycle: u64, rank: u64, buffer: B) {
        let list = self.free.entry(size).or_default();
        let entry = IdleEntry {
            serial,
            last_cycle,
            rank,
            buffer,
        };
        if list.last().is_none_or(|e| rank <= e.rank) {
            list.push(entry);
        } else {
            let mut pos = list.len() - 1;
            while pos > 0 && list[pos - 1].rank < rank {
                pos -= 1;
            }
            list.insert(pos, entry);
        }
        self.pooled_bytes += size;
    }

    /// Removes completed idle buffers (`serial <= done`) matching optional
    /// `max_cycle` (`last_cycle <= max_cycle`), oldest cycle and submission
    /// first and highest rank first within a submission, until at most `max`
    /// bytes remain.
    fn trim_matching(&mut self, max: u64, done: u64, max_cycle: Option<u64>) -> Vec<(u64, B)> {
        if self.pooled_bytes <= max {
            return Vec::new();
        }
        let mut candidates: Vec<(u64, u64, Reverse<u64>, u64, usize)> = Vec::new();
        for (&size, list) in &self.free {
            for (idx, entry) in list.iter().enumerate() {
                if entry.serial <= done && max_cycle.is_none_or(|c| entry.last_cycle <= c) {
                    candidates.push((
                        entry.last_cycle,
                        entry.serial,
                        Reverse(entry.rank),
                        size,
                        idx,
                    ));
                }
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        candidates.sort_unstable();
        self.remove_candidates(
            candidates
                .into_iter()
                .map(|(_, _, _, size, idx)| (size, idx)),
            max,
        )
    }

    /// Evicts completed idle buffers of size `>= min_size` from earlier cycles
    /// to free at least `bytes_needed`, without dropping below `floor_bytes`.
    ///
    /// Buffers untouched for a full cycle (`last_cycle + 1 < current_cycle`)
    /// are always evicted before buffers from the immediately previous cycle
    /// (`last_cycle + 1 == current_cycle`, included only when
    /// `allow_previous_cycle` is true), and buffers no larger than
    /// `requested_size` are preferred over larger working-set buffers.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal eviction policy takes the cycle, size, and floor bounds directly"
    )]
    fn evict_stale_bytes(
        &mut self,
        min_size: u64,
        done: u64,
        current_cycle: u64,
        requested_size: u64,
        bytes_needed: u64,
        floor_bytes: u64,
        allow_previous_cycle: bool,
    ) -> Vec<(u64, B)> {
        if bytes_needed == 0 || self.pooled_bytes <= floor_bytes || current_cycle == 0 {
            return Vec::new();
        }
        let max_evict_cycle = if allow_previous_cycle {
            current_cycle - 1
        } else {
            let Some(stale) = current_cycle.checked_sub(2) else {
                return Vec::new();
            };
            stale
        };
        let target = self
            .pooled_bytes
            .saturating_sub(bytes_needed)
            .max(floor_bytes);
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct StaleCandidate {
            is_prev_cycle: bool,
            oversized: bool,
            last_cycle: u64,
            serial: u64,
            rank_desc: Reverse<u64>,
            size: u64,
            idx: usize,
        }
        let mut candidates: Vec<StaleCandidate> = Vec::new();
        for (&size, list) in self.free.range(min_size..) {
            for (idx, entry) in list.iter().enumerate() {
                if entry.serial <= done && entry.last_cycle <= max_evict_cycle {
                    candidates.push(StaleCandidate {
                        is_prev_cycle: entry.last_cycle + 1 == current_cycle,
                        oversized: size > requested_size,
                        last_cycle: entry.last_cycle,
                        serial: entry.serial,
                        rank_desc: Reverse(entry.rank),
                        size,
                        idx,
                    });
                }
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        candidates.sort_unstable();
        self.remove_candidates(candidates.into_iter().map(|c| (c.size, c.idx)), target)
    }

    #[expect(
        clippy::expect_used,
        reason = "indices were collected from the current free lists before removal"
    )]
    fn remove_candidates(
        &mut self,
        candidates: impl IntoIterator<Item = (u64, usize)>,
        target: u64,
    ) -> Vec<(u64, B)> {
        let mut remaining = self.pooled_bytes;
        let mut by_size: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        let mut selected = 0usize;
        for (size, idx) in candidates {
            if remaining <= target {
                break;
            }
            by_size.entry(size).or_default().push(idx);
            remaining -= size;
            selected += 1;
        }
        let mut out = Vec::with_capacity(selected);
        for (size, mut indices) in by_size {
            indices.sort_unstable();
            let list = self.free.get_mut(&size).expect("listed size");
            let mut drop_iter = indices.into_iter().peekable();
            let mut kept = Vec::with_capacity(list.len());
            for (idx, entry) in list.drain(..).enumerate() {
                if drop_iter.peek() == Some(&idx) {
                    drop_iter.next();
                    self.pooled_bytes -= size;
                    out.push((size, entry.buffer));
                } else {
                    kept.push(entry);
                }
            }
            if kept.is_empty() {
                self.free.remove(&size);
            } else {
                *list = kept;
            }
        }
        out
    }

    fn drain(&mut self) -> Vec<(u64, B)> {
        self.pooled_bytes = 0;
        std::mem::take(&mut self.free)
            .into_iter()
            .flat_map(|(size, list)| list.into_iter().map(move |e| (size, e.buffer)))
            .collect()
    }
}

impl std::fmt::Debug for BufferPool {
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.buffers.lock().unwrap();
        let counts: HashMap<u64, usize> = state
            .lists
            .free
            .iter()
            .map(|(sz, list)| (*sz, list.len()))
            .collect();
        f.debug_struct("BufferPool")
            .field("usage", &self.usage)
            .field("buffer_counts", &counts)
            .field("pooled_bytes", &state.lists.pooled_bytes)
            .field("overflow", &state.overflow)
            .finish()
    }
}

impl BufferPool {
    /// A pool whose buffers are created with `usage`, with overflow on.
    pub fn new(usage: BufferUsages) -> Self {
        Self::new_with_context(usage, Arc::new(GpuCounters::default()), None)
    }

    /// A pool wired to a [`WgpuContext`](crate::WgpuContext)'s shared counters
    /// and cached `max_buffer_size` limit.
    pub(crate) fn new_with_context(
        usage: BufferUsages,
        counters: Arc<GpuCounters>,
        max_buffer_size_limit: Option<u64>,
    ) -> Self {
        let max_buffer_size = match max_buffer_size_limit {
            Some(limit) => OnceLock::from(limit),
            None => OnceLock::new(),
        };
        Self {
            buffers: Mutex::new(PoolState {
                lists: FreeLists::default(),
                next_rank: 0,
                cycle: 0,
                cycle_created_bytes: 0,
                max_pooled_bytes: DEFAULT_MAX_POOLED_BYTES,
                explicit_cap: false,
                overflow: true,
            }),
            usage,
            tracker: Arc::new(MemoryTracker::new()),
            counters,
            max_buffer_size,
            bind_groups: Arc::new(BindGroupCache::default()),
            pins: OnceLock::new(),
            created: AtomicU64::new(0),
            reused: AtomicU64::new(0),
            time_creates: AtomicBool::new(false),
            create_nanos: AtomicU64::new(0),
            bound: Mutex::new(HashMap::default()),
            bound_count: AtomicUsize::new(0),
        }
    }

    /// Runs a non-blocking device poll so wgpu destroys dropped buffers
    /// immediately, counting it in the shared GPU counters and logging errors.
    fn poll_device(&self, device: &Device) {
        self.counters.device_polls.fetch_add(1, Relaxed);
        let started = self.counters.clock();
        if let Err(e) = device.poll(wgpu::PollType::Poll) {
            log::warn!("non-blocking device poll failed during buffer pool trim: {e}");
        }
        GpuCounters::add_since(&self.counters.poll_nanos, started);
    }

    /// Counters of the tensors drawn from (and returned to) this pool, and
    /// of every other tensor of the context that owns it.
    pub fn tracker(&self) -> &Arc<MemoryTracker> {
        &self.tracker
    }

    /// The bind group cache of the context that owns this pool.
    pub(crate) fn bind_groups(&self) -> &Arc<BindGroupCache> {
        &self.bind_groups
    }

    /// The pins of the context that owns this pool, once it has them.
    pub(crate) fn pins(&self) -> &OnceLock<Arc<Pins>> {
        &self.pins
    }

    /// Takes `buffer`, about to be dropped, out of the pool's bytes, the bind
    /// groups and the pins.
    fn let_go(&self, buffer: &Buffer) {
        self.tracker.pool_let_go(buffer.size());
        self.bind_groups.evict(buffer);
        if let Some(pins) = self.pins.get() {
            pins.forget(buffer);
        }
    }

    /// Batch version of [`let_go`](Self::let_go) that evicts all dropped
    /// buffers from [`BindGroupCache`] under a single lock acquisition.
    fn let_go_batch(&self, dropped: &[(u64, Arc<Buffer>)]) {
        if dropped.is_empty() {
            return;
        }
        self.bind_groups
            .evict_batch(dropped.iter().map(|(_, buffer)| buffer.as_ref()));
        let pins = self.pins.get();
        for (size, buffer) in dropped {
            self.tracker.pool_let_go(buffer.size());
            if let Some(pins) = pins {
                pins.forget(buffer);
            }
            self.tracker.pool_take(*size);
        }
    }

    fn release_all(&self, state: &mut PoolState) {
        state.cycle_created_bytes = 0;
        let dropped = state.lists.drain();
        if dropped.is_empty() {
            return;
        }
        self.bind_groups
            .evict_batch(dropped.iter().map(|(_, buffer)| buffer.as_ref()));
        let pins = self.pins.get();
        for (size, buffer) in dropped {
            self.tracker.pool_let_go(buffer.size());
            if let Some(pins) = pins {
                pins.forget(&buffer);
            }
            self.tracker.pool_take(size);
            self.tracker.gpu_dropped(size);
        }
    }

    /// Change how many bytes of freed buffers the pool keeps (0 disables
    /// reuse once the GPU has finished with them). Buffers above the new
    /// cap are released immediately.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn set_max_pooled_bytes(&self, max: u64) {
        let mut state = self.buffers.lock().unwrap();
        state.max_pooled_bytes = max;
        state.explicit_cap = true;
        if state.lists.pooled_bytes > max {
            self.release_all(&mut state);
        }
    }

    /// The most bytes of freed buffers the pool keeps
    /// ([`DEFAULT_MAX_POOLED_BYTES`] unless changed).
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn max_pooled_bytes(&self) -> u64 {
        self.buffers.lock().unwrap().max_pooled_bytes
    }

    /// Keep buffers returned beyond the cap for reuse until the GPU has
    /// finished the work recorded before they were returned (`true`, the
    /// default), or drop them at once (`false`). See the
    /// [type docs](Self). Changes no results, only which buffers tensors
    /// get. The context sets it from [`POOL_OVERFLOW_ENV`] when created.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn set_overflow(&self, on: bool) {
        self.buffers.lock().unwrap().overflow = on;
    }

    /// Whether overflow is on (see [`set_overflow`](Self::set_overflow)).
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn overflow(&self) -> bool {
        self.buffers.lock().unwrap().overflow
    }

    /// Bytes currently held for reuse.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn pooled_bytes(&self) -> u64 {
        self.buffers.lock().unwrap().lists.pooled_bytes
    }

    /// Buffers this pool has created (requests no idle buffer could serve).
    pub fn buffers_created(&self) -> u64 {
        self.created.load(Relaxed)
    }

    /// Starts timing the buffers this pool creates, for
    /// [`creation_time`](Self::creation_time).
    pub fn enable_creation_timing(&self) {
        self.time_creates.store(true, Relaxed);
    }

    /// Wall time spent creating buffers since
    /// [`enable_creation_timing`](Self::enable_creation_timing).
    pub fn creation_time(&self) -> std::time::Duration {
        std::time::Duration::from_nanos(self.create_nanos.load(Relaxed))
    }

    /// Requests served by an idle buffer.
    pub fn buffers_reused(&self) -> u64 {
        self.reused.load(Relaxed)
    }

    /// A free buffer for a tensor of `size` bytes: an idle one of the
    /// [`size_class`] of `size`, else the smallest idle one within its reuse
    /// window, else a new one of that size.
    pub fn get(&self, device: &Device, size: u64) -> Arc<Buffer> {
        self.get_with_rank(device, size).0
    }

    /// [`get`](Self::get) returning the buffer together with its creation rank.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub(crate) fn get_with_rank(&self, device: &Device, size: u64) -> (Arc<Buffer>, u64) {
        let exact = wgpu_buffer_size(size);
        let class = size_class(size);
        let max_buffer_size = *self
            .max_buffer_size
            .get_or_init(|| device.limits().max_buffer_size);
        let created = if class <= max_buffer_size {
            class
        } else {
            exact
        };
        let evicted = {
            let mut state = self.buffers.lock().unwrap();
            let mut idle = state
                .lists
                .take(class)
                .map(|(rank, buffer)| (class, rank, buffer));
            if idle.is_none() && class != exact {
                idle = state
                    .lists
                    .take(exact)
                    .map(|(rank, buffer)| (exact, rank, buffer));
            }
            if idle.is_none() {
                idle = state.lists.take_up_to(class, max_reuse_size(class));
            }
            if let Some((taken, rank, buffer)) = idle {
                drop(state);
                self.tracker.pool_take(taken);
                self.reused.fetch_add(1, Relaxed);
                self.note_bound(&buffer, exact);
                return (buffer, rank);
            }
            if created >= STALE_EVICT_MIN_BYTES {
                state.cycle_created_bytes = state.cycle_created_bytes.saturating_add(created);
            }
            if !state.explicit_cap
                && created >= STALE_EVICT_MIN_BYTES
                && state.cycle > 0
                && state.lists.pooled_bytes > state.max_pooled_bytes
            {
                let completed = self.tracker.completed_serial();
                let current_cycle = state.cycle;
                let floor = state.max_pooled_bytes;
                let allow_previous_cycle = state.cycle_created_bytes > floor;
                let evict_bytes = if allow_previous_cycle {
                    (state.cycle_created_bytes - floor).min(created)
                } else {
                    created
                };
                state.lists.evict_stale_bytes(
                    STALE_EVICT_MIN_BYTES,
                    completed,
                    current_cycle,
                    created,
                    evict_bytes,
                    floor,
                    allow_previous_cycle,
                )
            } else {
                Vec::new()
            }
        };
        if !evicted.is_empty() {
            self.let_go_batch(&evicted);
            drop(evicted);
            self.poll_device(device);
        }

        self.created.fetch_add(1, Relaxed);
        let started = self
            .time_creates
            .load(Relaxed)
            .then(std::time::Instant::now);
        let label = "Pooled Buffer";
        let pinned = self
            .pins
            .get()
            .and_then(|pins| pins.zeroed(label, created, self.usage));
        let buffer = Arc::new(pinned.unwrap_or_else(|| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: created,
                usage: self.usage,
                mapped_at_creation: false,
            })
        }));
        if let Some(started) = started {
            let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.create_nanos.fetch_add(nanos, Relaxed);
        }
        let rank = self.buffers.lock().unwrap().next_rank();
        self.tracker.pool_created(buffer.size());
        self.note_bound(&buffer, exact);
        (buffer, rank)
    }

    /// Records that `buffer` holds a tensor of `size` bytes, when it is
    /// larger than that.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn note_bound(&self, buffer: &Buffer, size: u64) {
        if buffer.size() != size {
            let mut bound = self.bound.lock().unwrap();
            if bound.insert(buffer.clone(), size).is_none() {
                self.bound_count.fetch_add(1, Relaxed);
            }
        }
    }

    /// The bytes of `buffer` a kernel must see when the buffer is larger than
    /// the tensor it holds; `None` for any other buffer, which is bound whole.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub(crate) fn bound_size(&self, buffer: &Buffer) -> Option<u64> {
        if self.bound_count.load(Relaxed) == 0 {
            return None;
        }
        self.bound.lock().unwrap().get(buffer).copied()
    }

    /// Forgets the tensor size of `buffer`, which is no longer in use.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn forget_bound(&self, buffer: &Buffer) {
        if self.bound_count.load(Relaxed) == 0 {
            return;
        }
        let mut bound = self.bound.lock().unwrap();
        if bound.remove(buffer).is_some() {
            self.bound_count.fetch_sub(1, Relaxed);
        }
    }

    /// Returns `buffer` (of `size` bytes, its own size) to the pool for reuse.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn return_buffer(&self, size: u64, buffer: Arc<Buffer>) {
        let rank = self.buffers.lock().unwrap().next_rank();
        self.return_buffer_with_rank(size, rank, buffer);
    }

    /// Returns `buffer` together with its creation `rank`.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub(crate) fn return_buffer_with_rank(&self, size: u64, rank: u64, buffer: Arc<Buffer>) {
        self.forget_bound(&buffer);
        let mut state = self.buffers.lock().unwrap();
        if !state.overflow && state.lists.pooled_bytes + size > state.max_pooled_bytes {
            // Dropping the last reference releases the GPU memory once the
            // work using it has finished and the device is polled.
            drop(state);
            self.let_go(&buffer);
            self.tracker.gpu_dropped(size);
            return;
        }
        let serial = self.tracker.recording_serial();
        let cycle = state.cycle;
        state.lists.put(size, serial, cycle, rank, buffer);
        self.tracker.pool_put(size);
    }

    /// Drops completed idle buffers that are outside the active cycle working
    /// set (or above `max_pooled_bytes` when an explicit cap is set).
    pub(crate) fn trim(&self) -> usize {
        self.trim_inner(false, false)
    }

    /// Advances the cycle counter and drops completed idle buffers untouched
    /// across a full cycle (or above `max_pooled_bytes` under an explicit cap).
    pub(crate) fn trim_after_cycle(&self) -> usize {
        self.trim_inner(true, false)
    }

    /// Drops completed idle buffers down to [`max_pooled_bytes`](Self::max_pooled_bytes)
    /// on an explicit synchronisation.
    pub(crate) fn trim_to_cap(&self) -> usize {
        self.trim_inner(false, true)
    }

    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn trim_inner(&self, advance_cycle: bool, force_cap: bool) -> usize {
        let completed = self.tracker.completed_serial();
        let dropped = {
            let mut state = self.buffers.lock().unwrap();
            if advance_cycle {
                state.cycle = state.cycle.saturating_add(1);
                state.cycle_created_bytes = 0;
            }
            let max = state.max_pooled_bytes;
            if force_cap || state.explicit_cap {
                state.lists.trim_matching(max, completed, None)
            } else if let Some(stale_cycle) = state.cycle.checked_sub(2) {
                state.lists.trim_matching(max, completed, Some(stale_cycle))
            } else {
                Vec::new()
            }
        };
        self.let_go_batch(&dropped);
        dropped.len()
    }

    /// Drops every pooled buffer.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn clear(&self) {
        let mut state = self.buffers.lock().unwrap();
        self.release_all(&mut state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_matches_exact_size_lowest_rank_first() {
        let mut l = FreeLists::default();
        l.put(64, 1, 0, 2, "later_created");
        l.put(64, 2, 0, 0, "first_created");
        l.put(64, 3, 0, 1, "mid_created");
        l.put(128, 2, 0, 0, "c");
        assert_eq!(l.pooled_bytes, 320);
        assert_eq!(l.take(32), None, "no size classes");
        assert_eq!(l.take(64), Some((0, "first_created")));
        assert_eq!(l.take(64), Some((1, "mid_created")));
        assert_eq!(l.take(64), Some((2, "later_created")));
        assert_eq!(l.take(64), None);
        assert_eq!(l.pooled_bytes, 128);
    }

    #[test]
    fn take_up_to_gives_the_smallest_idle_size_in_range() {
        let mut l = FreeLists::default();
        l.put(300, 1, 0, 0, "a");
        l.put(400, 1, 0, 2, "b");
        l.put(400, 2, 0, 1, "c");
        l.put(900, 2, 0, 3, "d");
        assert_eq!(
            l.take_up_to(301, 600),
            Some((400, 1, "c")),
            "lowest rank of 400"
        );
        assert_eq!(l.take_up_to(301, 600), Some((400, 2, "b")));
        assert_eq!(l.take_up_to(301, 600), None, "900 is out of range");
        assert_eq!(
            l.take_up_to(300, 600),
            Some((300, 0, "a")),
            "the bounds count"
        );
        assert_eq!(l.take_up_to(500, 400), None, "empty range");
        assert_eq!(l.take_up_to(500, 900), Some((900, 3, "d")));
        assert_eq!(l.pooled_bytes, 0);
        assert!(l.free.is_empty());
    }

    #[test]
    fn trim_keeps_buffers_the_gpu_may_still_use() {
        let mut l = FreeLists::default();
        l.put(100, 1, 0, 0, "old");
        l.put(100, 3, 0, 2, "new");
        l.put(50, 2, 0, 1, "mid");
        // Cap 0, but only submission 1 is known to be done.
        let out = l.trim_matching(0, 1, None);
        assert_eq!(out, vec![(100, "old")]);
        assert_eq!(l.pooled_bytes, 150);
        // Oldest first; stops once under the cap.
        let out = l.trim_matching(100, 3, None);
        assert_eq!(out, vec![(50, "mid")]);
        assert_eq!(l.pooled_bytes, 100);
        assert_eq!(l.trim_matching(100, 3, None), vec![]);
        assert_eq!(l.trim_matching(0, 3, None), vec![(100, "new")]);
        assert_eq!(l.pooled_bytes, 0);
        assert!(l.free.is_empty());
    }

    #[test]
    fn trim_evicts_highest_rank_first_and_preserves_rank_order() {
        let mut l = FreeLists::default();
        l.put(64, 1, 0, 0, "layer0");
        l.put(64, 1, 0, 1, "layer1");
        l.put(64, 1, 0, 2, "layer2");
        let out = l.trim_matching(128, 1, None);
        assert_eq!(out, vec![(64, "layer2")]);
        assert_eq!(l.take(64), Some((0, "layer0")));
        assert_eq!(l.take(64), Some((1, "layer1")));
    }

    #[test]
    fn cycle_trim_keeps_recent_working_set_and_drops_stale_cycles() {
        let mut l = FreeLists::default();
        l.put(1024, 1, 0, 0, "cycle0_unused");
        l.put(1024, 2, 1, 1, "cycle1_active");
        // After cycle 1 ends (cycle == 2), max_cycle = Some(0) drops cycle 0
        // while keeping cycle 1 untouched.
        let out = l.trim_matching(0, 2, Some(0));
        assert_eq!(out, vec![(1024, "cycle0_unused")]);
        assert_eq!(l.pooled_bytes, 1024);
        assert_eq!(l.take(1024), Some((1, "cycle1_active")));
    }

    #[test]
    fn evict_stale_bytes_reclaims_previous_cycle_only_when_allowed_and_prefers_smaller() {
        let mut l = FreeLists::default();
        l.put(512, 1, 0, 0, "old_small");
        l.put(1024, 1, 0, 1, "old_fit_low");
        l.put(1024, 1, 0, 2, "old_fit_high");
        l.put(4096, 1, 0, 3, "old_huge");
        l.put(1024, 2, 1, 4, "current_cycle");

        // With allow_previous_cycle=false on cycle 1, previous-cycle (cycle 0)
        // active working-set buffers are left intact.
        let none = l.evict_stale_bytes(1024, 2, 1, 1024, 1024, 512, false);
        assert!(none.is_empty());

        // When allowed (shape jump past headroom), buffers <= requested_size
        // are evicted before oversized ones, highest rank first.
        let evicted = l.evict_stale_bytes(1024, 2, 1, 1024, 1024, 512, true);
        assert_eq!(evicted, vec![(1024, "old_fit_high")]);
        assert_eq!(l.pooled_bytes, 512 + 1024 + 4096 + 1024);
        assert_eq!(l.take(1024), Some((1, "old_fit_low")));
        assert_eq!(l.take(1024), Some((4, "current_cycle")));
        assert_eq!(l.take(4096), Some((3, "old_huge")));
        assert_eq!(l.take(512), Some((0, "old_small")));
    }

    #[test]
    fn freed_buffer_of_a_requested_size_is_reused() {
        let mut l = FreeLists::default();
        let mut created = 0u32;
        let mut get = |l: &mut FreeLists<u32>, size: u64| {
            l.take(size).map(|(_, b)| b).unwrap_or_else(|| {
                created += 1;
                created
            })
        };
        let a = get(&mut l, 4096);
        l.put(4096, 1, 0, u64::from(a), a);
        let b = get(&mut l, 4096);
        assert_eq!(b, a, "reused");
        let _ = get(&mut l, 8192);
        assert_eq!(created, 2);
    }

    #[test]
    fn size_classes_round_up_by_at_most_an_eighth() {
        // Small requests keep their exact (4-byte aligned) size.
        assert_eq!(size_class(0), 4);
        assert_eq!(size_class(1), 4);
        assert_eq!(size_class(6), 8);
        assert_eq!(size_class(252), 252);
        // 8 classes per power of two from 256 bytes up.
        assert_eq!(size_class(256), 256);
        assert_eq!(size_class(257), 288);
        assert_eq!(size_class(288), 288);
        assert_eq!(size_class(300), 320);
        assert_eq!(size_class(4000), 4096);
        assert_eq!(size_class(4096), 4096);
        assert_eq!(size_class(4097), 4608);
        assert_eq!(size_class(5000), 5120);
        assert_eq!(size_class(196_608_000), 201_326_592);
        for requested in
            (1..70_000u64).chain([1 << 20, (1 << 20) + 1, 3 << 28, u64::from(u32::MAX)])
        {
            let class = size_class(requested);
            let exact = wgpu_buffer_size(requested);
            assert!(class >= exact, "{requested}: class {class} below {exact}");
            assert_eq!(class % 4, 0, "{requested}");
            assert!(
                class - exact <= exact / 8,
                "{requested}: class {class} is more than an eighth above {exact}"
            );
            assert_eq!(size_class(class), class, "{requested}: classes are stable");
        }
    }

    #[test]
    fn lengths_that_differ_every_micro_batch_share_few_classes() {
        // A [len, 64] f32 activation for every length from 64 to 255, as
        // exact padding produces them.
        let mut classes: Vec<u64> = (64..256u64).map(|len| size_class(len * 64 * 4)).collect();
        classes.dedup();
        classes.sort_unstable();
        classes.dedup();
        assert!(classes.len() <= 17, "{} classes", classes.len());
        let exact = (64..256u64).count();
        assert!(classes.len() * 10 < exact, "{} of {exact}", classes.len());
    }

    #[test]
    fn a_request_is_served_by_at_most_twice_its_class() {
        assert_eq!(max_reuse_size(4096), 8192);
        assert_eq!(max_reuse_size(u64::MAX), u64::MAX, "no overflow");
        // Small activations (< 4 MiB) reuse up to twice their class; a buffer
        // three times the class does not fit.
        let request = size_class(1000 * 576 * 4);
        assert!(request < TIGHT_REUSE_BYTES);
        let mut l = FreeLists::default();
        l.put(request * 3, 1, 0, 0, "three times");
        assert_eq!(l.take_up_to(request, max_reuse_size(request)), None);
        l.put(request * 2, 1, 0, 1, "twice");
        assert_eq!(
            l.take_up_to(request, max_reuse_size(request)),
            Some((request * 2, 1, "twice"))
        );
        // Large activations (>= 4 MiB) cap slack at +25%.
        let big = size_class(16 * 1024 * 1024);
        assert_eq!(max_reuse_size(big), big + big / 4);
        l.put(big * 2, 1, 0, 2, "double big");
        assert_eq!(l.take_up_to(big, max_reuse_size(big)), None);
        l.put(big + big / 4, 1, 0, 3, "quarter big");
        assert_eq!(
            l.take_up_to(big, max_reuse_size(big)),
            Some((big + big / 4, 3, "quarter big"))
        );
    }

    #[test]
    fn a_pool_keeps_at_most_128_mib_until_told_otherwise() {
        let pool = BufferPool::new(BufferUsages::STORAGE);
        assert_eq!(pool.max_pooled_bytes(), 134_217_728);
        pool.set_max_pooled_bytes(536_870_912);
        assert_eq!(pool.max_pooled_bytes(), 536_870_912);
        pool.set_max_pooled_bytes(0);
        assert_eq!(pool.max_pooled_bytes(), 0);
    }

    #[test]
    fn env_value_turns_overflow_off() {
        assert!(pool_overflow_from_env_value(None));
        assert!(pool_overflow_from_env_value(Some("1")));
        assert!(pool_overflow_from_env_value(Some("on")));
        for off in ["0", "false", "OFF", " no "] {
            assert!(!pool_overflow_from_env_value(Some(off)), "{off}");
        }
    }
}
