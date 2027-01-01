use crate::bind_cache::{BindGroupCache, FastBuildHasher};
use crate::memory::{wgpu_buffer_size, MemoryTracker};
use crate::metal::Pins;
use crate::profile::GpuCounters;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device};

/// Default cap on the bytes a pool keeps for reuse (128 MiB), for every
/// model and GPU; active-cycle working-set buffers stay pooled between
/// consecutive steps until a shape change, an untouched cycle, or an explicit
/// synchronize. [`BufferPool::set_max_pooled_bytes`] gives a pool an explicit
/// cap applied at every trim; no environment variable or CLI flag does.
///
/// Measured on one NVIDIA L4 (Vulkan) with the small-block memory hint: LoRA
/// training of SmolLM2-1.7B and Qwen2.5-0.5B held less GPU memory at this cap
/// than at 512 MiB, with no difference in step time beyond the spread between
/// runs. Training that updates every weight (15 and 100 million parameters)
/// peaked at the same level at either cap: its saving comes from the hint.
/// Generation was not run with the hint at 512 MiB, so the share of this cap
/// there is not known.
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

/// Submissions without a readback or wait before the pool advances its cycle
/// on its own, bounding idle memory for submit-only loops.
const MAX_SUBMITS_WITHOUT_CYCLE: u32 = 64;

#[derive(Clone, Copy)]
pub(crate) enum TrimMode {
    Submit,
    Cycle,
    Wait,
    ToCap,
}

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
/// that size, else by the smallest idle buffer of up to twice that size,
/// so a buffer can be up to twice as large as the tensor in it.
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
/// Under the default cap (`DEFAULT_MAX_POOLED_BYTES`), buffers returned in the
/// active readback or micro-batch cycle stay pooled for the next cycle (lowest
/// creation rank first so steady-state steps hit cached bind groups). Completed
/// earlier-cycle buffers trim to `max_pooled_bytes` before a new-cycle miss,
/// after an untouched cycle, or on `synchronize()` / `set_max_pooled_bytes`.
/// With *overflow* on (default), buffers returned beyond the cap stay reusable
/// until their GPU work finishes; with overflow off they drop on return.
pub struct BufferPool {
    buffers: Mutex<PoolState>,
    usage: BufferUsages,
    tracker: Arc<MemoryTracker>,
    counters: Arc<GpuCounters>,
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
    gpu_timeout: Option<Duration>,
    gpu_stalled: Arc<AtomicBool>,
    queue: Option<Arc<wgpu::Queue>>,
    #[cfg(test)]
    oom_limit: AtomicU64,
    /// A rest in milliseconds after memory was given back.
    #[cfg(test)]
    oom_rest: AtomicU64,
}

struct PoolState {
    lists: FreeLists<Arc<Buffer>>,
    next_rank: u64,
    cycle: u64,
    cycle_created: bool,
    prior_cycle_count: usize,
    submits_since_cycle: u32,
    max_pooled_bytes: u64,
    explicit_cap: bool,
    overflow: bool,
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
    fn count(&self, max_cycle: Option<u64>) -> usize {
        self.free
            .values()
            .flatten()
            .filter(|e| max_cycle.is_none_or(|c| e.last_cycle <= c))
            .count()
    }

    fn take_entry(&mut self, size: u64) -> Option<IdleEntry<B>> {
        let list = self.free.get_mut(&size)?;
        let entry = list.pop()?;
        if list.is_empty() {
            self.free.remove(&size);
        }
        self.pooled_bytes -= size;
        Some(entry)
    }

    #[cfg(test)]
    fn take(&mut self, size: u64) -> Option<(u64, B)> {
        self.take_entry(size).map(|e| (e.rank, e.buffer))
    }

    fn take_entry_up_to(&mut self, size: u64, max: u64) -> Option<(u64, IdleEntry<B>)> {
        if size > max {
            return None;
        }
        let found = *self.free.range(size..=max).next()?.0;
        self.take_entry(found).map(|e| (found, e))
    }

    #[cfg(test)]
    fn take_up_to(&mut self, size: u64, max: u64) -> Option<(u64, u64, B)> {
        self.take_entry_up_to(size, max)
            .map(|(sz, e)| (sz, e.rank, e.buffer))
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
    /// `max_cycle` (`last_cycle <= max_cycle`), oldest cycle/submission and
    /// highest rank first, until `<= max` bytes remain. Returns `(dropped, remaining_matching)`;
    /// when `pooled_bytes <= max`, no scan runs and `remaining_matching` is 0.
    fn trim_matching(
        &mut self,
        max: u64,
        done: u64,
        max_cycle: Option<u64>,
    ) -> (Vec<(u64, B)>, usize) {
        if self.pooled_bytes <= max {
            return (Vec::new(), 0);
        }
        let (mut cand, mut rem) = (Vec::new(), 0usize);
        for (&sz, list) in &self.free {
            for (idx, e) in list.iter().enumerate() {
                if max_cycle.is_none_or(|c| e.last_cycle <= c) {
                    if e.serial <= done {
                        cand.push((e.last_cycle, e.serial, Reverse(e.rank), sz, idx));
                    } else {
                        rem += 1;
                    }
                }
            }
        }
        if cand.is_empty() {
            return (Vec::new(), rem);
        }
        cand.sort_unstable();
        let (mut left, mut take) = (self.pooled_bytes, 0);
        while take < cand.len() && left > max {
            left -= cand[take].3;
            take += 1;
        }
        rem += cand.len() - take;
        cand.truncate(take);
        cand.sort_unstable_by_key(|a| Reverse((a.3, a.4)));
        let mut out = Vec::with_capacity(take);
        for (_, _, _, sz, idx) in cand {
            if let Some(list) = self.free.get_mut(&sz) {
                out.push((sz, list.remove(idx).buffer));
                self.pooled_bytes -= sz;
                if list.is_empty() {
                    self.free.remove(&sz);
                }
            }
        }
        (out, rem)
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
        let env = std::env::var(crate::context::GPU_TIMEOUT_ENV).ok();
        let timeout = crate::context::gpu_timeout_from_env_value(env.as_deref());
        Self::new_with_context(
            usage,
            Arc::new(GpuCounters::default()),
            None,
            (timeout, Arc::new(AtomicBool::new(false)), None),
        )
    }

    pub(crate) fn new_with_context(
        usage: BufferUsages,
        counters: Arc<GpuCounters>,
        max_buffer_size: Option<u64>,
        (gpu_timeout, gpu_stalled, queue): (
            Option<Duration>,
            Arc<AtomicBool>,
            Option<Arc<wgpu::Queue>>,
        ),
    ) -> Self {
        Self {
            buffers: Mutex::new(PoolState {
                lists: FreeLists::default(),
                next_rank: 0,
                cycle: 0,
                cycle_created: false,
                prior_cycle_count: 0,
                submits_since_cycle: 0,
                max_pooled_bytes: DEFAULT_MAX_POOLED_BYTES,
                explicit_cap: false,
                overflow: true,
            }),
            usage,
            tracker: Arc::new(MemoryTracker::new()),
            counters,
            max_buffer_size: max_buffer_size.map_or_else(OnceLock::new, OnceLock::from),
            bind_groups: Arc::new(BindGroupCache::default()),
            pins: OnceLock::new(),
            created: AtomicU64::new(0),
            reused: AtomicU64::new(0),
            time_creates: AtomicBool::new(false),
            create_nanos: AtomicU64::new(0),
            bound: Mutex::new(HashMap::default()),
            bound_count: AtomicUsize::new(0),
            gpu_timeout,
            gpu_stalled,
            queue,
            #[cfg(test)]
            oom_limit: AtomicU64::new(0),
            #[cfg(test)]
            oom_rest: AtomicU64::new(0),
        }
    }

    fn poll_device_checked(&self, device: &Device) -> Result<(), crate::tensor::ReadbackError> {
        self.counters.device_polls.fetch_add(1, Relaxed);
        let started = self.counters.clock();
        let res = device
            .poll(wgpu::PollType::Poll)
            .map(|_| ())
            .map_err(|e| crate::tensor::ReadbackError::Poll(Arc::new(e)));
        GpuCounters::add_since(&self.counters.poll_nanos, started);
        res
    }

    fn poll_device(&self, device: &Device) {
        if let Err(e) = self.poll_device_checked(device) {
            log::warn!("device poll failed during buffer pool maintenance: {e}");
        }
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

    fn let_go_dropped(&self, dropped: &[(u64, Arc<Buffer>)], awaiting_gpu: bool) {
        if dropped.is_empty() {
            return;
        }
        self.bind_groups
            .evict_batch(dropped.iter().map(|(_, b)| b.as_ref()));
        let pins = self.pins.get();
        for (size, buffer) in dropped {
            self.tracker.pool_let_go(buffer.size());
            if let Some(pins) = pins {
                pins.forget(buffer);
            }
            self.tracker.pool_take(*size);
            if awaiting_gpu {
                self.tracker.gpu_dropped(*size);
            }
        }
    }

    fn release_all(&self, state: &mut PoolState) {
        state.cycle_created = false;
        state.prior_cycle_count = 0;
        let dropped = state.lists.drain();
        self.let_go_dropped(&dropped, true);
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

    /// Base cap on freed buffers kept across synchronisations, shape changes,
    /// untouched cycles, or every trim when set explicitly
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

    fn finish_hit(
        &self,
        taken: u64,
        rank: u64,
        buffer: Arc<Buffer>,
        exact: u64,
    ) -> (Arc<Buffer>, u64) {
        self.tracker.pool_take(taken);
        self.reused.fetch_add(1, Relaxed);
        self.note_bound(&buffer, exact);
        (buffer, rank)
    }

    fn create_buffer_raw(&self, device: &Device, created: u64) -> Buffer {
        let label = "Pooled Buffer";
        self.pins
            .get()
            .and_then(|pins| pins.zeroed(label, created, self.usage))
            .unwrap_or_else(|| {
                device.create_buffer(&BufferDescriptor {
                    label: Some(label),
                    size: created,
                    usage: self.usage,
                    mapped_at_creation: false,
                })
            })
    }

    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.buffers.lock().unwrap()
    }

    fn drop_and_poll(&self, device: &Device, dropped: Vec<(u64, Arc<Buffer>)>) {
        if !dropped.is_empty() {
            self.let_go_dropped(&dropped, false);
            drop(dropped);
            self.poll_device(device);
        }
    }

    fn reclaim_all_idle_on_oom(&self, device: &Device) {
        let done = self.tracker.completed_serial();
        let first = self.lock().lists.trim_matching(0, done, None).0;
        self.drop_and_poll(device, first);
        let target = self.tracker.recording_serial().saturating_sub(1);
        let q_done = Arc::new(AtomicBool::new(self.queue.is_none()));
        if let Some(q) = &self.queue {
            let f = Arc::clone(&q_done);
            q.on_submitted_work_done(move || f.store(true, Release));
        }
        let waited = crate::context::wait_until(
            self.gpu_timeout,
            &self.gpu_stalled,
            || self.poll_device_checked(device),
            || q_done.load(Acquire) && self.tracker.completed_serial() >= target,
        );
        assert!(
            waited.is_ok(),
            "GPU wait during out-of-memory buffer reclamation failed: {:?}",
            waited.err()
        );
        let rest = {
            let mut st = self.lock();
            let dropped = st
                .lists
                .trim_matching(0, self.tracker.completed_serial(), None)
                .0;
            st.prior_cycle_count = st
                .cycle
                .checked_sub(1)
                .map_or(0, |p| st.lists.count(Some(p)));
            dropped
        };
        self.drop_and_poll(device, rest);
    }

    pub(crate) fn create_with_oom_retry(
        &self,
        device: &Device,
        size_hint: u64,
        mut make: impl FnMut() -> Buffer,
    ) -> Buffer {
        #[cfg(test)]
        let over = || {
            let l = self.oom_limit.load(Relaxed);
            l > 0 && self.pooled_bytes() + self.tracker.awaiting_gpu_bytes() + size_hint > l
        };
        #[cfg(not(test))]
        let _ = size_hint;
        #[cfg(test)]
        let sim = over();
        #[cfg(not(test))]
        let sim = false;
        if !sim {
            let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buf = make();
            if pollster::block_on(scope.pop()).is_none() {
                return buf;
            }
            drop(buf);
        }
        self.reclaim_all_idle_on_oom(device);
        #[cfg(test)]
        std::thread::sleep(std::time::Duration::from_millis(
            self.oom_rest.load(Relaxed),
        ));
        #[cfg(test)]
        assert!(
            !over(),
            "OOM creating {size_hint}-byte buffer after reclaim"
        );
        make()
    }

    fn needs_prior_trim(st: &PoolState) -> bool {
        !st.explicit_cap
            && st.cycle > 0
            && st.prior_cycle_count > 0
            && st.lists.pooled_bytes > st.max_pooled_bytes
    }

    /// A free buffer for `size` bytes with its creation rank: an idle one of
    /// [`size_class`], else the smallest idle one in its reuse window, else a new one.
    pub fn get_with_rank(&self, device: &Device, size: u64) -> (Arc<Buffer>, u64) {
        let (exact, class) = (wgpu_buffer_size(size), size_class(size));
        let max_buf = *self
            .max_buffer_size
            .get_or_init(|| device.limits().max_buffer_size);
        let created = if class <= max_buf { class } else { exact };
        let take_idle = |st: &mut PoolState| {
            let (taken, e) = st
                .lists
                .take_entry(class)
                .map(|e| (class, e))
                .or_else(|| st.lists.take_entry(exact).map(|e| (exact, e)))
                .or_else(|| st.lists.take_entry_up_to(class, max_reuse_size(class)))?;
            if e.last_cycle < st.cycle {
                st.prior_cycle_count = st.prior_cycle_count.saturating_sub(1);
            }
            Some((taken, e.rank, e.buffer))
        };
        let evicted = {
            let mut st = self.lock();
            if let Some((t, r, b)) = take_idle(&mut st) {
                drop(st);
                return self.finish_hit(t, r, b, exact);
            }
            if Self::needs_prior_trim(&st) {
                drop(st);
                self.poll_device(device);
                st = self.lock();
                if let Some((t, r, b)) = take_idle(&mut st) {
                    drop(st);
                    return self.finish_hit(t, r, b, exact);
                }
            }
            st.cycle_created = true;
            if Self::needs_prior_trim(&st) {
                let (max, prev) = (st.max_pooled_bytes, st.cycle - 1);
                let (dropped, still) =
                    st.lists
                        .trim_matching(max, self.tracker.completed_serial(), Some(prev));
                st.prior_cycle_count = still;
                dropped
            } else {
                Vec::new()
            }
        };
        self.drop_and_poll(device, evicted);
        self.created.fetch_add(1, Relaxed);
        let started = self
            .time_creates
            .load(Relaxed)
            .then(std::time::Instant::now);
        let raw =
            self.create_with_oom_retry(device, created, || self.create_buffer_raw(device, created));
        let buffer = Arc::new(raw);
        if let Some(started) = started {
            let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.create_nanos.fetch_add(nanos, Relaxed);
        }
        let rank = {
            let mut st = self.lock();
            let r = st.next_rank;
            st.next_rank = r.wrapping_add(1);
            r
        };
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

    /// Returns `buffer` (of `size` bytes, its own size) to the pool together
    /// with its creation `rank`.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn return_buffer_with_rank(&self, size: u64, rank: u64, buffer: Arc<Buffer>) {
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

    pub(crate) fn reset_cycle_created(&self) {
        self.lock().cycle_created = false;
    }

    pub(crate) fn trim(&self, mode: TrimMode) -> usize {
        let completed = self.tracker.completed_serial();
        let dropped = {
            let mut st = self.lock();
            let force_cap = matches!(mode, TrimMode::ToCap);
            let advance = match mode {
                TrimMode::Cycle | TrimMode::Wait => true,
                TrimMode::ToCap => false,
                TrimMode::Submit => {
                    st.submits_since_cycle = st.submits_since_cycle.saturating_add(1);
                    st.submits_since_cycle >= MAX_SUBMITS_WITHOUT_CYCLE
                }
            };
            if advance || force_cap {
                st.submits_since_cycle = 0;
            }
            let shape_changed = matches!(mode, TrimMode::Wait) && st.cycle_created;
            if advance {
                st.cycle = st.cycle.saturating_add(1);
                st.cycle_created = false;
                st.prior_cycle_count = st.lists.count(None);
            }
            let max = st.max_pooled_bytes;
            let dropped = if force_cap || st.explicit_cap || shape_changed {
                st.lists.trim_matching(max, completed, None).0
            } else if let Some(stale) = st.cycle.checked_sub(2) {
                st.lists.trim_matching(max, completed, Some(stale)).0
            } else {
                Vec::new()
            };
            if !dropped.is_empty() {
                st.prior_cycle_count = st
                    .cycle
                    .checked_sub(1)
                    .map_or(0, |p| st.lists.count(Some(p)));
            }
            dropped
        };
        self.let_go_dropped(&dropped, false);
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
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn take_matches_exact_size_lowest_rank_first() {
        let mut l = FreeLists::default();
        l.put(64, 1, 0, 2, "later");
        l.put(64, 2, 0, 0, "first");
        l.put(64, 3, 0, 1, "mid");
        l.put(128, 2, 0, 0, "c");
        assert_eq!(l.pooled_bytes, 320);
        assert_eq!(l.take(32), None, "no size classes");
        assert_eq!(l.take(64), Some((0, "first")));
        assert_eq!(l.take(64), Some((1, "mid")));
        assert_eq!(l.take(64), Some((2, "later")));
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
        let (out, _) = l.trim_matching(0, 1, None);
        assert_eq!(out, vec![(100, "old")]);
        assert_eq!(l.pooled_bytes, 150);
        let (out, _) = l.trim_matching(100, 3, None);
        assert_eq!(out, vec![(50, "mid")]);
        assert_eq!(l.pooled_bytes, 100);
        assert_eq!(l.trim_matching(100, 3, None).0, vec![]);
        assert_eq!(l.trim_matching(0, 3, None).0, vec![(100, "new")]);
        assert_eq!(l.pooled_bytes, 0);
        assert!(l.free.is_empty());
    }

    #[test]
    fn cycle_trim_keeps_active_cycle_and_tracks_remaining_prior_entries() {
        let mut l = FreeLists::default();
        l.put(1024, 1, 0, 0, "cycle0_done");
        l.put(1024, 2, 1, 1, "cycle1_active");
        let (out, still_prior) = l.trim_matching(0, 2, Some(0));
        assert_eq!(out, vec![(1024, "cycle0_done")]);
        assert_eq!(still_prior, 0);
        assert_eq!(l.pooled_bytes, 1024);
        assert_eq!(l.take(1024), Some((1, "cycle1_active")));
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
    #[ignore = "needs a GPU"]
    fn oom_recovery_reclaims_idle_buffers_waits_and_retries_once(
    ) -> Result<(), crate::tensor::ReadbackError> {
        let ctx = pollster::block_on(crate::WgpuContext::new());
        let engine = crate::ComputeEngine::new(&ctx);
        let six: Vec<_> = (0..6)
            .map(|_| {
                let t = crate::UnifiedTensor::empty(&ctx, &[8 << 20]);
                engine.gradient_scale(&ctx, &t, 1.0);
                t
            })
            .collect();
        drop(six);
        ctx.flush();
        let unsub = crate::UnifiedTensor::empty(&ctx, &[8 << 20]);
        engine.gradient_scale(&ctx, &unsub, 1.0);
        drop(unsub);
        let live = crate::UnifiedTensor::new(&ctx, &[2.0, 4.0], &[2]);
        engine.gradient_scale(&ctx, &live, 3.0);
        assert_eq!(
            (ctx.pool.pooled_bytes(), ctx.memory().recording_serial()),
            (6 * 33_554_432, 2)
        );
        ctx.pool.oom_limit.store(96 << 20, Relaxed);
        let (buf, _) = ctx.pool.get_with_rank(&ctx.device, 48 << 20);
        let extra = ctx.zeroed_buffer("OomExtra", 4 << 20);
        assert_eq!((buf.size(), extra.size()), (50_331_648, 4 << 20));
        assert_eq!(
            (
                ctx.pool.pooled_bytes(),
                ctx.memory().completed_serial(),
                ctx.memory().recording_serial(),
            ),
            (33_554_432, 1, 2)
        );
        drop((buf, extra));
        assert_eq!(pollster::block_on(live.to_vec(&ctx))?, vec![6.0, 12.0]);
        ctx.pool.oom_limit.store(16 << 20, Relaxed);
        let fail = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ctx.pool.get_with_rank(&ctx.device, 24 << 20)
        }));
        ctx.pool.oom_limit.store(0, Relaxed);
        assert!(fail.is_err());
        Ok(())
    }

    /// Puts `ctx` on a device of its GPU that refuses memory over `percent` of what the driver
    /// reports, as a full GPU does. `false` when that leaves it no memory at all.
    fn refuse_memory_over(ctx: &mut crate::WgpuContext, percent: u8) -> bool {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::VULKAN;
        desc.memory_budget_thresholds.for_resource_creation = Some(percent);
        let found = wgpu::Instance::new(desc).enumerate_adapters(wgpu::Backends::VULKAN);
        let name = ctx.adapter.get_info().name;
        let mut found = pollster::block_on(found).into_iter();
        let adapter = found.find(|a| a.get_info().name == name).expect("the GPU");
        let wanted = wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            // Small blocks, as in a context: a block kept empty still counts as used.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wanted)) else {
            return false;
        };
        (ctx.device, ctx.queue) = (Arc::new(device), Arc::new(queue));
        let pool = Arc::get_mut(&mut ctx.pool).expect("nobody else has the pool yet");
        pool.queue = Some(Arc::clone(&ctx.queue));
        pool.set_max_pooled_bytes(u64::MAX);
        // Software Vulkan goes by the free memory of the machine, which Linux counts once a second.
        pool.oom_rest.store(1500, Relaxed);
        true
    }

    /// Takes and touches memory in pieces of `size` bytes until the device refuses more.
    fn take_all(device: &Device, size: u64) -> Vec<Arc<Buffer>> {
        let ones = vec![1; size as usize];
        let mut taken = Vec::new();
        while taken.len() < 256 {
            let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buffer = device.create_buffer(&BufferDescriptor {
                label: None,
                size,
                // Written directly: a copy on its way would keep the memory for a while.
                usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            if pollster::block_on(scope.pop()).is_some() {
                break;
            }
            let mapped = buffer.get_mapped_range_mut(..);
            mapped.expect("mapped").slice(..).copy_from_slice(&ones);
            buffer.unmap();
            taken.push(Arc::new(buffer));
        }
        taken
    }

    /// An upload to a full GPU, where the device itself refuses the buffer. When the pool can
    /// give memory back, the upload arrives with the second try; when it cannot, the panic says
    /// that the memory is out, from which the command line makes its hint.
    #[test]
    #[ignore = "needs a GPU"]
    fn an_upload_that_the_gpu_refuses_is_tried_again_and_then_reported() {
        const PIECE: u64 = 16 << 20;
        let data: Vec<f32> = (0..PIECE as u32 / 2).map(|i| i as f32).collect();
        let (mut arrived, mut reported, mut percent) = (false, false, 1);
        // A driver may count what every program uses, which changes all the time. So each round
        // looks for its own limit, and a round in which nothing was refused shows nothing.
        for round in 0..400 {
            if arrived && reported {
                return;
            }
            let mut ctx = pollster::block_on(crate::WgpuContext::new());
            if ctx.adapter.get_info().backend != wgpu::Backend::Vulkan {
                eprintln!("skipped: only Vulkan can be told to refuse memory");
                return;
            }
            if !refuse_memory_over(&mut ctx, percent) {
                percent = percent % 100 + 1;
                continue;
            }
            let mut taken = take_all(&ctx.device, PIECE);
            if taken.len() < 24 {
                percent = percent % 100 + 1;
                continue;
            }
            if round % 2 == 0 {
                for buffer in taken.drain(..) {
                    ctx.pool.return_buffer_with_rank(PIECE, 0, buffer);
                }
                // They are idle once the work recorded before them is done.
                ctx.record(|_| ());
                ctx.flush();
            }
            let upload = || {
                let uploaded = crate::UnifiedTensor::new(&ctx, &data, &[data.len()]);
                let back = pollster::block_on(uploaded.to_vec(&ctx));
                assert!(back.expect("the upload") == data, "other bytes arrived");
            };
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(upload)) {
                Ok(()) => arrived |= taken.is_empty() && ctx.pool.pooled_bytes() == 0,
                Err(panic) => {
                    let message = panic.downcast_ref::<String>().cloned().unwrap_or_default();
                    assert!(message.contains("Out of Memory"), "{message}");
                    reported = true;
                }
            }
        }
        panic!("the device refused too little: arrived {arrived}, reported {reported}");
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
