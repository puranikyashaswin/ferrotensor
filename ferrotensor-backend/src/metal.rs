//! Metal buffers of our own behind wgpu ones: in the residency set of the
//! context (see [`crate::pin`]), or in memory that the host writes directly
//! (see [`crate::SlotMemory`]).

#![expect(
    unsafe_code,
    reason = "Metal buffers and their memory are reached only through wgpu's unsafe Metal interface and raw pointers"
)]

use crate::pin::{choose, PinOptions, PinnedBytes};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLCommandQueue, MTLDevice, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions,
};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use wgpu::hal::api::Metal;

/// The smallest buffer worth a place in the set.
const SMALLEST: u64 = 256 << 10;

/// New bytes after which a held set asks for its buffers again.
const STEP: u64 = 64 << 20;

/// Time between two requests while the set is held.
const REPEAT: Duration = Duration::from_millis(500);

type Raw = Retained<ProtocolObject<dyn MTLBuffer>>;
type Set = Retained<ProtocolObject<dyn MTLResidencySet>>;

/// A Metal buffer of `size` bytes and the wgpu buffer around it; `None` when
/// the device is not a Metal one or cannot make it.
///
/// wgpu takes the contents of a buffer it did not make as given and never
/// clears it, so the caller must fill all of it before anything reads it.
fn own_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
    storage: MTLResourceOptions,
) -> Option<(wgpu::Buffer, Raw)> {
    if size == 0 || !size.is_multiple_of(4) || size > device.limits().max_buffer_size {
        return None;
    }
    let length = usize::try_from(size).ok()?;
    // SAFETY: nothing here destroys the device or keeps it past the guard.
    let raw = unsafe { device.as_hal::<Metal>() }?
        .raw_device()
        .newBufferWithLength_options(length, storage)?;
    // SAFETY: `raw` is a buffer of `size` bytes.
    let hal = unsafe { wgpu::hal::metal::Device::buffer_from_raw(raw.clone(), size) };
    let descriptor = wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    };
    // SAFETY: the buffer was made on this device as `descriptor` says, is not
    // empty, and the callers here fill it before they give it away.
    let buffer = unsafe { device.create_buffer_from_hal::<Metal>(hal, &descriptor) };
    Some((buffer, raw))
}

/// The memory of a buffer that the host and the GPU share.
pub(crate) struct HostMemory {
    raw: Raw,
    len: usize,
    /// Start and end of the ranges given out now.
    taken: Mutex<Vec<(usize, usize)>>,
}

// SAFETY: a Metal buffer may be used and released from any thread, and its
// memory is only reached through ranges that do not overlap.
unsafe impl Send for HostMemory {}
// SAFETY: as above.
unsafe impl Sync for HostMemory {}

impl std::fmt::Debug for HostMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostMemory")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl HostMemory {
    /// A buffer of zeros whose memory the host can write; `None` on a GPU with
    /// memory of its own.
    pub(crate) fn buffer(
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Option<(wgpu::Buffer, Arc<Self>)> {
        // SAFETY: nothing here destroys the device or keeps it past the guard.
        let unified = unsafe { device.as_hal::<Metal>() }?
            .raw_device()
            .hasUnifiedMemory();
        if !unified {
            return None;
        }
        let storage = MTLResourceOptions::StorageModeShared;
        let (buffer, raw) = own_buffer(device, label, size, usage, storage)?;
        let len = raw.length();
        // Not a clear on the GPU: that would run after the first host writes.
        // SAFETY: the buffer is `len` bytes, and nobody else has it yet.
        unsafe { raw.contents().cast::<u8>().write_bytes(0, len) };
        let memory = Self {
            raw,
            len,
            taken: Mutex::default(),
        };
        Some((buffer, Arc::new(memory)))
    }

    /// Whether a range given out now overlaps the `len` bytes from `start` on.
    pub(crate) fn is_taken(&self, start: usize, len: usize) -> bool {
        let taken = self.taken.lock().unwrap_or_else(PoisonError::into_inner);
        taken
            .iter()
            .any(|&(s, e)| start < e && s < start.saturating_add(len))
    }

    /// `len` bytes from `start` on, unless they pass the end or overlap a
    /// range given out before that is still alive.
    pub(crate) fn range(self: &Arc<Self>, start: usize, len: usize) -> Option<HostRange> {
        let end = start.checked_add(len)?;
        if len == 0 || end > self.len {
            return None;
        }
        let mut taken = self.taken.lock().unwrap_or_else(PoisonError::into_inner);
        if taken.iter().any(|&(s, e)| start < e && s < end) {
            return None;
        }
        taken.push((start, end));
        drop(taken);
        Some(HostRange {
            memory: Arc::clone(self),
            start,
            len,
        })
    }
}

/// A part of the memory of a buffer, which nobody else on the host has.
#[derive(Debug)]
pub(crate) struct HostRange {
    memory: Arc<HostMemory>,
    start: usize,
    len: usize,
}

impl HostRange {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: the range lies in the buffer, which `memory` keeps alive and
        // which was filled when it was made. No other range alive overlaps it,
        // and `self` is borrowed for as long as the slice. The GPU does not
        // use these bytes meanwhile: whoever takes a range promises that.
        unsafe {
            let first = self.memory.raw.contents().cast::<u8>().add(self.start);
            std::slice::from_raw_parts_mut(first.as_ptr(), self.len)
        }
    }
}

impl Drop for HostRange {
    fn drop(&mut self) {
        let mut taken = self
            .memory
            .taken
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let own = (self.start, self.start + self.len);
        taken.retain(|&range| range != own);
    }
}

/// One buffer made here.
struct Pinned {
    raw: Raw,
    bytes: u64,
    weights: bool,
    /// Counts up over the buffers made.
    made: u64,
    in_set: bool,
}

impl Pinned {
    fn allocation(&self) -> &ProtocolObject<dyn MTLAllocation> {
        ProtocolObject::from_ref(&*self.raw)
    }
}

struct State {
    set: Set,
    buffers: HashMap<wgpu::Buffer, Pinned>,
    made: u64,
    /// Bytes made since the set was last brought up to date.
    fresh: u64,
    /// Whether the choice of buffers must be made again.
    stale: bool,
    /// Holds alive now.
    holds: usize,
    /// When the request ends, once no hold is left.
    until: Option<Instant>,
    /// Whether the request stands.
    requested: bool,
    /// Whether the log says already that not everything fits.
    told: bool,
    stop: bool,
}

// SAFETY: Metal objects may be used from any thread, one at a time for the
// set, which only the owner of the mutex around the state touches.
unsafe impl Send for State {}

impl State {
    /// Puts the buffers that fit below `limit` in the set, the others out.
    fn settle(&mut self, limit: u64) {
        if !std::mem::take(&mut self.stale) {
            return;
        }
        self.fresh = 0;
        let mut all: Vec<&mut Pinned> = self.buffers.values_mut().collect();
        all.sort_unstable_by_key(|b| b.made);
        let sizes: Vec<(bool, u64)> = all.iter().map(|b| (b.weights, b.bytes)).collect();
        let chosen = choose(&sizes, limit);
        for (buffer, &chosen) in all.iter_mut().zip(&chosen) {
            if chosen && !buffer.in_set {
                self.set.addAllocation(buffer.allocation());
            } else if !chosen && buffer.in_set {
                self.set.removeAllocation(buffer.allocation());
            }
            buffer.in_set = chosen;
        }
        self.set.commit();
        if !self.told && chosen.contains(&false) {
            self.told = true;
            let bytes = self.bytes();
            log::warn!(
                "{} of {} MB of GPU buffers stay in memory: the limit is {} MB, weights come first",
                bytes.pinned / 1_000_000,
                bytes.wanted / 1_000_000,
                limit / 1_000_000
            );
        }
    }

    fn request(&mut self) {
        self.set.requestResidency();
        self.requested = true;
    }

    fn end(&mut self) {
        self.set.endResidency();
        self.requested = false;
        self.until = None;
    }

    fn bytes(&self) -> PinnedBytes {
        let sum = |only_set: bool| {
            self.buffers
                .values()
                .filter(|b| b.in_set || !only_set)
                .map(|b| b.bytes)
                .sum()
        };
        PinnedBytes {
            pinned: sum(true),
            wanted: sum(false),
        }
    }
}

struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    options: PinOptions,
    /// Most bytes the set may hold.
    limit: u64,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The thread that repeats the request while it stands, and ends it.
    fn keep(&self) {
        let mut state = self.lock();
        while !state.stop {
            let now = Instant::now();
            let left = state.until.map(|t| t.saturating_duration_since(now));
            let wait = if state.holds > 0 || left.is_some_and(|l| !l.is_zero()) {
                autoreleasepool(|_| {
                    state.settle(self.limit);
                    state.request();
                });
                Some(left.map_or(REPEAT, |l| l.min(REPEAT)))
            } else {
                if state.requested {
                    autoreleasepool(|_| state.end());
                }
                None
            };
            state = match wait {
                Some(time) => {
                    let woken = self.wake.wait_timeout(state, time);
                    woken.unwrap_or_else(PoisonError::into_inner).0
                }
                None => {
                    let woken = self.wake.wait(state);
                    woken.unwrap_or_else(PoisonError::into_inner)
                }
            };
        }
    }
}

/// The large buffers of a context and the residency set that holds them.
pub(crate) struct Pins {
    shared: Arc<Shared>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    keeper: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for Pins {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pins")
            .field("limit", &self.shared.limit)
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

impl Pins {
    /// `None` when the system is older than residency sets, the GPU has its
    /// own memory, or the device is not a Metal one.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        options: PinOptions,
    ) -> Option<Self> {
        AnyClass::get(c"MTLResidencySetDescriptor")?;
        // SAFETY: nothing here destroys the device or keeps it past the guard.
        let hal = unsafe { device.as_hal::<Metal>() }?;
        let raw = hal.raw_device();
        if !raw.hasUnifiedMemory() {
            return None;
        }
        let limit = raw
            .recommendedMaxWorkingSetSize()
            .saturating_sub(options.reserve);
        let set = raw
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .map_err(|e| log::warn!("GPU buffers are not kept in memory: {e}"))
            .ok()?;
        drop(hal);
        // SAFETY: the queue is only told of a set, which it retains.
        unsafe { queue.as_hal::<Metal>() }?
            .as_raw()
            .addResidencySet(&set);
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                set,
                buffers: HashMap::new(),
                made: 0,
                fresh: 0,
                stale: false,
                holds: 0,
                until: None,
                requested: false,
                told: false,
                stop: false,
            }),
            wake: Condvar::new(),
            options,
            limit,
        });
        let theirs = Arc::clone(&shared);
        let keeper = std::thread::Builder::new()
            .name("ferrotensor-pin".to_string())
            .spawn(move || theirs.keep())
            .map_err(|e| log::warn!("GPU buffers are not kept in memory: {e}"))
            .ok();
        // Dropped without its thread, this takes the set off the queue.
        let pins = Self {
            shared,
            device: device.clone(),
            queue: queue.clone(),
            keeper,
        };
        pins.keeper.is_some().then_some(pins)
    }

    /// A buffer of zeros in the set, or `None` when it is too small or too
    /// large for that, or cannot be made.
    pub(crate) fn zeroed(
        &self,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Option<wgpu::Buffer> {
        // wgpu takes the contents of a buffer it did not make as given, so it
        // is cleared here, ahead of everything that can use it.
        self.make(label, size, usage, false, |buffer| {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.clear_buffer(buffer, 0, None);
            self.queue.submit([encoder.finish()]);
        })
    }

    /// A buffer of weights in the set with `contents`, zeros up to a whole
    /// word after them; `None` as for [`zeroed`](Self::zeroed).
    pub(crate) fn filled(
        &self,
        label: &str,
        contents: &[u8],
        usage: wgpu::BufferUsages,
    ) -> Option<wgpu::Buffer> {
        let size = crate::memory::wgpu_buffer_size(contents.len() as u64);
        self.make(label, size, usage, true, |buffer| {
            // wgpu copies these bytes before the next commands submitted.
            let whole = contents.len() / 4 * 4;
            self.queue.write_buffer(buffer, 0, &contents[..whole]);
            let rest = &contents[whole..];
            if !rest.is_empty() {
                let mut last = [0u8; 4];
                last[..rest.len()].copy_from_slice(rest);
                self.queue.write_buffer(buffer, whole as u64, &last);
            }
        })
    }

    /// Makes a private buffer that `fill` gives its contents, and adds it.
    fn make(
        &self,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
        weights: bool,
        fill: impl FnOnce(&wgpu::Buffer),
    ) -> Option<wgpu::Buffer> {
        if size < SMALLEST || !usage.contains(wgpu::BufferUsages::COPY_DST) {
            return None;
        }
        // The storage mode wgpu-hal gives a buffer that is never mapped.
        let storage = MTLResourceOptions::StorageModePrivate;
        let (buffer, raw) = own_buffer(&self.device, label, size, usage, storage)?;
        fill(&buffer);
        self.add(&buffer, raw, weights);
        Some(buffer)
    }

    /// Adds the buffer behind `memory`, which `buffer` shares.
    pub(crate) fn adopt(&self, buffer: &wgpu::Buffer, memory: &HostMemory) {
        if buffer.size() >= SMALLEST {
            self.add(buffer, memory.raw.clone(), false);
        }
    }

    fn add(&self, buffer: &wgpu::Buffer, raw: Raw, weights: bool) {
        let mut state = self.shared.lock();
        let bytes = raw.allocatedSize() as u64;
        state.made += 1;
        let pinned = Pinned {
            bytes,
            raw,
            weights,
            made: state.made,
            in_set: false,
        };
        state.buffers.insert(buffer.clone(), pinned);
        state.stale = true;
        state.fresh += bytes;
        if state.requested && state.fresh >= STEP {
            autoreleasepool(|_| {
                state.settle(self.shared.limit);
                state.request();
            });
        }
    }

    /// Lets go of `buffer`, whose last owner is about to drop it.
    pub(crate) fn forget(&self, buffer: &wgpu::Buffer) {
        if buffer.size() < SMALLEST {
            return;
        }
        let mut state = self.shared.lock();
        let Some(pinned) = state.buffers.remove(buffer) else {
            return;
        };
        if pinned.in_set {
            state.set.removeAllocation(pinned.allocation());
            state.set.commit();
        }
        // The room it leaves may be enough for another.
        state.stale = true;
    }

    /// Asks for the buffers now and until the matching [`finish`](Self::finish)
    /// and the idle time after it.
    pub(crate) fn begin(&self) {
        let mut state = self.shared.lock();
        state.holds += 1;
        state.until = None;
        autoreleasepool(|_| {
            state.settle(self.shared.limit);
            state.request();
        });
        drop(state);
        self.shared.wake.notify_all();
    }

    pub(crate) fn finish(&self) {
        let mut state = self.shared.lock();
        state.holds = state.holds.saturating_sub(1);
        if state.holds == 0 {
            state.until = Some(Instant::now() + self.shared.options.idle);
        }
        drop(state);
        self.shared.wake.notify_all();
    }

    pub(crate) fn bytes(&self) -> PinnedBytes {
        let mut state = self.shared.lock();
        if state.requested {
            autoreleasepool(|_| state.settle(self.shared.limit));
        }
        state.bytes()
    }
}

impl Drop for Pins {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.wake.notify_all();
        if let Some(keeper) = self.keeper.take() {
            if keeper.join().is_err() {
                log::warn!("the thread that keeps GPU buffers in memory panicked");
            }
        }
        let mut state = self.shared.lock();
        state.end();
        state.set.removeAllAllocations();
        state.set.commit();
        // SAFETY: the queue is only told to let go of the set.
        if let Some(queue) = unsafe { self.queue.as_hal::<Metal>() } {
            queue.as_raw().removeResidencySet(&state.set);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{DType, UnifiedTensor, WgpuContext};

    const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
        .union(wgpu::BufferUsages::COPY_DST)
        .union(wgpu::BufferUsages::COPY_SRC);
    const HALF_MB: u64 = 512 << 10;

    /// A context that pins, or `None` where the system cannot.
    fn context(options: PinOptions) -> Option<(WgpuContext, Arc<Pins>)> {
        let ctx = pollster::block_on(WgpuContext::new());
        if !ctx.pin_buffers(options) {
            eprintln!("SKIPPED: this system has no residency sets, or the environment says no");
            return None;
        }
        let pins = Arc::clone(ctx.pool.pins().get().unwrap());
        Some((ctx, pins))
    }

    /// Bytes in the committed set, as Metal counts them.
    fn in_set(pins: &Pins) -> u64 {
        pins.shared.lock().set.allocatedSize()
    }

    fn read(ctx: &WgpuContext, buffer: &wgpu::Buffer) -> Vec<u8> {
        let size = buffer.size();
        let host = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &host, 0, size);
        ctx.queue.submit([encoder.finish()]);
        host.slice(..)
            .map_async(wgpu::MapMode::Read, |r| assert!(r.is_ok()));
        ctx.synchronize();
        let view = host.slice(..).get_mapped_range().unwrap();
        view.to_vec()
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn pinned_buffers_hold_the_bytes_given_or_zeros() {
        let Some((ctx, pins)) = context(PinOptions::default()) else {
            return;
        };
        for extra in 0..4 {
            let len = SMALLEST as usize + extra;
            let bytes: Vec<u8> = (0..len).map(|i| (i * 7 % 251) as u8 + 1).collect();
            let buffer = pins.filled("Test", &bytes, USAGE).unwrap();
            let got = read(&ctx, &buffer);
            assert_eq!(got.len(), len.next_multiple_of(4));
            assert!(got[..len] == bytes[..], "{extra} bytes past a word");
            assert!(got[len..].iter().all(|&b| b == 0));
            pins.forget(&buffer);
        }
        // Memory that just held other bytes must come back as zeros.
        for _ in 0..8 {
            let dirty = pins.filled("Test", &[0xa5; 1 << 20], USAGE).unwrap();
            ctx.synchronize();
            pins.forget(&dirty);
            drop(dirty);
            ctx.synchronize();
            let clean = pins.zeroed("Test", 1 << 20, USAGE).unwrap();
            assert!(read(&ctx, &clean).iter().all(|&b| b == 0));
            pins.forget(&clean);
        }
        assert!(pins.zeroed("Test", SMALLEST - 4, USAGE).is_none(), "small");
        let largest = ctx.device.limits().max_buffer_size;
        assert!(pins.zeroed("Test", largest + 4, USAGE).is_none(), "large");
        assert_eq!(pins.bytes(), PinnedBytes::default());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn dropped_buffers_leave_the_set() {
        let Some((ctx, pins)) = context(PinOptions::default()) else {
            return;
        };
        let hold = ctx.hold_pins();
        let words = 1 << 18;
        let weights = UnifiedTensor::new(&ctx, &vec![1.0; words], &[words]);
        let slots = UnifiedTensor::empty_unpooled(&ctx, &[words], DType::FP32);
        let pooled = UnifiedTensor::empty(&ctx, &[words]);
        let view = weights.reshaped(&[2, words / 2]);
        let all = ctx.pinned_bytes();
        assert_eq!(all.pinned, 3 << 20);
        assert_eq!(all.wanted, all.pinned);
        assert_eq!(in_set(&pins), 3 << 20);
        drop(weights);
        assert_eq!(in_set(&pins), 3 << 20, "a view still holds the buffer");
        drop(view);
        assert_eq!(in_set(&pins), 2 << 20);
        drop(slots);
        drop(pooled);
        assert_eq!(in_set(&pins), 1 << 20, "the pool keeps its buffer");
        ctx.pool.clear();
        assert_eq!(in_set(&pins), 0);
        assert_eq!(ctx.pinned_bytes(), PinnedBytes::default());
        drop(hold);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn weights_go_first_when_not_everything_fits() {
        let all = PinOptions {
            reserve: 0,
            ..PinOptions::default()
        };
        let Some((_ctx, pins)) = context(all) else {
            return;
        };
        let reserve = pins.shared.limit - 5 * HALF_MB / 2;
        let Some((ctx, pins)) = context(PinOptions { reserve, ..all }) else {
            return;
        };
        let _hold = ctx.hold_pins();
        let words = HALF_MB as usize / 4;
        let _slots = UnifiedTensor::empty_unpooled(&ctx, &[words], DType::FP32);
        let mut weights: Vec<UnifiedTensor> = (0..3)
            .map(|_| UnifiedTensor::new(&ctx, &vec![1.0; words], &[words]))
            .collect();
        let part = |pins: &Pins| {
            let state = pins.shared.lock();
            let count = |w: bool| {
                let same = state.buffers.values().filter(|b| b.weights == w);
                same.filter(|b| b.in_set).count()
            };
            (count(true), count(false))
        };
        let expected = |pinned: u64, wanted: u64| PinnedBytes {
            pinned: pinned * HALF_MB,
            wanted: wanted * HALF_MB,
        };
        assert_eq!(ctx.pinned_bytes(), expected(2, 4), "two weights of three");
        assert_eq!(part(&pins), (2, 0));
        weights.truncate(1);
        assert_eq!(ctx.pinned_bytes(), expected(2, 2), "now the slots fit too");
        assert_eq!(part(&pins), (1, 1));
        assert_eq!(in_set(&pins), 2 * HALF_MB);
    }
}
