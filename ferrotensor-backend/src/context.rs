//! GPU device setup.

use crate::clock_hold::{hold_from_env_value, ClockHold, CLOCK_HOLD_ENV};
use crate::device_profile::DeviceProfile;
use crate::kernel_timing::{
    KernelLabel, KernelTimer, KernelTimes, KernelTiming, KernelTimingMode, PendingTimes,
};
use crate::machine::SubmissionCadence;
use crate::metal::{HostMemory, Pins};
use crate::pin::{pin_from_env_value, PinHold, PinOptions, PinnedBytes, PIN_ENV};
use crate::pool::BufferPool;
use crate::profile::{GpuCounterSnapshot, GpuCounters};
use crate::shader_checks::ShaderChecks;
use crate::slot_memory::Lent;
use crate::tensor::ReadbackError;
use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;
use wgpu::{
    Adapter, BindGroup, BufferUsages, CommandEncoder, ComputePipeline, Device, Instance, Queue,
};

/// How the buffer of a tensor may be used.
const TENSOR_USAGE: BufferUsages = BufferUsages::STORAGE
    .union(BufferUsages::COPY_DST)
    .union(BufferUsages::COPY_SRC);

/// Recorded GPU work is submitted once this many ops are pending, so the GPU
/// starts on long sequences without waiting for a sync point.
pub const MAX_PENDING_OPS: u32 = 128;

/// Queued dispatches are encoded into a pass once this many are waiting. On
/// an A10G (20 Nov 2026) a step of SmolLM2-135M ran faster the longer the
/// pass, up to this many, which is the pending-ops cap: each pass costs host
/// time in the driver, and a longer pass gave 1.7B no GPU slowdown.
const MAX_PASS_DISPATCHES: usize = 128;

/// Environment variable that replaces `MAX_PENDING_OPS` when the context is
/// created (a positive integer), to tune submission on a given GPU.
pub const PENDING_OPS_ENV: &str = "FERROTENSOR_PENDING_OPS";

/// Environment variable that, set to `1`, opts in to adaptive queue submission
/// cadence when [`PENDING_OPS_ENV`] is unset.
pub const ADAPTIVE_CADENCE_ENV: &str = "FERROTENSOR_ADAPTIVE_CADENCE";

/// Environment variable that replaces `MAX_PASS_DISPATCHES` when the context
/// is created (a positive integer).
pub const PASS_DISPATCHES_ENV: &str = "FERROTENSOR_PASS_DISPATCHES";

/// Environment variable that, set to `1` when the context is created, passes
/// kernel parameters in uniform buffers even on a device with immediates (see
/// [`WgpuContext::uses_immediates`]).
pub const UNIFORM_PARAMS_ENV: &str = "FERROTENSOR_UNIFORM_PARAMS";

/// How long a wait for the GPU may last before it fails with
/// [`ReadbackError::Stalled`], unless [`GPU_TIMEOUT_ENV`] says otherwise. A
/// healthy wait ends far sooner; the limit exists so that a GPU that never
/// reports its work done ends the run with a message instead of a silent
/// spin at full CPU.
const DEFAULT_GPU_TIMEOUT: Duration = Duration::from_secs(600);

/// Environment variable that sets, in whole seconds, how long a wait for the
/// GPU may last when the context is created: `0` waits without a limit, an
/// unset, empty or invalid value keeps the default of 600 s.
pub const GPU_TIMEOUT_ENV: &str = "FERROTENSOR_GPU_TIMEOUT_SECS";

/// The wait limit [`GPU_TIMEOUT_ENV`] asks for, from its `value`; `None` is
/// no limit.
fn gpu_timeout_from_env_value(value: Option<&str>) -> Option<Duration> {
    let Some(text) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Some(DEFAULT_GPU_TIMEOUT);
    };
    match text.parse::<u64>() {
        Ok(0) => None,
        Ok(secs) => Some(Duration::from_secs(secs)),
        Err(_) => {
            log::warn!(
                "{GPU_TIMEOUT_ENV}={text}: not a whole number of seconds; using {} s",
                DEFAULT_GPU_TIMEOUT.as_secs()
            );
            Some(DEFAULT_GPU_TIMEOUT)
        }
    }
}

/// Set once any wait for the GPU in this process has run past its limit.
static ANY_GPU_STALLED: AtomicBool = AtomicBool::new(false);

/// Whether a wait for the GPU in this process has run past its limit
/// ([`GPU_TIMEOUT_ENV`]). Code that catches a panic from a readback can use
/// it to tell a stalled GPU from another failure.
pub fn gpu_stalled() -> bool {
    ANY_GPU_STALLED.load(Ordering::Acquire)
}

/// Records that a wait for the GPU ran past its limit, as a real stall does.
/// Exists so that callers can test what they do after a stall without a
/// hung GPU.
#[doc(hidden)]
pub fn record_gpu_stall() {
    ANY_GPU_STALLED.store(true, Ordering::Release);
}

/// Calls `poll` until `done` returns true, pausing between calls, and gives
/// up with [`ReadbackError::Stalled`] once `timeout` has passed.
///
/// A wait that gives up sets `stalled`, and every later wait with the same
/// flag fails at once with a `waited` of zero, so that a run which goes on
/// after the first stall does not wait out the limit again each time. It
/// also sets the process-wide flag behind [`gpu_stalled`].
///
/// # Errors
/// What `poll` returns, or [`ReadbackError::Stalled`] on expiry or after an
/// earlier expiry.
fn wait_until(
    timeout: Option<Duration>,
    stalled: &AtomicBool,
    mut poll: impl FnMut() -> Result<(), ReadbackError>,
    done: impl Fn() -> bool,
) -> Result<(), ReadbackError> {
    if stalled.load(Ordering::Acquire) {
        return Err(ReadbackError::Stalled {
            waited: Duration::ZERO,
        });
    }
    let start = Instant::now();
    let mut polls = 0u32;
    loop {
        poll()?;
        if done() {
            return Ok(());
        }
        let waited = start.elapsed();
        if timeout.is_some_and(|limit| waited >= limit) {
            stalled.store(true, Ordering::Release);
            record_gpu_stall();
            return Err(ReadbackError::Stalled { waited });
        }
        if polls < 100 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
        polls = polls.saturating_add(1);
    }
}

/// A positive integer limit from an environment variable's `value`, or
/// `default` when it is unset, zero or not a number.
fn limit_from_env_value<T>(value: Option<&str>, default: T) -> T
where
    T: std::str::FromStr + PartialEq + From<u8>,
{
    match value.map(|v| v.trim().parse::<T>()) {
        Some(Ok(n)) if n != T::from(0) => n,
        _ => default,
    }
}

/// Returns whether an environment variable's `value` specifies a valid
/// positive `u32` override (distinct from unset or invalid values).
fn positive_env_override(value: Option<&str>) -> Option<u32> {
    value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
}

/// Process-local counter tagging distinct adapter pairs opened by
/// [`WgpuContext::try_open_pair`].
static NEXT_PAIR_ID: AtomicU64 = AtomicU64::new(1);

/// Lightweight metadata extracted from [`wgpu::AdapterInfo`] for deterministic
/// peer ordering and PCI bus deduplication.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PeerKey {
    backend: wgpu::Backend,
    device_type: wgpu::DeviceType,
    vendor: u32,
    device: u32,
    name: String,
    device_pci_bus_id: String,
}

impl PeerKey {
    fn from_info(info: &wgpu::AdapterInfo) -> Self {
        Self {
            backend: info.backend,
            device_type: info.device_type,
            vendor: info.vendor,
            device: info.device,
            name: info.name.clone(),
            device_pci_bus_id: info.device_pci_bus_id.clone(),
        }
    }
}

/// Device-class priority for peer adapter selection: discrete hardware GPUs
/// first, then integrated, virtual, other, and software rasterisers last.
const fn device_type_priority(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    }
}

/// Filters, stable-sorts, and PCI-deduplicates enumerated peer adapters.
///
/// - Drops `Cpu` adapters whenever `!allow_software` or `primary` itself is a
///   hardware GPU (so a hardware GPU is never paired with a CPU rasteriser).
/// - Stable-sorts by device class priority (`DiscreteGpu` < `IntegratedGpu` <
///   `VirtualGpu` < `Other` < `Cpu`), placing `primary` first within its class.
/// - Deduplicates by `(backend, device_pci_bus_id)` when `device_pci_bus_id`
///   is non-empty so duplicate Vulkan ICD entries do not expose the same card
///   twice.
fn order_peer_indices(peers: &[PeerKey], primary: &PeerKey, allow_software: bool) -> Vec<usize> {
    let keep_cpu = allow_software && primary.device_type == wgpu::DeviceType::Cpu;
    let mut indices: Vec<usize> = peers
        .iter()
        .enumerate()
        .filter(|(_, p)| keep_cpu || p.device_type != wgpu::DeviceType::Cpu)
        .map(|(i, _)| i)
        .collect();

    indices.sort_by_key(|&i| {
        let p = &peers[i];
        (device_type_priority(p.device_type), u8::from(p != primary))
    });

    let mut seen_pci: HashSet<(wgpu::Backend, &str)> = HashSet::new();
    indices.retain(|&i| {
        let p = &peers[i];
        let pci = p.device_pci_bus_id.trim();
        if pci.is_empty() {
            true
        } else {
            seen_pci.insert((p.backend, pci))
        }
    });
    indices
}

/// Returns true when `a` and `b` represent two distinct physical/enumerated
/// adapters rather than two logical contexts opened on the same device.
#[must_use]
pub(crate) fn are_distinct_devices(a: &WgpuContext, b: &WgpuContext) -> bool {
    if std::ptr::eq(a, b) {
        return false;
    }
    let ia = a.adapter.get_info();
    let ib = b.adapter.get_info();
    let pci_a = ia.device_pci_bus_id.trim();
    let pci_b = ib.device_pci_bus_id.trim();
    if !pci_a.is_empty() && !pci_b.is_empty() {
        return pci_a != pci_b || ia.backend != ib.backend;
    }
    if ia.backend != ib.backend
        || ia.vendor != ib.vendor
        || ia.device != ib.device
        || ia.name != ib.name
    {
        return true;
    }
    match (a.peer_identity, b.peer_identity) {
        (Some((pa, ra)), Some((pb, rb))) => pa == pb && ra != rb,
        _ => false,
    }
}

/// Pure cadence controller helper shared by [`WgpuContext`] and unit tests.
struct CadenceControl {
    max_pending_ops: Arc<AtomicU32>,
    pinned_by_env: bool,
    enabled: AtomicBool,
    in_flight_submits: Arc<AtomicU32>,
    cadence: Arc<Mutex<Option<SubmissionCadence>>>,
}

impl CadenceControl {
    fn new(env_value: Option<&str>) -> Self {
        let env_override = positive_env_override(env_value);
        let initial = env_override.unwrap_or(MAX_PENDING_OPS);
        Self {
            max_pending_ops: Arc::new(AtomicU32::new(initial)),
            pinned_by_env: env_override.is_some(),
            enabled: AtomicBool::new(false),
            in_flight_submits: Arc::new(AtomicU32::new(0)),
            cadence: Arc::new(Mutex::new(None)),
        }
    }

    fn enable(&self) -> bool {
        if self.pinned_by_env {
            return false;
        }
        let mut guard = self.cadence.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none() {
            let c = SubmissionCadence::with_max(MAX_PENDING_OPS);
            self.max_pending_ops
                .store(c.ops_per_submit(), Ordering::Release);
            *guard = Some(c);
            self.enabled.store(true, Ordering::Release);
        }
        true
    }

    fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    fn current_limit(&self) -> u32 {
        self.max_pending_ops.load(Ordering::Acquire)
    }

    fn observe_flush(&self, elapsed: Duration) -> u32 {
        self.observe_flush_with_backlog(elapsed, 1)
    }

    fn observe_flush_with_backlog(&self, elapsed: Duration, in_flight_at_submit: u32) -> u32 {
        if !self.is_enabled() {
            return self.current_limit();
        }
        if in_flight_at_submit > 1 && elapsed > crate::machine::SLOW_SUBMIT_THRESHOLD {
            return self.current_limit();
        }
        let mut guard = self.cadence.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(c) = guard.as_mut() {
            let next = c.observe_flush(elapsed);
            self.max_pending_ops.store(next, Ordering::Release);
            next
        } else {
            self.current_limit()
        }
    }
}

impl fmt::Debug for CadenceControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CadenceControl")
            .field("max_pending_ops", &self.current_limit())
            .field("pinned_by_env", &self.pinned_by_env)
            .field("enabled", &self.is_enabled())
            .finish()
    }
}

/// Uploaded bytes after which [`WgpuContext::note_upload`] waits for the
/// staging copies to finish so wgpu can free them.
pub const UPLOAD_RELEASE_BYTES: u64 = 256 << 20;

/// A GPU device, its queue and a buffer pool shared by tensors.
///
/// Kernel dispatches and copies from [`ComputeEngine`](crate::ComputeEngine)
/// are recorded into one pending command encoder and submitted together:
/// up to 8 consecutive dispatches share one compute pass, which a copy or a
/// submission also ends. They are submitted every 128 ops, and whenever a result is read
/// ([`UnifiedTensor::to_vec`](crate::UnifiedTensor::to_vec)) or a buffer is
/// written ([`UnifiedTensor::write_data`](crate::UnifiedTensor::write_data)).
/// Call [`flush`](Self::flush) before submitting work of your own on
/// `queue`, so it runs after the recorded ops, and
/// [`synchronize`](Self::synchronize) to wait for the GPU.
///
/// After each submission, and whenever it waits for the GPU, the context
/// drops pooled buffers above the pool's cap that the GPU has finished with
/// and polls the device without blocking, so wgpu destroys them at once (see
/// [`BufferPool`] on overflow).
///
/// Uploads (creating a tensor from host data, or writing one) go through a
/// host-side staging buffer that wgpu frees only after a later submission
/// completes. The context counts uploaded bytes and, every
/// [`UPLOAD_RELEASE_BYTES`], submits and waits so those buffers are freed;
/// without that, loading a model would hold a staging copy of every weight.
#[derive(Debug)]
pub struct WgpuContext {
    /// The wgpu instance the adapter came from.
    pub instance: Instance,
    /// The physical GPU.
    pub adapter: Adapter,
    /// Logical device; requested with the adapter's full limits.
    pub device: Arc<Device>,
    /// Queue that every kernel dispatch is submitted to.
    pub queue: Arc<Queue>,
    /// Pool that [`UnifiedTensor::empty`](crate::UnifiedTensor::empty) draws from.
    pub pool: Arc<BufferPool>,
    pending: Mutex<Pending>,
    /// Staging buffers for [`upload_staged`](Self::upload_staged).
    pub(crate) staging: Mutex<crate::staging::Staging>,
    /// Bytes uploaded since staging buffers were last released.
    staged: AtomicU64,
    pub(crate) counters: GpuCounters,
    /// Whether kernel parameters go through immediates.
    immediates: bool,
    /// Immutable hardware capabilities and routing policy of this adapter.
    profile: DeviceProfile,
    /// Timestamp queries, with [`KernelTiming::On`] on an adapter that has them.
    timer: Option<KernelTimer>,
    /// Dynamic or env-pinned pending-op threshold before queue submission.
    cadence: CadenceControl,
    /// Dispatches per compute pass, from [`PASS_DISPATCHES_ENV`].
    max_pass_dispatches: usize,
    /// Distinct pair `(pair_id, rank)` assigned by [`try_open_pair`](Self::try_open_pair)
    /// when two distinct enumerated adapters were opened.
    peer_identity: Option<(u64, u8)>,
    /// Runtime checks for the built-in kernels, from
    /// [`SHADER_CHECKS_ENV`](crate::SHADER_CHECKS_ENV).
    shader_checks: ShaderChecks,
    /// Longest wait for the GPU, from [`GPU_TIMEOUT_ENV`]; `None` is no limit.
    gpu_timeout: Option<Duration>,
    /// Set when a wait on this context ran past `gpu_timeout`; see [`wait_until`].
    gpu_stalled: AtomicBool,
    /// The spin on a second device that keeps the GPU's clock up between
    /// submissions, from [`CLOCK_HOLD_ENV`] or
    /// [`hold_gpu_clock`](Self::hold_gpu_clock).
    clock_hold: OnceLock<ClockHold>,
}

/// Recorded work not yet submitted: the encoder, and the dispatches not yet
/// encoded into it.
#[derive(Default)]
struct Pending {
    encoder: Option<CommandEncoder>,
    dispatches: Vec<Dispatch>,
    ops: u32,
    times: PendingTimes,
    /// While a [`HeldWork`] lives: nothing is submitted.
    held: bool,
    /// The copies that the submission of the held work carries in front of it.
    ahead: Option<CommandEncoder>,
    /// Held work that is ready for the queue, oldest first.
    sealed: Vec<wgpu::CommandBuffer>,
    /// The memory that the host still fills and the held work reads.
    filling: Vec<Lent>,
}

/// Keeps the work recorded since [`WgpuContext::hold`] from the GPU until it is
/// dropped; the next submission after that carries it.
///
/// The drop waits until every [`SlotMemory`](crate::SlotMemory) is dropped
/// whose slot the held work reads. So the thread that drops it may own none of
/// those.
#[must_use = "the work is held until this is dropped"]
pub struct HeldWork<'a> {
    ctx: &'a WgpuContext,
}

impl Drop for HeldWork<'_> {
    fn drop(&mut self) {
        loop {
            let mut pending = self
                .ctx
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            pending.filling.retain(Lent::is_alive);
            if pending.filling.is_empty() {
                pending.held = false;
                return;
            }
            drop(pending);
            // Whoever fills it is a read away from done, and a caller that
            // knows of the reads has waited for them.
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

impl std::fmt::Debug for Pending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pending")
            .field("ops", &self.ops)
            .field("dispatches", &self.dispatches.len())
            .finish()
    }
}

/// Kernel parameter bytes carried by a dispatch when immediates are active.
///
/// Every kernel's parameters fit within `IMMEDIATE_BYTES` (80 bytes), so the
/// common path copies on the stack with no heap allocation.
#[derive(Clone)]
pub(crate) enum ImmediateData {
    Inline {
        bytes: [u8; crate::engine::IMMEDIATE_BYTES as usize],
        len: u8,
    },
    Heap(Vec<u8>),
}

impl ImmediateData {
    pub(crate) fn from_slice(src: &[u8]) -> Self {
        if src.len() <= crate::engine::IMMEDIATE_BYTES as usize {
            let mut bytes = [0u8; crate::engine::IMMEDIATE_BYTES as usize];
            bytes[..src.len()].copy_from_slice(src);
            Self::Inline {
                bytes,
                len: src.len() as u8,
            }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { bytes, len } => &bytes[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// One kernel dispatch waiting to be encoded.
pub(crate) struct Dispatch {
    pub(crate) pipeline: Arc<ComputePipeline>,
    pub(crate) bind_group: BindGroup,
    pub(crate) groups: (u32, u32, u32),
    pub(crate) label: KernelLabel,
    /// The autotuner's sample this dispatch is part of: its GPU time is
    /// read back for the tuner (see `engine::coop::autotune`).
    pub(crate) tune: Option<u64>,
    /// The kernel's parameters, when they go through immediates.
    pub(crate) immediates: Option<ImmediateData>,
}

impl Dispatch {
    /// Binds this dispatch's buffers and parameters in `pass`, whose pipeline
    /// is already set, and dispatches it.
    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.bind_group, &[]);
        if let Some(bytes) = &self.immediates {
            pass.set_immediates(0, bytes.as_slice());
        }
        let (x, y, z) = self.groups;
        pass.dispatch_workgroups(x, y, z);
    }
}

/// Starts the clock hold of `cell`, or logs why there is none.
async fn start_clock_hold(cell: &OnceLock<ClockHold>, adapter: &wgpu::Adapter) {
    match ClockHold::start(adapter).await {
        Ok(hold) => {
            if cell.set(hold).is_err() {
                log::debug!("another thread started the GPU clock hold first");
            }
        }
        Err(e) => log::warn!("the GPU clock hold is off: {e}"),
    }
}

/// Why [`WgpuContext::try_new_with_options`] could not open a GPU.
#[derive(Debug)]
#[non_exhaustive]
pub enum ContextError {
    /// wgpu found no adapter on the backends it was allowed to try.
    NoAdapter {
        /// The backends that were tried (see [`crate::adapters::backends`]).
        backends: wgpu::Backends,
        /// Whether only the software fallback adapter was asked for.
        force_fallback_adapter: bool,
    },
    /// The adapter was found but refused to create a device.
    DeviceRefused {
        /// Adapter name reported by the driver.
        adapter: String,
        /// The error wgpu returned.
        source: wgpu::RequestDeviceError,
    },
}

impl fmt::Display for ContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter {
                backends,
                force_fallback_adapter,
            } => {
                let names: Vec<String> = backends
                    .iter_names()
                    .map(|(name, _)| name.to_lowercase())
                    .collect();
                let kind = if *force_fallback_adapter {
                    "software fallback"
                } else {
                    "GPU"
                };
                write!(
                    f,
                    "no {kind} adapter found for backends {}; check the GPU drivers, \
                     or set WGPU_BACKEND to one of vulkan, metal, dx12, gl",
                    names.join(", ")
                )
            }
            Self::DeviceRefused { adapter, source } => {
                write!(
                    f,
                    "GPU adapter {adapter} refused to create a device: {source}"
                )
            }
        }
    }
}

impl std::error::Error for ContextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NoAdapter { .. } => None,
            Self::DeviceRefused { source, .. } => Some(source),
        }
    }
}

impl WgpuContext {
    /// Opens the high-performance adapter.
    ///
    /// # Panics
    /// Panics with the [`ContextError`] message if no adapter or device is
    /// available; [`try_new`](Self::try_new) returns it instead.
    pub async fn new() -> Self {
        Self::new_with_options(wgpu::PowerPreference::HighPerformance, false).await
    }

    /// Opens an adapter like [`try_new_with_options`](Self::try_new_with_options).
    ///
    /// # Panics
    /// Panics with the [`ContextError`] message if no adapter or device is
    /// available.
    #[expect(
        clippy::panic,
        reason = "documented panic; try_new_with_options is the fallible constructor"
    )]
    pub async fn new_with_options(
        power_preference: wgpu::PowerPreference,
        force_fallback_adapter: bool,
    ) -> Self {
        Self::try_new_with_options(power_preference, force_fallback_adapter)
            .await
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Opens the high-performance adapter.
    ///
    /// # Errors
    /// See [`try_new_with_options`](Self::try_new_with_options).
    pub async fn try_new() -> Result<Self, ContextError> {
        Self::try_new_with_options(wgpu::PowerPreference::HighPerformance, false).await
    }

    /// Opens an adapter with the given power preference, optionally forcing
    /// the software fallback adapter. The `WGPU_BACKEND` environment variable
    /// (e.g. `vulkan`) restricts which backends are tried, and
    /// `WGPU_DX12_COMPILER` (`dxc` or `fxc`) picks the DX12 shader compiler.
    ///
    /// # Errors
    /// [`ContextError::NoAdapter`] if wgpu finds no adapter, and
    /// [`ContextError::DeviceRefused`] if the adapter will not create a device.
    pub async fn try_new_with_options(
        power_preference: wgpu::PowerPreference,
        force_fallback_adapter: bool,
    ) -> Result<Self, ContextError> {
        Self::try_new_with_timing(power_preference, force_fallback_adapter, KernelTiming::Off).await
    }

    /// Opens an adapter like [`try_new_with_options`](Self::try_new_with_options);
    /// with [`KernelTiming::On`] it also asks for timestamp queries, when the
    /// adapter has them, and times every kernel (see
    /// [`kernel_times`](Self::kernel_times)).
    ///
    /// # Errors
    /// As [`try_new_with_options`](Self::try_new_with_options).
    pub async fn try_new_with_timing(
        power_preference: wgpu::PowerPreference,
        force_fallback_adapter: bool,
        timing: KernelTiming,
    ) -> Result<Self, ContextError> {
        let backends = crate::adapters::backends();
        let instance = crate::adapters::instance(backends);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference,
                force_fallback_adapter,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| ContextError::NoAdapter {
                backends,
                force_fallback_adapter,
            })?;
        Self::try_from_adapter(instance, adapter, timing).await
    }

    /// Opens two independent GPU contexts for multi-card benchmarks and exchange
    /// probes. When at least two distinct hardware adapters are present, opens
    /// the first two physical adapters; otherwise opens two independent logical
    /// devices on the selected adapter (including software fallback adapters
    /// when `allow_software` is true).
    ///
    /// # Errors
    /// [`ContextError::NoAdapter`] if no suitable adapter exists, or
    /// [`ContextError::DeviceRefused`] if device creation fails.
    pub async fn try_open_pair(
        allow_software: bool,
        timing: KernelTiming,
    ) -> Result<(Arc<Self>, Arc<Self>), ContextError> {
        let backends = crate::adapters::backends();
        let probe_instance = crate::adapters::instance(backends);
        let primary = probe_instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| ContextError::NoAdapter {
                backends,
                force_fallback_adapter: false,
            })?;
        let primary_info = primary.get_info();
        if !allow_software && primary_info.device_type == wgpu::DeviceType::Cpu {
            return Err(ContextError::NoAdapter {
                backends,
                force_fallback_adapter: false,
            });
        }
        // Restrict peer enumeration to the primary adapter's backend so a
        // single GPU exposed on both Vulkan and OpenGL is not paired with its
        // own OpenGL wrapper.
        let same_backend = wgpu::Backends::from(primary_info.backend);
        let enum_instance = crate::adapters::instance(same_backend);
        let peers = enum_instance.enumerate_adapters(same_backend).await;
        let primary_key = PeerKey::from_info(&primary_info);
        let peer_keys: Vec<PeerKey> = peers
            .iter()
            .map(|a| PeerKey::from_info(&a.get_info()))
            .collect();
        let ordered = order_peer_indices(&peer_keys, &primary_key, allow_software);
        if ordered.len() >= 2 {
            let mut slots: Vec<Option<Adapter>> = peers.into_iter().map(Some).collect();
            let first = slots.get_mut(ordered[0]).and_then(Option::take);
            let second = slots.get_mut(ordered[1]).and_then(Option::take);
            if let (Some(a0), Some(a1)) = (first, second) {
                let mut ctx_a = Self::try_from_adapter(enum_instance.clone(), a0, timing).await?;
                let mut ctx_b = Self::try_from_adapter(enum_instance.clone(), a1, timing).await?;
                let pair_id = NEXT_PAIR_ID.fetch_add(1, Ordering::Relaxed);
                ctx_a.peer_identity = Some((pair_id, 0));
                ctx_b.peer_identity = Some((pair_id, 1));
                return Ok((Arc::new(ctx_a), Arc::new(ctx_b)));
            }
        }
        let ctx_a = Self::try_from_adapter(probe_instance, primary, timing).await?;
        let second_instance = crate::adapters::instance(same_backend);
        let secondary = second_instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| ContextError::NoAdapter {
                backends: same_backend,
                force_fallback_adapter: false,
            })?;
        let ctx_b = Self::try_from_adapter(second_instance, secondary, timing).await?;
        Ok((Arc::new(ctx_a), Arc::new(ctx_b)))
    }

    /// Opens a logical device and context on an already-enumerated `adapter`.
    ///
    /// # Errors
    /// [`ContextError::DeviceRefused`] if the adapter will not create a device.
    pub async fn try_from_adapter(
        instance: Instance,
        adapter: Adapter,
        timing: KernelTiming,
    ) -> Result<Self, ContextError> {
        // The autotuner times the dispatches it tags, so it needs timestamps
        // even when kernel timing is off.
        let tuning = crate::engine::autotune_requested(crate::adapters::coop_requested(&adapter));
        let timing_mode = match timing {
            KernelTiming::Off if !tuning => None,
            KernelTiming::Off | KernelTiming::On => {
                KernelTimingMode::for_features(adapter.features())
            }
        };
        let required_features = timing_mode
            .map_or(wgpu::Features::empty(), KernelTimingMode::features)
            | crate::adapters::optional_features(&adapter);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Ferrotensor Device"),
                required_features,
                // Use what the hardware supports rather than the WebGPU
                // defaults (e.g. 8 storage buffers per stage, 128 MiB
                // bindings), which are too small for model weights.
                required_limits: adapter.limits(),
                experimental_features: crate::adapters::experimental_features(required_features),
                ..Default::default()
            })
            .await
            .map_err(|source| ContextError::DeviceRefused {
                adapter: adapter.get_info().name,
                source,
            })?;
        let pool = Arc::new(BufferPool::new(TENSOR_USAGE));
        pool.set_overflow(crate::pool::pool_overflow_from_env_value(
            std::env::var(crate::pool::POOL_OVERFLOW_ENV)
                .ok()
                .as_deref(),
        ));
        let env = |name: &str| std::env::var(name).ok();
        let pending_env = env(PENDING_OPS_ENV);
        let cadence = CadenceControl::new(pending_env.as_deref());
        let max_pending_ops = cadence.current_limit();
        let max_pass_dispatches =
            limit_from_env_value(env(PASS_DISPATCHES_ENV).as_deref(), MAX_PASS_DISPATCHES);
        let timer = timing_mode.map(|mode| {
            KernelTimer::new(mode, &queue, max_pending_ops, timing == KernelTiming::On)
        });
        let immediates = device.features().contains(wgpu::Features::IMMEDIATES)
            && device.limits().max_immediate_size >= crate::engine::IMMEDIATE_BYTES
            && !env(UNIFORM_PARAMS_ENV).is_some_and(|v| v.trim() == "1");
        let profile = DeviceProfile::from_adapter_and_device(&adapter, &device, immediates);
        let clock_hold = OnceLock::new();
        if hold_from_env_value(env(CLOCK_HOLD_ENV).as_deref()) == Some(true) {
            start_clock_hold(&clock_hold, &adapter).await;
        }
        let context = Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            pool,
            pending: Mutex::new(Pending::default()),
            staged: AtomicU64::new(0),
            counters: GpuCounters::default(),
            timer,
            cadence,
            max_pass_dispatches,
            peer_identity: None,
            shader_checks: ShaderChecks::from_env(),
            gpu_timeout: gpu_timeout_from_env_value(env(GPU_TIMEOUT_ENV).as_deref()),
            gpu_stalled: AtomicBool::new(false),
            staging: Mutex::default(),
            immediates,
            profile,
            clock_hold,
        };
        if pin_from_env_value(env(PIN_ENV).as_deref()) == Some(true) {
            context.pin_buffers(PinOptions::default());
        }
        Ok(context)
    }

    /// Keeps the large GPU buffers made from now on in memory while a
    /// [`hold_pins`](Self::hold_pins) lives, so that macOS does not compress
    /// the weights of a model between its passes. Call it before the model is
    /// loaded. Returns whether the context pins; it does not on GPUs other than
    /// Apple's, before macOS 15, and with [`PIN_ENV`](crate::PIN_ENV) at `0`.
    /// A second call changes nothing.
    pub fn pin_buffers(&self, options: PinOptions) -> bool {
        let env = std::env::var(PIN_ENV).ok();
        if pin_from_env_value(env.as_deref()) == Some(false) {
            return false;
        }
        let pins = self.pool.pins();
        if pins.get().is_none() {
            if let Some(new) = Pins::new(&self.device, &self.queue, options) {
                if pins.set(Arc::new(new)).is_err() {
                    log::debug!("another thread pinned the buffers first");
                }
            }
        }
        pins.get().is_some()
    }

    /// Keeps the GPU awake between the submissions of this context from now on,
    /// so that it does not lower its clock while the host waits: a thread sends
    /// tiny kernels to a second device of the same adapter, and parks shortly
    /// after the last submission. No result changes. Returns whether the hold
    /// runs; it does not when the adapter refuses the second device, and with
    /// `FERROTENSOR_GPU_CLOCK_HOLD` at `0`. That variable at `1` starts it with
    /// the context. A second call changes nothing.
    pub fn hold_gpu_clock(&self) -> bool {
        let env = std::env::var(CLOCK_HOLD_ENV).ok();
        if hold_from_env_value(env.as_deref()) == Some(false) {
            return false;
        }
        if self.clock_hold.get().is_none() {
            pollster::block_on(start_clock_hold(&self.clock_hold, &self.adapter));
        }
        self.clock_hold.get().is_some_and(ClockHold::runs)
    }

    /// Asks macOS to keep the pinned buffers in memory, those made later
    /// included, until [`PinOptions::idle`] after the last hold is dropped.
    /// Take one for a run or a reply. Does nothing without
    /// [`pin_buffers`](Self::pin_buffers).
    pub fn hold_pins(&self) -> PinHold {
        PinHold::new(self.pool.pins().get())
    }

    /// What the context pins; zeros without [`pin_buffers`](Self::pin_buffers).
    pub fn pinned_bytes(&self) -> PinnedBytes {
        let pins = self.pool.pins().get();
        pins.map(|pins| pins.bytes()).unwrap_or_default()
    }

    /// A storage buffer with `contents` and zeros up to a whole word.
    pub(crate) fn filled_buffer(&self, label: &str, contents: &[u8]) -> wgpu::Buffer {
        let pins = self.pool.pins().get();
        pins.and_then(|pins| pins.filled(label, contents, TENSOR_USAGE))
            .unwrap_or_else(|| {
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage: TENSOR_USAGE,
                    })
            })
    }

    /// A storage buffer of zeros that the host can write directly, and its
    /// memory; `None` where the GPU has memory of its own.
    pub(crate) fn shared_buffer(
        &self,
        label: &str,
        bytes: u64,
    ) -> Option<(wgpu::Buffer, Arc<HostMemory>)> {
        let size = crate::memory::wgpu_buffer_size(bytes);
        let (buffer, memory) = HostMemory::buffer(&self.device, label, size, TENSOR_USAGE)?;
        if let Some(pins) = self.pool.pins().get() {
            pins.adopt(&buffer, &memory);
        }
        Some((buffer, memory))
    }

    /// A storage buffer of zeros for a tensor of `bytes` bytes.
    pub(crate) fn zeroed_buffer(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = crate::memory::wgpu_buffer_size(bytes);
        let pins = self.pool.pins().get();
        pins.and_then(|pins| pins.zeroed(label, size, TENSOR_USAGE))
            .unwrap_or_else(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size,
                    usage: TENSOR_USAGE,
                    mapped_at_creation: false,
                })
            })
    }

    /// Hardware capability and dispatch-policy profile of the active GPU.
    pub fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    /// Whether [`ComputeEngine`](crate::ComputeEngine) passes kernel
    /// parameters as immediates, set with each dispatch, rather than in a
    /// uniform buffer made for it. True when the device has
    /// `wgpu::Features::IMMEDIATES` for the largest parameters and
    /// [`UNIFORM_PARAMS_ENV`] was not `1`.
    pub fn uses_immediates(&self) -> bool {
        self.immediates
    }

    /// This context with kernel parameters in uniform buffers, as
    /// [`UNIFORM_PARAMS_ENV`] asks; build engines for it after this call.
    #[must_use]
    pub fn with_uniform_params(mut self) -> Self {
        self.immediates = false;
        self
    }

    /// Records GPU work into the pending command encoder; it runs after
    /// everything recorded before it. Submits once enough ops are pending.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub(crate) fn record(&self, f: impl FnOnce(&mut CommandEncoder)) {
        let mut pending = self.pending.lock().unwrap();
        f(self.encoder(&mut pending));
        self.count_op(&mut pending);
    }

    /// Enqueues a GPU-side copy of `size` bytes from `src` at `src_offset`
    /// into `dst` at `dst_offset` (all 4-byte aligned), without a host sync.
    pub fn copy_buffer_range(
        &self,
        src: &wgpu::Buffer,
        src_offset: u64,
        dst: &wgpu::Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        self.record(|encoder| {
            encoder.copy_buffer_to_buffer(src, src_offset, dst, dst_offset, size);
        });
    }

    /// Records a kernel dispatch into the open compute pass; it runs after
    /// everything recorded before it. Submits once enough ops are pending.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub(crate) fn record_dispatch(&self, dispatch: Dispatch) {
        let mut pending = self.pending.lock().unwrap();
        pending.dispatches.push(dispatch);
        if pending.dispatches.len() >= self.max_pass_dispatches {
            self.encoder(&mut pending);
        }
        self.count_op(&mut pending);
    }

    /// Enables adaptive queue submission cadence via [`SubmissionCadence`],
    /// starting at [`crate::machine::INITIAL_OPS_PER_SUBMIT`] (`4`) and dynamically adjusting
    /// pending ops within `[4, 128]` as submissions complete.
    ///
    /// Returns `false` (leaving `max_pending_ops` fixed) when
    /// [`PENDING_OPS_ENV`] was explicitly set in the environment.
    pub fn enable_adaptive_cadence(&self) -> bool {
        self.cadence.enable()
    }

    /// Current pending-op threshold before an automatic queue submission.
    #[must_use]
    pub fn max_pending_ops(&self) -> u32 {
        self.cadence.current_limit()
    }

    /// Whether adaptive queue submission cadence is active on this context.
    #[must_use]
    pub fn adaptive_cadence_enabled(&self) -> bool {
        self.cadence.is_enabled()
    }

    /// Feeds an observed flush/completion duration into the adaptive
    /// [`SubmissionCadence`] controller and returns the updated pending-op limit.
    pub fn observe_flush_duration(&self, elapsed: Duration) -> u32 {
        self.cadence.observe_flush(elapsed)
    }

    fn count_op(&self, pending: &mut Pending) {
        pending.ops += 1;
        if pending.ops >= self.cadence.current_limit() && !pending.held {
            self.submit(pending);
        }
    }

    /// The pending encoder, with the pending dispatches encoded into it as
    /// one compute pass (or one pass each, timed at its start and end, with
    /// [`KernelTimingMode::PassBoundaries`]).
    ///
    /// wgpu-core 0.19 builds usage trackers sized by the highest live buffer
    /// id for every pass and drops them at its end, so one pass per dispatch
    /// cost more host time than the dispatch. Within a pass wgpu still checks
    /// usage per dispatch and puts a barrier between a write and a later
    /// access, so each dispatch sees the results of those before it.
    fn encoder<'p>(&self, pending: &'p mut Pending) -> &'p mut CommandEncoder {
        let Pending {
            encoder,
            dispatches,
            times,
            ..
        } = pending;
        let encoder = encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
        });
        if dispatches.is_empty() {
            return encoder;
        }
        let started = self.counters.clock();
        let timer = self.timer.as_ref().filter(|t| t.times_any(dispatches));
        // `None` when every timing slot is in flight: the dispatches then run
        // untimed, as without a timer.
        let timed = timer.and_then(|timer| timer.encode(&self.device, encoder, dispatches, times));
        if let Some(passes) = timed {
            self.counters
                .compute_passes
                .fetch_add(passes, Ordering::Relaxed);
        } else {
            self.counters.compute_passes.fetch_add(1, Ordering::Relaxed);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let mut bound: Option<&Arc<ComputePipeline>> = None;
            for dispatch in dispatches.iter() {
                if !bound.is_some_and(|pipeline| Arc::ptr_eq(pipeline, &dispatch.pipeline)) {
                    pass.set_pipeline(&dispatch.pipeline);
                    bound = Some(&dispatch.pipeline);
                }
                dispatch.encode(&mut pass);
            }
            drop(pass);
        }
        GpuCounters::add_since(&self.counters.encode_nanos, started);
        dispatches.clear();
        encoder
    }

    /// Command buffers submitted so far, as in
    /// [`gpu_counters`](Self::gpu_counters).
    pub(crate) fn submit_count(&self) -> u64 {
        self.counters.submits.load(Ordering::Acquire)
    }

    /// Submits the work recorded so far and holds back what is recorded from
    /// now on until the result is dropped, so that the host can record kernels
    /// before the bytes that they read are there:
    /// [`ExpertSlots::write_ahead`](crate::ExpertSlots::write_ahead) puts those
    /// in front of the held work, whenever they come. Until then nothing is
    /// submitted, also not by a full recording or a [`flush`](Self::flush),
    /// and a readback or an upload into the recorded work fails.
    ///
    /// # Errors
    /// Returns an error while another hold lives.
    pub fn hold(&self) -> Result<HeldWork<'_>, String> {
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| "the recorded work is poisoned".to_string())?;
        if pending.held {
            return Err("the recorded work is held already".to_string());
        }
        self.submit(&mut pending);
        pending.held = true;
        Ok(HeldWork { ctx: self })
    }

    /// Records copies that run after the work submitted so far and before the
    /// held work.
    pub(crate) fn record_ahead(&self, f: impl FnOnce(&mut CommandEncoder)) -> Result<(), String> {
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| "the recorded work is poisoned".to_string())?;
        if !pending.held {
            // The work recorded before the hold would see the copies too.
            return Err("a copy ahead of the recorded work needs a hold".to_string());
        }
        f(pending.ahead.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
        }));
        Ok(())
    }

    /// Encodes the held work recorded so far, so that nothing but its
    /// submission is left when the hold ends: a kernel costs the host most of
    /// its time when the encoder is finished. For a host that has to wait
    /// anyway. Does nothing without a hold, and with kernel timing, whose
    /// slots belong to one submission.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn seal(&self) {
        let mut pending = self.pending.lock().unwrap();
        if !pending.held || self.timer.is_some() {
            return;
        }
        if !pending.dispatches.is_empty() {
            self.encoder(&mut pending);
        }
        if let Some(encoder) = pending.encoder.take() {
            pending.sealed.push(encoder.finish());
        }
    }

    /// Makes the hold wait until the host is done with `lent`, which the
    /// recorded work reads. `false` when no work is held.
    pub(crate) fn hold_for(&self, lent: Vec<Lent>) -> bool {
        self.pending.lock().is_ok_and(|mut pending| {
            pending.filling.extend(lent);
            if !pending.held {
                pending.filling.clear();
            }
            pending.held
        })
    }

    /// Whether the recorded work is held; see [`hold`](Self::hold).
    pub(crate) fn is_held(&self) -> bool {
        self.pending.lock().is_ok_and(|pending| pending.held)
    }

    /// Submits all recorded work to the queue. Reads and writes through
    /// [`UnifiedTensor`](crate::UnifiedTensor) do this themselves.
    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub fn flush(&self) {
        let mut pending = self.pending.lock().unwrap();
        self.submit(&mut pending);
    }

    /// Submits all recorded work and pending uploads and blocks until the
    /// GPU has finished them. Staging buffers of finished uploads are freed.
    ///
    /// A GPU that stays silent past the wait limit ([`GPU_TIMEOUT_ENV`]) is
    /// logged as an error and the call returns; use
    /// [`try_synchronize`](Self::try_synchronize) to get the error.
    pub fn synchronize(&self) {
        if let Err(e) = self.try_synchronize() {
            log::error!("GPU synchronize failed: {e}");
        }
    }

    /// As [`synchronize`](Self::synchronize), but returns the error when the
    /// wait fails.
    ///
    /// # Errors
    /// [`ReadbackError::Stalled`] when the GPU has not finished within the
    /// wait limit, [`ReadbackError::Poll`] when wgpu fails to poll the device.
    pub fn try_synchronize(&self) -> Result<(), ReadbackError> {
        self.counters.synchronizes.fetch_add(1, Ordering::Relaxed);
        self.staged.store(0, Ordering::Relaxed);
        self.flush();
        // An empty submission carries wgpu's pending buffer writes.
        self.queue.submit(std::iter::empty());
        let done = Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        self.queue
            .on_submitted_work_done(move || flag.store(true, Ordering::Release));
        self.poll_until(|| done.load(Ordering::Acquire))
    }

    /// Records that `bytes` were uploaded through a staging buffer (by
    /// `create_buffer_init` or `queue.write_buffer`). Once
    /// [`UPLOAD_RELEASE_BYTES`] have accumulated it
    /// [`synchronize`](Self::synchronize)s, so host memory held by staging
    /// stays bounded. [`UnifiedTensor`](crate::UnifiedTensor) calls this for
    /// its uploads; call it after uploading through `queue` yourself.
    pub fn note_upload(&self, bytes: u64) {
        self.counters
            .upload_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        let total = self.staged.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if total >= UPLOAD_RELEASE_BYTES {
            self.counters
                .forced_synchronizes
                .fetch_add(1, Ordering::Relaxed);
            self.synchronize();
        }
    }

    /// Counts `bytes` as uploaded without holding any staging memory: for an
    /// upload through a buffer that is kept and reused.
    pub(crate) fn count_upload(&self, bytes: u64) {
        self.counters
            .upload_bytes
            .fetch_add(bytes, Ordering::Relaxed);
    }

    /// Polls the device until `done` returns true.
    ///
    /// Never blocks in a waiting poll: wgpu-core 0.19 gave up waiting
    /// there after 5 s and then frees the still-running submission's
    /// resources as if it had finished, which crashed drivers that were still
    /// reading them (seen with long batches on lavapipe). A waiting poll
    /// (`PollType::Wait` with a timeout) exists in wgpu 30 but names the
    /// newest submission, not the one `done` is about, so the wait limit is
    /// kept here instead.
    ///
    /// # Errors
    /// As [`poll_until_done`](Self::poll_until_done). On error the work is
    /// not treated as finished.
    pub(crate) fn poll_until(&self, done: impl Fn() -> bool) -> Result<(), ReadbackError> {
        self.poll_until_done(done)?;
        // Callers wait for the last submitted work, so that poll let wgpu
        // destroy every buffer dropped before it.
        self.memory().gpu_reclaimed();
        self.release_idle_buffers();
        if let Some(timer) = &self.timer {
            timer.collect();
        }
        Ok(())
    }

    /// Polls the device until `done` returns true, counting the time as GPU
    /// wait; see [`poll_until`](Self::poll_until) for why it never blocks.
    /// Unlike `poll_until` it does not treat all submitted work as finished,
    /// so it is the wait for a result while later work is still queued.
    ///
    /// # Errors
    /// [`ReadbackError::Stalled`] when `done` is still false after the wait
    /// limit ([`GPU_TIMEOUT_ENV`]), [`ReadbackError::Poll`] when wgpu fails
    /// to poll the device.
    pub(crate) fn poll_until_done(&self, done: impl Fn() -> bool) -> Result<(), ReadbackError> {
        let start = Instant::now();
        let result = wait_until(self.gpu_timeout, &self.gpu_stalled, || self.poll(), done);
        GpuCounters::add_elapsed(&self.counters.gpu_wait_nanos, start);
        // A wait that fails at once because of an earlier stall is not logged again.
        match &result {
            Err(ReadbackError::Stalled { waited }) if !waited.is_zero() => {
                let memory = self.memory();
                log::error!(
                    "GPU wait gave up after {waited:?}: submission {} of {} finished",
                    memory.completed_serial(),
                    memory.recording_serial().saturating_sub(1)
                );
            }
            _ => {}
        }
        result
    }

    /// Spin-polls both `self` and `other` with non-blocking `PollType::Poll`
    /// until `done_a()` and `done_b()` are both true, honoring either context's
    /// GPU wait timeout and returning elapsed spin time in microseconds.
    ///
    /// # Errors
    /// [`ReadbackError::Stalled`] if either context already stalled or wait
    /// time exceeds the tighter timeout; [`ReadbackError::Poll`] on poll error.
    pub(crate) fn spin_poll_pair_until_us(
        &self,
        other: &Self,
        done_a: impl Fn() -> bool,
        done_b: impl Fn() -> bool,
    ) -> Result<f64, ReadbackError> {
        if self.gpu_stalled.load(Ordering::Acquire) || other.gpu_stalled.load(Ordering::Acquire) {
            return Err(ReadbackError::Stalled {
                waited: Duration::ZERO,
            });
        }
        let timeout = match (self.gpu_timeout, other.gpu_timeout) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let started = Instant::now();
        let mut polls = 0u32;
        let result = loop {
            let mut ready_a = done_a();
            let mut ready_b = done_b();
            if ready_a && ready_b {
                break Ok(started.elapsed().as_secs_f64() * 1e6);
            }
            if !ready_a {
                if let Err(err) = self.poll() {
                    break Err(err);
                }
                ready_a = done_a();
            }
            if !ready_b {
                if let Err(err) = other.poll() {
                    break Err(err);
                }
                ready_b = done_b();
            }
            if ready_a && ready_b {
                break Ok(started.elapsed().as_secs_f64() * 1e6);
            }
            if let Some(limit) = timeout {
                let waited = started.elapsed();
                if waited >= limit {
                    if !ready_a {
                        self.gpu_stalled.store(true, Ordering::Release);
                    }
                    if !ready_b {
                        other.gpu_stalled.store(true, Ordering::Release);
                    }
                    record_gpu_stall();
                    log::error!("bidirectional GPU spin-poll gave up after {waited:?}");
                    break Err(ReadbackError::Stalled { waited });
                }
            }
            polls = polls.saturating_add(1);
            if polls < 256 {
                std::hint::spin_loop();
            } else if polls < 1024 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        };
        GpuCounters::add_elapsed(&self.counters.gpu_wait_nanos, started);
        GpuCounters::add_elapsed(&other.counters.gpu_wait_nanos, started);
        result
    }

    /// Submits the recorded work and returns the number of the last
    /// submission, to pass to [`wait_for_submission`](Self::wait_for_submission).
    pub fn submission_mark(&self) -> u64 {
        self.flush();
        self.memory().recording_serial().saturating_sub(1)
    }

    /// Submits the recorded work, then polls until submission `mark` (from
    /// [`submission_mark`](Self::submission_mark)) has finished on the GPU
    /// and drops the pool's idle buffers above its cap that only that work
    /// used.
    ///
    /// Work submitted after `mark` keeps running. A trainer that never reads
    /// the GPU inside a window calls this once per micro-batch so the host
    /// stays at most one micro-batch ahead; otherwise, on a GPU-bound model,
    /// the pool cannot trim and holds the idle buffers of several
    /// micro-batches at once.
    ///
    /// A GPU that stays silent past the wait limit ([`GPU_TIMEOUT_ENV`]) is
    /// logged as an error and the call returns; use
    /// [`try_wait_for_submission`](Self::try_wait_for_submission) to get the
    /// error.
    pub fn wait_for_submission(&self, mark: u64) {
        if let Err(e) = self.try_wait_for_submission(mark) {
            log::error!("waiting for GPU submission {mark} failed: {e}");
        }
    }

    /// As [`wait_for_submission`](Self::wait_for_submission), but returns the
    /// error when the wait fails.
    ///
    /// # Errors
    /// As [`try_synchronize`](Self::try_synchronize).
    pub fn try_wait_for_submission(&self, mark: u64) -> Result<(), ReadbackError> {
        self.flush();
        let memory = self.memory();
        self.poll_until_done(|| memory.completed_serial() >= mark)?;
        self.release_idle_buffers();
        Ok(())
    }

    fn submit(&self, pending: &mut Pending) {
        if pending.held {
            return;
        }
        let had_ops = pending.ops > 0;
        pending.ops = 0;
        let ahead = pending.ahead.take();
        let sealed = std::mem::take(&mut pending.sealed);
        if !pending.dispatches.is_empty() {
            self.encoder(pending);
        }
        let mut recorded = pending.encoder.take();
        if let (Some(encoder), Some(timer)) = (&mut recorded, &self.timer) {
            timer.resolve(encoder, &pending.times);
        }
        if ahead.is_some() || !sealed.is_empty() || recorded.is_some() {
            let memory = self.memory();
            let serial = memory.begin_submission();
            let track_cadence = had_ops && self.cadence.is_enabled();
            let submitted_at = track_cadence.then(Instant::now);
            let in_flight_slot = Arc::clone(&self.cadence.in_flight_submits);
            let in_flight_at_submit = in_flight_slot.fetch_add(1, Ordering::AcqRel) + 1;
            // wgpu maintains the device here: it destroys buffers whose work
            // has finished and runs the callbacks of finished submissions.
            let started = self.counters.clock();
            let ahead = ahead.map(CommandEncoder::finish);
            let recorded = recorded.map(CommandEncoder::finish);
            self.queue
                .submit(ahead.into_iter().chain(sealed).chain(recorded));
            // Not before: a staging buffer whose copy counts as submitted is
            // mapped again by another thread.
            self.counters.submits.fetch_add(1, Ordering::Release);
            GpuCounters::add_since(&self.counters.submit_nanos, started);
            if let Some(hold) = self.clock_hold.get() {
                hold.touch();
            }
            if let Some(timer) = &self.timer {
                timer.submitted(&mut pending.times);
            }
            let tracker = memory.clone();
            if let Some(submitted_at) = submitted_at {
                let cadence_slot = Arc::clone(&self.cadence.cadence);
                let limit_slot = Arc::clone(&self.cadence.max_pending_ops);
                self.queue.on_submitted_work_done(move || {
                    in_flight_slot.fetch_sub(1, Ordering::AcqRel);
                    tracker.gpu_completed(serial);
                    // Ignore slow callbacks whose elapsed time includes queued backlog.
                    let elapsed = submitted_at.elapsed();
                    if in_flight_at_submit <= 1 || elapsed <= crate::machine::SLOW_SUBMIT_THRESHOLD
                    {
                        let mut guard = cadence_slot.lock().unwrap_or_else(PoisonError::into_inner);
                        if let Some(c) = guard.as_mut() {
                            let next = c.observe_flush(elapsed);
                            limit_slot.store(next, Ordering::Release);
                        }
                    }
                });
            } else {
                self.queue.on_submitted_work_done(move || {
                    in_flight_slot.fetch_sub(1, Ordering::AcqRel);
                    tracker.gpu_completed(serial);
                });
            }
            self.release_idle_buffers();
        }
    }

    /// Drops pooled buffers above the cap that the GPU has finished with and,
    /// if any, polls once without blocking so wgpu destroys them now rather
    /// than at the next submission.
    fn release_idle_buffers(&self) {
        if self.pool.trim() > 0 {
            if let Err(e) = self.poll() {
                log::warn!("non-blocking device poll failed: {e}");
            }
        }
    }

    /// Polls the device without blocking. Each poll runs wgpu's device
    /// maintenance, whose cost grows with the number of live buffers.
    ///
    /// # Errors
    /// [`ReadbackError::Poll`] when wgpu reports a poll error. `PollType::Poll`
    /// neither waits nor names a submission, so the two `PollError`s (a wait
    /// timeout, a wrong submission index) are not expected.
    pub(crate) fn poll(&self) -> Result<(), ReadbackError> {
        self.counters.device_polls.fetch_add(1, Ordering::Relaxed);
        let started = self.counters.clock();
        let result = self
            .device
            .poll(wgpu::PollType::Poll)
            .map(|_status| ())
            .map_err(|e| ReadbackError::Poll(Arc::new(e)));
        GpuCounters::add_since(&self.counters.poll_nanos, started);
        result
    }

    /// Byte counters of this context's tensors: live, peak, idle in the
    /// pool, and by [`MemoryCategory`](crate::MemoryCategory).
    pub fn memory(&self) -> &Arc<crate::MemoryTracker> {
        self.pool.tracker()
    }

    /// Totals of the GPU work recorded and waited for on this context.
    pub fn gpu_counters(&self) -> GpuCounterSnapshot {
        let mut snapshot = self.counters.snapshot();
        snapshot.pool_alloc_time = self.pool.creation_time();
        if let Some(timer) = self.timer.as_ref().filter(|timer| timer.all) {
            (snapshot.gpu_span_time, snapshot.gpu_gap_time) = timer.span_and_gap();
        }
        snapshot
    }

    /// Wall time the host has spent waiting for the GPU on this context, the
    /// `gpu_wait` of [`gpu_counters`](Self::gpu_counters) alone: one relaxed
    /// load, for a counter that a hot path reads twice per step.
    pub fn gpu_wait_time(&self) -> Duration {
        Duration::from_nanos(self.counters.gpu_wait_nanos.load(Ordering::Relaxed))
    }

    /// Starts timing the host side of the GPU work: recording dispatches,
    /// encoding and submitting them, device polls and creating pool buffers.
    /// The times appear in [`gpu_counters`](Self::gpu_counters) from now on.
    /// Until this is called each timed place costs one relaxed load.
    pub fn enable_host_timing(&self) {
        self.counters.host_timing.store(true, Ordering::Relaxed);
        self.pool.enable_creation_timing();
    }

    /// The runtime checks the built-in kernels are compiled with, read from
    /// [`SHADER_CHECKS_ENV`](crate::SHADER_CHECKS_ENV) when the context was created.
    pub fn shader_checks(&self) -> ShaderChecks {
        self.shader_checks
    }

    /// Runs `build` inside wgpu error scopes and returns its value.
    ///
    /// # Errors
    ///
    /// The message of the validation or internal error that `build` raised.
    // A backend that cannot translate a shader (MSL, HLSL, SPIR-V) reports an
    // internal error; a failed check of a module or pipeline is a validation
    // error. wgpu panics on an error that no scope catches, so a kernel built
    // at run time needs both scopes to fall back instead of ending the process.
    pub(crate) fn catch_errors<T>(&self, build: impl FnOnce() -> T) -> Result<T, String> {
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = build();
        // wgpu requires the innermost scope to be popped first.
        let validation_error = pollster::block_on(validation.pop());
        let internal_error = pollster::block_on(internal.pop());
        match validation_error.or(internal_error) {
            Some(e) => Err(e.to_string()),
            None => Ok(value),
        }
    }

    /// Where this context writes kernel timestamps; `None` when it was
    /// opened without [`KernelTiming::On`] or the adapter has no timestamp
    /// queries.
    pub fn kernel_timing_mode(&self) -> Option<KernelTimingMode> {
        self.timer
            .as_ref()
            .filter(|timer| timer.all)
            .map(|timer| timer.mode)
    }

    /// Whether the context can time the dispatches the autotuner tags.
    pub(crate) fn has_timestamps(&self) -> bool {
        self.timer.is_some()
    }

    /// The GPU times of the autotuner's tagged dispatches that the GPU has
    /// finished, each as its sample id and duration (`None`: unusable
    /// timestamps); never waits.
    pub(crate) fn take_tune_samples(&self) -> Vec<(u64, Option<Duration>)> {
        self.timer.as_ref().map_or_else(Vec::new, |timer| {
            timer.collect();
            timer.take_samples()
        })
    }

    /// GPU time by kernel, of the work the GPU finished before the last
    /// wait for it; empty without kernel timing. Never waits.
    pub fn kernel_times(&self) -> KernelTimes {
        self.timer
            .as_ref()
            .filter(|timer| timer.all)
            .map_or_else(KernelTimes::default, |timer| {
                timer.collect();
                timer.totals()
            })
    }

    /// Dispatches that ran untimed because every timing slot was still in
    /// flight (a timer makes at most 16 slots); 0 without
    /// kernel timing. Their GPU time is missing from
    /// [`kernel_times`](Self::kernel_times).
    pub fn untimed_dispatches(&self) -> u64 {
        self.timer.as_ref().map_or(0, KernelTimer::untimed)
    }

    /// The cooperative-matrix configurations this device can run; empty when
    /// it was opened without cooperative matrices.
    pub fn cooperative_matrix(&self) -> Vec<crate::adapters::CoopMatrixConfig> {
        if self
            .device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        {
            crate::adapters::cooperative_matrix_configs(&self.adapter)
        } else {
            Vec::new()
        }
    }

    /// Adapter name and backend, e.g. `"Apple M2 (Metal)"`.
    pub fn adapter_info(&self) -> String {
        let info = self.adapter.get_info();
        format!("{} ({:?})", info.name, info.backend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submit_limits_take_a_positive_integer_from_the_environment() {
        assert_eq!(limit_from_env_value(None, 128u32), 128);
        assert_eq!(limit_from_env_value(Some(" 64 "), 128u32), 64);
        assert_eq!(limit_from_env_value(Some("1"), 8usize), 1);
        for bad in ["0", "-3", "eight", ""] {
            assert_eq!(limit_from_env_value(Some(bad), 8usize), 8, "{bad:?}");
        }
    }

    #[test]
    fn gpu_timeout_env_value_is_seconds_zero_for_none_default_otherwise() {
        let default = Some(Duration::from_secs(600));
        assert_eq!(gpu_timeout_from_env_value(None), default);
        assert_eq!(gpu_timeout_from_env_value(Some("")), default);
        assert_eq!(gpu_timeout_from_env_value(Some("  ")), default);
        assert_eq!(gpu_timeout_from_env_value(Some("abc")), default);
        assert_eq!(gpu_timeout_from_env_value(Some("-5")), default);
        assert_eq!(gpu_timeout_from_env_value(Some("1.5")), default);
        assert_eq!(gpu_timeout_from_env_value(Some("0")), None);
        assert_eq!(gpu_timeout_from_env_value(Some(" 0 ")), None);
        assert_eq!(
            gpu_timeout_from_env_value(Some("30")),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            gpu_timeout_from_env_value(Some(" 7200 ")),
            Some(Duration::from_secs(7200))
        );
    }

    #[test]
    fn wait_that_never_finishes_fails_with_stalled_after_the_deadline() {
        let start = Instant::now();
        let polls = std::cell::Cell::new(0u32);
        let stalled = AtomicBool::new(false);
        let result = wait_until(
            Some(Duration::from_millis(40)),
            &stalled,
            || {
                polls.set(polls.get() + 1);
                Ok(())
            },
            || false,
        );
        let elapsed = start.elapsed();
        assert!(
            matches!(
                result,
                Err(ReadbackError::Stalled { waited })
                    if waited >= Duration::from_millis(40) && waited < Duration::from_secs(5)
            ),
            "{result:?}"
        );
        assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
        assert!(polls.get() > 1, "the wait polled {} times", polls.get());
        assert!(stalled.load(Ordering::Acquire));
        assert!(gpu_stalled());

        // After one stall the next wait fails at once, without polling.
        let polls_before = polls.get();
        let again_start = Instant::now();
        let again = wait_until(
            Some(Duration::from_secs(600)),
            &stalled,
            || {
                polls.set(polls.get() + 1);
                Ok(())
            },
            || true,
        );
        assert!(
            matches!(
                again,
                Err(ReadbackError::Stalled { waited }) if waited.is_zero()
            ),
            "{again:?}"
        );
        assert_eq!(polls.get(), polls_before, "the second wait polled");
        assert!(again_start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn wait_that_finishes_returns_ok_and_one_that_polls_wrongly_returns_the_error() {
        let polls = std::cell::Cell::new(0u32);
        let ok = wait_until(
            Some(Duration::from_secs(5)),
            &AtomicBool::new(false),
            || {
                polls.set(polls.get() + 1);
                Ok(())
            },
            || polls.get() >= 3,
        );
        assert!(ok.is_ok());
        assert_eq!(polls.get(), 3);

        let failed = wait_until(
            None,
            &AtomicBool::new(false),
            || Err(ReadbackError::Poll(Arc::new(wgpu::PollError::Timeout))),
            || false,
        );
        assert!(matches!(failed, Err(ReadbackError::Poll(_))), "{failed:?}");
    }

    #[test]
    fn stalled_message_names_the_variable_and_the_driver_checks() {
        let text = ReadbackError::Stalled {
            waited: Duration::from_secs(600),
        }
        .to_string();
        assert!(text.contains("FERROTENSOR_GPU_TIMEOUT_SECS"), "{text}");
        assert!(
            text.contains("nvidia-smi") && text.contains("dmesg"),
            "{text}"
        );
        assert!(text.contains("600s"), "{text}");
    }

    #[test]
    fn no_adapter_message_names_backends_and_what_to_do() {
        let err = ContextError::NoAdapter {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            force_fallback_adapter: false,
        };
        assert_eq!(
            err.to_string(),
            "no GPU adapter found for backends vulkan, metal; check the GPU drivers, \
             or set WGPU_BACKEND to one of vulkan, metal, dx12, gl"
        );
    }

    #[test]
    fn no_adapter_message_says_fallback_was_forced() {
        let err = ContextError::NoAdapter {
            backends: wgpu::Backends::VULKAN,
            force_fallback_adapter: true,
        };
        assert_eq!(
            err.to_string(),
            "no software fallback adapter found for backends vulkan; check the GPU drivers, \
             or set WGPU_BACKEND to one of vulkan, metal, dx12, gl"
        );
    }

    #[test]
    fn peer_ordering_prioritizes_discrete_gpus_dedups_pci_and_keeps_primary_first() {
        let mk = |device_type, name: &str, pci: &str| PeerKey {
            backend: wgpu::Backend::Vulkan,
            device_type,
            vendor: 0x10de,
            device: 0x2bb1,
            name: name.to_owned(),
            device_pci_bus_id: pci.to_owned(),
        };
        let igpu = mk(
            wgpu::DeviceType::IntegratedGpu,
            "Intel iGPU",
            "0000:00:02.0",
        );
        let gpu1 = mk(
            wgpu::DeviceType::DiscreteGpu,
            "NVIDIA RTX PRO 4500",
            "0000:42:00.0",
        );
        let gpu0 = mk(
            wgpu::DeviceType::DiscreteGpu,
            "NVIDIA RTX PRO 4500",
            "0000:41:00.0",
        );
        let gpu0_dup = mk(
            wgpu::DeviceType::DiscreteGpu,
            "NVIDIA RTX PRO 4500",
            "0000:41:00.0",
        );
        let cpu = mk(wgpu::DeviceType::Cpu, "llvmpipe", "");

        let peers = vec![
            igpu.clone(),
            gpu1.clone(),
            gpu0.clone(),
            gpu0_dup,
            cpu.clone(),
        ];
        let ordered = order_peer_indices(&peers, &gpu0, true);
        // Discrete primary first, then second discrete GPU, then iGPU; duplicate PCI
        // and CPU rasteriser are both dropped when primary is a hardware GPU.
        assert_eq!(ordered, vec![2, 1, 0]);

        // Single discrete GPU + llvmpipe with allow_software=true yields only 1 peer
        // so try_open_pair falls back to two logical contexts on the discrete GPU.
        let one_gpu = vec![gpu0.clone(), cpu.clone()];
        assert_eq!(order_peer_indices(&one_gpu, &gpu0, true), vec![0]);

        // Software-only host with allow_software=true retains the CPU adapter.
        let cpu_only = vec![cpu.clone()];
        assert_eq!(order_peer_indices(&cpu_only, &cpu, true), vec![0]);
        assert!(order_peer_indices(&cpu_only, &cpu, false).is_empty());
    }

    #[test]
    fn adaptive_cadence_adapts_within_bounds_and_yields_to_env_override() {
        let pinned = CadenceControl::new(Some("32"));
        assert_eq!(pinned.current_limit(), 32);
        assert!(!pinned.enable());
        assert!(!pinned.is_enabled());
        assert_eq!(pinned.observe_flush(Duration::from_millis(10)), 32);
        assert_eq!(pinned.observe_flush(Duration::from_secs(3)), 32);

        let adaptive = CadenceControl::new(None);
        assert_eq!(adaptive.current_limit(), MAX_PENDING_OPS);
        assert!(adaptive.enable());
        assert!(adaptive.is_enabled());
        assert_eq!(
            adaptive.current_limit(),
            crate::machine::INITIAL_OPS_PER_SUBMIT
        );
        assert_eq!(adaptive.observe_flush(Duration::from_millis(20)), 8);
        assert_eq!(adaptive.observe_flush(Duration::from_millis(20)), 12);
        // Queued backlog (`in_flight > 1`) must not shrink ops_per_submit.
        assert_eq!(
            adaptive.observe_flush_with_backlog(Duration::from_secs(2), 2),
            12
        );
        assert_eq!(adaptive.observe_flush(Duration::from_secs(2)), 6);
        assert_eq!(adaptive.observe_flush(Duration::from_secs(2)), 4);
        assert_eq!(adaptive.observe_flush(Duration::from_secs(2)), 4);
    }
}
