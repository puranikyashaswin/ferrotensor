//! Device abstraction for GPU/CPU computation.
//!
//! A [`Device`] is either the CPU or a wgpu GPU (Metal, Vulkan, DX12). Every
//! tensor op runs on both: the GPU path dispatches WGSL kernels, the CPU path
//! runs the reference implementation in `tensor::cpu`. Tensors on the CPU
//! device need no GPU at all, which is what the test suite and CI use.

use std::collections::HashMap;
use std::num::NonZeroU64;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};
use wgpu::{
    Adapter, BindGroupEntry, BindingResource, Buffer, BufferBinding, BufferUsages, CommandEncoder,
    Device as WgpuDevice, Queue,
};

use crate::backend::{
    folds_on_one_value, may_fold_to_a_constant, ChainRun, ComputeEngine, Dispatch, Kernel,
    KernelId, FUSED_LOAD, FUSED_STORAGE_BINDINGS, NO_STORE,
};
use crate::tensor::{alloc, Storage};

/// Ops recorded before the pending commands are submitted anyway, so the GPU
/// starts on long op sequences that never read back to the host.
const MAX_PENDING_OPS: usize = 256;

/// Size of the buffer holding the small per-op arguments ([`Arg::Params`],
/// [`Arg::Meta`]) of one batch.
const ARGS_BYTES: usize = 256 * 1024;

/// How long a wait busy-polls the GPU before sleeping between polls.
/// Sleeping costs up to its length on every read back of a short batch.
const SPIN_WAIT: Duration = Duration::from_millis(10);
/// Sleep between polls once [`SPIN_WAIT`] has passed.
const POLL_SLEEP: Duration = Duration::from_micros(50);

/// Default limit on a wait for the GPU, after which the wait panics.
const DEFAULT_GPU_TIMEOUT: Duration = Duration::from_secs(600);

/// Environment variable that sets the wait limit in whole seconds: `0` waits
/// without a limit; unset, empty or invalid keeps the default of 600 s.
const GPU_TIMEOUT_ENV: &str = "FERROTENSOR_GPU_TIMEOUT_SECS";

/// Set once a wait for the GPU in this process has run past its limit; every
/// later wait then fails at once.
static GPU_STALLED: AtomicBool = AtomicBool::new(false);

/// The wait limit that [`GPU_TIMEOUT_ENV`] asks for, from its `value`;
/// `None` is no limit.
fn gpu_timeout_from_env_value(value: Option<&str>) -> Option<Duration> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => Some(DEFAULT_GPU_TIMEOUT),
        Some(text) => match text.parse::<u64>() {
            Ok(0) => None,
            Ok(secs) => Some(Duration::from_secs(secs)),
            Err(_) => Some(DEFAULT_GPU_TIMEOUT),
        },
    }
}

/// The wait limit for this process, read from the environment once.
fn gpu_timeout() -> Option<Duration> {
    static LIMIT: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    *LIMIT
        .get_or_init(|| gpu_timeout_from_env_value(std::env::var(GPU_TIMEOUT_ENV).ok().as_deref()))
}

/// Environment variable that turns op fusion off with `0`, `false`, `off` or
/// `no`, in any case; unset or any other value keeps it on. A value that is
/// neither empty nor one of those or `1`, `true`, `on` or `yes` is reported
/// once on stderr. Read when a GPU device is made.
const FUSION_ENV: &str = "FERROTENSOR_FUSION";

/// Whether the `value` of [`FUSION_ENV`] keeps op fusion on.
fn fusion_from_env_value(value: Option<&str>) -> bool {
    let value = value.map(|v| v.trim().to_ascii_lowercase());
    !matches!(value.as_deref(), Some("0" | "false" | "off" | "no"))
}

/// What to say about a `value` of [`FUSION_ENV`] that is not empty and is
/// neither an off value nor an on value.
fn fusion_env_warning(value: Option<&str>) -> Option<String> {
    let value = value?.trim();
    let known = ["", "0", "false", "off", "no", "1", "true", "on", "yes"];
    if known.iter().any(|k| value.eq_ignore_ascii_case(k)) {
        return None;
    }
    Some(format!(
        "{FUSION_ENV}={value:?} is not a known value and is ignored. In any case, \
         0, false, off or no turn op fusion off, and 1, true, on or yes keep it on."
    ))
}

/// Why [`wait_on_channel`] gave up.
#[derive(Debug, PartialEq, Eq)]
enum WaitFailure {
    /// The callback sender was dropped: the device is lost.
    Disconnected,
    /// The wait limit passed (or an earlier wait passed it) after this long.
    Stalled(Duration),
}

/// Calls `poll` and then looks at `rx` until a value arrives, busy-polling
/// for [`SPIN_WAIT`] and sleeping [`POLL_SLEEP`] after that.
///
/// # Errors
/// [`WaitFailure::Stalled`] with the time waited when `timeout` passed first,
/// which also sets `stalled`, or with zero when `stalled` was already set;
/// [`WaitFailure::Disconnected`] when the sender was dropped.
fn wait_on_channel<T>(
    rx: &Receiver<T>,
    timeout: Option<Duration>,
    stalled: &AtomicBool,
    mut poll: impl FnMut(),
) -> Result<T, WaitFailure> {
    if stalled.load(Ordering::Acquire) {
        return Err(WaitFailure::Stalled(Duration::ZERO));
    }
    let start = Instant::now();
    loop {
        poll();
        match rx.try_recv() {
            Ok(value) => return Ok(value),
            Err(TryRecvError::Empty) => {}
            // The callback sender lives until wgpu fires it, so a dropped one
            // means the device is lost.
            Err(TryRecvError::Disconnected) => return Err(WaitFailure::Disconnected),
        }
        let waited = start.elapsed();
        if timeout.is_some_and(|limit| waited >= limit) {
            stalled.store(true, Ordering::Release);
            return Err(WaitFailure::Stalled(waited));
        }
        if waited < SPIN_WAIT {
            std::thread::yield_now();
        } else {
            std::thread::sleep(POLL_SLEEP);
        }
    }
}

/// Largest total size of freed tensor buffers kept for reuse.
const POOL_BYTES: u64 = 128 << 20;

/// Tensor buffers one `fused` dispatch binds (its last binding is the program).
const FUSED_SLOTS: usize = (FUSED_STORAGE_BINDINGS - 1) as usize;

/// Registers of the `fused` kernel (its `regs` array). A register holds an
/// input of the group or a result some tensor still holds, and each of those
/// has a binding slot, so there are as many registers as slots.
const FUSED_REGS: usize = FUSED_SLOTS;

/// A fused chain over at least this many elements gets a kernel of its shape
/// on its first run, a smaller one on its second (see [`ComputeEngine::chain`]).
/// Where the two costs met on llvmpipe: a compile takes about 3.5 ms per
/// instruction, and `fused` about 50 ns more per element and instruction than
/// a chain kernel.
pub(crate) const CHAIN_NOW_ELEMENTS: usize = 1 << 16;

/// One element-wise op for [`GpuContext::elementwise`].
pub(crate) struct ElementwiseStep {
    /// 0 for a `unary_op`, 1 for a `binary_op`.
    pub(crate) kind: u32,
    pub(crate) op: u32,
    /// Scalars of a unary op.
    pub(crate) a: f32,
    pub(crate) b: f32,
    /// One input for a unary op, two for a binary op, each with `n` elements.
    pub(crate) inputs: Vec<Arc<Storage>>,
    /// A new buffer of `n` elements.
    pub(crate) output: Arc<Storage>,
    pub(crate) n: usize,
}

/// The instructions of one `fused` dispatch.
#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct GroupSummary {
    /// Unary and binary steps.
    pub(crate) steps: usize,
    /// Inputs loaded from their buffers.
    pub(crate) loads: usize,
    /// Results written to their buffers.
    pub(crate) stores: usize,
}

#[cfg(test)]
impl GroupSummary {
    fn of(program: &[u32]) -> Self {
        let words = || program.chunks(8);
        Self {
            steps: words().filter(|w| w[0] != FUSED_LOAD).count(),
            loads: words().filter(|w| w[0] == FUSED_LOAD).count(),
            stores: words().filter(|w| w[7] != NO_STORE).count(),
        }
    }
}

/// What a register of an open fusion group holds.
enum Value {
    /// The group input bound at this slot.
    Input(usize),
    /// The result of the instruction that starts at this program word.
    Result { storage: Arc<Storage>, word: usize },
}

/// The instruction of a fused program that applies one op, with the slot of
/// each operand. `None` when the program applies more than one.
fn lone_step(program: &[u32]) -> Option<(&[u32; 8], [usize; 2])> {
    let mut slot_of = [0; FUSED_REGS];
    let mut steps = program.as_chunks::<8>().0.iter().filter(|word| {
        let load = word[0] == FUSED_LOAD;
        if load {
            slot_of[word[4] as usize] = word[2] as usize;
        }
        !load
    });
    let (step, None) = (steps.next()?, steps.next()) else {
        return None;
    };
    Some((step, [slot_of[step[2] as usize], slot_of[step[3] as usize]]))
}

/// The GPU buffer of an operand of a fusion group.
fn group_buffer(storage: &Storage) -> &Buffer {
    match storage {
        Storage::Gpu(buffer) => buffer,
        Storage::Cpu(_) => unreachable!("fused step on a CPU tensor"),
    }
}

/// The GPU buffer of the value in register `reg`, as [`GpuContext::stage_steps`]
/// holds them.
fn register_buffer(held: &[Option<Arc<Storage>>], reg: u32) -> &Buffer {
    match &held[reg as usize] {
        Some(storage) => group_buffer(storage),
        None => unreachable!("fused step reads a free register"),
    }
}

/// Element-wise steps over the same element count, recorded as one `fused`
/// dispatch when the group closes. A group of one op has nothing to merge and
/// is recorded as the ordinary dispatch of that op.
///
/// Values stay in the kernel's registers from step to step. A result is
/// written to its buffer only when a tensor still holds it at the close: a
/// result no tensor holds any more (an intermediate in code without
/// autograd) is freed at the next step or at the close, never written, and
/// its buffer goes back to the pool. Holding the storage of every input
/// keeps its buffer out of the pool until the dispatch is recorded.
struct FusionGroup {
    n: usize,
    /// Storage the group reads, by binding slot. The results that are written
    /// take the slots after them.
    inputs: Vec<Arc<Storage>>,
    /// What each register holds; `None` is free.
    regs: [Option<Value>; FUSED_REGS],
    /// Eight words per instruction; see the `fused` kernel.
    program: Vec<u32>,
}

impl FusionGroup {
    fn new(n: usize) -> Self {
        Self {
            n,
            inputs: Vec::new(),
            regs: Default::default(),
            program: Vec::new(),
        }
    }

    fn holds(&self, value: &Value, storage: &Arc<Storage>) -> bool {
        match value {
            Value::Input(slot) => Arc::ptr_eq(&self.inputs[*slot], storage),
            Value::Result { storage: s, .. } => Arc::ptr_eq(s, storage),
        }
    }

    /// The register holding `storage`, if any.
    fn register(&self, storage: &Arc<Storage>) -> Option<usize> {
        self.regs
            .iter()
            .position(|r| r.as_ref().is_some_and(|v| self.holds(v, storage)))
    }

    /// Free the registers of values no tensor holds any more: no later op
    /// can read them. A freed result is never stored, and dropping it here
    /// returns its buffer to the pool. An input keeps its slot, since an
    /// earlier instruction loads it.
    fn release_dead(&mut self) {
        for reg in &mut self.regs {
            let dead = match reg {
                Some(Value::Input(slot)) => Arc::strong_count(&self.inputs[*slot]) == 1,
                Some(Value::Result { storage, .. }) => Arc::strong_count(storage) == 1,
                None => false,
            };
            if dead {
                *reg = None;
            }
        }
    }

    /// Whether `step` fits: a slot for every input and for every result
    /// that may still be stored, and a register for every value. Call
    /// [`FusionGroup::release_dead`] first.
    fn fits(&self, step: &ElementwiseStep) -> bool {
        let mut loads = 0;
        let mut new_slots = 0;
        for (k, s) in step.inputs.iter().enumerate() {
            if self.register(s).is_some() || step.inputs[..k].iter().any(|t| Arc::ptr_eq(t, s)) {
                continue;
            }
            loads += 1;
            if !self.inputs.iter().any(|t| Arc::ptr_eq(t, s)) {
                new_slots += 1;
            }
        }
        let results = self
            .regs
            .iter()
            .filter(|r| matches!(r, Some(Value::Result { .. })))
            .count();
        let used = self.regs.iter().filter(|r| r.is_some()).count();
        self.inputs.len() + new_slots + results < FUSED_SLOTS && used + loads < FUSED_REGS
    }

    /// A free register. [`FusionGroup::fits`] leaves one for each new value.
    #[expect(
        clippy::expect_used,
        reason = "fits() is checked before a step is pushed"
    )]
    fn free_register(&self) -> usize {
        self.regs
            .iter()
            .position(Option::is_none)
            .expect("no free register in a fusion group")
    }

    /// Whether `step` is an op fast math could fold on two results of the
    /// group that a compiler can see are one value, as in
    /// `x.relu() - x.relu()`.
    fn folds_two_results(&self, step: &ElementwiseStep) -> bool {
        let [x, y] = step.inputs.as_slice() else {
            return false;
        };
        let result = |s| {
            self.register(s)
                .filter(|&r| matches!(self.regs[r], Some(Value::Result { .. })))
        };
        let (true, Some(x), Some(y)) =
            (folds_on_one_value(step.kind, step.op), result(x), result(y))
        else {
            return false;
        };
        let mut program = self.program.clone();
        let step = [step.kind, step.op, x as u32, y as u32, x as u32];
        program.extend_from_slice(&step);
        program.extend_from_slice(&[0, 0, NO_STORE]);
        may_fold_to_a_constant(&program)
    }

    /// Add `step` when it has the group's element count, fits, and gives fast
    /// math nothing to fold there.
    fn join(&mut self, step: &ElementwiseStep) -> bool {
        self.release_dead();
        let fits = self.n == step.n && self.fits(step) && !self.folds_two_results(step);
        if fits {
            self.push(step);
        }
        fits
    }

    fn push(&mut self, step: &ElementwiseStep) {
        let mut src = [0u32; 2];
        for (k, s) in step.inputs.iter().enumerate() {
            let reg = match self.register(s) {
                Some(reg) => reg,
                None => {
                    let slot = match self.inputs.iter().position(|t| Arc::ptr_eq(t, s)) {
                        Some(slot) => slot,
                        None => {
                            self.inputs.push(Arc::clone(s));
                            self.inputs.len() - 1
                        }
                    };
                    let reg = self.free_register();
                    self.regs[reg] = Some(Value::Input(slot));
                    self.program.extend_from_slice(&[
                        FUSED_LOAD,
                        0,
                        slot as u32,
                        0,
                        reg as u32,
                        0,
                        0,
                        NO_STORE,
                    ]);
                    reg
                }
            };
            src[k] = reg as u32;
        }
        let dst = self.free_register();
        self.regs[dst] = Some(Value::Result {
            storage: Arc::clone(&step.output),
            word: self.program.len(),
        });
        self.program.extend_from_slice(&[
            step.kind,
            step.op,
            src[0],
            src[1],
            dst as u32,
            step.a.to_bits(),
            step.b.to_bits(),
            NO_STORE,
        ]);
    }

    /// The storage to bind, by slot, and the program with a store for each
    /// result a tensor still holds. `None` when no tensor holds any result:
    /// the dispatch would then change nothing.
    fn finish(mut self) -> Option<(Vec<Arc<Storage>>, Vec<u32>)> {
        self.release_dead();
        let mut slots = self.inputs;
        let read = slots.len();
        for value in self.regs.into_iter().flatten() {
            if let Value::Result { storage, word } = value {
                self.program[word + 7] = slots.len() as u32;
                slots.push(storage);
            }
        }
        (slots.len() > read).then_some((slots, self.program))
    }
}

/// Freed tensor buffers by size, reused by later ops.
///
/// Reuse needs no synchronisation: the queue runs the new owner's ops after
/// every op of the old one that was recorded before it.
#[derive(Default)]
pub(crate) struct BufferPool {
    free: HashMap<u64, Vec<Buffer>>,
    bytes: u64,
}

/// A tensor's storage buffer; it goes back to its device's pool when dropped.
pub(crate) struct GpuBuffer {
    buffer: Option<Buffer>,
    pool: Arc<Mutex<BufferPool>>,
}

impl std::ops::Deref for GpuBuffer {
    type Target = Buffer;

    #[expect(clippy::expect_used, reason = "the buffer is taken out only in drop")]
    fn deref(&self) -> &Buffer {
        self.buffer.as_ref().expect("buffer used after drop")
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        let Ok(mut pool) = self.pool.lock() else {
            return;
        };
        let size = buffer.size();
        if pool.bytes + size <= POOL_BYTES {
            pool.bytes += size;
            pool.free.entry(size).or_default().push(buffer);
        }
    }
}

/// One binding of a kernel dispatch.
pub(crate) enum Arg<'a> {
    /// A storage buffer, bound whole.
    Buffer(&'a Buffer),
    /// A 16-byte uniform.
    Params([u32; 4]),
    /// A read-only `u32` storage array.
    Meta(&'a [u32]),
}

/// GPU resources shared by every tensor on one GPU device.
///
/// Ops are recorded and submitted together at the next sync point (a read
/// back, a host write, or every [`MAX_PENDING_OPS`] ops) instead of one
/// submission per op. Consecutive dispatches share one compute pass, and
/// their uniforms and shape metadata share one buffer that is written once
/// per batch. The queue runs everything in recording order, so results are
/// the same as submitting each op on its own.
pub(crate) struct GpuContext {
    pub(crate) adapter: Adapter,
    pub(crate) device: WgpuDevice,
    pub(crate) queue: Queue,
    pub(crate) engine: ComputeEngine,
    /// Holds [`Pending::args`] while the batch runs.
    args: Buffer,
    /// Offset alignment of uniform and storage bindings.
    align: usize,
    pending: Mutex<Pending>,
    pool: Arc<Mutex<BufferPool>>,
    /// Whether element-wise ops are fused: on unless [`FUSION_ENV`] turns it
    /// off, and only where the `fused` kernel can be bound.
    fusion: AtomicBool,
    /// Placeholders for the unused slots of a `fused` dispatch: allocated on
    /// first fused dispatch, one per slot so no buffer is bound twice as
    /// read-write.
    fused_dummies: OnceLock<[Buffer; FUSED_SLOTS]>,
    /// The last `fused` dispatch recorded.
    #[cfg(test)]
    last_fused: Mutex<Option<GroupSummary>>,
    /// Groups of two or more steps recorded, those that ran with a kernel of
    /// their chain's shape, and those that ran one dispatch per step.
    #[cfg(test)]
    fused_runs: AtomicUsize,
    #[cfg(test)]
    chain_runs: AtomicUsize,
    #[cfg(test)]
    step_runs: AtomicUsize,
    /// Steps on one tensor kept out of every group.
    #[cfg(test)]
    alone_runs: AtomicUsize,
}

/// Work recorded since the last submission.
#[derive(Default)]
struct Pending {
    encoder: Option<CommandEncoder>,
    /// Dispatches not yet encoded; they go into one compute pass.
    dispatches: Vec<Dispatch>,
    /// Contents of [`GpuContext::args`] for this batch.
    args: Vec<u8>,
    ops: usize,
    /// Element-wise steps not yet recorded as a `fused` dispatch.
    group: Option<FusionGroup>,
    /// Compute dispatches recorded since the device was made.
    dispatched: u64,
}

impl GpuContext {
    fn new(adapter: Adapter, device: WgpuDevice, queue: Queue) -> Self {
        let engine = ComputeEngine::new(&device);
        let limits = device.limits();
        let align = limits
            .min_uniform_buffer_offset_alignment
            .max(limits.min_storage_buffer_offset_alignment)
            .max(4) as usize;
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Op arguments"),
            size: ARGS_BYTES as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let switch = std::env::var_os(FUSION_ENV).map(|v| v.to_string_lossy().into_owned());
        if let Some(warning) = fusion_env_warning(switch.as_deref()) {
            static WARNED: Once = Once::new();
            WARNED.call_once(|| eprintln!("ferrotensor: {warning}"));
        }
        let fusion = engine.has("fused") && fusion_from_env_value(switch.as_deref());
        Self {
            adapter,
            device,
            queue,
            engine,
            args,
            align,
            pending: Mutex::default(),
            pool: Arc::default(),
            fusion: AtomicBool::new(fusion),
            fused_dummies: OnceLock::new(),
            #[cfg(test)]
            last_fused: Mutex::default(),
            #[cfg(test)]
            fused_runs: AtomicUsize::new(0),
            #[cfg(test)]
            chain_runs: AtomicUsize::new(0),
            #[cfg(test)]
            step_runs: AtomicUsize::new(0),
            #[cfg(test)]
            alone_runs: AtomicUsize::new(0),
        }
    }

    /// Whether element-wise ops go through [`GpuContext::elementwise`].
    pub(crate) fn fusion(&self) -> bool {
        self.fusion.load(Ordering::Relaxed)
    }

    /// Turn fusion on or off (on only where the `fused` kernel compiled).
    /// Tests use it to compare fused and unfused runs on one device.
    #[cfg(test)]
    pub(crate) fn set_fusion(&self, on: bool) {
        self.fusion
            .store(on && self.engine.has("fused"), Ordering::Relaxed);
    }

    /// Record an element-wise op, joining the open fusion group when it has
    /// the same element count and room for the op's buffers.
    ///
    /// A step fast math could write a constant for is kept out of the groups
    /// that would show a compiler its one value: `x - x` on one tensor is
    /// dispatched on its own, as with fusion off, and two results computed
    /// alike are written to their buffers before the step reads them.
    pub(crate) fn elementwise(&self, step: ElementwiseStep) {
        let mut pending = self.lock();
        let alone = folds_on_one_value(step.kind, step.op)
            && matches!(step.inputs.as_slice(), [x, y] if Arc::ptr_eq(x, y));
        if alone || !pending.group.as_mut().is_some_and(|g| g.join(&step)) {
            self.close_group(&mut pending);
            let mut group = FusionGroup::new(step.n);
            group.push(&step);
            pending.group = Some(group);
        }
        if alone {
            // A group of one step is recorded as that op's own dispatch.
            self.close_group(&mut pending);
            #[cfg(test)]
            self.alone_runs.fetch_add(1, Ordering::Relaxed);
        }
        self.count_op(&mut pending);
    }

    /// Record the open fusion group, if any: as one dispatch of `fused` or of
    /// the kernel of its chain's shape, or as one `unary` or `binary` dispatch
    /// per step for a single op and for a chain that gets no kernel. A group
    /// whose results no tensor holds records nothing.
    fn close_group(&self, pending: &mut Pending) {
        let Some(group) = pending.group.take() else {
            return;
        };
        let n = group.n;
        let Some((slots, program)) = group.finish() else {
            return;
        };
        let workgroups = ComputeEngine::workgroups_1d(n);
        if let Some((step, [x, y])) = lone_step(&program) {
            let buffers = [x, y, step[7] as usize].map(|slot| group_buffer(&slots[slot]));
            self.stage_step(pending, step, buffers, n, workgroups);
            return;
        }
        #[cfg(test)]
        if let Ok(mut last) = self.last_fused.lock() {
            *last = Some(GroupSummary::of(&program));
        }
        #[cfg(test)]
        self.fused_runs.fetch_add(1, Ordering::Relaxed);
        // A kernel of the chain's shape binds the same arguments as `fused`.
        let chain = match self.engine.chain(&program, n >= CHAIN_NOW_ELEMENTS) {
            ChainRun::Kernel(kernel) => Some(kernel),
            ChainRun::Fused => None,
            ChainRun::Steps => {
                #[cfg(test)]
                self.step_runs.fetch_add(1, Ordering::Relaxed);
                self.stage_steps(pending, &slots, &program, n, workgroups);
                return;
            }
        };
        #[cfg(test)]
        if chain.is_some() {
            self.chain_runs.fetch_add(1, Ordering::Relaxed);
        }
        let dummies = self.fused_dummies.get_or_init(|| {
            std::array::from_fn(|_| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Fused slot placeholder"),
                    size: 4,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            })
        });
        let args: [Arg<'_>; FUSED_SLOTS + 2] = std::array::from_fn(|i| {
            if i < FUSED_SLOTS {
                Arg::Buffer(slots.get(i).map_or(&dummies[i], |s| group_buffer(s)))
            } else if i == FUSED_SLOTS {
                Arg::Meta(&program)
            } else {
                Arg::Params([n as u32, (program.len() / 8) as u32, 0, 0])
            }
        });
        let kernel = chain
            .as_deref()
            .unwrap_or_else(|| self.engine.kernel(KernelId::Fused));
        self.stage(pending, kernel, &args, workgroups);
    }

    /// Record one instruction of a fused program as the dispatch of its own
    /// op: `unary` or `binary` over `n` elements of `x` (and `y`) into `out`.
    fn stage_step(
        &self,
        pending: &mut Pending,
        step: &[u32; 8],
        [x, y, out]: [&Buffer; 3],
        n: usize,
        workgroups: (u32, u32, u32),
    ) {
        let &[kind, op, _, _, _, a, b, _] = step;
        let n = n as u32;
        let (x, out) = (Arg::Buffer(x), Arg::Buffer(out));
        if kind == 0 {
            let params = Arg::Params([op, n, a, b]);
            let kernel = self.engine.kernel(KernelId::Unary);
            self.stage(pending, kernel, &[x, out, params], workgroups);
        } else {
            // One axis of `n` elements with stride 1 on both sides.
            let y = Arg::Buffer(y);
            let meta = [n, 1, 1];
            let args = [x, y, out, Arg::Params([op, n, 1, 0]), Arg::Meta(&meta)];
            let kernel = self.engine.kernel(KernelId::Binary);
            self.stage(pending, kernel, &args, workgroups);
        }
    }

    /// Record every step of `program` as its own dispatch, as with fusion off.
    /// `slots` holds the inputs and the stored results. A result no tensor
    /// holds goes to a buffer from the pool, which returns there once its
    /// register is used again or the group is recorded; the queue runs the
    /// dispatches in order, so a later user of that buffer comes after.
    fn stage_steps(
        &self,
        pending: &mut Pending,
        slots: &[Arc<Storage>],
        program: &[u32],
        n: usize,
        workgroups: (u32, u32, u32),
    ) {
        // The storage of the value in each register.
        let mut held: [Option<Arc<Storage>>; FUSED_REGS] = Default::default();
        for step in program.as_chunks::<8>().0 {
            let &[kind, _, x, y, dst, _, _, store] = step;
            if kind == FUSED_LOAD {
                held[dst as usize] = Some(Arc::clone(&slots[x as usize]));
                continue;
            }
            let out = match store {
                NO_STORE => Arc::new(Storage::Gpu(alloc(self, n))),
                slot => Arc::clone(&slots[slot as usize]),
            };
            let x = register_buffer(&held, x);
            // A unary op has one operand.
            let y = if kind == 0 {
                x
            } else {
                register_buffer(&held, y)
            };
            self.stage_step(pending, step, [x, y, group_buffer(&out)], n, workgroups);
            held[dst as usize] = Some(out);
        }
    }

    /// Groups of two or more steps recorded so far.
    #[cfg(test)]
    pub(crate) fn fused_runs(&self) -> usize {
        self.fused_runs.load(Ordering::Relaxed)
    }

    /// Groups recorded so far that ran with their chain's own kernel.
    #[cfg(test)]
    pub(crate) fn chain_runs(&self) -> usize {
        self.chain_runs.load(Ordering::Relaxed)
    }

    /// Groups recorded so far that ran one dispatch per step.
    #[cfg(test)]
    pub(crate) fn step_runs(&self) -> usize {
        self.step_runs.load(Ordering::Relaxed)
    }

    /// Steps on one tensor dispatched on their own so far.
    #[cfg(test)]
    pub(crate) fn alone_runs(&self) -> usize {
        self.alone_runs.load(Ordering::Relaxed)
    }

    /// The last `fused` dispatch recorded since the previous call.
    #[cfg(test)]
    pub(crate) fn last_fused(&self) -> Option<GroupSummary> {
        self.last_fused.lock().ok().and_then(|mut last| last.take())
    }

    /// Drop every pooled buffer.
    #[cfg(test)]
    pub(crate) fn clear_pool(&self) {
        if let Ok(mut pool) = self.pool.lock() {
            *pool = BufferPool::default();
        }
    }

    /// Free buffers of `bytes` bytes in the pool.
    #[cfg(test)]
    pub(crate) fn pooled(&self, bytes: u64) -> usize {
        self.pool
            .lock()
            .map_or(0, |pool| pool.free.get(&bytes).map_or(0, Vec::len))
    }

    /// A tensor buffer of `bytes` bytes: a freed one when available, else a
    /// new one made by `create`.
    #[expect(
        clippy::expect_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub(crate) fn buffer(&self, bytes: u64, create: impl FnOnce() -> Buffer) -> GpuBuffer {
        let reused = {
            let mut pool = self.pool.lock().expect("buffer pool lock poisoned");
            let buffer = pool.free.get_mut(&bytes).and_then(Vec::pop);
            if buffer.is_some() {
                pool.bytes -= bytes;
            }
            buffer
        };
        self.adopt(reused.unwrap_or_else(create))
    }

    /// Wrap a new tensor buffer so it goes to the pool when dropped.
    pub(crate) fn adopt(&self, buffer: Buffer) -> GpuBuffer {
        GpuBuffer {
            buffer: Some(buffer),
            pool: Arc::clone(&self.pool),
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn lock(&self) -> MutexGuard<'_, Pending> {
        self.pending.lock().expect("GPU command lock poisoned")
    }

    /// Record a dispatch of `kernel` with `args[i]` bound to `@binding(i)`.
    pub(crate) fn dispatch(&self, kernel: KernelId, args: &[Arg<'_>], workgroups: (u32, u32, u32)) {
        let mut pending = self.lock();
        self.close_group(&mut pending);
        self.stage(&mut pending, self.engine.kernel(kernel), args, workgroups);
        self.count_op(&mut pending);
    }

    /// Stage `args` in the batch's argument buffer and queue the dispatch.
    fn stage(
        &self,
        pending: &mut Pending,
        kernel: &Kernel,
        args: &[Arg<'_>],
        workgroups: (u32, u32, u32),
    ) {
        let align = self.align;
        let padded = |bytes: usize| bytes.div_ceil(align) * align;
        let needed: usize = args
            .iter()
            .map(|arg| match arg {
                Arg::Buffer(_) => 0,
                Arg::Params(_) => padded(16),
                Arg::Meta(words) => padded(words.len().max(1) * 4),
            })
            .sum();
        assert!(
            needed <= ARGS_BYTES,
            "kernel arguments exceed {ARGS_BYTES} bytes"
        );

        if pending.args.len() + needed > ARGS_BYTES {
            self.submit(pending);
        }
        let staged = &mut pending.args;
        let args_buf = &self.args;
        let mut entry = |i: usize| -> BindGroupEntry<'_> {
            let binding = i as u32;
            // A storage buffer is bound as it is; uniforms and meta words are
            // staged in the argument buffer first.
            let bytes: &[u8] = match &args[i] {
                Arg::Buffer(buffer) => {
                    return BindGroupEntry {
                        binding,
                        resource: buffer.as_entire_binding(),
                    }
                }
                Arg::Params(words) => bytemuck::cast_slice(words),
                Arg::Meta([]) => &[0; 4],
                Arg::Meta(words) => bytemuck::cast_slice(words),
            };
            let offset = staged.len();
            staged.extend_from_slice(bytes);
            staged.resize(padded(staged.len()), 0);
            BindGroupEntry {
                binding,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: args_buf,
                    offset: offset as u64,
                    size: NonZeroU64::new(bytes.len() as u64),
                }),
            }
        };
        let dispatch = match args.len() {
            3 => {
                let entries: [BindGroupEntry<'_>; 3] = std::array::from_fn(&mut entry);
                self.engine
                    .dispatch(&self.device, kernel, &entries, workgroups)
            }
            4 => {
                let entries: [BindGroupEntry<'_>; 4] = std::array::from_fn(&mut entry);
                self.engine
                    .dispatch(&self.device, kernel, &entries, workgroups)
            }
            5 => {
                let entries: [BindGroupEntry<'_>; 5] = std::array::from_fn(&mut entry);
                self.engine
                    .dispatch(&self.device, kernel, &entries, workgroups)
            }
            6 => {
                let entries: [BindGroupEntry<'_>; 6] = std::array::from_fn(&mut entry);
                self.engine
                    .dispatch(&self.device, kernel, &entries, workgroups)
            }
            9 => {
                let entries: [BindGroupEntry<'_>; 9] = std::array::from_fn(&mut entry);
                self.engine
                    .dispatch(&self.device, kernel, &entries, workgroups)
            }
            n => {
                let entries: Vec<BindGroupEntry<'_>> = (0..n).map(&mut entry).collect();
                self.engine
                    .dispatch(&self.device, kernel, &entries, workgroups)
            }
        };
        pending.dispatches.push(dispatch);
        pending.dispatched += 1;
    }

    /// Record a copy of the first `bytes` bytes of `src` into `dst`.
    pub(crate) fn copy(&self, src: &Buffer, dst: &Buffer, bytes: u64) {
        let mut pending = self.lock();
        self.encoder(&mut pending)
            .copy_buffer_to_buffer(src, 0, dst, 0, bytes);
        self.count_op(&mut pending);
    }

    /// Submit every recorded op.
    pub(crate) fn flush(&self) {
        self.submit(&mut self.lock());
    }

    /// Overwrite the start of `buffer` with `data`.
    ///
    /// The queue applies writes before the next submission's commands, so
    /// the ops recorded so far are submitted first.
    pub(crate) fn write_buffer(&self, buffer: &Buffer, data: &[u8]) {
        let mut pending = self.lock();
        self.submit(&mut pending);
        self.queue.write_buffer(buffer, 0, data);
    }

    /// Poll the device until a GPU callback sends on `rx`: busy-polling for
    /// up to [`SPIN_WAIT`], then sleeping [`POLL_SLEEP`] between polls.
    ///
    /// Never blocks in a waiting poll: wgpu-core 0.19 gave up waiting
    /// there after 5 s and then freed the still-running submission's
    /// resources as if it had finished, which crashed drivers that were still
    /// reading them.
    ///
    /// # Panics
    /// When the GPU has not answered within the wait limit
    /// ([`GPU_TIMEOUT_ENV`]), and on every later wait; and when the callback
    /// sender is dropped.
    #[expect(
        clippy::panic,
        reason = "the callback sender lives until wgpu fires it, so a dropped one means the device is lost"
    )]
    pub(crate) fn wait_for<T>(&self, rx: &Receiver<T>) -> T {
        // `PollType::Poll` neither waits nor names a submission, so neither
        // `PollError` (a wait timeout, a wrong submission index) can occur;
        // were one returned, `rx` stays empty and the loop polls again.
        let result = wait_on_channel(rx, gpu_timeout(), &GPU_STALLED, || {
            if let Err(e) = self.device.poll(wgpu::PollType::Poll) {
                eprintln!("ferrotensor: non-blocking device poll failed: {e}");
            }
        });
        match result {
            Ok(value) => value,
            Err(WaitFailure::Disconnected) => panic!("GPU callback dropped"),
            Err(WaitFailure::Stalled(waited)) => panic!(
                "the GPU did not finish its work within the wait limit (waited {waited:?}); \
                 the driver may be stuck. Check it (nvidia-smi, dmesg), or raise the limit \
                 with {GPU_TIMEOUT_ENV} (seconds; 0 waits without a limit)"
            ),
        }
    }

    fn count_op(&self, pending: &mut Pending) {
        pending.ops += 1;
        if pending.ops >= MAX_PENDING_OPS {
            self.submit(pending);
        }
    }

    /// The batch's encoder, with the pending dispatches (and the open
    /// fusion group) encoded into it.
    fn encoder<'p>(&self, pending: &'p mut Pending) -> &'p mut CommandEncoder {
        self.close_group(pending);
        let encoder = pending.encoder.get_or_insert_with(|| {
            self.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Ferrotensor ops"),
                })
        });
        if !pending.dispatches.is_empty() {
            self.engine.encode(encoder, &pending.dispatches);
            pending.dispatches.clear();
        }
        encoder
    }

    fn submit(&self, pending: &mut Pending) {
        if pending.ops == 0 {
            return;
        }
        self.encoder(pending);
        if !pending.args.is_empty() {
            self.queue.write_buffer(&self.args, 0, &pending.args);
            pending.args.clear();
        }
        if let Some(encoder) = pending.encoder.take() {
            self.queue.submit(std::iter::once(encoder.finish()));
        }
        pending.ops = 0;
    }
}

#[derive(Clone)]
enum Kind {
    Cpu,
    Gpu(Arc<GpuContext>),
}

/// A compute device: the CPU or a GPU.
///
/// Cloning is cheap; clones refer to the same GPU context.
///
/// On a GPU, element-wise ops that follow one another on tensors of one size
/// run as one dispatch (op fusion), with the same results as one dispatch per
/// op. `FERROTENSOR_FUSION=0` (or `false`, `off`, `no`, in any case), read
/// when the device is made, turns this off; a GPU that cannot bind the fused
/// kernel's buffers runs every op on its own.
///
/// Drop a GPU device and its tensors before the process exits, and do not keep
/// them in a `static`, which is never dropped. The NVIDIA Vulkan driver
/// recompiles busy kernels on a thread of its own, and on Linux an exit during
/// such a compile can end in a segmentation fault after the program's last
/// line. Dropping the device waits for that thread.
///
/// # Example
/// ```rust,no_run
/// use ferrotensor::Device;
///
/// // A GPU if one is available, else the CPU.
/// let device = Device::best();
/// println!("Using: {} ({})", device.name(), device.backend());
///
/// // Always available, no GPU needed.
/// let cpu = Device::cpu();
/// assert!(cpu.is_cpu());
/// ```
#[derive(Clone)]
pub struct Device {
    kind: Kind,
}

impl Device {
    /// Create a GPU device with the best available backend.
    ///
    /// On macOS this is Metal; on Windows/Linux, Vulkan or DX12. Set the
    /// `WGPU_BACKEND` environment variable (e.g. `vulkan`) to restrict the
    /// choice.
    ///
    /// # Panics
    /// Panics when no GPU adapter is available. Use [`Device::gpu`] to get an
    /// `Option`, or [`Device::best`] to fall back to the CPU.
    #[expect(
        clippy::expect_used,
        reason = "documented panic; Device::gpu and Device::best are the fallible constructors"
    )]
    pub fn new() -> Self {
        Self::gpu().expect("no GPU adapter available; use Device::best() or Device::cpu()")
    }

    /// The CPU device.
    pub fn cpu() -> Self {
        Self { kind: Kind::Cpu }
    }

    /// A GPU device, or `None` when no adapter or device can be created.
    pub fn gpu() -> Option<Self> {
        pollster::block_on(Self::gpu_async())
    }

    /// Async version of [`Device::gpu`].
    pub async fn gpu_async() -> Option<Self> {
        // WGPU_BACKEND (e.g. "vulkan", "metal", "dx12", "gl") restricts the backends tried.
        // WGPU_DX12_COMPILER ("dxc" or "fxc") picks the DX12 shader compiler.
        // The flag variables of wgpu count too, so with
        // WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1 this device is the one
        // that `ferrotensor info` lists.
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all());
        desc.flags = wgpu::InstanceFlags::from_build_config().with_env();
        desc.backend_options = wgpu::BackendOptions::from_env_or_default();
        let instance = wgpu::Instance::new(desc);
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                apply_limit_buckets: false,
                force_fallback_adapter: false,
            })
            .await
            .ok()?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Ferrotensor Device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .ok()?;
        Some(Self {
            kind: Kind::Gpu(Arc::new(GpuContext::new(adapter, device, queue))),
        })
    }

    /// Async version of [`Device::new`].
    ///
    /// # Panics
    /// Panics when no GPU is available.
    #[expect(
        clippy::expect_used,
        reason = "documented panic; Device::gpu_async is the fallible constructor"
    )]
    pub async fn new_async() -> Self {
        Self::gpu_async()
            .await
            .expect("no GPU adapter available; use Device::best() or Device::cpu()")
    }

    /// A GPU if one is available, otherwise the CPU.
    pub fn best() -> Self {
        Self::gpu().unwrap_or_else(Self::cpu)
    }

    /// True for the CPU device.
    pub fn is_cpu(&self) -> bool {
        matches!(self.kind, Kind::Cpu)
    }

    /// True for a GPU device.
    pub fn is_gpu(&self) -> bool {
        !self.is_cpu()
    }

    /// Name of the device ("CPU" or the GPU adapter name).
    pub fn name(&self) -> String {
        match &self.kind {
            Kind::Cpu => "CPU".to_string(),
            Kind::Gpu(ctx) => ctx.adapter.get_info().name,
        }
    }

    /// Backend name: "Cpu", or the wgpu backend (Metal, Vulkan, Dx12, ...).
    pub fn backend(&self) -> String {
        match &self.kind {
            Kind::Cpu => "Cpu".to_string(),
            Kind::Gpu(ctx) => format!("{:?}", ctx.adapter.get_info().backend),
        }
    }

    /// Whether the device can run training (every device can).
    pub fn supports_training(&self) -> bool {
        true
    }

    /// Compute dispatches recorded on this device since it was made (0 on the
    /// CPU), for benchmarks; an open fusion group counts once it is recorded,
    /// at the latest by [`Device::synchronize`].
    #[doc(hidden)]
    pub fn dispatch_count(&self) -> u64 {
        self.gpu_ctx().map_or(0, |ctx| ctx.lock().dispatched)
    }

    /// True when both handles refer to the same device.
    pub fn same_as(&self, other: &Device) -> bool {
        match (&self.kind, &other.kind) {
            (Kind::Cpu, Kind::Cpu) => true,
            (Kind::Gpu(a), Kind::Gpu(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Wait until every op issued on this device has finished.
    ///
    /// GPU ops are queued and run asynchronously; reading a tensor's values
    /// waits for the ops it depends on, so this is only needed for timing.
    /// Does nothing on the CPU.
    pub fn synchronize(&self) {
        if let Some(ctx) = self.gpu_ctx() {
            ctx.flush();
            let (tx, rx) = std::sync::mpsc::channel();
            ctx.queue.on_submitted_work_done(move || {
                let _ = tx.send(());
            });
            ctx.wait_for(&rx);
        }
    }

    /// The GPU context, or `None` on the CPU.
    pub(crate) fn gpu_ctx(&self) -> Option<&GpuContext> {
        match &self.kind {
            Kind::Cpu => None,
            Kind::Gpu(ctx) => Some(ctx),
        }
    }
}

impl Default for Device {
    /// Same as [`Device::best`].
    fn default() -> Self {
        Self::best()
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("name", &self.name())
            .field("backend", &self.backend())
            .finish()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

    use super::*;
    use std::sync::RwLock;

    #[test]
    fn gpu_timeout_env_value_is_seconds_zero_for_none_default_otherwise() {
        let default = Some(DEFAULT_GPU_TIMEOUT);
        assert_eq!(gpu_timeout_from_env_value(None), default);
        assert_eq!(gpu_timeout_from_env_value(Some(" ")), default);
        assert_eq!(gpu_timeout_from_env_value(Some("abc")), default);
        assert_eq!(gpu_timeout_from_env_value(Some("0")), None);
        assert_eq!(
            gpu_timeout_from_env_value(Some(" 30 ")),
            Some(Duration::from_secs(30))
        );
    }

    /// Every spelling of one off value turns fusion off.
    fn assert_turns_fusion_off(spellings: &[&str]) {
        for value in spellings {
            assert!(!fusion_from_env_value(Some(value)), "{value:?}");
        }
    }

    #[test]
    fn fusion_env_value_0_turns_fusion_off() {
        assert_turns_fusion_off(&["0", " 0\n"]);
    }

    #[test]
    fn fusion_env_value_false_turns_fusion_off() {
        assert_turns_fusion_off(&["false", "False", "FALSE", " false "]);
    }

    #[test]
    fn fusion_env_value_off_turns_fusion_off() {
        assert_turns_fusion_off(&["off", "Off", "OFF", " off\n"]);
    }

    #[test]
    fn fusion_env_value_no_turns_fusion_off() {
        assert_turns_fusion_off(&["no", "No", "NO", "\tno "]);
    }

    #[test]
    fn other_fusion_env_values_keep_fusion_on() {
        assert!(fusion_from_env_value(None), "unset");
        for value in [
            "", " ", "1", "on", "true", "yes", "00", "0.0", "none", "n", "offf", "disabled",
        ] {
            assert!(fusion_from_env_value(Some(value)), "{value:?}");
        }
    }

    #[test]
    fn unknown_fusion_env_values_are_named_with_the_accepted_ones() {
        for value in ["disabled", "none", "00", "0.0", "n", "offf", "2", " maybe "] {
            let warning = fusion_env_warning(Some(value)).expect(value);
            for part in [
                FUSION_ENV,
                value.trim(),
                "0, false, off or no",
                "1, true, on or yes",
            ] {
                assert!(warning.contains(part), "{value:?}: {warning}");
            }
        }
        for value in [
            "", "  ", "0", "False", " off\n", "NO", "1", "true", "On", "yes",
        ] {
            assert_eq!(fusion_env_warning(Some(value)), None, "{value:?}");
        }
        assert_eq!(fusion_env_warning(None), None, "unset");
    }

    /// The warning reaches stderr, once however many GPU devices the process
    /// makes. The test runs itself again with an unknown value.
    #[test]
    fn an_unknown_fusion_env_value_warns_once_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        const CHILD: &str = "FERROTENSOR_TEST_FUSION_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let gpu = crate::tensor::tests::shared_gpu();
            for _ in 0..2 {
                assert!(another_device(&gpu, |_| {}).gpu_ctx().is_some());
            }
            return;
        }
        let this = std::env::current_exe().expect("this test binary");
        let output = std::process::Command::new(this)
            .args([
                "--exact",
                "device::tests::an_unknown_fusion_env_value_warns_once_on_gpu",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env(FUSION_ENV, "disabled")
            .output()
            .expect("run this test again");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        let warnings = stderr
            .lines()
            .filter(|line| line.starts_with("ferrotensor: FERROTENSOR_FUSION="))
            .count();
        assert_eq!(warnings, 1, "{stderr}");
    }

    /// A second device on the shared adapter, with nothing compiled yet and
    /// its limits changed by `limits`. The caller holds the shared device's
    /// lock, so GPU tests still run one at a time.
    fn another_device(shared: &Device, limits: impl FnOnce(&mut wgpu::Limits)) -> Device {
        let adapter = &shared.gpu_ctx().expect("GPU device").adapter;
        let mut required_limits = adapter.limits();
        limits(&mut required_limits);
        device_on(adapter, required_limits)
    }

    /// A new device on `adapter`.
    pub(crate) fn device_on(adapter: &Adapter, required_limits: wgpu::Limits) -> Device {
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits,
            ..Default::default()
        }))
        .expect("a device on this adapter");
        Device {
            kind: Kind::Gpu(Arc::new(GpuContext::new(adapter.clone(), device, queue))),
        }
    }

    /// A new device fuses unless the environment says not to, and 1,000 runs
    /// of one chain dispatch once each and compile its kernel once, on the
    /// second run.
    #[test]
    fn a_thousand_runs_of_one_chain_compile_it_once_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let gpu = crate::tensor::tests::shared_gpu();
        let device = another_device(&gpu, |_| {});
        let ctx = device.gpu_ctx().expect("GPU device");
        let off = std::env::var("FERROTENSOR_FUSION").is_ok_and(|value| {
            ["0", "false", "off", "no"].contains(&value.trim().to_ascii_lowercase().as_str())
        });
        assert_eq!(ctx.fusion(), !off && ctx.engine.has("fused"));
        ctx.set_fusion(true);
        if !ctx.fusion() {
            return;
        }

        let x = crate::Tensor::from_data(&[-1.0, 0.5, 2.0, 3.0], &[4], &device);
        let chain = |k: f32| x.mul_scalar(k).add_scalar(-1.0).relu().add(&x);
        // `fused` runs a small chain the first time.
        assert_eq!(chain(3.0).to_vec(), [-1.0, 1.0, 7.0, 11.0]);
        assert_eq!(ctx.engine.compiled_chains(), 0);
        for _ in 1..1000 {
            assert_eq!(chain(3.0).to_vec(), [-1.0, 1.0, 7.0, 11.0]);
        }
        assert_eq!(device.dispatch_count(), 1000);
        assert_eq!(
            (ctx.engine.compiled_count(), ctx.engine.compiled_chains()),
            (1, 1)
        );
        assert_eq!(ctx.chain_runs(), 999);
        // The scalars are not part of the shape: one kernel serves them all.
        assert_eq!(chain(5.0).to_vec(), [-1.0, 2.0, 11.0, 17.0]);
        assert_eq!(ctx.engine.compiled_chains(), 1);

        // A large chain gets its kernel on its first run.
        let n = CHAIN_NOW_ELEMENTS;
        let large = crate::Tensor::from_data(&vec![2.0; n], &[n], &device);
        assert_eq!(large.neg().add_scalar(0.5).to_vec(), vec![-1.5; n]);
        assert_eq!(ctx.engine.compiled_chains(), 2);
        assert_eq!(ctx.chain_runs(), 1001);

        ctx.set_fusion(false);
        assert_eq!(chain(3.0).to_vec(), [-1.0, 1.0, 7.0, 11.0]);
        assert_eq!(device.dispatch_count(), 1006);
    }

    /// A chain whose kernel does not compile runs one dispatch per step,
    /// without a second try, and chains of other shapes still get their
    /// kernels.
    #[test]
    fn a_chain_kernel_that_does_not_compile_runs_its_chain_step_by_step_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let gpu = crate::tensor::tests::shared_gpu();
        let device = another_device(&gpu, |_| {});
        let ctx = device.gpu_ctx().expect("GPU device");
        ctx.set_fusion(true);
        if !ctx.fusion() {
            return;
        }

        // Large enough for a kernel on the first run.
        let n = CHAIN_NOW_ELEMENTS;
        let values: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
        let x = crate::Tensor::from_data(&values, &[n], &device);
        // Another factor on each run: a buffer left unwritten then holds the
        // values of an earlier one. The chain's shape stays the same.
        let check = |k: f32| {
            let want: Vec<f32> = values.iter().map(|v| (v * k + 1.0).max(0.0)).collect();
            assert_eq!(x.mul_scalar(k).add_scalar(1.0).relu().to_vec(), want);
        };
        ctx.set_fusion(false);
        check(3.0);
        ctx.set_fusion(true);

        ctx.engine.spoil_chains(true);
        check(4.0);
        ctx.engine.spoil_chains(false);
        check(5.0);
        assert_eq!((ctx.engine.compiled_chains(), ctx.chain_runs()), (0, 0));
        // Three runs of three ops, each op in its own dispatch.
        assert_eq!((ctx.step_runs(), device.dispatch_count()), (2, 9));

        let negated: Vec<f32> = values.iter().map(|v| 0.5 - v).collect();
        assert_eq!(x.neg().add_scalar(0.5).to_vec(), negated);
        assert_eq!((ctx.engine.compiled_chains(), ctx.chain_runs()), (1, 1));
        assert_eq!((ctx.step_runs(), device.dispatch_count()), (2, 10));
    }

    /// A device keeps at most 256 chain kernels and runs a new shape past
    /// that one dispatch per step, not on `fused`. Shapes that ran once and
    /// never again do not keep a later shape from its kernel.
    #[test]
    fn chain_shapes_past_the_cap_run_step_by_step_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let gpu = crate::tensor::tests::shared_gpu();
        let device = another_device(&gpu, |_| {});
        let ctx = device.gpu_ctx().expect("GPU device");
        ctx.set_fusion(true);
        if !ctx.fusion() {
            return;
        }

        let x = crate::Tensor::from_data(&[1.5; 4], &[4], &device);
        let n = CHAIN_NOW_ELEMENTS;
        let large = crate::Tensor::from_data(&vec![1.5; n], &[n], &device);
        // Two unary ops, a different pair for every `shape` below 258.
        let run = |x: &crate::Tensor, shape: u32| {
            x.unary_raw(shape % 16, 0.5, 0.25)
                .unary_raw(shape / 16, 0.5, 0.25)
                .to_vec()
        };
        let counts = || {
            (
                ctx.engine.compiled_chains(),
                ctx.chain_runs(),
                ctx.step_runs(),
                device.dispatch_count(),
            )
        };
        // 256 shapes that run once, on `fused`, and one more that runs twice.
        for shape in 0..=256 {
            run(&x, shape);
        }
        run(&x, 256);
        assert_eq!(counts(), (1, 1, 0, 258));
        // Each of these runs twice in a row and gets its kernel.
        for shape in 0..255 {
            run(&x, shape);
            run(&x, shape);
        }
        assert_eq!(counts(), (256, 256, 0, 768));
        // All 256 kernels are taken: a new shape runs step by step, small or
        // large, and a compiled one keeps its kernel.
        run(&x, 255);
        run(&large, 257);
        run(&large, 0);
        assert_eq!(counts(), (256, 257, 2, 773));
    }

    /// A group of one op has nothing to merge: it runs through `unary` or
    /// `binary`, as with fusion off.
    #[test]
    fn a_lone_op_runs_through_its_own_kernel_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let gpu = crate::tensor::tests::shared_gpu();
        let device = another_device(&gpu, |_| {});
        let ctx = device.gpu_ctx().expect("GPU device");
        ctx.set_fusion(true);
        if !ctx.fusion() {
            return;
        }
        let tensor = |data: &[f32]| crate::Tensor::from_data(data, &[data.len()], &device);

        let x = tensor(&[-1.0, 0.5, 2.0]);
        let y = x.mul_scalar(3.0);
        assert_eq!(y.to_vec(), [-3.0, 1.5, 6.0]);
        assert_eq!(x.sub(&y).to_vec(), [2.0, -1.0, -4.0]);
        assert_eq!(x.add(&x).to_vec(), [-2.0, 1.0, 4.0]);
        assert_eq!(x.clamp(-0.5, 1.0).to_vec(), [-0.5, 0.5, 1.0]);
        // The operand is dropped before the dispatch is recorded.
        assert_eq!(tensor(&[1.0, 2.0]).add_scalar(1.0).to_vec(), [2.0, 3.0]);
        assert_eq!(device.dispatch_count(), 5);
        assert_eq!(ctx.last_fused(), None);
        // `unary` and `binary`, not `fused`.
        assert_eq!(ctx.engine.compiled_count(), 2);
    }

    /// A GPU that cannot bind the `fused` kernel's buffers runs every
    /// element-wise op on its own, never an error, even with fusion asked for.
    #[test]
    fn a_gpu_without_room_for_the_fused_kernel_runs_unfused_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let gpu = crate::tensor::tests::shared_gpu();
        let small = another_device(&gpu, |limits| {
            limits.max_storage_buffers_per_shader_stage = FUSED_STORAGE_BINDINGS - 1;
        });
        let ctx = small.gpu_ctx().expect("GPU device");
        ctx.set_fusion(true);
        assert!(!ctx.fusion());

        let x = crate::Tensor::from_data(&[1.0, 2.0, 3.0], &[3], &small);
        let y = x.add(&x).mul_scalar(3.0).sub(&x);
        assert_eq!(y.to_vec(), vec![5.0, 10.0, 15.0]);
        assert_eq!(small.dispatch_count(), 3);
        assert_eq!(ctx.last_fused(), None);
    }

    #[test]
    fn wait_on_channel_gives_up_after_the_limit_then_fails_at_once() {
        let (_tx, rx) = std::sync::mpsc::channel::<u32>();
        let stalled = AtomicBool::new(false);
        let first = wait_on_channel(&rx, Some(Duration::from_millis(30)), &stalled, || {});
        assert!(
            matches!(first, Err(WaitFailure::Stalled(w)) if w >= Duration::from_millis(30)),
            "{first:?}"
        );
        let mut polled = false;
        let start = Instant::now();
        let second = wait_on_channel(&rx, Some(Duration::from_secs(600)), &stalled, || {
            polled = true;
        });
        assert_eq!(second, Err(WaitFailure::Stalled(Duration::ZERO)));
        assert!(!polled && start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn wait_on_channel_returns_the_value_and_reports_a_dropped_sender() {
        let (tx, rx) = std::sync::mpsc::channel::<u32>();
        tx.send(7).expect("receiver alive");
        let stalled = AtomicBool::new(false);
        assert_eq!(wait_on_channel(&rx, None, &stalled, || {}), Ok(7));
        drop(tx);
        assert_eq!(
            wait_on_channel(&rx, None, &stalled, || {}),
            Err(WaitFailure::Disconnected)
        );
    }

    fn storage() -> Arc<Storage> {
        Arc::new(Storage::Cpu(RwLock::new(Vec::new())))
    }

    fn step(inputs: &[&Arc<Storage>], output: &Arc<Storage>) -> ElementwiseStep {
        ElementwiseStep {
            kind: inputs.len() as u32 - 1,
            op: 0,
            a: 0.0,
            b: 0.0,
            inputs: inputs.iter().map(|s| Arc::clone(s)).collect(),
            output: Arc::clone(output),
            n: 4,
        }
    }

    /// The store word of each unary or binary instruction, in order.
    fn stores(program: &[u32]) -> Vec<u32> {
        program
            .chunks(8)
            .filter(|w| w[0] != FUSED_LOAD)
            .map(|w| w[7])
            .collect()
    }

    #[test]
    fn a_chain_whose_intermediates_are_dropped_stores_only_its_result() {
        let x = storage();
        let mut group = FusionGroup::new(4);
        let mut y = Arc::clone(&x);
        for _ in 0..100 {
            let next = storage();
            assert!(group.join(&step(&[&y], &next)));
            y = next;
        }
        let (slots, program) = group.finish().expect("y holds a result");
        assert_eq!(slots.len(), 2);
        assert!(Arc::ptr_eq(&slots[0], &x) && Arc::ptr_eq(&slots[1], &y));
        assert_eq!(program.len(), 101 * 8, "one load and 100 steps");
        let mut expected = vec![NO_STORE; 100];
        expected[99] = 1;
        assert_eq!(stores(&program), expected);
    }

    #[test]
    fn held_results_take_slots_and_are_all_stored() {
        let x = storage();
        let mut group = FusionGroup::new(4);
        let mut kept = vec![Arc::clone(&x)];
        for _ in 0..FUSED_SLOTS {
            let next = storage();
            if !group.join(&step(&[kept.last().unwrap()], &next)) {
                break;
            }
            kept.push(next);
        }
        assert_eq!(kept.len(), FUSED_SLOTS, "x and six held results");

        // Dropping a held result frees its slot for one more step, and that
        // result is not stored.
        drop(kept.remove(3));
        let next = storage();
        assert!(group.join(&step(&[kept.last().unwrap()], &next)));
        kept.push(next);

        let (slots, program) = group.finish().expect("results are held");
        assert_eq!(slots.len(), FUSED_SLOTS);
        let stores = stores(&program);
        assert_eq!(stores.len(), 7);
        assert_eq!(stores[2], NO_STORE, "the dropped result");
        let written: Vec<&Arc<Storage>> = stores
            .iter()
            .filter(|&&s| s != NO_STORE)
            .map(|&s| &slots[s as usize])
            .collect();
        assert_eq!(written.len(), 6);
        for (slot, held) in written.iter().zip(&kept[1..]) {
            assert!(Arc::ptr_eq(slot, held));
        }
    }

    #[test]
    fn a_dropped_input_keeps_its_slot() {
        let mut group = FusionGroup::new(4);
        let mut y = storage();
        let mut steps = 0;
        for _ in 0..FUSED_SLOTS {
            let w = storage();
            let next = storage();
            if !group.join(&step(&[&y, &w], &next)) {
                break;
            }
            y = next;
            steps += 1;
        }
        // Slots: the first y and four w, all dropped, and the last result.
        assert_eq!(steps, 4);
        let (slots, program) = group.finish().expect("y holds a result");
        assert_eq!(slots.len(), 6);
        assert_eq!(stores(&program), [NO_STORE, NO_STORE, NO_STORE, 5]);
    }

    #[test]
    fn an_input_on_both_sides_is_loaded_once() {
        let x = storage();
        let out = storage();
        let mut group = FusionGroup::new(4);
        assert!(group.join(&step(&[&x, &x], &out)));
        let (slots, program) = group.finish().expect("out is held");
        assert_eq!(slots.len(), 2);
        assert_eq!(program.len(), 2 * 8);
        let (load, add) = program.split_at(8);
        assert_eq!(load[0], FUSED_LOAD);
        assert_eq!((add[2], add[3]), (load[4], load[4]));
    }

    #[test]
    fn a_group_whose_results_are_all_dropped_records_nothing() {
        let x = storage();
        let mut group = FusionGroup::new(4);
        assert!(group.join(&step(&[&x], &storage())));
        assert!(group.finish().is_none());
    }

    #[test]
    fn a_step_of_another_length_does_not_join() {
        let x = storage();
        let out = storage();
        let mut group = FusionGroup::new(4);
        let mut other = step(&[&x], &out);
        other.n = 5;
        assert!(!group.join(&other));
    }
}
