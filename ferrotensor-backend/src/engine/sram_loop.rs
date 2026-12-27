//! The persistent loop: K steps of norm, linear or gated update and
//! activation on a hidden state, run in workgroup memory by one kernel, and
//! its backward, whose memory does not grow with K.
//!
//! One step, for each row of H values, with `m = 1 / sqrt(mean(h^2) + eps)`:
//! `n = m h s`, `a = n W + b`, then `u = a` or, gated, `silu(n Wg + bg) a`,
//! and `h' = act(u)` or, residual, `h' = h + act(u)`.
//!
//! A workgroup owns a few whole rows, so the width H is bounded by the
//! device's workgroup memory. [`ComputeEngine::sram_loop_check`] says whether
//! the kernels run given shapes. Running them is not always the faster way:
//! [`ComputeEngine::sram_loop_takes_kernels`] says where the tape takes them,
//! and everywhere else it runs the same steps as the ordinary ops.
//!
//! A forward that will be run back,
//! [`ComputeEngine::sram_loop_forward_train`], also saves the input state and
//! the linear outputs of its first eight steps in one buffer whose size does
//! not depend on K. Up to eight steps the backward reads them; above that it
//! recomputes every state.
//!
//! No dispatch is to run long enough for a driver's watchdog: rows beyond what
//! one dispatch should take go to further dispatches, each submitted on its
//! own, and a loop too long for one workgroup is refused.

use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex, PoisonError};

use super::{grid, uniform_buffer, Arg, ComputeEngine, Kernel, Scratch};
use crate::{DType, UnifiedTensor, WgpuContext};

const COMMON: &str = include_str!("../shaders/sram_loop_common.wgsl");
const FORWARD: &str = include_str!("../shaders/sram_loop_forward.wgsl");
const BACKWARD: &str = include_str!("../shaders/sram_loop_backward.wgsl");

/// Lanes asked of a workgroup; a device that allows fewer gives fewer.
const LANES: u32 = 64;
/// The most states the backward keeps in workgroup memory besides h0.
const MAX_SLOTS: u32 = 3;
/// The steps a training forward saves for its backward, the most the tape
/// takes as kernels. The buffer has this many places whatever K is.
const SAVED_STEPS: u32 = 8;
// The bounds on work are in multiply-adds, one for each weight a row reads.
/// The most one workgroup does in one dispatch. A workgroup cannot be split,
/// so a loop that needs more is refused and runs as ordinary ops.
const MAX_GROUP_WORK: u64 = 1 << 30;
/// The most one dispatch does; more rows go to more dispatches. Windows by
/// default resets a device that does not yield for 2 seconds (`TdrDelay`), and
/// a GPU that reads over 1.1 billion weights a second is done by then.
const MAX_DISPATCH_WORK: u64 = 1 << 31;
/// What one product of a workgroup's rows and a matrix counts as at least: the
/// norm and the barriers of a step take time however narrow the rows are.
const MIN_PRODUCT_WORK: u64 = 1 << 12;
/// The most slices of the backward's partial weight gradients.
const MAX_SLICES: u64 = 256;
/// Bytes the slices take together, unless one slice alone is larger.
const MAX_PART_BYTES: u64 = 32 << 20;
/// The fewest chunks of rows a dispatch of the backward should run side by
/// side, where there are that many. A wide row has a large slice and leaves
/// room for few under `MAX_PART_BYTES`, so that the backward runs nearly a
/// chunk at a time.
const MIN_BACKWARD_GROUPS: u64 = 16;
// The shapes the tape runs as kernels, from the only GPU that was timed: an
// NVIDIA L4 (Vulkan), a gated SiLU step, the kernels called directly against
// the ordinary ones. Metal and DX12 are not timed.
/// The widest row. At 64 values a row the kernels were faster than the
/// ordinary ones and at 256 slower; no other width up to 256 is measured.
const TAPE_MAX_WIDTH: u32 = 64;
/// The most rows: the L4 was timed with 1 and 64.
const TAPE_MAX_ROWS: u32 = 64;
/// The steps. At 64 values one step was slower (forward and backward together
/// 0.53 to 0.65 times as fast as the ordinary kernels) and 4 and 8 were faster
/// (1.13 to 1.39 times). 2 and 3 are not measured, and neither is more than 8,
/// where the backward replays ever more states.
const TAPE_STEPS: RangeInclusive<u32> = 4..=8;

/// The activation of a loop step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopAct {
    /// `x`.
    Identity,
    /// `max(x, 0)`.
    Relu,
    /// `x sigmoid(x)`.
    Silu,
    /// GELU in its tanh approximation.
    GeluTanh,
    /// GELU of the error function.
    GeluErf,
}

impl LoopAct {
    /// The WGSL of the activation at `x`, and of what it passes back of
    /// `lam`, the gradient of its output.
    fn wgsl(self) -> (&'static str, &'static str) {
        match self {
            Self::Identity => ("x", "lam"),
            // Nothing where the unit is off, of an infinite `lam` too, as the
            // ordinary ReLU backward gives.
            Self::Relu => (
                "sl_relu(x)",
                "select(vec4<f32>(0.0), lam, x > vec4<f32>(0.0))",
            ),
            Self::Silu => ("sl_silu(x)", "lam * sl_silu_slope(x)"),
            Self::GeluTanh => ("sl_gelu_tanh(x)", "lam * sl_gelu_tanh_slope(x)"),
            Self::GeluErf => ("sl_gelu_erf(x)", "lam * sl_gelu_erf_slope(x)"),
        }
    }
}

/// How the loop steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopSpec {
    /// K, at least 1.
    pub steps: u32,
    /// Added to each row's mean square before the root in its norm.
    pub eps: f32,
    /// The activation of the update.
    pub act: LoopAct,
    /// Each step adds its activation to the state instead of replacing it.
    pub residual: bool,
}

/// The weights every step of the loop shares, all f32.
#[derive(Debug, Clone, Copy)]
pub struct LoopWeights<'a> {
    /// RMSNorm scale `[H]`.
    pub norm: &'a UnifiedTensor,
    /// Update matrix `[H, H]`: the update starts from `n @ linear + bias`.
    pub linear: &'a UnifiedTensor,
    /// `[H]`.
    pub bias: &'a UnifiedTensor,
    /// Gate matrix `[H, H]` and bias `[H]`: the update is then
    /// `silu(n @ gate + gate_bias) * (n @ linear + bias)`.
    pub gate: Option<(&'a UnifiedTensor, &'a UnifiedTensor)>,
}

/// The gradients [`ComputeEngine::sram_loop_backward`] returns, each in the
/// shape of the tensor it belongs to.
#[derive(Debug, Clone)]
pub struct LoopGrads {
    /// Of the input state h.
    pub hidden: UnifiedTensor,
    /// Of the norm scale.
    pub norm: UnifiedTensor,
    /// Of the update matrix.
    pub linear: UnifiedTensor,
    /// Of the bias.
    pub bias: UnifiedTensor,
    /// Of the gate matrix and bias.
    pub gate: Option<(UnifiedTensor, UnifiedTensor)>,
}

/// What [`ComputeEngine::sram_loop_forward_train`] keeps for
/// [`ComputeEngine::sram_loop_backward_train`]: the call's spec and shapes
/// and, where the device holds them, the input state and linear outputs of its
/// first eight steps.
#[derive(Debug, Clone)]
pub struct LoopSaved {
    spec: LoopSpec,
    dims: Dims,
    /// h, a and, gated, g of each of the eight places, each `[M, H]`, in the
    /// order the shaders index them; `None` when the backward recomputes.
    steps: Option<UnifiedTensor>,
}

impl LoopSaved {
    /// Whether the backward reads what was saved instead of recomputing.
    #[doc(hidden)]
    pub fn reads_saved_steps(&self) -> bool {
        self.steps.is_some() && self.spec.steps <= SAVED_STEPS
    }
}

/// Why a loop call did not run as a kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SramLoopError {
    /// The arguments are wrong: a shape, a type or the spec.
    Input(String),
    /// The arguments are right, but the kernels cannot run them on this
    /// device; the ordinary ops can.
    Unsupported(String),
}

impl std::fmt::Display for SramLoopError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(why) => write!(f, "sram_loop: {why}"),
            Self::Unsupported(why) => write!(f, "sram_loop: no kernel for this call: {why}"),
        }
    }
}

impl std::error::Error for SramLoopError {}

/// Rows M, width H and the gate of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dims {
    rows: u32,
    hidden: u32,
    gated: bool,
}

fn elements(t: &UnifiedTensor) -> usize {
    t.shape.iter().product()
}

/// Checks every shape and type of a call.
fn dims(
    h: &UnifiedTensor,
    weights: &LoopWeights<'_>,
    spec: LoopSpec,
) -> Result<Dims, SramLoopError> {
    let wrong = |why: String| Err(SramLoopError::Input(why));
    if spec.steps == 0 {
        return wrong("steps must be at least 1".into());
    }
    let hidden = h.shape.last().copied().unwrap_or(0);
    let len = elements(h);
    if hidden == 0 || len == 0 {
        return wrong(format!("h needs rows of values, has shape {:?}", h.shape));
    }
    let gate = weights.gate.map(|(matrix, _)| matrix);
    let gate_bias = weights.gate.map(|(_, bias)| bias);
    let tensors = [
        ("h", Some(h)),
        ("norm", Some(weights.norm)),
        ("linear", Some(weights.linear)),
        ("bias", Some(weights.bias)),
        ("gate", gate),
        ("gate bias", gate_bias),
    ];
    for (name, t) in tensors {
        if let Some(t) = t.filter(|t| t.dtype != DType::FP32) {
            return wrong(format!("{name} is {:?}, the loop takes f32", t.dtype));
        }
    }
    for (name, t) in [("linear", Some(weights.linear)), ("gate", gate)] {
        if let Some(t) = t.filter(|t| t.shape != [hidden, hidden]) {
            return wrong(format!(
                "{name} has shape {:?}, needs [{hidden}, {hidden}]",
                t.shape
            ));
        }
    }
    for (name, t) in [
        ("norm", Some(weights.norm)),
        ("bias", Some(weights.bias)),
        ("gate bias", gate_bias),
    ] {
        if let Some(t) = t.filter(|t| elements(t) != hidden) {
            return wrong(format!("{name} has {} values, needs {hidden}", elements(t)));
        }
    }
    match (u32::try_from(len / hidden), u32::try_from(hidden)) {
        (Ok(rows), Ok(hidden)) => Ok(Dims {
            rows,
            hidden,
            gated: gate.is_some(),
        }),
        _ => wrong(format!("shape {:?} is too large", h.shape)),
    }
}

/// [`dims`], and `out` is f32 of `h`'s size in a buffer of its own.
fn forward_dims(
    h: &UnifiedTensor,
    weights: &LoopWeights<'_>,
    spec: LoopSpec,
    out: &UnifiedTensor,
) -> Result<Dims, SramLoopError> {
    let dims = dims(h, weights, spec)?;
    if out.dtype != DType::FP32 || elements(out) != elements(h) {
        return Err(SramLoopError::Input(format!(
            "out must be f32 of shape {:?}, is {:?} {:?}",
            h.shape, out.dtype, out.shape
        )));
    }
    let mut read = vec![h, weights.norm, weights.linear, weights.bias];
    if let Some((matrix, bias)) = weights.gate {
        read.extend([matrix, bias]);
    }
    if read.iter().any(|t| t.buffer() == out.buffer()) {
        return Err(SramLoopError::Input(
            "out shares a buffer with an input".into(),
        ));
    }
    Ok(dims)
}

/// [`dims`], and `grad_out` is f32 of `h`'s size.
fn backward_dims(
    h: &UnifiedTensor,
    weights: &LoopWeights<'_>,
    spec: LoopSpec,
    grad_out: &UnifiedTensor,
) -> Result<Dims, SramLoopError> {
    let dims = dims(h, weights, spec)?;
    if grad_out.dtype != DType::FP32 || elements(grad_out) != elements(h) {
        return Err(SramLoopError::Input(format!(
            "grad_out must be f32 of shape {:?}, is {:?} {:?}",
            h.shape, grad_out.dtype, grad_out.shape
        )));
    }
    Ok(dims)
}

/// How the workgroups of one kernel split a loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Plan {
    lanes: u32,
    /// Rows one workgroup owns.
    rows: u32,
    /// States the backward keeps besides h0; 0 for the forward.
    slots: u32,
    /// The backward keeps the factors of every saved step in workgroup memory
    /// and writes each weight gradient once a chunk.
    once: bool,
    /// The backward step's row sums are spread over the lanes.
    spread: bool,
}

/// Bytes the kernel's workgroup arrays take, counted as the workgroup storage
/// limit counts them.
fn workgroup_bytes(plan: Plan, h4: u32, gated: bool, backward: bool) -> u64 {
    let rows = u64::from(plan.rows);
    let array = 16 * rows * u64::from(h4);
    let scalars = (4 * rows).div_ceil(16) * 16;
    // The backward's w_m and w_dot, or w_m and a part of a row sum per lane.
    let sums = if plan.spread {
        scalars + (4 * u64::from(plan.lanes)).div_ceil(16) * 16
    } else {
        2 * scalars
    };
    if plan.once {
        // w_h, w_n, w_lam, then w_nk, w_da, (w_dg) of every saved step, w_ds,
        // and the row sums
        let factors = u64::from(SAVED_STEPS) * (2 + u64::from(gated));
        array * (3 + factors) + 16 * u64::from(h4) + sums
    } else if backward {
        // w_ck, w_h, w_n, w_lam, w_da, (w_dg), and the row sums
        array * (u64::from(plan.slots) + 4 + u64::from(gated)) + sums
    } else {
        // w_h, w_n, w_m
        2 * array + scalars
    }
}

/// The plan for rows of `4 * h4` values, or `None` when one row does not fit.
/// A workgroup owns enough rows to give every lane work, as far as they fit,
/// and the backward then keeps as many states as still fit.
fn plan(h4: u32, max_lanes: u32, max_bytes: u32, gated: bool, backward: bool) -> Option<Plan> {
    let lanes = max_lanes.clamp(1, LANES);
    let fits = |rows, slots| {
        let plan = Plan {
            lanes,
            rows,
            slots,
            once: false,
            spread: false,
        };
        workgroup_bytes(plan, h4, gated, backward) <= u64::from(max_bytes)
    };
    let wanted = lanes.div_ceil(h4.max(1));
    let rows = (1..=wanted).rev().find(|&rows| fits(rows, 0))?;
    let slots = if backward {
        (0..=MAX_SLOTS).rev().find(|&slots| fits(rows, slots))?
    } else {
        0
    };
    Some(Plan {
        lanes,
        rows,
        slots,
        once: false,
        spread: false,
    })
}

/// The backward plan with the step's row sums spread over the lanes, where the
/// parts of them still fit.
fn with_spread(plan: Plan, h4: u32, gated: bool, max_bytes: u32) -> Plan {
    let spread = Plan {
        spread: true,
        ..plan
    };
    if workgroup_bytes(spread, h4, gated, true) <= u64::from(max_bytes) {
        spread
    } else {
        plan
    }
}

/// The plan of a backward that reads the saved steps: it recomputes none, so it
/// keeps no state, and it writes the weight gradients once a chunk where the
/// factors of every saved step fit.
fn saved_plan(plan: Plan, h4: u32, gated: bool, max_bytes: u32) -> Plan {
    let once = Plan {
        slots: 0,
        once: true,
        ..plan
    };
    let fits = workgroup_bytes(once, h4, gated, true) <= u64::from(max_bytes);
    Plan { once: fits, ..once }
}

/// Bytes of the buffer a training forward saves its steps into.
fn saved_bytes(dims: Dims) -> u64 {
    let kinds = 2 + u64::from(dims.gated);
    (4 * u64::from(SAVED_STEPS) * kinds)
        .saturating_mul(u64::from(dims.rows))
        .saturating_mul(u64::from(dims.hidden))
}

/// Matrix-vector products one row costs the backward with a kept state every
/// `stride` steps: three per step, plus the forward steps that fill and replay
/// the kept states.
fn backward_matvecs(steps: u32, stride: u32) -> u64 {
    let (k, s) = (u64::from(steps), u64::from(stride.max(1)));
    let (full, rest) = (k / s, k % s);
    let kept = k.saturating_sub(1) / s * s;
    let replayed = full
        .saturating_mul(s * (s - 1) / 2)
        .saturating_add(rest * rest.saturating_sub(1) / 2);
    (3 * k).saturating_add(kept).saturating_add(replayed)
}

/// vec4s of one workgroup's partial gradients: dW and, gated, dWg, each
/// `H x H4`, then ds, db and, gated, dbg, each `H4`. The shader's `AT_*`
/// constants name the same places.
fn slice_len(h4: u32, gated: bool) -> u64 {
    let h4 = u64::from(h4);
    let matrices = 1 + u64::from(gated);
    matrices * 4 * h4 * h4 + (matrices + 1) * h4
}

/// Whether `rows` rows of `hidden` values run for `steps` steps are within the
/// shapes the tape takes as kernels.
fn measured_faster(hidden: u32, rows: u32, steps: u32) -> bool {
    hidden <= TAPE_MAX_WIDTH && rows <= TAPE_MAX_ROWS && TAPE_STEPS.contains(&steps)
}

/// Slices of the backward's partial gradients for `chunks` chunks of rows: one
/// each, as far as `MAX_SLICES`, `MAX_PART_BYTES` and a binding of `binding`
/// bytes allow, and at least one. `slice` is in vec4s.
fn slice_count(chunks: u32, slice: u64, binding: u64) -> u64 {
    u64::from(chunks)
        .min(MAX_SLICES)
        .min(MAX_PART_BYTES / (16 * slice))
        .min(binding / (16 * slice))
        .max(1)
}

/// Chunks of rows that `bound` multiply-adds hold, at least one.
fn chunks_within(bound: u64, chunk_work: u64) -> u32 {
    u32::try_from(bound / chunk_work.max(1))
        .unwrap_or(u32::MAX)
        .max(1)
}

/// What a kernel is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    backward: bool,
    hidden: u32,
    plan: Plan,
    gated: bool,
    act: LoopAct,
    residual: bool,
    /// The forward saves its steps, or the backward reads them.
    saved: bool,
}

/// The WGSL module of `key`: its sizes and activation, then the shared step
/// and the forward or the backward, with the blocks of the other variants left
/// out.
fn source(key: Key) -> String {
    let (act, back) = key.act.wgsl();
    let mut src = format!(
        "const H: u32 = {}u;\nconst H4: u32 = {}u;\nconst R: u32 = {}u;\n\
         const WG: u32 = {}u;\nconst SLOTS: u32 = {}u;\nconst RESIDUAL: bool = {};\n\
         const SAVED: u32 = {SAVED_STEPS}u;\nconst KINDS: u32 = {}u;\n\
         fn loop_act(x: vec4<f32>) -> vec4<f32> {{\n    return {act};\n}}\n\
         fn loop_back(lam: vec4<f32>, x: vec4<f32>) -> vec4<f32> {{\n    return {back};\n}}\n",
        key.hidden,
        key.hidden / 4,
        key.plan.rows,
        key.plan.lanes,
        key.plan.slots,
        key.residual,
        2 + u32::from(key.gated),
    );
    let body = if key.backward { BACKWARD } else { FORWARD };
    for part in [COMMON, body] {
        // The open blocks, outermost first; a line is kept when all are on.
        let mut open = Vec::new();
        for line in part.lines() {
            match line.trim() {
                "//#gated" => open.push(key.gated),
                "//#plain" => open.push(!key.gated),
                "//#slots" => open.push(key.plan.slots > 0),
                "//#saved" => open.push(key.saved),
                "//#unsaved" => open.push(!key.saved),
                "//#once" => open.push(key.plan.once),
                "//#stepwise" => open.push(!key.plan.once),
                "//#spread" => open.push(key.plan.spread),
                "//#perrow" => open.push(!key.plan.spread),
                "//#end" => {
                    open.pop();
                }
                _ if open.iter().all(|&on| on) => {
                    src.push_str(line);
                    src.push('\n');
                }
                _ => {}
            }
        }
    }
    src
}

/// The pipelines of one key: the loop, and the backward's sum of its slices.
pub(super) struct Kernels {
    main: Kernel,
    reduce: Option<Kernel>,
}

/// The kernels of one engine, compiled on first use; a refusal is kept too.
pub(super) type Cache = Mutex<HashMap<Key, Result<Arc<Kernels>, String>>>;

fn compile(ctx: &WgpuContext, key: Key) -> Result<Kernels, String> {
    let src = source(key);
    let entry = if key.backward {
        "sram_loop_backward"
    } else {
        "sram_loop_forward"
    };
    let module = ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, entry, src))?;
    ctx.catch_errors(|| Kernels {
        main: Kernel::new(ctx, &module, entry),
        reduce: key
            .backward
            .then(|| Kernel::new(ctx, &module, "sram_loop_reduce")),
    })
}

/// The parameters of one dispatch, in a uniform buffer on every device. With
/// immediates, llvmpipe (Mesa 25.2.8, LLVM 20.1.2, aarch64) crashed in the
/// code it compiled for some of these kernels, at rows of 48 values and more;
/// with a uniform buffer the same kernels run.
fn params(ctx: &WgpuContext, words: &[u32]) -> Scratch {
    Scratch(uniform_buffer(ctx, bytemuck::cast_slice(words)))
}

/// How one direction of a call runs.
struct Route {
    plan: Plan,
    kernels: Arc<Kernels>,
    /// Steps between the states the backward keeps; K for the forward.
    stride: u32,
    /// Multiply-adds a workgroup runs for its rows.
    chunk_work: u64,
}

impl ComputeEngine {
    fn sram_loop_kernels(&self, ctx: &WgpuContext, key: Key) -> Result<Arc<Kernels>, String> {
        self.sram_loop
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert_with(|| {
                compile(ctx, key)
                    .map(Arc::new)
                    .inspect_err(|e| log::warn!("sram_loop: the device refused a kernel: {e}"))
            })
            .clone()
    }

    /// The plan and kernels of one direction, or why it cannot run. `saved`
    /// asks for the forward that saves its steps or the backward that reads
    /// them.
    fn sram_loop_route(
        &self,
        ctx: &WgpuContext,
        dims: Dims,
        spec: LoopSpec,
        backward: bool,
        saved: bool,
    ) -> Result<Route, SramLoopError> {
        let no = |why: String| {
            log::debug!("sram_loop: no kernel: {why}");
            SramLoopError::Unsupported(why)
        };
        if !dims.hidden.is_multiple_of(4) {
            return Err(no(format!("{} is not a multiple of 4", dims.hidden)));
        }
        let h4 = dims.hidden / 4;
        let limits = ctx.device.limits();
        let gates = u32::from(dims.gated);
        let buffers = match (backward, saved) {
            (false, false) => 5 + 2 * gates,
            (false, true) => 6 + 2 * gates,
            (true, false) => 7 + 2 * gates,
            // h, the bias and the gate bias are not read.
            (true, true) => 6 + gates,
        };
        if buffers > limits.max_storage_buffers_per_shader_stage {
            return Err(no(format!(
                "needs {buffers} storage buffers per stage, this device allows {}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        let profile = ctx.profile();
        let Some(plan) = plan(
            h4,
            profile.max_workgroup_threads,
            profile.max_workgroup_storage_bytes,
            dims.gated,
            backward,
        ) else {
            return Err(no(format!(
                "a row of {} values does not fit {} bytes of workgroup memory",
                dims.hidden, profile.max_workgroup_storage_bytes
            )));
        };
        // A backward that reads the saved steps needs two products a step.
        let plan = if backward && saved {
            saved_plan(plan, h4, dims.gated, profile.max_workgroup_storage_bytes)
        } else {
            plan
        };
        let plan = if backward {
            with_spread(plan, h4, dims.gated, profile.max_workgroup_storage_bytes)
        } else {
            plan
        };
        let (stride, matvecs) = match (backward, saved) {
            (false, _) => (spec.steps, u64::from(spec.steps)),
            (true, true) => (spec.steps, 2 * u64::from(spec.steps)),
            (true, false) => {
                let stride = spec.steps.div_ceil(plan.slots + 1);
                (stride, backward_matvecs(spec.steps, stride))
            }
        };
        if saved {
            let bytes = saved_bytes(dims);
            let binding = limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size);
            if bytes > binding {
                return Err(no(format!(
                    "{bytes} bytes of saved steps are more than a binding may be"
                )));
            }
        }
        let chunk_work = u64::from(plan.rows.min(dims.rows))
            .saturating_mul(u64::from(dims.hidden) * u64::from(dims.hidden))
            .saturating_mul(1 + u64::from(dims.gated))
            .max(MIN_PRODUCT_WORK)
            .saturating_mul(matvecs);
        if chunk_work > MAX_GROUP_WORK {
            return Err(no(format!(
                "{} steps of {} values are too much work for one dispatch",
                spec.steps, dims.hidden
            )));
        }
        if backward {
            let bytes = 16 * slice_len(h4, dims.gated);
            if bytes
                > limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size)
            {
                return Err(no(format!(
                    "a {bytes}-byte gradient slice is larger than a binding may be"
                )));
            }
        }
        let key = Key {
            backward,
            hidden: dims.hidden,
            plan,
            gated: dims.gated,
            act: spec.act,
            residual: spec.residual,
            saved,
        };
        let kernels = self.sram_loop_kernels(ctx, key).map_err(no)?;
        Ok(Route {
            plan,
            kernels,
            stride,
            chunk_work,
        })
    }

    /// Checks that [`sram_loop_forward`](Self::sram_loop_forward), and with
    /// `train` also [`sram_loop_backward`](Self::sram_loop_backward), can run
    /// these shapes on this device, compiling the kernels they need.
    ///
    /// # Errors
    ///
    /// [`SramLoopError::Input`] for shapes, types or a spec the loop does not
    /// take. [`SramLoopError::Unsupported`] when only the kernels cannot run
    /// them: rows too wide for the workgroup memory or not a multiple of 4,
    /// too few storage buffers per stage, a loop too long for one dispatch, or
    /// a kernel the device refuses.
    pub fn sram_loop_check(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        train: bool,
    ) -> Result<(), SramLoopError> {
        let dims = dims(h, weights, spec)?;
        self.sram_loop_route(ctx, dims, spec, false, false)?;
        if train {
            self.sram_loop_route(ctx, dims, spec, true, false)?;
        }
        Ok(())
    }

    /// Whether the tape runs this call as kernels: they can run it, with the
    /// backward too when `train`, as
    /// [`sram_loop_check`](Self::sram_loop_check) says, and its shape is within
    /// the bounds set by timings on an NVIDIA L4 (Vulkan): rows of at most 64
    /// values, at most 64 rows and 4 to 8 steps. Where this is false,
    /// `Tensor::sram_loop` runs the same steps as the ordinary ops.
    ///
    /// # Errors
    ///
    /// [`SramLoopError::Input`] for shapes, types or a spec the loop does not
    /// take.
    pub fn sram_loop_takes_kernels(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        train: bool,
    ) -> Result<bool, SramLoopError> {
        // Shapes first: a wrong one is an error at any size.
        let dims = dims(h, weights, spec)?;
        if !measured_faster(dims.hidden, dims.rows, spec.steps) {
            return Ok(false);
        }
        match self.sram_loop_check(ctx, h, weights, spec, train) {
            Ok(()) => Ok(true),
            Err(SramLoopError::Unsupported(_)) => Ok(false),
            Err(wrong) => Err(wrong),
        }
    }

    /// Whether the backward of these shapes runs side by side: a dispatch of it
    /// takes at least 16 chunks of rows, or all of them.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_check`](Self::sram_loop_check) with `train`.
    pub fn sram_loop_backward_is_parallel(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
    ) -> Result<bool, SramLoopError> {
        let dims = dims(h, weights, spec)?;
        let route = self.sram_loop_route(ctx, dims, spec, true, false)?;
        let chunks = dims.rows.div_ceil(route.plan.rows);
        let slice = slice_len(dims.hidden / 4, dims.gated);
        let binding = ctx.device.limits().max_storage_buffer_binding_size;
        let bounded = chunks_within(MAX_DISPATCH_WORK, route.chunk_work);
        let at_once = slice_count(chunks, slice, binding).min(u64::from(bounded));
        Ok(at_once >= u64::from(chunks).min(MIN_BACKWARD_GROUPS))
    }

    /// Runs `spec.steps` steps of the loop on `h [..., H]` and writes the last
    /// state to `out`. That is one dispatch; rows that are more work than one
    /// dispatch should take are split over several, each submitted on its own
    /// unless the context holds its work.
    ///
    /// Above 64 values a row this is slower than the ordinary kernels, and at
    /// one step it is no faster than they are. On an NVIDIA L4 (Vulkan), with a
    /// gated step, K = 8 and 1 and 64 rows, it ran 3.39 to 3.83 times as fast
    /// as they did at 64 values; wider states (256 and 1024 values) were slower
    /// in direct engine calls, and `Tensor::sram_loop` runs those as the
    /// ordinary ops. Metal and DX12 are not measured.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_check`](Self::sram_loop_check), and
    /// [`SramLoopError::Input`] when `out` is not f32 of `h`'s size or shares
    /// a buffer with an input. Nothing is recorded then.
    pub fn sram_loop_forward(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        out: &UnifiedTensor,
    ) -> Result<(), SramLoopError> {
        self.sram_loop_forward_split(ctx, h, weights, spec, out, MAX_DISPATCH_WORK)
    }

    /// [`sram_loop_forward`](Self::sram_loop_forward) with `max_dispatch_work`
    /// multiply-adds as the bound on one dispatch, for tests of where it splits.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_forward`](Self::sram_loop_forward).
    #[doc(hidden)]
    pub fn sram_loop_forward_split(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        out: &UnifiedTensor,
        max_dispatch_work: u64,
    ) -> Result<(), SramLoopError> {
        let dims = forward_dims(h, weights, spec, out)?;
        let route = self.sram_loop_route(ctx, dims, spec, false, false)?;
        self.run_loop_forward(
            ctx,
            h,
            weights,
            spec,
            out,
            dims,
            &route,
            None,
            max_dispatch_work,
        );
        Ok(())
    }

    /// [`sram_loop_forward`](Self::sram_loop_forward) for a call that will be
    /// run back with
    /// [`sram_loop_backward_train`](Self::sram_loop_backward_train): it also
    /// saves the input state and linear outputs of the first eight steps, in
    /// one buffer whose size depends on the rows and their width and not on
    /// the number of steps. Where the device cannot hold that buffer it saves
    /// nothing, and the backward recomputes.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_forward`](Self::sram_loop_forward).
    pub fn sram_loop_forward_train(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        out: &UnifiedTensor,
    ) -> Result<LoopSaved, SramLoopError> {
        self.sram_loop_forward_train_split(ctx, h, weights, spec, out, MAX_DISPATCH_WORK)
    }

    /// [`sram_loop_forward_train`](Self::sram_loop_forward_train) with
    /// `max_dispatch_work` multiply-adds as the bound on one dispatch, for
    /// tests of where it splits.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_forward`](Self::sram_loop_forward).
    #[doc(hidden)]
    pub fn sram_loop_forward_train_split(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        out: &UnifiedTensor,
        max_dispatch_work: u64,
    ) -> Result<LoopSaved, SramLoopError> {
        let dims = forward_dims(h, weights, spec, out)?;
        let (route, steps) = match self.sram_loop_route(ctx, dims, spec, false, true) {
            Ok(route) => {
                // Within a binding, or the route would have been refused.
                let values = (saved_bytes(dims) / 4) as usize;
                (route, Some(UnifiedTensor::empty(ctx, &[values])))
            }
            Err(_) => (self.sram_loop_route(ctx, dims, spec, false, false)?, None),
        };
        self.run_loop_forward(
            ctx,
            h,
            weights,
            spec,
            out,
            dims,
            &route,
            steps.as_ref(),
            max_dispatch_work,
        );
        Ok(LoopSaved { spec, dims, steps })
    }

    /// Records the dispatches of a forward of checked shapes.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call's own arguments, its route and where to save"
    )]
    fn run_loop_forward(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        out: &UnifiedTensor,
        dims: Dims,
        route: &Route,
        steps: Option<&UnifiedTensor>,
        max_dispatch_work: u64,
    ) {
        let mut entries: Vec<(u32, &dyn Arg)> = vec![
            (1, h.buffer()),
            (2, weights.norm.buffer()),
            (3, weights.linear.buffer()),
            (4, weights.bias.buffer()),
        ];
        if let Some((matrix, bias)) = weights.gate {
            entries.push((5, matrix.buffer()));
            entries.push((6, bias.buffer()));
        }
        entries.push((7, out.buffer()));
        if let Some(steps) = steps {
            entries.push((10, steps.buffer()));
        }
        let chunks = dims.rows.div_ceil(route.plan.rows);
        let per_dispatch = chunks_within(max_dispatch_work, route.chunk_work);
        // Split, each dispatch gets a command buffer of its own.
        let split = chunks > per_dispatch;
        if split {
            ctx.flush();
        }
        let mut first = 0u32;
        while first < chunks {
            let count = per_dispatch.min(chunks - first);
            let end = dims
                .rows
                .min((first + count).saturating_mul(route.plan.rows));
            let eps = spec.eps.to_bits();
            let params = params(ctx, &[end, spec.steps, eps, first, dims.rows, 0, 0, 0]);
            let mut entries = entries.clone();
            entries.push((0, &params));
            self.run(ctx, &route.kernels.main, &entries, grid(count));
            if split {
                ctx.flush();
            }
            first += count;
        }
    }

    /// The gradients of the loop for `h`, its weights and `grad_out`, the
    /// gradient of the last state. The states are recomputed in workgroup
    /// memory, so no memory grows with the number of steps. A call that is more
    /// work than one dispatch should take is split as
    /// [`sram_loop_forward`](Self::sram_loop_forward) is.
    ///
    /// Above 64 values a row this is slower than the ordinary kernels, and at
    /// one step it is slower at 64 too. On an NVIDIA L4 (Vulkan), with a gated
    /// step, K = 8 and 1 and 64 rows, it ran 0.94 to 1.08 times as fast as
    /// they did at 64 values; wider states (256 and 1024 values) were slower in
    /// direct engine calls, and `Tensor::sram_loop` runs those as the ordinary
    /// ops. Metal and DX12 are not measured.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_check`](Self::sram_loop_check) with `train`, and
    /// [`SramLoopError::Input`] when `grad_out` is not f32 of `h`'s size.
    /// Nothing is recorded then.
    pub fn sram_loop_backward(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
    ) -> Result<LoopGrads, SramLoopError> {
        self.sram_loop_backward_split(ctx, h, grad_out, weights, spec, MAX_DISPATCH_WORK)
    }

    /// [`sram_loop_backward`](Self::sram_loop_backward) with
    /// `max_dispatch_work` multiply-adds as the bound on one dispatch, for tests
    /// of where it splits.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_backward`](Self::sram_loop_backward).
    #[doc(hidden)]
    pub fn sram_loop_backward_split(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        max_dispatch_work: u64,
    ) -> Result<LoopGrads, SramLoopError> {
        let dims = backward_dims(h, weights, spec, grad_out)?;
        let route = self.sram_loop_route(ctx, dims, spec, true, false)?;
        self.run_loop_backward(
            ctx,
            h,
            grad_out,
            weights,
            spec,
            dims,
            &route,
            None,
            max_dispatch_work,
        )
    }

    /// The gradients of a loop that ran with
    /// [`sram_loop_forward_train`](Self::sram_loop_forward_train), from what it
    /// saved, `grad_out` and the same `h` and weights. Up to eight steps it
    /// reads the saved states and linear outputs; above that, or where nothing
    /// was saved, it recomputes them as
    /// [`sram_loop_backward`](Self::sram_loop_backward) does.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_backward`](Self::sram_loop_backward), and
    /// [`SramLoopError::Input`] when `h` and the weights are not of the
    /// forward's shapes.
    pub fn sram_loop_backward_train(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        saved: &LoopSaved,
    ) -> Result<LoopGrads, SramLoopError> {
        self.sram_loop_backward_train_split(ctx, h, grad_out, weights, saved, MAX_DISPATCH_WORK)
    }

    /// [`sram_loop_backward_train`](Self::sram_loop_backward_train) with
    /// `max_dispatch_work` multiply-adds as the bound on one dispatch, for
    /// tests of where it splits.
    ///
    /// # Errors
    ///
    /// As [`sram_loop_backward_train`](Self::sram_loop_backward_train).
    #[doc(hidden)]
    pub fn sram_loop_backward_train_split(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        saved: &LoopSaved,
        max_dispatch_work: u64,
    ) -> Result<LoopGrads, SramLoopError> {
        let spec = saved.spec;
        let dims = backward_dims(h, weights, spec, grad_out)?;
        if dims != saved.dims {
            return Err(SramLoopError::Input(format!(
                "the forward ran {:?}, the backward is given {dims:?}",
                saved.dims
            )));
        }
        let reading = saved
            .steps
            .as_ref()
            .filter(|_| saved.reads_saved_steps())
            .and_then(|steps| {
                let route = self.sram_loop_route(ctx, dims, spec, true, true).ok()?;
                Some((route, Some(steps)))
            });
        let (route, steps) = match reading {
            Some(reading) => reading,
            None => (self.sram_loop_route(ctx, dims, spec, true, false)?, None),
        };
        self.run_loop_backward(
            ctx,
            h,
            grad_out,
            weights,
            spec,
            dims,
            &route,
            steps,
            max_dispatch_work,
        )
    }

    /// Records the dispatches of a backward of checked shapes, reading the
    /// saved `steps` when the route was made for that.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call's own arguments, its route and what was saved"
    )]
    fn run_loop_backward(
        &self,
        ctx: &WgpuContext,
        h: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        weights: &LoopWeights<'_>,
        spec: LoopSpec,
        dims: Dims,
        route: &Route,
        steps: Option<&UnifiedTensor>,
        max_dispatch_work: u64,
    ) -> Result<LoopGrads, SramLoopError> {
        let Some(reduce) = &route.kernels.reduce else {
            return Err(SramLoopError::Unsupported("no gradient sum kernel".into()));
        };

        // One slice of partial gradients per workgroup. A dispatch takes a
        // window of the chunks that keeps each workgroup, which runs its chunks
        // one after another, and the whole of it within their bounds.
        let slice = slice_len(dims.hidden / 4, dims.gated);
        let chunks = dims.rows.div_ceil(route.plan.rows);
        let binding = ctx.device.limits().max_storage_buffer_binding_size;
        let slices = slice_count(chunks, slice, binding);
        let per_slice = chunks_within(MAX_GROUP_WORK, route.chunk_work);
        let window = u32::try_from(slices.saturating_mul(u64::from(per_slice)))
            .unwrap_or(u32::MAX)
            .min(chunks_within(max_dispatch_work, route.chunk_work));
        // At most 256 slices or one, so it fits.
        let slices = slices as u32;
        let part = UnifiedTensor::empty(ctx, &[(4 * slice * u64::from(slices)) as usize]);
        let empty = |t: &UnifiedTensor| UnifiedTensor::empty(ctx, &t.shape);
        let hidden = empty(h);

        let split = chunks > window;
        if split {
            ctx.flush();
        }
        let mut first = 0u32;
        while first < chunks {
            let end = first.saturating_add(window).min(chunks);
            let params = params(
                ctx,
                &[
                    dims.rows,
                    spec.steps,
                    spec.eps.to_bits(),
                    route.stride,
                    slices,
                    first,
                    end,
                    u32::from(first == 0),
                ],
            );
            let mut entries: Vec<(u32, &dyn Arg)> = vec![
                (0, &params),
                (2, weights.norm.buffer()),
                (3, weights.linear.buffer()),
                (7, grad_out.buffer()),
                (8, hidden.buffer()),
                (9, part.buffer()),
            ];
            if let Some((matrix, _)) = weights.gate {
                entries.push((5, matrix.buffer()));
            }
            match steps {
                Some(steps) => entries.push((10, steps.buffer())),
                None => {
                    entries.push((1, h.buffer()));
                    entries.push((4, weights.bias.buffer()));
                    if let Some((_, bias)) = weights.gate {
                        entries.push((6, bias.buffer()));
                    }
                }
            }
            self.run(ctx, &route.kernels.main, &entries, grid(slices));
            if split {
                ctx.flush();
            }
            first = end;
        }

        let linear = empty(weights.linear);
        let gate = weights.gate.map(|(matrix, _)| empty(matrix));
        let norm = empty(weights.norm);
        let bias = empty(weights.bias);
        let gate_bias = weights.gate.map(|(_, bias)| empty(bias));
        // One dispatch adds up the slices of every gradient. A slice's bytes
        // fit a binding, so its vec4s are within u32.
        let params = params(ctx, &[slices, 0, 0, 0]);
        let mut entries: Vec<(u32, &dyn Arg)> = vec![
            (0, &params),
            (1, part.buffer()),
            (2, linear.buffer()),
            (4, norm.buffer()),
            (5, bias.buffer()),
        ];
        if let (Some(gate), Some(gate_bias)) = (&gate, &gate_bias) {
            entries.push((3, gate.buffer()));
            entries.push((6, gate_bias.buffer()));
        }
        let groups = grid((slice as u32).div_ceil(route.plan.lanes));
        self.run(ctx, reduce, &entries, groups);
        Ok(LoopGrads {
            hidden,
            norm,
            linear,
            bias,
            gate: gate.zip(gate_bias),
        })
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        backward_matvecs, measured_faster, plan, saved_plan, slice_len, source, with_spread,
        workgroup_bytes, Key, LoopAct, Plan,
    };

    const ACTS: [LoopAct; 5] = [
        LoopAct::Identity,
        LoopAct::Relu,
        LoopAct::Silu,
        LoopAct::GeluTanh,
        LoopAct::GeluErf,
    ];

    /// One key per variant the templates have, for a few shapes.
    fn keys() -> Vec<Key> {
        let mut keys = Vec::new();
        for (hidden, rows, slots) in [(4, 64, 3), (8, 1, 0), (64, 4, 1), (1024, 1, 3)] {
            for (backward, saved) in [(false, false), (false, true), (true, false), (true, true)] {
                // Only a backward that reads the saved steps sums them once,
                // and only a backward spreads its row sums.
                let plans: &[(bool, bool)] = match (backward, saved) {
                    (false, _) => &[(false, false)],
                    (true, false) => &[(false, false), (false, true)],
                    (true, true) => &[(false, false), (false, true), (true, false), (true, true)],
                };
                for gated in [false, true] {
                    for act in ACTS {
                        for residual in [false, true] {
                            for &(once, spread) in plans {
                                let slots = if backward && !saved { slots } else { 0 };
                                let plan = Plan {
                                    lanes: 64,
                                    rows,
                                    slots,
                                    once,
                                    spread,
                                };
                                keys.push(Key {
                                    backward,
                                    hidden,
                                    plan,
                                    gated,
                                    act,
                                    residual,
                                    saved,
                                });
                            }
                        }
                    }
                }
            }
        }
        keys
    }

    fn validate(key: Key, src: &str, caps: naga::valid::Capabilities) -> naga::Module {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(module) => module,
            Err(e) => panic!("{key:?}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
        if let Err(e) = validator.validate(&module) {
            panic!("{key:?}: WGSL validation error:\n{}", e.emit_to_string(src));
        }
        module
    }

    fn constant(module: &naga::Module, name: &str) -> u64 {
        let found = module
            .constants
            .iter()
            .find(|(_, c)| c.name.as_deref() == Some(name));
        match found.map(|(_, c)| &module.global_expressions[c.init]) {
            Some(naga::Expression::Literal(naga::Literal::U32(v))) => u64::from(*v),
            other => panic!("{name}: {other:?}"),
        }
    }

    #[test]
    fn every_kernel_validates_and_takes_the_planned_workgroup_memory() {
        for key in keys() {
            let src = source(key);
            // No marker line survives, a misspelt one included.
            let marker = src.lines().any(|l| l.trim_start().starts_with("//#"));
            assert!(!marker, "{key:?}");
            let module = validate(key, &src, naga::valid::Capabilities::empty());
            let bytes: u64 = module
                .global_variables
                .iter()
                .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
                .map(|(_, v)| {
                    let size = module.types[v.ty].inner.size(module.to_ctx());
                    u64::from(size.div_ceil(16) * 16)
                })
                .sum();
            let h4 = key.hidden / 4;
            let planned = workgroup_bytes(key.plan, h4, key.gated, key.backward);
            assert_eq!(bytes, planned, "{key:?}");
            if key.backward {
                let slice = slice_len(h4, key.gated);
                assert_eq!(constant(&module, "SLICE"), slice, "{key:?}");
                let matrices = 1 + u64::from(key.gated);
                let ds = matrices * 4 * u64::from(h4).pow(2);
                assert_eq!(constant(&module, "AT_DS"), ds, "{key:?}");
            }
        }
    }

    #[test]
    fn the_tape_takes_kernels_only_within_the_measured_shapes() {
        // (width, rows, steps, taken)
        for (hidden, rows, steps, taken) in [
            (4, 1, 4, true),
            (64, 1, 8, true),
            (64, 64, 4, true),
            (68, 1, 4, false),
            (256, 1, 8, false),
            (64, 65, 4, false),
            (64, 64, 1, false),
            (64, 64, 3, false),
            (64, 64, 9, false),
        ] {
            let what = format!("width {hidden}, {rows} rows, K={steps}");
            assert_eq!(measured_faster(hidden, rows, steps), taken, "{what}");
        }
    }

    #[test]
    fn a_row_fits_up_to_the_workgroup_limit() {
        // (bytes, gated, backward, the widest row)
        for (bytes, gated, backward, widest) in [
            (32_768, false, false, 4092),
            (32_768, true, false, 4092),
            (16_384, false, false, 2044),
            (32_768, false, true, 2044),
            (32_768, true, true, 1636),
            (16_384, false, true, 1020),
            (16_384, true, true, 816),
        ] {
            let fits = |hidden: u32| plan(hidden / 4, 256, bytes, gated, backward);
            let at = fits(widest).map(|p| (p.rows, p.lanes));
            assert_eq!(at, Some((1, 64)), "{bytes} {gated} {backward}");
            assert_eq!(fits(widest + 4), None, "{bytes} {gated} {backward}");
        }
    }

    #[test]
    fn narrow_rows_share_a_workgroup_and_keep_states() {
        let plan_of = |h4, backward| plan(h4, 256, 32_768, true, backward);
        let at = |lanes, rows, slots| {
            Some(Plan {
                lanes,
                rows,
                slots,
                once: false,
                spread: false,
            })
        };
        assert_eq!(plan_of(1, false), at(64, 64, 0));
        assert_eq!(plan_of(2, true), at(64, 32, 3));
        assert_eq!(plan_of(16, true), at(64, 4, 3));
        // 16 * 409 * 5 bytes leave no room for a kept state.
        assert_eq!(plan_of(409, true), at(64, 1, 0));
        assert_eq!(plan(16, 16, 32_768, false, false), at(16, 1, 0));
    }

    #[test]
    fn a_saved_backward_sums_once_where_every_steps_factors_fit() {
        // (h4, gated, bytes, once)
        for (h4, gated, bytes, once) in [
            (16, true, 32_768, true),
            (16, true, 16_384, false),
            (64, true, 32_768, true),
            (75, true, 32_768, false),
            (75, true, 49_152, true),
            (256, false, 32_768, false),
        ] {
            let got = plan(h4, 256, bytes, gated, true).map(|p| saved_plan(p, h4, gated, bytes));
            let got = got.map(|p| (p.slots, p.once));
            assert_eq!(
                got,
                Some((0, once)),
                "h4 {h4}, gated {gated}, {bytes} bytes"
            );
        }
    }

    #[test]
    fn row_sums_are_spread_where_their_parts_fit() {
        // The widest gated row a backward takes leaves no 256 bytes for them.
        for (h4, bytes, spread) in [(16, 32_768, true), (409, 32_768, false)] {
            let got = plan(h4, 256, bytes, true, true).map(|p| with_spread(p, h4, true, bytes));
            assert_eq!(
                got.map(|p| p.spread),
                Some(spread),
                "h4 {h4}, {bytes} bytes"
            );
        }
    }

    #[test]
    fn backward_cost_counts_the_replayed_steps() {
        assert_eq!(backward_matvecs(1, 1), 3);
        // Four kept states 0, 2, 4, 6: 24 + 6 to fill them + 4 replays.
        assert_eq!(backward_matvecs(8, 2), 34);
        // Only h0: 24 + 0 + (0 + 1 + ... + 7) replays.
        assert_eq!(backward_matvecs(8, 8), 52);
        // Kept 0, 3, 6 of 7 steps: 21 + 6 + (3 + 3 + 0).
        assert_eq!(backward_matvecs(7, 3), 33);
    }
}
