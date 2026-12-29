//! The mixture-of-experts feed-forward block of Qwen4 for one token at a time
//! (a decode step, or a short prefill that loops over its tokens): the router,
//! the routed experts read from slots, and the shared expert behind its
//! sigmoid gate. See moe_experts.wgsl for the kernels and the slot layout.
//!
//! The expert weights live in an [`ExpertSlots`] buffer. The block never asks
//! for "expert e" but for "the slot that holds expert e": a callback maps the
//! picked experts of a token to slots before the kernels run. With every
//! expert resident that map is the identity; a streaming store copies the
//! missing experts into slots in the callback. The module is its own and is
//! built on first use.

use super::moe_rows::{RowBatch, ROW_TILE};
use super::{immediate_params, uniform, ComputeEngine, Kernel, Params};
use crate::q4::Q4Group;
use crate::shader_checks::ShaderChecks;
use crate::slot_memory::{Lent, SlotUses, SlotsInUse};
use crate::{DType, SlotMemory, UnifiedTensor, WgpuContext};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;

/// The shader of this module.
pub(super) fn source() -> String {
    with_format(include_str!("../shaders/moe_q4_format.wgsl"))
}

/// The shader for slots of [`ExpertEncoding::Fp4`], whose 4-bit kernels read that format.
fn fp4_source() -> String {
    with_format(include_str!("../shaders/moe_fp4_format.wgsl"))
}

fn with_format(format: &str) -> String {
    include_str!("../shaders/moe_experts.wgsl")
        .replace("%MO_4BIT%", format)
        .replace("\r\n", "\n")
}

/// Rows of an output a workgroup covers, fixed by the shader.
const ROWS: usize = 8;

/// Threads of a workgroup of the expert kernels, fixed by the shader.
const THREADS: u32 = 256;

/// Bytes of workgroup memory the expert kernels declare.
const WORKGROUP_BYTES: u32 = 2 * 4 * 256;

/// Bytes of workgroup memory the rows kernels declare: two sums of 256 values
/// for each row of a tile.
const ROWS_WORKGROUP_BYTES: u32 = WORKGROUP_BYTES * ROW_TILE as u32;

/// The kernels that run an expert for several rows of a chunk.
struct RowsKernels {
    gate_up: Kernel,
    down: Kernel,
    gate_up_q4: Kernel,
    down_q4: Kernel,
    combine: Kernel,
}

impl RowsKernels {
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module = ctx.catch_errors(|| {
            ctx.shader_checks()
                .module(&ctx.device, "moe_experts_rows", src)
        })?;
        ctx.catch_errors(|| Self {
            gate_up: kernel_without_zeroing(ctx, &module, "moe_gate_up_rows"),
            down: kernel_without_zeroing(ctx, &module, "moe_down_rows"),
            gate_up_q4: kernel_without_zeroing(ctx, &module, "moe_gate_up_q4_rows"),
            down_q4: kernel_without_zeroing(ctx, &module, "moe_down_q4_rows"),
            combine: kernel_without_zeroing(ctx, &module, "moe_combine_rows"),
        })
    }
}

/// The pipeline of `entry_point` without the zeroing of workgroup memory.
/// Every kernel built with it writes each of its workgroup values (the rows
/// kernels: all rows of the tile, all 256 threads) before the first barrier
/// and reads only values it wrote, so the zeroing only costs time: the rows
/// kernels declare 2 KiB a row of the tile, which every workgroup would clear.
fn kernel_without_zeroing(
    ctx: &WgpuContext,
    module: &wgpu::ShaderModule,
    entry_point: &'static str,
) -> Kernel {
    let checks = ShaderChecks {
        zero_workgroup_memory: false,
        ..ctx.shader_checks()
    };
    let pipeline = Arc::new(
        ctx.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module,
                entry_point: Some(entry_point),
                compilation_options: checks.compilation_options(),
                cache: None,
            }),
    );
    let layout = pipeline.get_bind_group_layout(0);
    Kernel {
        pipeline,
        layout,
        entry_point,
        exact_sizes: super::needs_exact_size(entry_point),
    }
}

/// The kernels of one engine.
pub(super) struct MoeKernels {
    gate_up: Kernel,
    down: Kernel,
    gate_up_q4: Kernel,
    down_q4: Kernel,
    scalar_gate: Kernel,
    /// The rows kernels, compiled the first time a batch runs so that
    /// decoding does not pay for them.
    rows: OnceLock<Option<RowsKernels>>,
    /// The fast 4-bit down kernel, in a module of its own because it uses
    /// subgroup operations, compiled the first time a one-token down call
    /// reaches a device that has them.
    down_q4_fast: OnceLock<Option<Kernel>>,
    /// The gate-and-up and the down kernel that run the shared expert beside
    /// the routed ones, compiled the first time a block of the sizes of
    /// Qwen4-35B-A3B reaches a device that runs them.
    with_shared: OnceLock<Option<[Kernel; 2]>>,
    /// The two 4-bit kernels for slots of [`ExpertEncoding::Fp4`], compiled the first time
    /// such a slot runs.
    fp4: OnceLock<Result<[Kernel; 2], String>>,
}

/// The shader of `with_shared` and of the late experts (Apple GPUs only, the
/// sizes of [`fits_joint_kernels`]).
pub(super) const JOINT_SOURCE: &str = include_str!("../shaders/qwen4_moe.wgsl");

/// The fast 4-bit down shader (Metal with subgroup operations only).
const DOWN_Q4_FAST_SOURCE: &str = include_str!("../shaders/moe_down_q4_fast.wgsl");

impl MoeKernels {
    /// The gate-and-up and the down kernel for slots of [`ExpertEncoding::Fp4`].
    fn fp4(&self, ctx: &WgpuContext, immediates: bool) -> Result<&[Kernel; 2], String> {
        let compile = || {
            let mut src = fp4_source();
            if immediates {
                src = immediate_params(&src);
            }
            let checks = ctx.shader_checks();
            let module = ctx.catch_errors(|| checks.module(&ctx.device, "moe_experts_fp4", src))?;
            let names = ["moe_gate_up_q4", "moe_down_q4"];
            ctx.catch_errors(|| names.map(|name| Kernel::new(ctx, &module, name)))
        };
        self.fp4.get_or_init(compile).as_ref().map_err(Clone::clone)
    }

    /// Compiles every entry point, or returns why the device refused them.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module =
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "moe_experts", src))?;
        ctx.catch_errors(|| Self {
            gate_up: Kernel::new(ctx, &module, "moe_gate_up"),
            down: Kernel::new(ctx, &module, "moe_down"),
            gate_up_q4: Kernel::new(ctx, &module, "moe_gate_up_q4"),
            down_q4: Kernel::new(ctx, &module, "moe_down_q4"),
            scalar_gate: Kernel::new(ctx, &module, "moe_scalar_gate"),
            rows: OnceLock::new(),
            down_q4_fast: OnceLock::new(),
            with_shared: OnceLock::new(),
            fp4: OnceLock::new(),
        })
    }
}

impl ComputeEngine {
    /// The fast 4-bit down kernel of `slots`, or `None` when this device or
    /// these sizes do not run it.
    fn moe_down_q4_fast(&self, ctx: &WgpuContext, slots: &ExpertSlots) -> Option<&Kernel> {
        if !matches!(slots.encoding, ExpertEncoding::Q4 { .. }) {
            return None;
        }
        // Each of the 32 threads of a simdgroup takes one block of 16 codes of
        // a row, so a row has at most 512.
        let fits = slots.inter.is_multiple_of(16) && slots.inter <= 32 * 16;
        if !fits || !super::matvec_q4_fast::apple_subgroups(ctx) {
            return None;
        }
        let kernels = self.moe_kernels(ctx)?;
        kernels
            .down_q4_fast
            .get_or_init(|| {
                let mut src = DOWN_Q4_FAST_SOURCE.to_string();
                if self.immediates {
                    src = immediate_params(&src);
                }
                let built = ctx.catch_errors(|| {
                    let module = ctx
                        .shader_checks()
                        .module(&ctx.device, "moe_down_q4_fast", src);
                    Kernel::new(ctx, &module, "moe_down_q4_fast")
                });
                match built {
                    Ok(kernel) => Some(kernel),
                    Err(e) => {
                        log::warn!(
                            "the fast 4-bit down kernel is off, this device refused it: {e}"
                        );
                        None
                    }
                }
            })
            .as_ref()
    }
}

impl ComputeEngine {
    /// The kernels that run the shared expert as one more routed expert, or
    /// `None` when the sizes or the device are not theirs.
    fn moe_with_shared(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        shared: &ExpertSlots,
    ) -> Option<&[Kernel; 2]> {
        if !fits_joint_kernels(slots)
            || !fits_joint_kernels(shared)
            || !super::matvec_q4_fast::apple_subgroups(ctx)
        {
            return None;
        }
        self.moe_kernels(ctx)?
            .with_shared
            .get_or_init(|| {
                let mut src = JOINT_SOURCE.to_string();
                if self.immediates {
                    src = immediate_params(&src);
                }
                let built = ctx.catch_errors(|| {
                    ctx.shader_checks().module(&ctx.device, "qwen4_moe", src)
                });
                let built = built.and_then(|module| {
                    ctx.catch_errors(|| {
                        ["moe_all_gate_up", "moe_all_down"]
                            .map(|entry| Kernel::new(ctx, &module, entry))
                    })
                });
                match built {
                    Ok(kernels) => Some(kernels),
                    Err(e) => {
                        log::warn!(
                            "the shared expert runs on its own, this device refused the joint kernels: {e}"
                        );
                        None
                    }
                }
            })
            .as_ref()
    }

    /// Records the gate and up products of the experts `picks` of a token as
    /// [`gate_up`](Self::gate_up) does and, with `shared`, those of the shared
    /// expert and its scalar gate. `act` has two rows more than the token has
    /// experts: the row of the shared expert and the one of its gate.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries both slot buffers, the token, its slots, the experts to run and their activations"
    )]
    fn gate_up_with_shared(
        &self,
        ctx: &WgpuContext,
        kernel: &Kernel,
        slots: &ExpertSlots,
        shared: (&ExpertSlots, &UnifiedTensor, bool),
        x: &UnifiedTensor,
        token: usize,
        slot_ids: &[u32],
        picks: &[u32],
        act: &UnifiedTensor,
    ) -> Result<(), String> {
        let mut call_ids = Vec::with_capacity(2 * picks.len() + 1);
        for &j in picks {
            let slot = slot_ids
                .get(j as usize)
                .ok_or_else(|| format!("expert {j} of {} picks", slot_ids.len()))?;
            call_ids.push(*slot);
        }
        call_ids.extend_from_slice(picks);
        if call_ids.is_empty() {
            call_ids.push(0); // A buffer cannot be empty.
        }
        let ids =
            UnifiedTensor::from_bytes(ctx, bytemuck::cast_slice(&call_ids), &[call_ids.len()]);
        let experts = (picks.len(), slot_ids.len());
        self.gate_up_ids_with_shared(ctx, kernel, slots, shared, x, token, &ids, experts, act)
    }

    /// [`gate_up_with_shared`](Self::gate_up_with_shared) for ids on the
    /// device, in the layout of [`gate_up_ids`](Self::gate_up_ids):
    /// `(experts of the call, experts of the token)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries both slot buffers, the token, its slots, how many experts run and their activations"
    )]
    fn gate_up_ids_with_shared(
        &self,
        ctx: &WgpuContext,
        kernel: &Kernel,
        slots: &ExpertSlots,
        (shared, shared_gate, run_shared): (&ExpertSlots, &UnifiedTensor, bool),
        x: &UnifiedTensor,
        token: usize,
        ids: &UnifiedTensor,
        (picks, experts): (usize, usize),
        act: &UnifiedTensor,
    ) -> Result<(), String> {
        let calls = picks + usize::from(run_shared);
        if calls == 0 {
            return Ok(());
        }
        ctx.check_storage_buffer(x.buffer(), "moe gate_up input x")?;
        ctx.check_storage_buffer(ids.buffer(), "moe gate_up ids")?;
        ctx.check_storage_buffer(slots.weights.buffer(), "moe gate_up expert slots")?;
        ctx.check_storage_buffer(shared.weights.buffer(), "moe gate_up shared slots")?;
        ctx.check_storage_buffer(shared_gate.buffer(), "moe gate_up shared_gate")?;
        ctx.check_storage_buffer(act.buffer(), "moe gate_up activations")?;
        let params = with_shared_params(ctx, slots, token, picks, experts)?;
        let calls = u32::try_from(calls).map_err(|_| format!("{calls} experts in one call"))?;
        self.run(
            ctx,
            kernel,
            &[
                (0, &params),
                (1, x.buffer()),
                (2, ids.buffer()),
                (3, slots.weights.buffer()),
                (4, slots.weights.buffer()),
                (5, shared.weights.buffer()),
                (6, shared.weights.buffer()),
                (7, shared_gate.buffer()),
                (8, act.buffer()),
            ],
            (64, calls, 1),
        );
        Ok(())
    }

    /// Records the one sum over the `experts` routed experts of a token, whose
    /// slots are the first values of `ids` on the device, and the shared
    /// expert, written over row `token` of `out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries both slot buffers, the token, its slots, activations and weights, and the output"
    )]
    fn down_ids_with_shared(
        &self,
        ctx: &WgpuContext,
        kernel: &Kernel,
        slots: &ExpertSlots,
        shared: &ExpertSlots,
        token: usize,
        ids: &UnifiedTensor,
        experts: usize,
        act: &UnifiedTensor,
        weights: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        ctx.check_storage_buffer(act.buffer(), "moe down activations")?;
        ctx.check_storage_buffer(ids.buffer(), "moe down ids")?;
        ctx.check_storage_buffer(slots.weights.buffer(), "moe down expert slots")?;
        ctx.check_storage_buffer(shared.weights.buffer(), "moe down shared slots")?;
        ctx.check_storage_buffer(weights.buffer(), "moe down weights")?;
        ctx.check_storage_buffer(out.buffer(), "moe down output")?;
        let params = with_shared_params(ctx, slots, token, 0, experts)?;
        self.run(
            ctx,
            kernel,
            &[
                (0, &params),
                (1, act.buffer()),
                (2, ids.buffer()),
                (3, slots.weights.buffer()),
                (4, slots.weights.buffer()),
                (5, shared.weights.buffer()),
                (6, shared.weights.buffer()),
                (7, weights.buffer()),
                (8, out.buffer()),
            ],
            (256, 1, 1),
        );
        Ok(())
    }

    /// Records the block of one token whose experts are all in their slots:
    /// `out[token] = sum_j weights[j] * expert_{ids[j]}(x[token]) +
    /// sigmoid(shared_gate . x[token]) * shared(x[token])` over `experts`
    /// experts, with `ids` on the device: the slot of each, then the numbers
    /// from 0 to `experts - 1`. One with the slot `u32::MAX` is skipped.
    /// Returns whether this device and these sizes have the kernels; if not,
    /// nothing is recorded.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries both slot buffers, the token, its slots and weights, and the output"
    )]
    pub(super) fn experts_and_shared_ids(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        (shared, shared_gate): (&ExpertSlots, &UnifiedTensor),
        x: &UnifiedTensor,
        token: usize,
        ids: &UnifiedTensor,
        experts: usize,
        weights: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<bool, String> {
        let Some([gate_up, down]) = self.moe_with_shared(ctx, slots, shared) else {
            return Ok(false);
        };
        check_shared_gate(shared, shared_gate)?;
        let _shared = shared.record(vec![0])?;
        let act = UnifiedTensor::empty(ctx, &[(experts + 2) * slots.inter]);
        let (block, all) = ((shared, shared_gate, true), (experts, experts));
        self.gate_up_ids_with_shared(ctx, gate_up, slots, block, x, token, ids, all, &act)?;
        self.down_ids_with_shared(
            ctx, down, slots, shared, token, ids, experts, &act, weights, out,
        )?;
        Ok(true)
    }
}

/// Refuses a shared gate that is not one f32 value per hidden unit.
fn check_shared_gate(shared: &ExpertSlots, shared_gate: &UnifiedTensor) -> Result<(), String> {
    let h = shared.hidden;
    if shared_gate.dtype != DType::FP32 || shared_gate.shape.iter().product::<usize>() != h {
        return Err(format!(
            "the shared gate must be {h} f32 values, not {:?} {:?}",
            shared_gate.dtype, shared_gate.shape
        ));
    }
    Ok(())
}

/// Whether `slots` holds experts of the size and encoding that qwen4_moe.wgsl
/// is written for, without a limit on their activations, which it does not know.
pub(super) fn fits_joint_kernels(slots: &ExpertSlots) -> bool {
    (slots.hidden, slots.inter, slots.encoding) == (2048, 512, ExpertEncoding::Q4 { group: 64 })
        && slots.swiglu_limit == 0.0
}

/// The parameters of the kernels of qwen4_moe.wgsl for a call over `picks`
/// routed experts of a token that has `experts`.
fn with_shared_params(
    ctx: &WgpuContext,
    slots: &ExpertSlots,
    token: usize,
    picks: usize,
    experts: usize,
) -> Result<Params, String> {
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit in a u32"));
    let words = slots.slot_bytes() / 4;
    Ok(uniform(
        ctx,
        bytemuck::cast_slice(&[
            to_u32(picks)?,
            to_u32(token * slots.hidden / 4)?,
            to_u32(words)?,
            to_u32(words / 3)?,
            to_u32(experts)?,
            0,
            0,
            0,
        ]),
    ))
}

/// The engine's cell for the kernels.
pub(super) type MoeCell = OnceLock<Option<MoeKernels>>;

/// How the weights of one expert are stored in a slot. The expert kernels are
/// chosen by this value, so a new encoding adds a variant, its slot size and
/// its kernels, and nothing in [`ExpertSlots`]'s callers changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ExpertEncoding {
    /// f16 values, two to a word.
    #[default]
    F16,
    /// The 4-bit entry of a FerroPack, byte for byte: the gate, up and down
    /// matrices as sections of 4-bit codes and per-group f16 scale and
    /// minimum words, each section padded to 256 bytes. The
    /// kernels decode the codes in registers, so a slot is a quarter of the
    /// f16 size and a miss copies the bytes a `pread` returned.
    Q4 {
        /// Weights per scale and minimum; one of `Q4Group::SIZES`.
        group: u32,
    },
    /// FP4 (E2M1) with a power of two for every [`FP4_GROUP`] weights of a row, as
    /// DeepSeek-V4's experts are published: the gate, up and down matrices one after the
    /// other, each the bytes of its values, two to a byte, and then those of its scales
    /// (E8M0).
    Fp4,
}

/// Weights of a row that share a scale in [`ExpertEncoding::Fp4`].
pub const FP4_GROUP: usize = 32;

/// The alignment of each section of a [`ExpertEncoding::Q4`] entry, the same
/// as `SECTION_ALIGN` of the FerroPack format.
const Q4_SECTION_ALIGN: usize = 256;

impl ExpertEncoding {
    /// Bytes of one expert of `hidden` by `inter` in this encoding.
    pub fn slot_bytes(self, hidden: usize, inter: usize) -> usize {
        match self {
            Self::F16 => 6 * inter * hidden,
            Self::Q4 { group } => 3 * Self::q4_section_bytes(hidden, inter, group as usize),
            Self::Fp4 => 3 * Self::fp4_matrix_bytes(hidden, inter),
        }
    }

    /// Bytes of one matrix of an expert in [`Fp4`](Self::Fp4), values and scales.
    pub fn fp4_matrix_bytes(hidden: usize, inter: usize) -> usize {
        hidden * inter / 2 + hidden * inter / FP4_GROUP
    }

    /// Bytes from the start of one section of a q4 entry to the start of the
    /// next: the codes (4 bits each) and the scale word of every group, padded.
    /// The three sections hold `inter * hidden` weights each.
    pub fn q4_section_bytes(hidden: usize, inter: usize, group: usize) -> usize {
        let numel = hidden * inter;
        (numel / 8 * 4 + numel / group.max(1) * 4).next_multiple_of(Q4_SECTION_ALIGN)
    }
}

/// A buffer of expert slots. In the [`ExpertEncoding::F16`] encoding a slot holds the weights of one expert as f16:
/// the fused `gate_up` matrix `[2 * inter, hidden]` (gate rows first, then up
/// rows, as `Qwen4MoeTextExperts` stores it) followed by `down`
/// `[hidden, inter]`, `3 * inter * hidden` values in all.
///
/// The slots start with undefined contents. Fill one with
/// [`write_expert_f32`](Self::write_expert_f32) or
/// [`write_slot_bytes`](Self::write_slot_bytes); a write waits for the work
/// already recorded, so it is safe to refill a slot that an earlier token
/// used. One buffer is one storage binding, so its size is bounded by the
/// device's limit; a larger pool is several `ExpertSlots`.
pub struct ExpertSlots {
    /// Work that reads or writes it is recorded under a
    /// [`record`](Self::record) of the slots it names.
    weights: UnifiedTensor,
    uses: SlotUses,
    slots: usize,
    hidden: usize,
    inter: usize,
    encoding: ExpertEncoding,
    swiglu_limit: f32,
}

impl ExpertSlots {
    /// A buffer of `slots` f16 slots for experts of `hidden` by `inter`.
    ///
    /// # Errors
    ///
    /// As [`with_encoding`](Self::with_encoding).
    pub fn new(
        ctx: &WgpuContext,
        slots: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<Self, String> {
        Self::with_encoding(ctx, slots, hidden, inter, ExpertEncoding::F16)
    }

    /// A buffer of `slots` slots for experts of `hidden` by `inter`, stored as
    /// `encoding`.
    ///
    /// # Errors
    ///
    /// Returns an error when `slots`, `hidden` or `inter` is zero, when
    /// `hidden` or `inter` is not a multiple of 4, and when the buffer would
    /// be larger than one storage binding of this device.
    pub fn with_encoding(
        ctx: &WgpuContext,
        slots: usize,
        hidden: usize,
        inter: usize,
        encoding: ExpertEncoding,
    ) -> Result<Self, String> {
        if slots == 0 || hidden == 0 || inter == 0 {
            return Err("an expert slot buffer needs slots, hidden and inter above 0".to_string());
        }
        if !hidden.is_multiple_of(4) || !inter.is_multiple_of(4) {
            return Err(format!(
                "hidden {hidden} and inter {inter} must be multiples of 4"
            ));
        }
        if let ExpertEncoding::Q4 { group } = encoding {
            let g = group as usize;
            if !Q4Group::SIZES.contains(&g) || !hidden.is_multiple_of(g) || !inter.is_multiple_of(g)
            {
                return Err(format!(
                    "a q4 group of {group} must be one of {:?} and divide hidden {hidden} and inter {inter}",
                    Q4Group::SIZES
                ));
            }
        }
        if encoding == ExpertEncoding::Fp4
            && (!hidden.is_multiple_of(FP4_GROUP) || !inter.is_multiple_of(FP4_GROUP))
        {
            return Err(format!(
                "hidden {hidden} and inter {inter} must be multiples of {FP4_GROUP} for FP4"
            ));
        }
        let bytes = (slots as u64)
            .checked_mul(encoding.slot_bytes(hidden, inter) as u64)
            .ok_or_else(|| "expert slot byte size overflows".to_string())?;
        ctx.check_storage_binding_bytes(bytes, &format!("{slots} slots of {hidden} x {inter}"))?;
        // A buffer of its own, not one of the pool: the pool keeps dropped
        // buffers for reuse, and a pool that shrinks must give its memory back.
        let (shape, dtype) = match encoding {
            ExpertEncoding::F16 => ([slots, 3 * inter * hidden], DType::FP16),
            ExpertEncoding::Q4 { .. } | ExpertEncoding::Fp4 => {
                ([slots, encoding.slot_bytes(hidden, inter) / 4], DType::FP32)
            }
        };
        let weights = UnifiedTensor::empty_shared(ctx, &shape, dtype);
        let uses = SlotUses::new(slots, ctx.memory().clone(), ctx.device.clone());
        Ok(Self {
            weights,
            uses,
            slots,
            hidden,
            inter,
            encoding,
            swiglu_limit: 0.0,
        })
    }

    /// The same buffer with its experts' SwiGLU clamped as DeepSeek-V4's
    /// experts clamp it: with a positive `limit`, the up product is held to
    /// `-limit ..= limit` and the gate product to at most `limit` before
    /// `silu(gate) * up`. The default, 0, clamps nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when `limit` is negative or not finite.
    pub fn with_swiglu_limit(mut self, limit: f32) -> Result<Self, String> {
        if !limit.is_finite() || limit < 0.0 {
            return Err(format!(
                "a SwiGLU limit of {limit} is not a finite value of 0 or more"
            ));
        }
        self.swiglu_limit = limit;
        Ok(self)
    }

    /// A buffer of `slots` slots whose slot `i` holds what slot `keep[i]` of
    /// this one holds; the slots after `keep.len()` start undefined. The
    /// copies join the recorded commands, so they run after every write and
    /// kernel recorded on this buffer before the call.
    ///
    /// # Errors
    ///
    /// As [`with_encoding`](Self::with_encoding), and when `keep` is longer
    /// than `slots` or names a slot this buffer does not have or a
    /// [`SlotMemory`] holds.
    pub fn resized(&self, ctx: &WgpuContext, slots: usize, keep: &[usize]) -> Result<Self, String> {
        if keep.len() > slots {
            return Err(format!(
                "{} slots cannot keep {} experts",
                slots,
                keep.len()
            ));
        }
        if let Some(bad) = keep.iter().find(|s| **s >= self.slots) {
            return Err(format!("slot {bad} of {}", self.slots));
        }
        let mut new = Self::with_encoding(ctx, slots, self.hidden, self.inter, self.encoding)?;
        new.swiglu_limit = self.swiglu_limit;
        let _from = self.record(keep.iter().map(|&s| s as u32).collect())?;
        let filled = new.record((0u32..).take(keep.len()).collect())?;
        let bytes = self.slot_bytes() as u64;
        // Slots that stay next to each other move in one copy.
        let mut to = 0;
        while to < keep.len() {
            let mut run = 1;
            while to + run < keep.len() && keep[to + run] == keep[to] + run {
                run += 1;
            }
            let (from, at, len) = (
                keep[to] as u64 * bytes,
                to as u64 * bytes,
                run as u64 * bytes,
            );
            ctx.record(|encoder| {
                encoder.copy_buffer_to_buffer(
                    self.weights.buffer(),
                    from,
                    new.weights.buffer(),
                    at,
                    len,
                );
            });
            to += run;
        }
        drop(filled);
        Ok(new)
    }

    /// Number of slots.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The buffer of every slot.
    pub(super) fn weights(&self) -> &UnifiedTensor {
        &self.weights
    }

    /// Values of the model's hidden size in one expert's input.
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// Size of the expert's intermediate layer.
    pub fn inter(&self) -> usize {
        self.inter
    }

    /// How the weights in a slot are stored.
    pub fn encoding(&self) -> ExpertEncoding {
        self.encoding
    }

    /// Bytes of one slot.
    pub fn slot_bytes(&self) -> usize {
        self.encoding.slot_bytes(self.hidden, self.inter)
    }

    /// The memory of `slot`, for a thread that reads an expert straight into
    /// it: [`slot_bytes`](Self::slot_bytes) bytes in the slot layout. The
    /// other slots may be in use meanwhile.
    ///
    /// `None` when the GPU does not share its memory with the host, for a slot
    /// this buffer does not have, while an earlier `SlotMemory` of it is alive,
    /// and while recorded or unfinished work names the slot: then
    /// [`write_slot_bytes`](Self::write_slot_bytes), which queues behind that
    /// work, still does it. As long as the `SlotMemory` lives, calls that name
    /// the slot return an error. See the invariant of [`SlotMemory`].
    pub fn slot_memory(&self, slot: usize) -> Option<SlotMemory> {
        if slot >= self.slots {
            return None;
        }
        let bytes = self.slot_bytes();
        // Taken first and looked at after: `record` does it the other way
        // around, so of two threads at least one sees the other.
        let memory = self.weights.slot_memory(slot * bytes, bytes)?;
        self.uses.is_free(slot).then_some(memory)
    }

    /// Marks `slots` as used by the work recorded until the guard drops, or
    /// says which of them a [`SlotMemory`] holds.
    pub(super) fn record(&self, slots: Vec<u32>) -> Result<SlotsInUse<'_>, String> {
        let used = self.uses.record(slots);
        let filling = self.lent(used.slots()).next().map(|(slot, _)| slot);
        match filling {
            Some(slot) => Err(being_filled(slot)),
            None => Ok(used),
        }
    }

    /// [`record`](Self::record) for work that reads the slots. A slot that a
    /// [`SlotMemory`] holds is allowed while `ctx` holds the recorded work:
    /// the hold then lasts until the memory is dropped.
    pub(super) fn record_read(
        &self,
        ctx: &WgpuContext,
        slots: Vec<u32>,
    ) -> Result<SlotsInUse<'_>, String> {
        let used = self.uses.record(slots);
        let (slots, lent): (Vec<u32>, Vec<Lent>) = self.lent(used.slots()).unzip();
        match slots.first() {
            Some(&slot) if !ctx.hold_for(lent) => Err(being_filled(slot)),
            _ => Ok(used),
        }
    }

    /// Those of `slots` that a [`SlotMemory`] holds.
    fn lent<'a>(&'a self, slots: &'a [u32]) -> impl Iterator<Item = (u32, Lent)> + 'a {
        let bytes = self.slot_bytes();
        let lent = move |slot: u32| self.weights.lent(slot as usize * bytes, bytes);
        slots.iter().filter_map(move |&s| Some((s, lent(s)?)))
    }

    /// Writes the bytes of one expert into `slot`, in the slot layout: the f16
    /// little-endian values, or for [`ExpertEncoding::Q4`] the entry of the
    /// pack. This is what a streaming store copies from a pack.
    ///
    /// # Errors
    ///
    /// Returns an error when `slot` is out of range or held by a
    /// [`SlotMemory`], or `bytes` is not exactly
    /// [`slot_bytes`](Self::slot_bytes) long.
    pub fn write_slot_bytes(
        &self,
        ctx: &WgpuContext,
        slot: usize,
        bytes: &[u8],
    ) -> Result<(), String> {
        let at = self.slot_at(slot, bytes)?;
        let _slot = self.record(vec![slot as u32])?;
        // The copy joins the recorded commands, so the tokens recorded before
        // it still see the old expert and the ones after it see the new one.
        ctx.upload_staged(self.weights.buffer(), at, bytes)
    }

    /// Writes the bytes of one expert into each of `targets`, slots and the
    /// number of one, after the submitted work and in front of the work that a
    /// [`WgpuContext::hold`] keeps back.
    ///
    /// # Errors
    ///
    /// As [`write_slot_bytes`](Self::write_slot_bytes), and when no work is
    /// held.
    pub fn write_ahead(
        ctx: &WgpuContext,
        targets: &[(&Self, usize)],
        bytes: &[u8],
    ) -> Result<(), String> {
        let at = targets
            .iter()
            .map(|&(slots, slot)| Ok((slots.weights.buffer(), slots.slot_at(slot, bytes)?)))
            .collect::<Result<Vec<_>, String>>()?;
        let _slots = targets
            .iter()
            .map(|&(slots, slot)| slots.record(vec![slot as u32]))
            .collect::<Result<Vec<_>, String>>()?;
        ctx.upload_ahead(&at, bytes)
    }

    /// Records a copy of slot `from_slot` of `from` into `slot`. As a product
    /// may, it can name a slot of `from` that a [`SlotMemory`] holds while
    /// `ctx` holds the recorded work.
    ///
    /// # Errors
    ///
    /// Returns an error when a slot is out of range or held by a
    /// [`SlotMemory`], when `from` is the same buffer, and when its slots have
    /// another layout.
    pub fn copy_slot(
        &self,
        ctx: &WgpuContext,
        slot: usize,
        (from, from_slot): (&Self, usize),
    ) -> Result<(), String> {
        if slot >= self.slots || from_slot >= from.slots {
            return Err(format!(
                "a copy of slot {from_slot} of {} to slot {slot} of {}",
                from.slots, self.slots
            ));
        }
        let layout = |s: &Self| (s.encoding, s.hidden, s.inter);
        if layout(self) != layout(from) || self.weights.buffer() == from.weights.buffer() {
            return Err("a slot is copied between two buffers of one layout".to_string());
        }
        let _from = from.record_read(ctx, vec![from_slot as u32])?;
        let _to = self.record(vec![slot as u32])?;
        let bytes = self.slot_bytes() as u64;
        let (at, to) = (from_slot as u64 * bytes, slot as u64 * bytes);
        ctx.record(|encoder| {
            let (from, buffer) = (from.weights.buffer(), self.weights.buffer());
            encoder.copy_buffer_to_buffer(from, at, buffer, to, bytes);
        });
        Ok(())
    }

    /// The offset of `slot`, when `bytes` fit it.
    fn slot_at(&self, slot: usize, bytes: &[u8]) -> Result<u64, String> {
        if slot >= self.slots {
            return Err(format!("slot {slot} of {}", self.slots));
        }
        if bytes.len() != self.slot_bytes() {
            return Err(format!(
                "a slot is {} bytes, not {}",
                self.slot_bytes(),
                bytes.len()
            ));
        }
        Ok((slot * self.slot_bytes()) as u64)
    }

    /// Writes one expert into `slot` from f32 values rounded to f16:
    /// `gate_up` is `[2 * inter, hidden]` with the gate rows first, `down` is
    /// `[hidden, inter]`.
    ///
    /// # Errors
    ///
    /// As [`write_slot_bytes`](Self::write_slot_bytes), when the slices have the
    /// wrong lengths, and for a slot buffer that is not f16.
    pub fn write_expert_f32(
        &self,
        ctx: &WgpuContext,
        slot: usize,
        gate_up: &[f32],
        down: &[f32],
    ) -> Result<(), String> {
        if self.encoding != ExpertEncoding::F16 {
            return Err(format!(
                "f32 values go into f16 slots, not {:?}; write the bytes of the entry",
                self.encoding
            ));
        }
        let (h, i) = (self.hidden, self.inter);
        if gate_up.len() != 2 * i * h || down.len() != h * i {
            return Err(format!(
                "an expert is gate_up {} and down {} values, not {} and {}",
                2 * i * h,
                h * i,
                gate_up.len(),
                down.len()
            ));
        }
        use half::slice::HalfFloatSliceExt;
        const STRIP: usize = 1024;
        let total = gate_up.len() + down.len();
        let mut bytes = vec![0u8; total * 2];
        let mut halves = [half::f16::ZERO; STRIP];
        let mut out_offset = 0usize;
        for slice in [gate_up, down] {
            for src in slice.chunks(STRIP) {
                let h = &mut halves[..src.len()];
                h.convert_from_f32_slice(src);
                let dst_slice = &mut bytes[out_offset..out_offset + src.len() * 2];
                for (dst, &val) in dst_slice.as_chunks_mut::<2>().0.iter_mut().zip(h.iter()) {
                    *dst = val.to_le_bytes();
                }
                out_offset += src.len() * 2;
            }
        }
        self.write_slot_bytes(ctx, slot, &bytes)
    }
}

fn being_filled(slot: u32) -> String {
    format!("slot {slot} is being filled by the host")
}

/// The experts a token is sent to and the weight of each, in the order of
/// decreasing router probability.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MoeRouting {
    /// Expert indexes.
    pub experts: Vec<u32>,
    /// The weight of each expert's output.
    pub weights: Vec<f32>,
}

/// The routing of one token from its router logits, as
/// `Qwen4MoeTextTopKRouter` does it: a softmax over all experts, the
/// `top_k` largest probabilities (the lower index first on a tie), and with
/// `norm_topk_prob` those probabilities divided by their sum.
///
/// # Errors
///
/// Returns an error when `top_k` is zero or above the number of logits, and
/// when a logit is NaN.
pub fn moe_route(logits: &[f32], top_k: usize, norm_topk_prob: bool) -> Result<MoeRouting, String> {
    moe_route_skipping(logits, top_k, norm_topk_prob, 0.0)
}

/// Drops from `order` and `weights` (parallel, largest weight first) every
/// expert whose weight is below `beta` times the largest, then scales the
/// kept weights so that they add up to what all of them did.
///
/// The largest weight is never below `beta` times itself for `beta < 1`, so
/// one expert always stays. A `beta` of 0 changes nothing.
fn skip_small_weights(order: &mut Vec<usize>, weights: &mut Vec<f64>, beta: f64) {
    let Some(largest) = weights.iter().copied().max_by(f64::total_cmp) else {
        return;
    };
    let cutoff = beta * largest;
    let before: f64 = weights.iter().sum();
    let mut keep = weights.iter().map(|&w| w >= cutoff);
    order.retain(|_| keep.next().unwrap_or(true));
    weights.retain(|&w| w >= cutoff);
    let after: f64 = weights.iter().sum();
    for w in weights.iter_mut() {
        *w *= before / after;
    }
}

/// [`moe_route`] with dynamic expert skipping: after the top-k and the
/// renormalisation, every expert whose weight is below `skip_beta` times the
/// largest weight of the token is dropped, and the kept weights are scaled to
/// the sum they had before (1 with `norm_topk_prob`). The experts and weights
/// that remain keep the order of decreasing probability. With a `skip_beta`
/// of 0 the result is that of [`moe_route`].
///
/// # Errors
///
/// As [`moe_route`], and when `skip_beta` is not in `0..1`.
pub fn moe_route_skipping(
    logits: &[f32],
    top_k: usize,
    norm_topk_prob: bool,
    skip_beta: f32,
) -> Result<MoeRouting, String> {
    if top_k == 0 || top_k > logits.len() {
        return Err(format!("top_k {top_k} of {} experts", logits.len()));
    }
    if !(0.0..1.0).contains(&skip_beta) {
        return Err(format!("the skip threshold {skip_beta} is not in 0..1"));
    }
    if logits.iter().any(|v| v.is_nan()) {
        return Err("a router logit is NaN".to_string());
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&v| f64::from(v - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let cmp = |&a: &usize, &b: &usize| exps[b].total_cmp(&exps[a]).then(a.cmp(&b));
    if top_k < order.len() {
        order.select_nth_unstable_by(top_k - 1, cmp);
        order.truncate(top_k);
    }
    order.sort_unstable_by(cmp);
    let picked: f64 = order.iter().map(|&e| exps[e]).sum();
    let norm = if norm_topk_prob { picked } else { total };
    if skip_beta == 0.0 {
        return Ok(MoeRouting {
            experts: order.iter().map(|&e| e as u32).collect(),
            weights: order.iter().map(|&e| (exps[e] / norm) as f32).collect(),
        });
    }
    let mut weights: Vec<f64> = order.iter().map(|&e| exps[e] / norm).collect();
    skip_small_weights(&mut order, &mut weights, f64::from(skip_beta));
    Ok(MoeRouting {
        experts: order.iter().map(|&e| e as u32).collect(),
        weights: weights.iter().map(|&w| w as f32).collect(),
    })
}

/// DeepSeek-V4's expert routing: each logit becomes `sqrt(softplus(logit))`,
/// computed in f64; the `top_k` experts with the largest
/// `score + bias` are picked (the lower index first on a tie), in that order;
/// their weights are their raw scores divided by the sum of the picked
/// scores plus 1e-20, times `route_scale`. The bias steers the choice only.
/// `softplus` is PyTorch's: `ln(1 + e^x)`, and `x` itself above 20.
///
/// # Errors
///
/// Returns an error when `top_k` is zero or above the number of logits, when
/// `bias` does not have one value per logit, and when a logit or a bias is
/// NaN.
pub fn moe_route_sqrt_softplus(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    route_scale: f32,
) -> Result<MoeRouting, String> {
    if top_k == 0 || top_k > logits.len() {
        return Err(format!("top_k {top_k} of {} experts", logits.len()));
    }
    if bias.len() != logits.len() {
        return Err(format!(
            "{} bias values for {} experts",
            bias.len(),
            logits.len()
        ));
    }
    if !route_scale.is_finite() {
        return Err(format!("route_scale {route_scale} is not finite"));
    }
    if logits.iter().chain(bias).any(|v| !v.is_finite()) {
        return Err("a router logit or bias is not finite".to_string());
    }
    let softplus = |x: f64| if x > 20.0 { x } else { x.exp().ln_1p() };
    let scores: Vec<f64> = logits
        .iter()
        .map(|&v| softplus(f64::from(v)).sqrt())
        .collect();
    let keys: Vec<f64> = scores
        .iter()
        .zip(bias)
        .map(|(&s, &b)| s + f64::from(b))
        .collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let cmp = |&a: &usize, &b: &usize| keys[b].total_cmp(&keys[a]).then(a.cmp(&b));
    if top_k < order.len() {
        order.select_nth_unstable_by(top_k - 1, cmp);
        order.truncate(top_k);
    }
    order.sort_unstable_by(cmp);
    let picked: f64 = order.iter().map(|&e| scores[e]).sum();
    let norm = picked + 1e-20;
    Ok(MoeRouting {
        experts: order.iter().map(|&e| e as u32).collect(),
        weights: order
            .iter()
            .map(|&e| (scores[e] / norm * f64::from(route_scale)) as f32)
            .collect(),
    })
}

/// The callback of [`ComputeEngine::moe_block_forward`]: the picked experts
/// of a token in, the slot that holds each out.
pub type ResolveSlots<'a> = dyn FnMut(&[u32]) -> Result<Vec<u32>, String> + 'a;

/// Where the picked experts of one token sit, from [`ExpertStore::place`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlacedExperts {
    /// The slot of each picked expert, in the order of the picks.
    pub slots: Vec<u32>,
    /// For each pick, whether its slot gets the expert only in
    /// [`ExpertStore::load`]; `false` for an expert the slot holds already.
    pub loading: Vec<bool>,
}

/// A store that brings experts into slots while a block runs, for
/// [`ComputeEngine::moe_block_forward_streamed`]. Per token `route`, `place`
/// and `load` are called once, in this order.
pub trait ExpertStore {
    /// Chooses the experts of a token from its router logits, before
    /// `place`. The default is the routing of the model,
    /// [`moe_route_skipping`]; a store that overrides it changes what the
    /// token computes.
    ///
    /// # Errors
    ///
    /// Why the token cannot be routed.
    fn route(
        &mut self,
        logits: &[f32],
        top_k: usize,
        norm_topk_prob: bool,
        skip_beta: f32,
    ) -> Result<MoeRouting, String> {
        moe_route_skipping(logits, top_k, norm_topk_prob, skip_beta)
    }

    /// Maps the picked experts of a token to slots and starts to fetch the
    /// ones that no slot holds, without waiting for them.
    ///
    /// # Errors
    ///
    /// Why the picks have no slots.
    fn place(&mut self, experts: &[u32]) -> Result<PlacedExperts, String>;

    /// Writes every expert that `place` reported as loading into its slot.
    /// The shared expert and the experts that were in a slot are recorded
    /// by now: a store that waits here submits them first (a readback does,
    /// or [`WgpuContext::flush`]), so the GPU runs them during the wait.
    ///
    /// # Errors
    ///
    /// Why an expert could not be loaded.
    fn load(&mut self, ctx: &WgpuContext) -> Result<(), String>;

    /// An f32 tensor, already queued, that the store wants to read together
    /// with the router logits: the block copies both to the host in one
    /// readback, so the host waits for the GPU once and not twice. `None`
    /// (the default) asks for nothing. A store that returns a tensor gets
    /// its values from [`set_companion`](Self::set_companion) before
    /// `place`.
    fn companion(&self) -> Option<UnifiedTensor> {
        None
    }

    /// The values of [`companion`](Self::companion), read with the router
    /// logits.
    fn set_companion(&mut self, _values: Vec<f32>) {}
}

/// Copies `a` and `b` (f32 tensors) to the host with one readback: the two
/// are joined on the GPU in order and the joined tensor is read, so the host
/// waits once. The values are those of two separate reads.
fn read_together(
    ctx: &WgpuContext,
    a: &UnifiedTensor,
    b: &UnifiedTensor,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if a.dtype != DType::FP32 || b.dtype != DType::FP32 {
        return Err("a joined readback is for f32 tensors".to_string());
    }
    let (bytes_a, bytes_b) = (a.size_in_bytes(), b.size_in_bytes());
    let joined = UnifiedTensor::empty(ctx, &[((bytes_a + bytes_b) / 4) as usize]);
    ctx.record(|encoder| {
        encoder.copy_buffer_to_buffer(a.buffer(), 0, joined.buffer(), 0, bytes_a);
        encoder.copy_buffer_to_buffer(b.buffer(), 0, joined.buffer(), bytes_a, bytes_b);
    });
    let mut values = pollster::block_on(joined.to_vec(ctx)).map_err(|e| e.to_string())?;
    let second = values.split_off((bytes_a / 4) as usize);
    Ok((values, second))
}

/// A [`ResolveSlots`] callback as a store: every expert is in its slot when
/// `place` returns.
struct Resolved<'a, 'b>(&'a mut ResolveSlots<'b>);

impl ExpertStore for Resolved<'_, '_> {
    fn place(&mut self, experts: &[u32]) -> Result<PlacedExperts, String> {
        let slots = (self.0)(experts)?;
        Ok(PlacedExperts {
            loading: vec![false; slots.len()],
            slots,
        })
    }

    fn load(&mut self, _ctx: &WgpuContext) -> Result<(), String> {
        Ok(())
    }
}

/// Refuses an expert call the kernels cannot run: see the errors of
/// [`ComputeEngine::moe_experts`].
fn check_experts(
    slots: &ExpertSlots,
    x: &UnifiedTensor,
    token: usize,
    slot_ids: &[u32],
    weights: &UnifiedTensor,
    out: &UnifiedTensor,
) -> Result<(), String> {
    let h = slots.hidden;
    let k = slot_ids.len();
    if k == 0 {
        return Err("an expert call needs at least one slot".to_string());
    }
    if let Some(&slot) = slot_ids.iter().find(|&&s| s as usize >= slots.slots) {
        return Err(format!("slot {slot} of {}", slots.slots));
    }
    let rows = |t: &UnifiedTensor| t.shape.iter().product::<usize>() / h;
    for (name, t) in [("x", x), ("out", out)] {
        if t.dtype != DType::FP32 || t.shape.iter().product::<usize>() != rows(t) * h {
            return Err(format!(
                "{name} must be f32 rows of {h} values, not {:?} {:?}",
                t.dtype, t.shape
            ));
        }
        if token >= rows(t) {
            return Err(format!("token {token} of {} rows of {name}", rows(t)));
        }
    }
    if weights.dtype != DType::FP32 || weights.shape.iter().product::<usize>() < k {
        return Err(format!(
            "{k} f32 weights are needed, not {:?}",
            weights.shape
        ));
    }
    Ok(())
}

/// The parameters of an expert kernel over `experts` experts of `slots`, for
/// row `token` of the input and the output.
fn expert_params(
    ctx: &WgpuContext,
    slots: &ExpertSlots,
    experts: usize,
    token: usize,
    accumulate: bool,
) -> Result<Params, String> {
    let (h, i) = (slots.hidden, slots.inter);
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit in a u32"));
    let (group, section_words) = match slots.encoding {
        ExpertEncoding::F16 => (0, 0),
        ExpertEncoding::Q4 { group } => (
            group,
            ExpertEncoding::q4_section_bytes(h, i, group as usize) / 4,
        ),
        ExpertEncoding::Fp4 => (FP4_GROUP as u32, ExpertEncoding::fp4_matrix_bytes(h, i) / 4),
    };
    Ok(uniform(
        ctx,
        bytemuck::cast_slice(&[
            to_u32(h)?,
            to_u32(i)?,
            to_u32(experts)?,
            to_u32(token * h)?,
            to_u32(token * h)?,
            u32::from(accumulate),
            group,
            to_u32(slots.slot_bytes() / 4)?,
            to_u32(section_words)?,
            to_u32(2 * section_words)?,
            0,
            0,
            slots.swiglu_limit.to_bits(),
            0,
            0,
            0,
        ]),
    ))
}

/// The device buffers of the rows calls for one layer of a chunk: the table
/// and weights of a [`RowBatch`], the activations of its entries and their
/// down products. Made once for the largest chunk and refilled for each layer
/// with [`fill`](Self::fill): a refill is a queue write after the work already
/// recorded, so the layer before keeps its own table until it has run.
pub struct RowBuffers {
    table: UnifiedTensor,
    weights: UnifiedTensor,
    /// The activations `silu(gate x) * (up x)` of the entries.
    act: UnifiedTensor,
    /// The down products of the entries, not yet weighted.
    part: UnifiedTensor,
    entries: usize,
    table_words: usize,
    hidden: usize,
    inter: usize,
    /// The id of the batch the table holds, 0 for none.
    filled: AtomicU64,
}

impl RowBuffers {
    /// Buffers for any batch of at most `rows` rows and `entries` entries over
    /// experts of `slots`' size.
    ///
    /// # Errors
    ///
    /// Returns an error for no entries, and when a buffer would be larger than
    /// one storage binding of this device.
    pub fn with_capacity(
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        rows: usize,
        entries: usize,
    ) -> Result<Self, String> {
        if rows == 0 || entries == 0 {
            return Err("row buffers need rows and entries above 0".to_string());
        }
        let table_words = RowBatch::max_table_words(rows, entries);
        let values = entries
            .checked_mul(slots.hidden.max(slots.inter))
            .ok_or_else(|| "row buffer size overflows".to_string())?;
        let widest = (values.max(table_words) as u64)
            .checked_mul(4)
            .ok_or_else(|| "row buffer byte size overflows".to_string())?;
        ctx.check_storage_binding_bytes(
            widest,
            &format!(
                "{entries} entries of {} values",
                slots.hidden.max(slots.inter)
            ),
        )?;
        Ok(Self {
            table: UnifiedTensor::empty_unpooled(ctx, &[table_words], DType::FP32),
            weights: UnifiedTensor::empty_unpooled(ctx, &[entries], DType::FP32),
            act: UnifiedTensor::empty_unpooled(ctx, &[entries * slots.inter], DType::FP32),
            part: UnifiedTensor::empty_unpooled(ctx, &[entries * slots.hidden], DType::FP32),
            entries,
            table_words,
            hidden: slots.hidden,
            inter: slots.inter,
            filled: AtomicU64::new(0),
        })
    }

    /// Writes the table and weights of `batch`. The calls recorded before run
    /// with what the buffers held, the ones after with `batch`.
    ///
    /// # Errors
    ///
    /// Returns an error when the batch has more entries than the buffers were
    /// made for, or a table that is longer, and while work is held
    /// ([`WgpuContext::hold`]), which the write would overtake.
    pub fn fill(&self, ctx: &WgpuContext, batch: &RowBatch) -> Result<(), String> {
        if ctx.is_held() {
            return Err("a batch cannot be written while work is held".to_string());
        }
        if batch.entries() > self.entries || batch.table().len() > self.table_words {
            return Err(format!(
                "a batch of {} entries and {} table words does not fit buffers of {} and {}",
                batch.entries(),
                batch.table().len(),
                self.entries,
                self.table_words
            ));
        }
        self.table
            .write_data(ctx, bytemuck::cast_slice(batch.table()));
        self.weights
            .write_data(ctx, bytemuck::cast_slice(batch.weights()));
        self.filled.store(batch.id(), Ordering::Relaxed);
        Ok(())
    }
}

/// Refuses a rows call the kernels cannot run: see the errors of
/// [`ComputeEngine::moe_experts_rows`].
fn check_experts_rows(
    slots: &ExpertSlots,
    x: &UnifiedTensor,
    batch: &RowBatch,
    buffers: &RowBuffers,
    wave: usize,
) -> Result<(), String> {
    let h = slots.hidden;
    if wave >= batch.waves() {
        return Err(format!("wave {wave} of {}", batch.waves()));
    }
    if batch.wave_tiles(wave).len() > 65535 {
        return Err(format!(
            "wave {wave} has {} tiles, above the 65535 of a grid",
            batch.wave_tiles(wave).len()
        ));
    }
    if batch.max_slot() as usize >= slots.slots {
        return Err(format!("slot {} of {}", batch.max_slot(), slots.slots));
    }
    if x.dtype != DType::FP32 || x.shape.iter().product::<usize>() % h != 0 {
        return Err(format!(
            "x must be f32 rows of {h} values, not {:?} {:?}",
            x.dtype, x.shape
        ));
    }
    let x_rows = x.shape.iter().product::<usize>() / h;
    if batch.rows() > x_rows {
        return Err(format!(
            "{} rows in the batch, {x_rows} rows of x",
            batch.rows()
        ));
    }
    if buffers.hidden != h || buffers.inter != slots.inter {
        return Err(format!(
            "buffers for experts of {} by {}, slots of {h} by {}",
            buffers.hidden, buffers.inter, slots.inter
        ));
    }
    if buffers.filled.load(Ordering::Relaxed) != batch.id() {
        return Err("the buffers hold another batch: fill them with this one first".to_string());
    }
    Ok(())
}

/// Why slots of [`ExpertEncoding::Fp4`] run one token at a time.
const NO_FP4_ROWS: &str = "the kernels for several rows do not read experts in FP4";

/// The parameters of a rows kernel: the table section it reads and the first
/// tile of its wave.
fn rows_params(
    ctx: &WgpuContext,
    slots: &ExpertSlots,
    table_off: usize,
    tile0: usize,
    accumulate: bool,
) -> Result<Params, String> {
    let (h, i) = (slots.hidden, slots.inter);
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit in a u32"));
    let (group, section_words) = match slots.encoding {
        ExpertEncoding::F16 => (0, 0),
        ExpertEncoding::Q4 { group } => (
            group,
            ExpertEncoding::q4_section_bytes(h, i, group as usize) / 4,
        ),
        ExpertEncoding::Fp4 => return Err(NO_FP4_ROWS.to_string()),
    };
    Ok(uniform(
        ctx,
        bytemuck::cast_slice(&[
            to_u32(h)?,
            to_u32(i)?,
            0,
            0,
            0,
            u32::from(accumulate),
            group,
            to_u32(slots.slot_bytes() / 4)?,
            to_u32(section_words)?,
            to_u32(2 * section_words)?,
            to_u32(table_off)?,
            to_u32(tile0)?,
            slots.swiglu_limit.to_bits(),
            0,
            0,
            0,
        ]),
    ))
}

/// The weights of one MoE block, which [`ComputeEngine::moe_block_forward`]
/// reads.
pub struct MoeBlock<'a> {
    /// The router, `[experts, hidden]`, f32 or f16. Prefer f32: an f16 router
    /// runs through the f16-weight matmul, whose logits are off by about 1e-4
    /// at hidden 2048 (a few units of 1e-5 in the output weights), and a
    /// 256-expert router in f32 is 2 MiB a layer.
    pub router: &'a UnifiedTensor,
    /// The routed experts' slots.
    pub experts: &'a ExpertSlots,
    /// The shared expert: one slot, with its own `inter`.
    pub shared: &'a ExpertSlots,
    /// The weight of `shared_expert_gate`, f32 `[hidden]`.
    pub shared_gate: &'a UnifiedTensor,
    /// Experts per token.
    pub top_k: usize,
    /// Divide the picked probabilities by their sum (`norm_topk_prob`).
    pub norm_topk_prob: bool,
    /// Skip the experts whose weight is below this fraction of the largest
    /// weight of the token (see [`moe_route_skipping`]); 0 skips none.
    pub skip_beta: f32,
}

impl ComputeEngine {
    /// The kernels, compiled on the first call, or `None` when this device
    /// cannot build them.
    fn moe_kernels(&self, ctx: &WgpuContext) -> Option<&MoeKernels> {
        self.moe
            .get_or_init(|| match MoeKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("the MoE kernels are off, this device refused them: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Adds up the weighted outputs of experts for one token: row `token` of
    /// `x` (`[n, hidden]`, f32) goes through each expert held by the slots
    /// `slot_ids` of `slots`, and `out[token] = sum_j weights[j] *
    /// expert_{slot_ids[j]}(x[token])`, or with `accumulate` that sum is
    /// added to what `out` holds. An expert is
    /// `down(silu(gate x) * (up x))`.
    ///
    /// # Errors
    ///
    /// Returns an error when `slot_ids` and `weights` differ in length or are
    /// empty, when a slot is out of range or, without a
    /// [`WgpuContext::hold`], held by a [`SlotMemory`], when `x` or `out` is
    /// not f32 with `hidden` values per row, when `token` is not a row of both,
    /// and when this device cannot build the kernels or lacks their workgroup
    /// memory.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries the slot buffer, the token, its slots and weights, and the output"
    )]
    pub fn moe_experts(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        x: &UnifiedTensor,
        token: usize,
        slot_ids: &[u32],
        weights: &UnifiedTensor,
        out: &UnifiedTensor,
        accumulate: bool,
    ) -> Result<(), String> {
        check_experts(slots, x, token, slot_ids, weights, out)?;
        ctx.check_storage_buffer(x.buffer(), "moe_experts input x")?;
        ctx.check_storage_buffer(out.buffer(), "moe_experts output")?;
        ctx.check_storage_buffer(weights.buffer(), "moe_experts weights")?;
        ctx.check_storage_buffer(slots.weights.buffer(), "moe_experts expert slots")?;
        let k = slot_ids.len();
        let act_elems = k
            .checked_mul(slots.inter)
            .ok_or_else(|| "moe_experts activation size overflows".to_string())?;
        let act_bytes = (act_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "moe_experts activation bytes overflow".to_string())?;
        ctx.check_storage_binding_bytes(act_bytes, "moe_experts activations")?;
        let _slots = slots.record_read(ctx, slot_ids.to_vec())?;
        let act = UnifiedTensor::empty(ctx, &[act_elems]);
        let rows: Vec<u32> = (0u32..).take(k).collect();
        self.gate_up(ctx, slots, x, token, slot_ids, &rows, &act)?;
        self.down(ctx, slots, token, slot_ids, &act, weights, out, accumulate)
    }

    /// Records the gate and up products of some experts of one token: for
    /// each `j` of `picks`, row `j` of `act` becomes `silu(gate x) * (up x)`
    /// of the expert in slot `slot_ids[j]`. The rows of the other experts are
    /// left as they are, so a later call can fill them.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries the slot buffer, the token, its slots, the experts to run and their activations"
    )]
    fn gate_up(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        x: &UnifiedTensor,
        token: usize,
        slot_ids: &[u32],
        picks: &[u32],
        act: &UnifiedTensor,
    ) -> Result<(), String> {
        if picks.is_empty() {
            return Ok(());
        }
        // The slot of each expert of this call, then the row of `act` it writes.
        let mut call_ids = Vec::with_capacity(2 * picks.len());
        for &j in picks {
            let slot = slot_ids
                .get(j as usize)
                .ok_or_else(|| format!("expert {j} of {} picks", slot_ids.len()))?;
            call_ids.push(*slot);
        }
        call_ids.extend_from_slice(picks);
        let ids =
            UnifiedTensor::from_bytes(ctx, bytemuck::cast_slice(&call_ids), &[call_ids.len()]);
        self.gate_up_ids(ctx, slots, x, token, &ids, picks.len(), act)
    }

    /// [`gate_up`](Self::gate_up) for `experts` experts whose ids are on the
    /// device: `ids` holds the slot of each, then the row of `act` each one
    /// writes. An expert with the slot `u32::MAX` is skipped.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries the slot buffer, the token, its slots, the experts to run and their activations"
    )]
    pub(super) fn gate_up_ids(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        x: &UnifiedTensor,
        token: usize,
        ids: &UnifiedTensor,
        experts: usize,
        act: &UnifiedTensor,
    ) -> Result<(), String> {
        ctx.check_storage_buffer(x.buffer(), "moe gate_up input x")?;
        ctx.check_storage_buffer(slots.weights.buffer(), "moe gate_up expert slots")?;
        ctx.check_storage_buffer(ids.buffer(), "moe gate_up ids")?;
        ctx.check_storage_buffer(act.buffer(), "moe gate_up activations")?;
        let kernels = self.moe_kernels_checked(ctx)?;
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit in a u32"));
        let params = expert_params(ctx, slots, experts, token, false)?;
        // The gate and up matrices are two of the three of a slot.
        let groups = (to_u32(slots.inter.div_ceil(ROWS))?, to_u32(experts)?, 1);
        match slots.encoding {
            ExpertEncoding::F16 => self.run(
                ctx,
                &kernels.gate_up,
                &[
                    (0, &params),
                    (1, x.buffer()),
                    (2, slots.weights.buffer()),
                    (3, ids.buffer()),
                    (4, act.buffer()),
                ],
                groups,
            ),
            ExpertEncoding::Q4 { .. } | ExpertEncoding::Fp4 => self.run(
                ctx,
                match slots.encoding {
                    ExpertEncoding::Fp4 => &kernels.fp4(ctx, self.immediates)?[0],
                    _ => &kernels.gate_up_q4,
                },
                &[
                    (0, &params),
                    (1, x.buffer()),
                    (3, ids.buffer()),
                    (4, act.buffer()),
                    (10, slots.weights.buffer()),
                ],
                groups,
            ),
        }
        Ok(())
    }

    /// Records the down products of every expert of one token, in the order
    /// of `slot_ids`: `out[token] = sum_j weights[j] * (down_j . act[j])`, or
    /// with `accumulate` that sum added to what `out` holds.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries the slot buffer, the token, its slots, activations and weights, and the output"
    )]
    fn down(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        token: usize,
        slot_ids: &[u32],
        act: &UnifiedTensor,
        weights: &UnifiedTensor,
        out: &UnifiedTensor,
        accumulate: bool,
    ) -> Result<(), String> {
        let ids = UnifiedTensor::from_bytes(ctx, bytemuck::cast_slice(slot_ids), &[slot_ids.len()]);
        let experts = slot_ids.len();
        self.down_ids(
            ctx, slots, token, &ids, experts, act, weights, out, accumulate,
        )
    }

    /// [`down`](Self::down) for `experts` experts whose slots are the first
    /// values of `ids` on the device. One with the slot `u32::MAX` is skipped.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries the slot buffer, the token, its slots, activations and weights, and the output"
    )]
    pub(super) fn down_ids(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        token: usize,
        ids: &UnifiedTensor,
        experts: usize,
        act: &UnifiedTensor,
        weights: &UnifiedTensor,
        out: &UnifiedTensor,
        accumulate: bool,
    ) -> Result<(), String> {
        ctx.check_storage_buffer(slots.weights.buffer(), "moe down expert slots")?;
        ctx.check_storage_buffer(ids.buffer(), "moe down ids")?;
        ctx.check_storage_buffer(act.buffer(), "moe down activations")?;
        ctx.check_storage_buffer(weights.buffer(), "moe down weights")?;
        ctx.check_storage_buffer(out.buffer(), "moe down output")?;
        let kernels = self.moe_kernels_checked(ctx)?;
        let params = expert_params(ctx, slots, experts, token, accumulate)?;
        let rows = u32::try_from(slots.hidden.div_ceil(ROWS))
            .map_err(|_| format!("hidden {} does not fit in a u32", slots.hidden))?;
        match slots.encoding {
            ExpertEncoding::F16 => self.run(
                ctx,
                &kernels.down,
                &[
                    (0, &params),
                    (2, slots.weights.buffer()),
                    (3, ids.buffer()),
                    (5, act.buffer()),
                    (6, weights.buffer()),
                    (9, out.buffer()),
                ],
                (rows, 1, 1),
            ),
            ExpertEncoding::Q4 { .. } | ExpertEncoding::Fp4 => {
                let entries: [(u32, &dyn super::Arg); 6] = [
                    (0, &params),
                    (3, ids.buffer()),
                    (5, act.buffer()),
                    (6, weights.buffer()),
                    (9, out.buffer()),
                    (10, slots.weights.buffer()),
                ];
                if let Some(fast) = self.moe_down_q4_fast(ctx, slots) {
                    let alias = slots.weights.buffer();
                    let fast_entries: [(u32, &dyn super::Arg); 7] = [
                        (0, &params),
                        (3, ids.buffer()),
                        (5, act.buffer()),
                        (6, weights.buffer()),
                        (9, out.buffer()),
                        (10, alias),
                        (13, alias),
                    ];
                    self.run(ctx, fast, &fast_entries, (rows, 1, 1))
                } else {
                    let down = match slots.encoding {
                        ExpertEncoding::Fp4 => &kernels.fp4(ctx, self.immediates)?[1],
                        _ => &kernels.down_q4,
                    };
                    self.run(ctx, down, &entries, (rows, 1, 1))
                }
            }
        }
        Ok(())
    }

    /// The rows kernels, or why they cannot run here.
    fn moe_rows_kernels(&self, ctx: &WgpuContext) -> Result<&RowsKernels, String> {
        if THREADS > self.small_m_max_threads || ROWS_WORKGROUP_BYTES > self.small_m_max_bytes {
            return Err(format!(
                "this device lacks the threads or the {ROWS_WORKGROUP_BYTES} bytes of workgroup memory of the rows kernels"
            ));
        }
        self.moe_kernels_checked(ctx)?
            .rows
            .get_or_init(|| match RowsKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("the MoE rows kernels are off, this device refused them: {e}");
                    None
                }
            })
            .as_ref()
            .ok_or_else(|| "this device cannot build the MoE rows kernels".to_string())
    }

    /// Runs the experts of one wave of `batch` for every row that picked them:
    /// two dispatches. Each entry `e` of the wave gets
    /// `act[e] = silu(gate x[row_e]) * (up x[row_e])` of the expert in its
    /// slot, then `part[e] = down . act[e]`. The router weights are applied by
    /// [`moe_combine_rows`](Self::moe_combine_rows). The sums are those of the
    /// one-row call ([`moe_experts`](Self::moe_experts)) apart from fused
    /// multiply-add rounding.
    ///
    /// # Errors
    ///
    /// Returns an error when `wave` is not a wave of `batch`, when a slot of
    /// the batch is not one of `slots`, when `x` is not f32 rows of `hidden`
    /// values or has fewer rows than the batch, when `buffers` were made for
    /// other experts or hold another batch, and when this device cannot build
    /// the kernels or lacks their workgroup memory (8 KiB).
    pub fn moe_experts_rows(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        x: &UnifiedTensor,
        batch: &RowBatch,
        buffers: &RowBuffers,
        wave: usize,
    ) -> Result<(), String> {
        check_experts_rows(slots, x, batch, buffers, wave)?;
        ctx.check_storage_buffer(x.buffer(), "moe_experts_rows input x")?;
        ctx.check_storage_buffer(slots.weights.buffer(), "moe_experts_rows expert slots")?;
        ctx.check_storage_buffer(buffers.act.buffer(), "moe_experts_rows activations")?;
        ctx.check_storage_buffer(buffers.table.buffer(), "moe_experts_rows table")?;
        ctx.check_storage_buffer(buffers.part.buffer(), "moe_experts_rows part")?;
        let tiles = batch.wave_tiles(wave);
        let kernels = self.moe_rows_kernels(ctx)?;
        if tiles.is_empty() {
            return Ok(());
        }
        let slot_of = |tile| batch.tile_info(tile).map(|(slot, _, _)| slot);
        let _slots = slots.record(tiles.clone().filter_map(slot_of).collect())?;
        let params = rows_params(ctx, slots, batch.entry_row_at(), tiles.start, false)?;
        let n = u32::try_from(tiles.len()).map_err(|_| "too many tiles".to_string())?;
        let inter_groups = u32::try_from(slots.inter.div_ceil(ROWS))
            .map_err(|_| format!("inter {} does not fit in a u32", slots.inter))?;
        let hidden_groups = u32::try_from(slots.hidden.div_ceil(ROWS))
            .map_err(|_| format!("hidden {} does not fit in a u32", slots.hidden))?;
        match slots.encoding {
            ExpertEncoding::F16 => {
                self.run(
                    ctx,
                    &kernels.gate_up,
                    &[
                        (0, &params),
                        (1, x.buffer()),
                        (2, slots.weights.buffer()),
                        (4, buffers.act.buffer()),
                        (11, buffers.table.buffer()),
                    ],
                    (inter_groups, n, 1),
                );
                self.run(
                    ctx,
                    &kernels.down,
                    &[
                        (0, &params),
                        (2, slots.weights.buffer()),
                        (5, buffers.act.buffer()),
                        (11, buffers.table.buffer()),
                        (12, buffers.part.buffer()),
                    ],
                    (hidden_groups, n, 1),
                );
            }
            ExpertEncoding::Q4 { .. } => {
                self.run(
                    ctx,
                    &kernels.gate_up_q4,
                    &[
                        (0, &params),
                        (1, x.buffer()),
                        (4, buffers.act.buffer()),
                        (10, slots.weights.buffer()),
                        (11, buffers.table.buffer()),
                    ],
                    (inter_groups, n, 1),
                );
                self.run(
                    ctx,
                    &kernels.down_q4,
                    &[
                        (0, &params),
                        (5, buffers.act.buffer()),
                        (10, slots.weights.buffer()),
                        (11, buffers.table.buffer()),
                        (12, buffers.part.buffer()),
                    ],
                    (hidden_groups, n, 1),
                );
            }
            ExpertEncoding::Fp4 => return Err(NO_FP4_ROWS.to_string()),
        }
        Ok(())
    }

    /// Adds up the weighted down products of every row of `batch`, after the
    /// calls of all its waves: `out[row] = sum_e weights[e] * part[e]` over the
    /// entries of the row in the order of its waves, or with `accumulate` that
    /// sum added to what `out` holds (the shared expert written first). One
    /// dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error when `out` is not f32 rows of `hidden` values with
    /// at least the rows of the batch, when `buffers` were made for other
    /// experts or hold another batch, and when this device cannot build the
    /// kernels.
    pub fn moe_combine_rows(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        batch: &RowBatch,
        buffers: &RowBuffers,
        out: &UnifiedTensor,
        accumulate: bool,
    ) -> Result<(), String> {
        let h = slots.hidden;
        if out.dtype != DType::FP32 || out.shape.iter().product::<usize>() % h != 0 {
            return Err(format!(
                "out must be f32 rows of {h} values, not {:?} {:?}",
                out.dtype, out.shape
            ));
        }
        let out_rows = out.shape.iter().product::<usize>() / h;
        if batch.rows() > out_rows {
            return Err(format!(
                "{} rows in the batch, {out_rows} rows of out",
                batch.rows()
            ));
        }
        if buffers.hidden != h || buffers.filled.load(Ordering::Relaxed) != batch.id() {
            return Err("the buffers are for other experts or hold another batch".to_string());
        }
        ctx.check_storage_buffer(out.buffer(), "moe_combine_rows output")?;
        ctx.check_storage_buffer(buffers.weights.buffer(), "moe_combine_rows weights")?;
        ctx.check_storage_buffer(buffers.table.buffer(), "moe_combine_rows table")?;
        ctx.check_storage_buffer(buffers.part.buffer(), "moe_combine_rows part")?;
        let kernels = self.moe_rows_kernels(ctx)?;
        let params = rows_params(ctx, slots, batch.row_off_at(), 0, accumulate)?;
        let rows = u32::try_from(batch.rows()).map_err(|_| "too many rows".to_string())?;
        if rows > 65535 {
            return Err(format!("{rows} rows, above the 65535 of a grid"));
        }
        let columns = u32::try_from(h.div_ceil(256)).map_err(|_| "hidden too large".to_string())?;
        self.run(
            ctx,
            &kernels.combine,
            &[
                (0, &params),
                (6, buffers.weights.buffer()),
                (9, out.buffer()),
                (11, buffers.table.buffer()),
                (12, buffers.part.buffer()),
            ],
            (columns, rows, 1),
        );
        Ok(())
    }

    /// The kernels, or why they cannot run here.
    fn moe_kernels_checked(&self, ctx: &WgpuContext) -> Result<&MoeKernels, String> {
        if THREADS > self.small_m_max_threads || WORKGROUP_BYTES > self.small_m_max_bytes {
            return Err(
                "this device lacks the threads or workgroup memory of the MoE kernels".to_string(),
            );
        }
        self.moe_kernels(ctx)
            .ok_or_else(|| "this device cannot build the MoE kernels".to_string())
    }

    /// Adds the shared expert's output for row `token` of `x` to `out`:
    /// `out[token] += sigmoid(shared_gate . x[token]) * expert(x[token])`,
    /// the expert being the one held by slot 0 of `shared`.
    ///
    /// # Errors
    ///
    /// As [`moe_experts`](Self::moe_experts), and when `shared_gate` is not f32
    /// with `hidden` values.
    pub fn moe_shared_expert(
        &self,
        ctx: &WgpuContext,
        shared: &ExpertSlots,
        shared_gate: &UnifiedTensor,
        x: &UnifiedTensor,
        token: usize,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        self.shared_expert(ctx, shared, shared_gate, x, token, out, true)
    }

    /// [`moe_shared_expert`](Self::moe_shared_expert), or without
    /// `accumulate` the shared expert's output replaces row `token` of `out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the call carries the shared slot and its gate, the token, the output and how it is written"
    )]
    pub(super) fn shared_expert(
        &self,
        ctx: &WgpuContext,
        shared: &ExpertSlots,
        shared_gate: &UnifiedTensor,
        x: &UnifiedTensor,
        token: usize,
        out: &UnifiedTensor,
        accumulate: bool,
    ) -> Result<(), String> {
        let h = shared.hidden;
        check_shared_gate(shared, shared_gate)?;
        ctx.check_storage_buffer(x.buffer(), "moe_shared_expert input x")?;
        ctx.check_storage_buffer(out.buffer(), "moe_shared_expert output")?;
        ctx.check_storage_buffer(shared_gate.buffer(), "moe_shared_expert shared_gate")?;
        ctx.check_storage_buffer(shared.weights.buffer(), "moe_shared_expert shared slots")?;
        let kernels = self.moe_kernels_checked(ctx)?;
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit in a u32"));
        let gate = UnifiedTensor::empty(ctx, &[1]);
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(h)?,
                0,
                1,
                to_u32(token * h)?,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.scalar_gate,
            &[
                (0, &params),
                (1, x.buffer()),
                (7, gate.buffer()),
                (8, shared_gate.buffer()),
            ],
            (1, 1, 1),
        );
        self.moe_experts(ctx, shared, x, token, &[0], &gate, out, accumulate)
    }

    /// Queues the router matmul of `x` (f32 `[n, hidden]`) and returns the
    /// logits `[n, experts]` as a tensor, without waiting for the GPU: read
    /// them with `to_vec` when they are needed. [`moe_route`] turns one row
    /// into picks, as [`moe_block_forward`](Self::moe_block_forward) does, so
    /// the router of another layer can be applied to a stream early.
    ///
    /// # Errors
    ///
    /// Returns an error for a router that is not f16 or f32 `[experts,
    /// hidden]`, or an `x` that is not f32 with a multiple of `hidden` values.
    pub fn moe_router_logits(
        &self,
        ctx: &WgpuContext,
        router: &UnifiedTensor,
        x: &UnifiedTensor,
    ) -> Result<UnifiedTensor, String> {
        let &[experts, h] = &router.shape[..] else {
            return Err(format!(
                "the router must be [experts, hidden], not {:?}",
                router.shape
            ));
        };
        let total = x.shape.iter().product::<usize>();
        if x.dtype != DType::FP32 || h == 0 || total % h != 0 {
            return Err(format!("x must be f32 [n, {h}], not {:?}", x.shape));
        }
        let n_rows = total / h;
        let logit_elems = n_rows
            .checked_mul(experts)
            .ok_or_else(|| "moe_router_logits size overflows".to_string())?;
        let logit_bytes = (logit_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "moe_router_logits byte size overflows".to_string())?;
        ctx.check_storage_buffer(x.buffer(), "moe_router_logits input x")?;
        ctx.check_storage_buffer(router.buffer(), "moe_router_logits router")?;
        ctx.check_storage_binding_bytes(logit_bytes, "moe_router_logits output")?;
        let x2 = x.reshaped(&[n_rows, h]);
        let logits = UnifiedTensor::empty(ctx, &[n_rows, experts]);
        match router.dtype {
            DType::FP16 => self.matmul_bt_f16b(ctx, &x2, router, &logits),
            DType::FP32 => self.matmul_bt(ctx, &x2, router, &logits),
            other => return Err(format!("the router cannot be {other:?}")),
        }
        Ok(logits)
    }

    /// The whole block for `n` tokens: `x` and `out` are f32 `[n, hidden]`.
    /// Each token is routed (router logits on the device, the softmax and
    /// top-k on the host), its experts are mapped to slots by `resolve`, and
    /// `out[t] = sum_j w_j expert_j(x[t]) + sigmoid(shared_gate . x[t]) *
    /// shared(x[t])`. Returns each token's routing.
    ///
    /// `resolve` gets the picked expert indexes of a token and returns the
    /// slot that holds each, in the same order; it is called once per token,
    /// before that token's experts run. A store that keeps every expert
    /// resident passes `|experts| Ok(experts.to_vec())`; one that copies the
    /// missing experts into slots can do it there, or load them while the
    /// GPU works through
    /// [`moe_block_forward_streamed`](Self::moe_block_forward_streamed).
    ///
    /// # Errors
    ///
    /// Returns an error for tensors of the wrong type or size, for a router
    /// that is not `[experts, hidden]`, for `top_k` of zero or above the number
    /// of experts, for a `resolve` that fails or returns the wrong number of
    /// slots, and for what [`moe_experts`](Self::moe_experts) refuses.
    pub fn moe_block_forward(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
        resolve: &mut ResolveSlots<'_>,
    ) -> Result<Vec<MoeRouting>, String> {
        self.moe_block_forward_streamed(ctx, block, x, out, &mut Resolved(resolve))
    }

    /// [`moe_block_forward`](Self::moe_block_forward) with a store that may
    /// still be reading some of a token's experts when the token starts. Per
    /// token: `store.place`, then the shared expert and the gate and up
    /// products of the experts that are in a slot are recorded, then
    /// `store.load` brings in the rest, and their gate and up products and
    /// the down products of all the experts follow. The result has the same
    /// bits as with every expert resident: an expert's gate and up products
    /// do not depend on the other experts, and the down kernel still adds
    /// all of them in the order of the picks in one call.
    ///
    /// # Errors
    ///
    /// As [`moe_block_forward`](Self::moe_block_forward), with the store's
    /// errors in place of `resolve`'s.
    pub fn moe_block_forward_streamed(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
        store: &mut dyn ExpertStore,
    ) -> Result<Vec<MoeRouting>, String> {
        let h = block.experts.hidden;
        if block.shared.hidden != h {
            return Err(format!(
                "the shared expert has hidden {}, the routed ones {h}",
                block.shared.hidden
            ));
        }
        let n = x.shape.iter().product::<usize>() / h;
        let &[experts, router_h] = &block.router.shape[..] else {
            return Err(format!(
                "the router must be [experts, hidden], not {:?}",
                block.router.shape
            ));
        };
        if router_h != h || experts < block.top_k {
            return Err(format!(
                "a router [{experts}, {router_h}] does not fit hidden {h} and top_k {}",
                block.top_k
            ));
        }
        if x.dtype != DType::FP32 || x.shape.iter().product::<usize>() != n * h {
            return Err(format!("x must be f32 [n, {h}], not {:?}", x.shape));
        }
        ctx.check_storage_buffer(x.buffer(), "moe_block input x")?;
        ctx.check_storage_buffer(out.buffer(), "moe_block output")?;
        ctx.check_storage_buffer(block.router.buffer(), "moe_block router")?;
        ctx.check_storage_buffer(block.shared_gate.buffer(), "moe_block shared_gate")?;
        ctx.check_storage_buffer(block.experts.weights.buffer(), "moe_block expert slots")?;
        ctx.check_storage_buffer(block.shared.weights.buffer(), "moe_block shared slots")?;
        let x2 = x.reshaped(&[n, h]);
        let router_logits = self.moe_router_logits(ctx, block.router, &x2)?;
        // One readback per layer: a tensor that the store queued before the
        // router (the guess of the next layer) comes back with the logits.
        let logits = if let Some(companion) = store.companion() {
            let (logits, values) = read_together(ctx, &router_logits, &companion)?;
            store.set_companion(values);
            logits
        } else {
            pollster::block_on(router_logits.to_vec(ctx)).map_err(|e| e.to_string())?
        };
        check_shared_gate(block.shared, block.shared_gate)?;
        let joint = self.moe_with_shared(ctx, block.experts, block.shared);
        let mut routings = Vec::with_capacity(n);
        for t in 0..n {
            // A skipped expert is gone before `place`, so it gets no slot, no
            // read and no kernel call.
            let routing = store.route(
                &logits[t * experts..(t + 1) * experts],
                block.top_k,
                block.norm_topk_prob,
                block.skip_beta,
            )?;
            let k = routing.experts.len();
            if k == 0 {
                return Err(format!("the store chose no expert for token {t}"));
            }
            let placed = store.place(&routing.experts)?;
            if placed.slots.len() != k || placed.loading.len() != k {
                return Err(format!(
                    "the store placed {} slots ({} loading flags) for {k} experts",
                    placed.slots.len(),
                    placed.loading.len()
                ));
            }
            let weights = UnifiedTensor::new(ctx, &routing.weights, &[k]);
            check_experts(block.experts, &x2, t, &placed.slots, &weights, out)?;
            // The shared expert and the experts in a slot need nothing from
            // the store, so they go first and the GPU has them to run while
            // the store reads the others. One down call runs over all the
            // experts in the order of the picks: two partial sums would round
            // differently from the one sum.
            let (late, ready): (Vec<u32>, Vec<u32>) =
                (0u32..).take(k).partition(|&j| placed.loading[j as usize]);
            let ids = &placed.slots;
            // The store may still fill the slots of the others.
            let now = ready.iter().map(|&j| ids[j as usize]).collect();
            let _ready = block.experts.record(now)?;
            if let Some([gate_up, down]) = joint {
                let _shared = block.shared.record(vec![0])?;
                let act = UnifiedTensor::empty(ctx, &[(k + 2) * block.experts.inter]);
                let gates = |picks: &[u32], shared: bool| {
                    let shared = (block.shared, block.shared_gate, shared);
                    self.gate_up_with_shared(
                        ctx,
                        gate_up,
                        block.experts,
                        shared,
                        &x2,
                        t,
                        ids,
                        picks,
                        &act,
                    )
                };
                gates(&ready, true)?;
                store.load(ctx)?;
                let _all = block.experts.record(ids.clone())?;
                gates(&late, false)?;
                let (experts, shared) = (block.experts, block.shared);
                let slots = UnifiedTensor::from_bytes(ctx, bytemuck::cast_slice(ids), &[k]);
                self.down_ids_with_shared(
                    ctx, down, experts, shared, t, &slots, k, &act, &weights, out,
                )?;
            } else {
                // `shared + routed` has the same bits as `routed + shared`.
                self.shared_expert(ctx, block.shared, block.shared_gate, &x2, t, out, false)?;
                let act = UnifiedTensor::empty(ctx, &[k * block.experts.inter]);
                self.gate_up(ctx, block.experts, &x2, t, ids, &ready, &act)?;
                store.load(ctx)?;
                let _all = block.experts.record(ids.clone())?;
                self.gate_up(ctx, block.experts, &x2, t, ids, &late, &act)?;
                self.down(ctx, block.experts, t, ids, &act, &weights, out, true)?;
            }
            routings.push(routing);
        }
        Ok(routings)
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{moe_route, moe_route_skipping, skip_small_weights, source};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("moe experts: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "moe experts: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    #[test]
    fn the_expert_shader_validates() {
        validate(
            &source(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
    }

    #[test]
    fn the_expert_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(
            &src,
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::IMMEDIATES,
        );
    }

    #[test]
    fn the_shader_with_the_shared_expert_validates() {
        let capabilities = naga::valid::Capabilities::all();
        validate(super::JOINT_SOURCE, capabilities);
        let src = super::immediate_params(super::JOINT_SOURCE);
        assert!(!src.contains("var<uniform>"));
        validate(&src, capabilities);
    }

    #[test]
    fn the_shader_has_the_tile_of_the_engine() {
        let line = format!("const MO_R: u32 = {}u;", super::ROW_TILE);
        assert!(source().contains(&line));
    }

    #[test]
    fn routing_takes_the_largest_probabilities_and_renormalises_them() {
        // Probabilities of exp(0), exp(1), exp(2), exp(1): picks 2 then the
        // lower index of the tie, 1.
        let r = moe_route(&[0.0, 1.0, 2.0, 1.0], 2, true).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.experts, vec![2, 1]);
        let (a, b) = (2f64.exp(), 1f64.exp());
        assert!((f64::from(r.weights[0]) - a / (a + b)).abs() < 1e-7);
        assert!((f64::from(r.weights[1]) - b / (a + b)).abs() < 1e-7);
        // Without the renormalisation the weights are softmax probabilities.
        let r = moe_route(&[0.0, 1.0, 2.0, 1.0], 2, false).unwrap_or_else(|e| panic!("{e}"));
        let total = 1.0 + 2.0 * b + a;
        assert!((f64::from(r.weights[0]) - a / total).abs() < 1e-7);
    }

    #[test]
    fn routing_refuses_a_bad_request() {
        assert!(moe_route(&[0.0, 1.0], 0, true).is_err());
        assert!(moe_route(&[0.0, 1.0], 3, true).is_err());
        assert!(moe_route(&[0.0, f32::NAN], 1, true).is_err());
    }

    fn skipped(weights: &[f64], beta: f64) -> (Vec<usize>, Vec<f64>) {
        let mut order: Vec<usize> = (0..weights.len()).collect();
        let mut kept = weights.to_vec();
        skip_small_weights(&mut order, &mut kept, beta);
        (order, kept)
    }

    #[test]
    fn skipping_drops_the_weights_below_beta_times_the_largest_and_rescales() {
        // Binary fractions, so every product below is exact: 0.5 + 0.25 +
        // 0.125 + 0.0625 + 0.0625 = 1.
        let w = [0.5, 0.25, 0.125, 0.0625, 0.0625];
        // Cutoff 0.3 * 0.5 = 0.15: only 0.5 and 0.25 stay, 0.75 in all, so
        // they become 2/3 and 1/3.
        let (order, kept) = skipped(&w, 0.3);
        assert_eq!(order, vec![0, 1]);
        assert!((kept[0] - 2.0 / 3.0).abs() < 1e-15);
        assert!((kept[1] - 1.0 / 3.0).abs() < 1e-15);
        // Cutoff 0.25 * 0.5 = 0.125: a weight equal to the cutoff stays; the
        // kept sum is 0.875, so 4/7, 2/7 and 1/7.
        let (order, kept) = skipped(&w, 0.25);
        assert_eq!(order, vec![0, 1, 2]);
        for (got, want) in kept.iter().zip([4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]) {
            assert!((got - want).abs() < 1e-15);
        }
        // Cutoff 0.99 * 0.5: the largest stays alone with the whole sum.
        let (order, kept) = skipped(&w, 0.99);
        assert_eq!((order, kept), (vec![0], vec![1.0]));
        // Beta 0 keeps everything unchanged.
        let (order, kept) = skipped(&w, 0.0);
        assert_eq!(order.len(), 5);
        assert_eq!(kept, w.to_vec());
    }

    #[test]
    fn skipping_keeps_the_sum_the_weights_had() {
        // Without the renormalisation of the top-k the weights add up to
        // less than 1: 0.4 + 0.2 + 0.1 = 0.7. At beta 0.4 the cutoff is 0.16,
        // so 0.4 and 0.2 stay and are scaled to 0.7: 0.4 * 0.7 / 0.6 and
        // 0.2 * 0.7 / 0.6.
        let (order, kept) = skipped(&[0.4, 0.2, 0.1], 0.4);
        assert_eq!(order, vec![0, 1]);
        assert!((kept[0] - 0.4 * 0.7 / 0.6).abs() < 1e-15);
        assert!((kept[1] - 0.2 * 0.7 / 0.6).abs() < 1e-15);
    }

    #[test]
    fn a_skipping_route_follows_the_logits_and_beta_zero_is_the_plain_route() {
        // Probabilities 8, 4, 2, 1 and 1 over 16.
        let logits = [8f32.ln(), 4f32.ln(), 2f32.ln(), 1f32.ln(), 1f32.ln()];
        // Top 4 renormalised: 8/15, 4/15, 2/15, 1/15. Beta 0.3 has the cutoff
        // 2.4/15, so 8 and 4 stay as 2/3 and 1/3.
        let r = moe_route_skipping(&logits, 4, true, 0.3).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.experts, vec![0, 1]);
        assert!((f64::from(r.weights[0]) - 2.0 / 3.0).abs() < 1e-6);
        assert!((f64::from(r.weights[1]) - 1.0 / 3.0).abs() < 1e-6);
        // Beta 0.2 has the cutoff 1.6/15: 8, 4 and 2 stay as 8/14, 4/14, 2/14.
        let r = moe_route_skipping(&logits, 4, true, 0.2).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.experts, vec![0, 1, 2]);
        assert!((f64::from(r.weights[2]) - 2.0 / 14.0).abs() < 1e-6);
        // Beta 0 gives the plain route, bit for bit.
        let plain = moe_route(&logits, 4, true).unwrap_or_else(|e| panic!("{e}"));
        let zero = moe_route_skipping(&logits, 4, true, 0.0).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(plain, zero);
        assert_eq!(plain.experts.len(), 4);
    }

    #[test]
    fn keeping_k_experts_renormalises_the_top_k_and_skipping_works_on_those() {
        // Probabilities 8, 4, 2, 1 and 1 over 16; K is the `top_k` argument.
        let logits = [8f32.ln(), 4f32.ln(), 2f32.ln(), 1f32.ln(), 1f32.ln()];
        let near = |got: &[f32], want: &[f64]| {
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(want) {
                assert!((f64::from(*g) - w).abs() < 1e-6, "{g} against {w}");
            }
        };
        // K 3 keeps 8, 4 and 2 of 14; K 2 keeps 8 and 4 of 12; K 1 keeps one
        // expert with the whole weight.
        let k3 = moe_route_skipping(&logits, 3, true, 0.0).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(k3.experts, vec![0, 1, 2]);
        near(&k3.weights, &[8.0 / 14.0, 4.0 / 14.0, 2.0 / 14.0]);
        let k2 = moe_route(&logits, 2, true).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(k2.experts, vec![0, 1]);
        near(&k2.weights, &[2.0 / 3.0, 1.0 / 3.0]);
        let k1 = moe_route(&logits, 1, true).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((k1.experts, k1.weights), (vec![0], vec![1.0]));
        // Skipping runs on the K picks: K 3 then beta 0.3 has the cutoff
        // 2.4/14, so 2 of 14 goes and 8 and 4 are left as 2/3 and 1/3.
        let both = moe_route_skipping(&logits, 3, true, 0.3).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(both.experts, vec![0, 1]);
        near(&both.weights, &[2.0 / 3.0, 1.0 / 3.0]);
        // K equal to the number of picks the model makes is the plain route.
        let all = moe_route(&logits, 5, true).unwrap_or_else(|e| panic!("{e}"));
        near(&all.weights, &[0.5, 0.25, 0.125, 0.0625, 0.0625]);
    }

    #[test]
    fn skipping_refuses_a_beta_outside_zero_to_one() {
        for beta in [-0.1, 1.0, 2.0, f32::NAN] {
            assert!(moe_route_skipping(&[0.0, 1.0], 1, true, beta).is_err());
        }
    }

    #[test]
    fn the_fp4_expert_shader_validates() {
        validate(
            &super::fp4_source(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        let src = super::immediate_params(&super::fp4_source());
        assert!(!src.contains("var<uniform>"));
        validate(
            &src,
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::IMMEDIATES,
        );
    }

    fn sqrt_softplus(x: f64) -> f64 {
        if x > 20.0 {
            x.sqrt()
        } else {
            (1.0 + x.exp()).ln().sqrt()
        }
    }

    #[test]
    fn the_deepseek_bias_picks_experts_but_does_not_weigh_them() {
        let r = super::moe_route_sqrt_softplus(&[0.0; 4], &[0.0, 1.0, 0.0, 2.0], 2, 1.5)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.experts, vec![3, 1]);
        for w in &r.weights {
            assert!((f64::from(*w) - 0.75).abs() < 1e-7, "{w}");
        }
    }

    #[test]
    fn the_deepseek_weights_are_the_raw_scores_renormalised_and_scaled() {
        let logits = [1.0f32, 2.0, 3.0, -1.0, 25.0];
        let bias = [0.5f32, 0.0, 0.0, 9.0, -100.0];
        let r = super::moe_route_sqrt_softplus(&logits, &bias, 3, 1.5)
            .unwrap_or_else(|e| panic!("{e}"));
        let s: Vec<f64> = logits
            .iter()
            .map(|&v| sqrt_softplus(f64::from(v)))
            .collect();
        assert!(s[0] + 0.5 < s[2], "the test's order assumption");
        assert_eq!(r.experts, vec![3, 2, 0]);
        let sum = s[3] + s[2] + s[0];
        for (e, w) in r.experts.iter().zip(&r.weights) {
            let want = s[*e as usize] / (sum + 1e-20) * 1.5;
            assert!(
                (f64::from(*w) - want).abs() < 1e-6,
                "expert {e}: {w} against {want}"
            );
        }
        let total: f32 = r.weights.iter().sum();
        assert!((total - 1.5).abs() < 1e-6);
        let big = super::moe_route_sqrt_softplus(&[30.0, 0.0], &[0.0, 0.0], 1, 1.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(big.experts, vec![0]);
        assert!((sqrt_softplus(30.0) - 30f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn the_deepseek_routing_refuses_a_bad_request() {
        assert!(super::moe_route_sqrt_softplus(&[0.0, 1.0], &[0.0, 0.0], 0, 1.0).is_err());
        assert!(super::moe_route_sqrt_softplus(&[0.0, 1.0], &[0.0, 0.0], 3, 1.0).is_err());
        assert!(super::moe_route_sqrt_softplus(&[0.0, 1.0], &[0.0], 1, 1.0).is_err());
        assert!(super::moe_route_sqrt_softplus(&[f32::NAN, 1.0], &[0.0, 0.0], 1, 1.0).is_err());
        assert!(super::moe_route_sqrt_softplus(&[0.0, 1.0], &[0.0, f32::NAN], 1, 1.0).is_err());
        let r = super::moe_route_sqrt_softplus(&[1.0, 1.0, 1.0], &[0.0; 3], 2, 1.0)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(r.experts, vec![0, 1]);
    }
}
