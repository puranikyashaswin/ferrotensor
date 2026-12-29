//! The kernels of one Qwen4 decode step that do the work of several others:
//! the recurrence of a Gated DeltaNet layer with its small inputs and its
//! gated norm (qwen4_delta_core.wgsl), and a hyper-connection with the combine
//! of the one before it (qwen4_hyper.wgsl).
//!
//! They hold the sizes of Qwen4-35B-A3B and need simdgroups of 32 threads, so
//! each has a `routes` question; everything else runs the kernels of
//! linear_attn.wgsl, whose results differ by rounding only.

use super::matvec_q4_fast::subgroups_of_32;
use super::{immediate_params, uniform, Arg, ComputeEngine, Kernel};
use crate::{DType, DeltaDims, LinearAttnError, UnifiedTensor, WgpuContext};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

/// Updates a [`DeltaList`] holds before they are folded into the state.
const LIST: usize = 8;
/// Simdgroups that share the rows of a head's state.
const DELTA_SIMDGROUPS: usize = 2;
/// The most tokens of one [`ComputeEngine::delta_core`] call.
pub const DELTA_CORE_ROWS: usize = 3;
/// The most tokens of one [`ComputeEngine::hyper_mix`] call.
pub const HYPER_MIX_ROWS: usize = 8;
/// [`HYPER_MIX_ROWS`] with `FERROTENSOR_SUBGROUP32`, the largest batch `serve`
/// takes by default.
const HYPER_MIX_ROWS_SUBGROUP32: usize = 32;

const DIMS: DeltaDims = DeltaDims {
    key_heads: 16,
    value_heads: 32,
    key_dim: 128,
    value_dim: 128,
};
const HIDDEN: usize = 2048;
const STREAMS: usize = 4;
const TOTAL: usize = HIDDEN * STREAMS;
const LOWRANK: usize = 256;

/// The compiled kernels of one engine, each made at its first use.
pub(super) struct Qwen4StepKernels {
    delta: [OnceLock<Result<Kernel, String>>; DELTA_CORE_ROWS],
    fold: OnceLock<Result<Kernel, String>>,
    hyper: OnceLock<Result<[Kernel; 3], String>>,
    /// The last two of them, for calls with a [`HyperKeep`].
    hyper_keep: OnceLock<Result<[Kernel; 2], String>>,
}

impl Qwen4StepKernels {
    pub(super) fn new() -> Self {
        Self {
            delta: std::array::from_fn(|_| OnceLock::new()),
            fold: OnceLock::new(),
            hyper: OnceLock::new(),
            hyper_keep: OnceLock::new(),
        }
    }
}

fn delta_source(rows: usize) -> String {
    include_str!("../shaders/qwen4_delta_core.wgsl")
        .replace("%M%", &LIST.to_string())
        .replace("%P%", &DELTA_SIMDGROUPS.to_string())
        .replace("%R%", &rows.to_string())
}

/// The hyper-connection shader; with `keep` its last two kernels also write
/// their results into the tensors of a [`HyperKeep`].
fn hyper_source(keep: bool) -> String {
    let markers = [
        (
            "%DOWN_BINDINGS%",
            "@group(0) @binding(7) var<storage, read_write> hd_kept: array<f32>;",
        ),
        (
            "%KEEP_COEF%",
            "hd_kept[(hd_params.y + t) * 4u + g] = 1.0 / (1.0 + exp(-s));",
        ),
        (
            "%UP_BINDINGS%",
            "@group(0) @binding(5) var<storage, read_write> hu_kept: array<vec4<f32>>;\n\
             @group(0) @binding(6) var<uniform> hu_params: vec4<u32>; // first kept row",
        ),
        (
            "%KEEP_X%",
            "hu_kept[(hu_params.x + wg.y) * 512u + i] = 0.25 * mix;",
        ),
    ];
    markers.iter().fold(
        include_str!("../shaders/qwen4_hyper.wgsl").to_string(),
        |src, (marker, code)| src.replace(marker, if keep { code } else { "" }),
    )
}

fn compile<const N: usize>(
    ctx: &WgpuContext,
    immediates: bool,
    label: &'static str,
    source: &str,
    entries: [&'static str; N],
) -> Result<[Kernel; N], String> {
    let source = if immediates {
        immediate_params(source)
    } else {
        source.to_string()
    };
    let module = ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, label, source))?;
    ctx.catch_errors(|| entries.map(|entry| Kernel::new(ctx, &module, entry)))
}

/// Says once in the log that a device refused the kernels.
fn warned<T>(kernels: Result<T, String>) -> Result<T, String> {
    if let Err(e) = &kernels {
        log::warn!("the fused Qwen4 step kernels are off, this device refused them: {e}");
    }
    kernels
}

fn built<T>(kernels: &Result<T, String>) -> Result<&T, LinearAttnError> {
    kernels
        .as_ref()
        .map_err(|e| LinearAttnError(format!("the Qwen4 step kernels failed to build: {e}")))
}

fn need(
    name: &str,
    t: &UnifiedTensor,
    dtype: DType,
    expected: usize,
) -> Result<(), LinearAttnError> {
    let len = t.shape.iter().product::<usize>();
    if t.dtype == dtype && len == expected {
        Ok(())
    } else {
        Err(LinearAttnError(format!(
            "{name} is {:?} with {len} elements, the kernel needs {dtype:?} with {expected}",
            t.dtype
        )))
    }
}

/// The updates of a Gated DeltaNet state that are not in its matrices yet: for
/// each of the last tokens the key, the change and the decay of every head.
///
/// The state is the matrices and this list together. Whoever reads or writes
/// the matrices by another way calls [`ComputeEngine::delta_fold`] first.
pub struct DeltaList {
    entries: UnifiedTensor,
    used: AtomicUsize,
}

impl DeltaList {
    /// An empty list (266 KB) for a layer that
    /// [`delta_core`](ComputeEngine::delta_core) can run on this device: `None`
    /// for other sizes, for projections that are not f16 and for other GPUs.
    #[must_use]
    pub fn for_layer(
        ctx: &WgpuContext,
        dims: DeltaDims,
        proj_ab: (&UnifiedTensor, &UnifiedTensor),
    ) -> Option<Self> {
        let fits = |t: &UnifiedTensor| t.dtype == DType::FP16 && t.shape == [32, HIDDEN];
        let routes = dims == DIMS && fits(proj_ab.0) && fits(proj_ab.1) && subgroups_of_32(ctx);
        routes.then(|| Self {
            entries: UnifiedTensor::zeros(ctx, &[DIMS.value_heads, LIST * 65, 4]),
            used: AtomicUsize::new(0),
        })
    }

    /// The buffer of the list, to save it beside the state.
    #[must_use]
    pub fn tensor(&self) -> &UnifiedTensor {
        &self.entries
    }

    /// Says that [`tensor`](Self::tensor) was written from a saved list that
    /// held `tokens` waiting updates.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] for more tokens than a list holds.
    pub fn restore(&self, tokens: usize) -> Result<(), LinearAttnError> {
        if tokens > LIST {
            return Err(LinearAttnError(format!(
                "{tokens} waiting updates, a list holds {LIST}"
            )));
        }
        self.used.store(tokens, Relaxed);
        Ok(())
    }

    /// The tokens whose updates wait in the list.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.used.load(Relaxed)
    }

    /// The tokens that still fit before the updates go into the matrices, after
    /// which [`undo`](Self::undo) reaches none of them.
    #[must_use]
    pub fn room(&self) -> usize {
        LIST.saturating_sub(self.pending())
    }

    /// Forgets every waiting update, for a state that is cleared or replaced.
    pub fn clear(&self) {
        self.used.store(0, Relaxed);
    }

    /// Undoes the last `tokens` tokens: the state is again what it was before
    /// them, bit for bit. Possible for the tokens of the last
    /// [`ComputeEngine::delta_core`] call, and for earlier ones that are not
    /// folded yet.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when fewer tokens wait in the list.
    pub fn undo(&self, tokens: usize) -> Result<(), LinearAttnError> {
        let used = self.pending();
        let left = used.checked_sub(tokens).ok_or_else(|| {
            LinearAttnError(format!("{tokens} tokens to undo, the list holds {used}"))
        })?;
        self.used.store(left, Relaxed);
        Ok(())
    }
}

/// The tensors of one [`ComputeEngine::delta_core`] call. `rows` tokens lie one
/// after the other in `qk`, `v`, `z` and `x`.
pub struct DeltaCore<'a> {
    /// q of the 16 key heads, then k of them, not normalised, `[rows * 32, 128]`.
    pub qk: &'a UnifiedTensor,
    /// `[rows, 4096]`.
    pub v: &'a UnifiedTensor,
    /// The gate of the output, `[rows, 4096]`.
    pub z: &'a UnifiedTensor,
    /// The input of the layer, `[rows, 2048]`.
    pub x: &'a UnifiedTensor,
    /// `in_proj_a` and `in_proj_b`, f16 `[32, 2048]`.
    pub proj_ab: (&'a UnifiedTensor, &'a UnifiedTensor),
    /// `A_log` and `dt_bias`, `[32]`.
    pub decay: (&'a UnifiedTensor, &'a UnifiedTensor),
    /// The weight of the gated norm, `[128]`.
    pub norm: &'a UnifiedTensor,
    /// The epsilons of the l2 norm and of the gated norm.
    pub eps: (f32, f32),
}

/// The weights of one hyper-connection for [`ComputeEngine::hyper_mix`].
pub struct HyperWeights<'a> {
    /// `[8192]`, f32.
    pub norm: &'a UnifiedTensor,
    /// `[256, 8192]` at 4 bits, groups of 64.
    pub down: &'a UnifiedTensor,
    /// `[8192, 256]` at 4 bits, groups of 64.
    pub up: &'a UnifiedTensor,
    /// `[4, 8192]`, f16; the last mixer has none.
    pub inject: Option<&'a UnifiedTensor>,
    /// Epsilon of the norm.
    pub eps: f32,
}

/// A combine that has not run yet: `streams[g] += scale * coef[g] * block`.
pub struct HyperPending<'a> {
    /// The output of the block, `[rows, 2048]`.
    pub block: &'a UnifiedTensor,
    /// `[rows, 4]`.
    pub coef: &'a UnifiedTensor,
    /// The factor of the rule, 2 for Qwen4.
    pub scale: f32,
}

/// Tensors that keep the block inputs and coefficients of several layers, as
/// [`ComputeEngine::moe_late_experts`] reads them.
#[derive(Clone, Copy)]
pub struct HyperKeep<'a> {
    /// `[n, 2048]`, f32.
    pub block_input: &'a UnifiedTensor,
    /// `[n, 4]`, f32.
    pub coef: &'a UnifiedTensor,
    /// The row for the first token of the call; the others follow it.
    pub first_row: usize,
}

/// What [`ComputeEngine::hyper_mix`] returns.
pub struct HyperMixOut {
    /// The input of the block, `[rows, 2048]`.
    pub block_input: UnifiedTensor,
    /// The coefficients of the combine after the block, `[rows, 4]`, when the
    /// connection has an injection matrix.
    pub coef: Option<UnifiedTensor>,
    /// The streams after the pending combine, when there was one.
    pub streams: Option<UnifiedTensor>,
}

impl ComputeEngine {
    /// Whether this device builds the kernels of [`delta_core`](Self::delta_core)
    /// and [`delta_fold`](Self::delta_fold); compiles them at the first call.
    /// Where it does not, the caller keeps to [`delta_step`](Self::delta_step)
    /// and a list stays empty.
    #[must_use]
    pub fn delta_core_builds(&self, ctx: &WgpuContext) -> bool {
        self.delta_kernel(ctx, 1).is_ok() && self.fold_kernel(ctx).is_ok()
    }

    fn delta_kernel(&self, ctx: &WgpuContext, rows: usize) -> Result<&Kernel, LinearAttnError> {
        built(self.qwen4_step.delta[rows - 1].get_or_init(|| {
            warned(compile(
                ctx,
                self.immediates,
                "qwen4_delta_core",
                &delta_source(rows),
                ["delta_core"],
            ))
            .map(|[kernel]| kernel)
        }))
    }

    fn fold_kernel(&self, ctx: &WgpuContext) -> Result<&Kernel, LinearAttnError> {
        built(self.qwen4_step.fold.get_or_init(|| {
            warned(compile(
                ctx,
                self.immediates,
                "qwen4_delta_fold",
                &delta_source(1),
                ["delta_fold"],
            ))
            .map(|[kernel]| kernel)
        }))
    }

    fn hyper_kernels(&self, ctx: &WgpuContext) -> Result<&[Kernel; 3], LinearAttnError> {
        built(self.qwen4_step.hyper.get_or_init(|| {
            warned(compile(
                ctx,
                self.immediates,
                "qwen4_hyper",
                &hyper_source(false),
                ["hyper_norm", "hyper_down", "hyper_up"],
            ))
        }))
    }

    fn hyper_keep_kernels(&self, ctx: &WgpuContext) -> Result<&[Kernel; 2], LinearAttnError> {
        built(self.qwen4_step.hyper_keep.get_or_init(|| {
            warned(compile(
                ctx,
                self.immediates,
                "qwen4_hyper_keep",
                &hyper_source(true),
                ["hyper_down", "hyper_up"],
            ))
        }))
    }

    /// The recurrence of a Gated DeltaNet layer for 1 to [`DELTA_CORE_ROWS`]
    /// tokens in one dispatch: what [`l2_norm`](Self::l2_norm), the products
    /// with `in_proj_a` and `in_proj_b` and their gates,
    /// [`delta_step`](Self::delta_step) and
    /// [`gated_rms_norm`](Self::gated_rms_norm) do, up to rounding. `out` is
    /// `[total, 4096]`, and the call runs `rows` of the `total` tokens in the
    /// tensors. The updates of the tokens go to `list`; `state` is
    /// written only when the list has no room left for them.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong type or size
    /// or the device cannot build the kernel; nothing is dispatched then.
    pub fn delta_core(
        &self,
        ctx: &WgpuContext,
        input: &DeltaCore<'_>,
        (state, list): (&UnifiedTensor, &DeltaList),
        out: &UnifiedTensor,
        q_scale: f32,
        rows: std::ops::Range<usize>,
    ) -> Result<(), LinearAttnError> {
        let total = out.shape.iter().product::<usize>() / 4096;
        let (first, rows) = (rows.start, rows.len());
        if rows == 0 || rows > DELTA_CORE_ROWS || first + rows > total {
            return Err(LinearAttnError(format!(
                "a delta core call takes 1 to {DELTA_CORE_ROWS} of the {total} tokens, not {rows} from {first}"
            )));
        }
        for (name, t, len) in [
            ("qk", input.qk, total * 4096),
            ("v", input.v, total * 4096),
            ("z", input.z, total * 4096),
            ("x", input.x, total * HIDDEN),
            ("A_log", input.decay.0, 32),
            ("dt_bias", input.decay.1, 32),
            ("norm", input.norm, 128),
            ("state", state, 32 * 128 * 128),
            ("out", out, total * 4096),
        ] {
            need(name, t, DType::FP32, len)?;
        }
        need("in_proj_a", input.proj_ab.0, DType::FP16, 32 * HIDDEN)?;
        need("in_proj_b", input.proj_ab.1, DType::FP16, 32 * HIDDEN)?;
        let kernel = self.delta_kernel(ctx, rows)?;
        let used = list.pending();
        let fold = used + rows > LIST;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                used as u32,
                u32::from(fold),
                q_scale.to_bits(),
                input.eps.0.to_bits(),
                input.eps.1.to_bits(),
                first as u32,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            kernel,
            &[
                (0, input.qk.buffer()),
                (1, input.v.buffer()),
                (2, input.x.buffer()),
                (3, input.proj_ab.0.buffer()),
                (4, input.proj_ab.1.buffer()),
                (5, input.decay.0.buffer()),
                (6, input.decay.1.buffer()),
                (7, input.z.buffer()),
                (8, input.norm.buffer()),
                (9, state.buffer()),
                (10, list.entries.buffer()),
                (11, out.buffer()),
                (12, &params),
            ],
            (DIMS.value_heads as u32, 1, 1),
        );
        list.used
            .store(if fold { rows } else { used + rows }, Relaxed);
        Ok(())
    }

    /// Writes the waiting updates of `list` into `state` and empties the list.
    /// Does nothing for an empty list.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when `state` has the wrong size or the
    /// device cannot build the kernel.
    pub fn delta_fold(
        &self,
        ctx: &WgpuContext,
        state: &UnifiedTensor,
        list: &DeltaList,
    ) -> Result<(), LinearAttnError> {
        let used = list.pending();
        if used == 0 {
            return Ok(());
        }
        need("state", state, DType::FP32, 32 * 128 * 128)?;
        let kernel = self.fold_kernel(ctx)?;
        let params = uniform(ctx, bytemuck::cast_slice(&[used as u32, 0, 0, 0]));
        self.run(
            ctx,
            kernel,
            &[
                (0, list.entries.buffer()),
                (1, state.buffer()),
                (2, &params),
            ],
            (DIMS.value_heads as u32, 1, 1),
        );
        list.clear();
        Ok(())
    }

    /// Whether [`hyper_mix`](Self::hyper_mix) runs these weights on this device;
    /// compiles its kernels when they fit. Where it does not, the caller keeps
    /// to the separate kernels.
    #[must_use]
    pub fn hyper_mix_routes(&self, ctx: &WgpuContext, w: &HyperWeights<'_>) -> bool {
        // A 4-bit matrix has the shape [inputs, outputs].
        let q4 = |t: &UnifiedTensor, k: usize, n: usize| {
            t.dtype == DType::Q4
                && t.shape == [k, n]
                && t.q4_group().is_some_and(|g| g.size() == 64)
        };
        w.norm.shape.iter().product::<usize>() == TOTAL
            && w.norm.dtype == DType::FP32
            && q4(w.down, TOTAL, LOWRANK)
            && q4(w.up, LOWRANK, TOTAL)
            && w.inject
                .is_none_or(|t| t.dtype == DType::FP16 && t.shape == [STREAMS, TOTAL])
            && subgroups_of_32(ctx)
            && self.hyper_kernels(ctx).is_ok()
    }

    /// The most tokens of one [`hyper_mix`](Self::hyper_mix) call on `ctx`:
    /// [`HYPER_MIX_ROWS`], or 32 with
    /// [`SUBGROUP32_ENV`](crate::SUBGROUP32_ENV).
    #[must_use]
    pub fn hyper_mix_rows(&self, ctx: &WgpuContext) -> usize {
        if ctx.subgroup32() {
            HYPER_MIX_ROWS_SUBGROUP32
        } else {
            HYPER_MIX_ROWS
        }
    }

    /// One hyper-connection in three dispatches, for 1 to
    /// [`hyper_mix_rows`](Self::hyper_mix_rows)
    /// tokens (`streams` is `[rows, 8192]`): the `pending` combine of the
    /// connection before it, the grouped RMSNorm, the low-rank gate of the
    /// block input and the coefficients of the next combine. The result is that
    /// of the separate kernels up to rounding, and a token has the same bits
    /// alone and beside others.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when the weights do not
    /// [route](Self::hyper_mix_routes) here, a tensor has the wrong size, or
    /// the device cannot build the kernels.
    pub fn hyper_mix(
        &self,
        ctx: &WgpuContext,
        w: &HyperWeights<'_>,
        streams: &UnifiedTensor,
        pending: Option<&HyperPending<'_>>,
    ) -> Result<HyperMixOut, LinearAttnError> {
        self.hyper_mix_keeping(ctx, w, streams, pending, None)
    }

    /// [`hyper_mix`](Self::hyper_mix), with the block inputs and the
    /// coefficients also written into rows of `keep`, bit for bit those of the
    /// result, in the same dispatches.
    ///
    /// # Errors
    /// As [`hyper_mix`](Self::hyper_mix), and when `keep` has no room for the
    /// rows or the weights have no injection matrix.
    pub fn hyper_mix_keeping(
        &self,
        ctx: &WgpuContext,
        w: &HyperWeights<'_>,
        streams: &UnifiedTensor,
        pending: Option<&HyperPending<'_>>,
        keep: Option<HyperKeep<'_>>,
    ) -> Result<HyperMixOut, LinearAttnError> {
        let rows = streams.shape.iter().product::<usize>() / TOTAL;
        if !self.hyper_mix_routes(ctx, w) || rows == 0 || rows > self.hyper_mix_rows(ctx) {
            return Err(LinearAttnError(format!(
                "these weights or {rows} rows are not for the Qwen4 hyper-connection kernels"
            )));
        }
        need("streams", streams, DType::FP32, rows * TOTAL)?;
        if let Some(p) = pending {
            need("block", p.block, DType::FP32, rows * HIDDEN)?;
            need("coef", p.coef, DType::FP32, rows * STREAMS)?;
        }
        let [norm, mut down, mut up] = self.hyper_kernels(ctx)?.each_ref();
        if let Some(keep) = &keep {
            let n = keep.block_input.shape.iter().product::<usize>() / HIDDEN;
            need(
                "kept block_input",
                keep.block_input,
                DType::FP32,
                n * HIDDEN,
            )?;
            need("kept coef", keep.coef, DType::FP32, n * STREAMS)?;
            if keep.first_row + rows > n || w.inject.is_none() {
                return Err(LinearAttnError(format!(
                    "rows {} to {} of {n} to keep, injection matrix: {}",
                    keep.first_row,
                    keep.first_row + rows,
                    w.inject.is_some()
                )));
            }
            [down, up] = self.hyper_keep_kernels(ctx)?.each_ref();
        }
        let first_kept = keep.map_or(0, |k| k.first_row as u32);
        let rows32 = rows as u32;
        let u = UnifiedTensor::empty(ctx, &[rows, TOTAL + 256]);
        let low = UnifiedTensor::empty(ctx, &[rows, 260]);
        let coef = UnifiedTensor::empty(ctx, &[rows, STREAMS]);
        let block_input = UnifiedTensor::empty(ctx, &[rows, HIDDEN]);
        // Without a pending combine the kernel reads neither the block nor the
        // coefficients and does not write the streams: any tensor will do.
        let combined =
            UnifiedTensor::empty(ctx, &[rows, if pending.is_some() { TOTAL } else { 4 }]);
        let (block, block_coef) = pending.map_or((streams, w.norm), |p| (p.block, p.coef));
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                u32::from(pending.is_some()),
                pending.map_or(0.0, |p| p.scale).to_bits(),
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            norm,
            &[
                (0, streams.buffer()),
                (1, block.buffer()),
                (2, block_coef.buffer()),
                (3, w.norm.buffer()),
                (4, combined.buffer()),
                (5, u.buffer()),
                (6, &params),
            ],
            ((TOTAL / 128) as u32, rows32, 1),
        );
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[w.eps.to_bits(), first_kept, 0, 0]),
        );
        // Without an injection matrix its four workgroups are not run.
        let inject = w.inject.unwrap_or(w.norm);
        let groups = LOWRANK / 4 + if w.inject.is_some() { STREAMS } else { 0 };
        let mut down_args: Vec<(u32, &dyn Arg)> = vec![
            (0, u.buffer()),
            (1, w.down.buffer()),
            (2, w.down.buffer()),
            (3, inject.buffer()),
            (4, low.buffer()),
            (5, coef.buffer()),
            (6, &params),
        ];
        let mut up_args: Vec<(u32, &dyn Arg)> = vec![
            (0, low.buffer()),
            (1, w.up.buffer()),
            (2, w.up.buffer()),
            (3, u.buffer()),
            (4, block_input.buffer()),
        ];
        let up_params = keep.map(|_| uniform(ctx, bytemuck::cast_slice(&[first_kept, 0, 0, 0])));
        if let (Some(keep), Some(up_params)) = (&keep, &up_params) {
            down_args.push((7, keep.coef.buffer()));
            up_args.push((5, keep.block_input.buffer()));
            up_args.push((6, up_params));
        }
        self.run(ctx, down, &down_args, (groups as u32, rows32, 1));
        self.run(ctx, up, &up_args, ((HIDDEN / 16) as u32, rows32, 1));
        Ok(HyperMixOut {
            block_input,
            coef: w.inject.map(|_| coef),
            streams: pending.map(|_| combined),
        })
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{delta_source, hyper_source, immediate_params, DELTA_CORE_ROWS};

    #[test]
    fn the_shaders_validate_with_uniforms_and_with_immediates() {
        let mut sources: Vec<String> = (1..=DELTA_CORE_ROWS).map(delta_source).collect();
        sources.extend([hyper_source(false), hyper_source(true)]);
        for src in sources.clone() {
            sources.push(immediate_params(&src));
        }
        for src in sources {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("WGSL parse error:\n{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation error:\n{}", e.emit_to_string(&src)));
        }
    }
}
