//! The kernels of a Gated DeltaNet layer and a dilated depthwise convolution for the rows
//! of many sequences in one step (see delta_rows.wgsl and ple_conv_rows.wgsl). The states
//! of the sequences have places in the tensors of the layer: a step reads each at one and
//! writes what comes of it to another, so that it can run again. [`StateRows`] says which
//! rows belong to which.

use super::{
    check_workgroups, checked_product, holds, immediate_params, to_u32, uniform, ComputeEngine,
    DeltaDims, GateAct, Kernel,
};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Refuses any buffer bound both writable and read-only (or writable twice)
/// in the same compute pass, which WebGPU / wgpu rejects with a validation panic.
fn check_no_alias(
    op: &str,
    reads: &[(&str, &UnifiedTensor)],
    writes: &[(&str, &UnifiedTensor)],
) -> Result<(), String> {
    for (i, (w_name, w)) in writes.iter().enumerate() {
        for (r_name, r) in reads {
            if w.buffer() == r.buffer() {
                return Err(format!("{op}: {w_name} cannot alias {r_name}"));
            }
        }
        for (other_name, other) in &writes[i + 1..] {
            if w.buffer() == other.buffer() {
                return Err(format!("{op}: {w_name} cannot alias {other_name}"));
            }
        }
    }
    Ok(())
}

/// The rows of one sequence in a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateSpan {
    /// The rows: one of a sequence that decodes, more of a prompt.
    pub rows: usize,
    /// The place of its state before them in the tensors of every layer, or `None` when it
    /// starts here.
    pub from: Option<u32>,
    /// The place for its state after them.
    pub to: u32,
    /// The last two tokens of the sequence before these rows, padded with the model's
    /// end-of-text token when fewer than two precede them; carried on [`StateRows::spans`]
    /// for stateful models that hash preceding token history across steps.
    pub prev_tokens: [u32; 2],
}

/// The place that no state has, fixed by the shader.
const NO_PLACE: u32 = u32::MAX;

/// Which rows of a step belong to which sequence, and where the states of these are, on
/// the device.
pub struct StateRows {
    rows: usize,
    sequences: usize,
    /// One more than the last place.
    places: usize,
    spans: Vec<StateSpan>,
    table: UnifiedTensor,
}

impl StateRows {
    /// The rows of `spans`, one sequence after the other.
    ///
    /// # Errors
    /// When there are no rows, when two sequences share any state place (reading or
    /// writing), when a place equals `u32::MAX`, when the state table exceeds one
    /// storage binding, and when a number does not fit in a `u32`.
    pub fn new(ctx: &WgpuContext, spans: &[StateSpan]) -> Result<Self, String> {
        let mut places: Vec<u32> = Vec::with_capacity(2 * spans.len());
        for span in spans {
            if span.to == NO_PLACE || span.from == Some(NO_PLACE) {
                return Err("state place u32::MAX is reserved as the empty sentinel".to_string());
            }
            places.push(span.to);
            places.extend(span.from.filter(|from| *from != span.to));
        }
        places.sort_unstable();
        if places.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("two sequences of a step have their states in one place".to_string());
        }
        let mut words = Vec::with_capacity(4 * spans.len());
        let mut rows: usize = 0;
        for span in spans {
            words.extend([
                to_u32(rows)?,
                to_u32(span.rows)?,
                span.from.unwrap_or(NO_PLACE),
                span.to,
            ]);
            rows = rows
                .checked_add(span.rows)
                .ok_or_else(|| "total state rows overflow".to_string())?;
        }
        if rows == 0 {
            return Err("a step has no rows".to_string());
        }
        to_u32(rows)?;
        to_u32(spans.len())?;
        let table_bytes = (words.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| "state row table byte size overflows".to_string())?;
        ctx.check_storage_binding_bytes(table_bytes, "state row table")?;
        Ok(Self {
            rows,
            sequences: spans.len(),
            places: places.last().map_or(0, |&place| place as usize + 1),
            spans: spans.to_vec(),
            table: UnifiedTensor::from_u32(ctx, &words, &[spans.len(), 4]),
        })
    }

    /// The rows of the step.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// The spans of the sequences in the step, in row order.
    #[must_use]
    pub fn spans(&self) -> &[StateSpan] {
        &self.spans
    }

    /// Whether `state`, with `each` f32 values for a place, has every place of the rows.
    fn reach(&self, name: &str, state: &UnifiedTensor, each: usize) -> Result<(), String> {
        if state.dtype != DType::FP32 {
            return Err(format!("{name} must be FP32, got {:?}", state.dtype));
        }
        let has = checked_product(name, &state.shape)?;
        let need = self
            .places
            .checked_mul(each)
            .ok_or_else(|| format!("{name} required size overflows"))?;
        if has < need {
            return Err(format!(
                "{name} holds {has} values and the rows need {need}"
            ));
        }
        Ok(())
    }
}

/// The sizes that the Gated DeltaNet kernels are written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DeltaShape {
    key_dim: u32,
    value_dim: u32,
}

/// The sizes that the dilated convolution kernel is written for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PleConvShape {
    taps: u32,
    dilation: u32,
}

/// The kernels for one shape.
pub(super) struct DeltaRowKernels {
    rule: Kernel,
    norm: Kernel,
}

/// The kernels of an engine by their shape, or why this device refused them.
type BuiltDeltaRows = Mutex<HashMap<DeltaShape, Result<Arc<DeltaRowKernels>, String>>>;
type BuiltPleConvRows = Mutex<HashMap<PleConvShape, Result<Arc<Kernel>, String>>>;

/// Cached multi-sequence stateful kernels on [`ComputeEngine`].
#[derive(Default)]
pub(super) struct DeltaRowPool {
    delta: BuiltDeltaRows,
    ple: BuiltPleConvRows,
}

/// The most values of a key: bounded so `delta_rule`'s workgroup memory
/// (`dd_k` + `dd_q` + `dd_unit` = `64 * key_dim + 64` bytes) stays within
/// WebGPU's 16,384-byte guarantee (`key_dim = 252` uses 16,192 bytes).
const MAX_KEY: usize = 252;
const _: () = assert!(64 * MAX_KEY + 64 <= 16_384);
const _: () = assert!(64 * (MAX_KEY + 4) + 64 > 16_384);

/// Largest carried history length `(taps - 1) * dilation` kept in thread registers.
const MAX_PLE_SPAN: usize = 64;

impl DeltaShape {
    fn of(dims: DeltaDims, taps: usize) -> Result<Self, String> {
        let DeltaDims {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
        } = dims;
        let whole = |n: usize| n > 0 && n.is_multiple_of(4);
        let fits = key_heads > 0 && value_heads > 0 && value_heads.is_multiple_of(key_heads);
        if !fits || !whole(key_dim) || !whole(value_dim) || key_dim > MAX_KEY {
            return Err(format!(
                "no kernels for {dims:?} with {taps} taps: the value heads must be a multiple of the key heads, and a head a multiple of 4 values"
            ));
        }
        PleConvShape::of(taps, 1)?;
        Ok(Self {
            key_dim: to_u32(key_dim)?,
            value_dim: to_u32(value_dim)?,
        })
    }

    /// The WGSL of the kernels.
    pub(super) fn source(self) -> String {
        let k4 = self.key_dim / 4;
        let shape = format!(
            "const DR_K4: u32 = {k4}u;\nconst DR_VALUES: u32 = {}u;",
            self.value_dim
        );
        let lines = |line: &dyn Fn(u32) -> String| {
            (0..k4).fold(String::new(), |mut all, n| {
                all.push_str(&line(n));
                all.push('\n');
                all
            })
        };
        let load = lines(&|n| {
            format!("    var s_{n} = select(dd_state[at + {n}u], vec4<f32>(0.0), fresh);")
        });
        let seen = lines(&|n| format!("                seen += dot(s_{n}, dd_k[base + {n}u]);"));
        let step = lines(&|n| {
            format!(
                "                s_{n} = s_{n} * decay + dd_k[base + {n}u] * change; out += dot(s_{n}, dd_q[base + {n}u]);"
            )
        });
        let store = lines(&|n| format!("        dd_state[after + {n}u] = s_{n};"));
        include_str!("../shaders/delta_rows.wgsl")
            .replace("\r\n", "\n")
            .replace("%DR_SHAPE%", &shape)
            .replace("%DR_LOAD%\n", &load)
            .replace("%DR_SEEN%\n", &seen)
            .replace("%DR_STEP%\n", &step)
            .replace("%DR_STORE%\n", &store)
    }
}

impl PleConvShape {
    fn of(taps: usize, dilation: usize) -> Result<Self, String> {
        let span = taps
            .checked_sub(1)
            .and_then(|t| t.checked_mul(dilation))
            .unwrap_or(usize::MAX);
        if taps < 2 || dilation == 0 || span > MAX_PLE_SPAN {
            return Err(format!(
                "no dilated convolution kernel for {taps} taps and dilation {dilation}"
            ));
        }
        Ok(Self {
            taps: to_u32(taps)?,
            dilation: to_u32(dilation)?,
        })
    }

    pub(super) fn source(self) -> String {
        let span = (self.taps - 1) * self.dilation;
        let past = span + 1;
        let shape = format!(
            "const PC_TAPS: u32 = {}u;\nconst PC_DILATION: u32 = {}u;\nconst PC_SPAN: u32 = {span}u;\nconst PC_PAST: u32 = {past}u;",
            self.taps, self.dilation
        );
        include_str!("../shaders/ple_conv_rows.wgsl")
            .replace("\r\n", "\n")
            .replace("%PC_SHAPE%", &shape)
    }
}

fn ple_conv_sizes(
    rows: usize,
    taps: usize,
    dilation: usize,
    channels: usize,
) -> Result<(usize, usize, usize), String> {
    let span = taps
        .checked_sub(1)
        .and_then(|t| t.checked_mul(dilation))
        .ok_or_else(|| "dilated convolution span overflows".to_string())?;
    let rows_elems = rows
        .checked_mul(channels)
        .ok_or_else(|| "dilated convolution row size overflows".to_string())?;
    let weight_elems = taps
        .checked_mul(channels)
        .ok_or_else(|| "dilated convolution weight size overflows".to_string())?;
    let state_elems = span
        .checked_mul(channels)
        .ok_or_else(|| "dilated convolution state size overflows".to_string())?;
    Ok((rows_elems, weight_elems, state_elems))
}

impl ComputeEngine {
    /// The kernels for a layer of `dims` with a convolution of `taps`, compiled on the
    /// first call.
    ///
    /// # Errors
    /// When there are none for these sizes, or this device refuses them.
    pub fn delta_rows_ready(
        &self,
        ctx: &WgpuContext,
        dims: DeltaDims,
        taps: usize,
    ) -> Result<(), String> {
        self.ple_conv_rows_ready(ctx, taps, 1)?;
        self.delta_row_kernels(ctx, dims, taps).map(|_| ())
    }

    fn delta_row_kernels(
        &self,
        ctx: &WgpuContext,
        dims: DeltaDims,
        taps: usize,
    ) -> Result<Arc<DeltaRowKernels>, String> {
        let shape = DeltaShape::of(dims, taps)?;
        let mut built = self
            .delta_rows
            .delta
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let compile = || {
            let mut src = shape.source();
            if self.immediates {
                src = immediate_params(&src);
            }
            let module =
                ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "delta_rows", src))?;
            ctx.catch_errors(|| {
                Arc::new(DeltaRowKernels {
                    rule: Kernel::new(ctx, &module, "delta_rule"),
                    norm: Kernel::new(ctx, &module, "delta_norm"),
                })
            })
        };
        let kernels = built.entry(shape).or_insert_with(compile);
        kernels
            .clone()
            .map_err(|e| format!("this device cannot build the kernels of a delta rule: {e}"))
    }

    /// Compiles the multi-sequence dilated causal convolution kernel for `(taps, dilation)`
    /// on the first call.
    ///
    /// # Errors
    /// When `(taps, dilation)` is outside the supported range or this device refuses the
    /// shader.
    pub fn ple_conv_rows_ready(
        &self,
        ctx: &WgpuContext,
        taps: usize,
        dilation: usize,
    ) -> Result<(), String> {
        self.ple_conv_kernel(ctx, taps, dilation).map(|_| ())
    }

    fn ple_conv_kernel(
        &self,
        ctx: &WgpuContext,
        taps: usize,
        dilation: usize,
    ) -> Result<Arc<Kernel>, String> {
        let shape = PleConvShape::of(taps, dilation)?;
        let mut built = self
            .delta_rows
            .ple
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let compile = || {
            let mut src = shape.source();
            if self.immediates {
                src = immediate_params(&src);
            }
            let module = ctx.catch_errors(|| {
                ctx.shader_checks()
                    .module(&ctx.device, "ple_conv_rows", src)
            })?;
            ctx.catch_errors(|| Arc::new(Kernel::new(ctx, &module, "ple_conv_rows")))
        };
        let kernel = built.entry(shape).or_insert_with(compile);
        kernel
            .clone()
            .map_err(|e| format!("this device cannot build the dilated convolution kernel: {e}"))
    }

    /// The causal convolution of every channel of `x` (`[rows, channels]`) over the inputs
    /// of its own sequence, then silu: `out[t][c] = silu(sum_k weight[k][c]
    /// x[t - taps + 1 + k][c])`, with `weight` of shape `[taps, channels]`. The shape of `state` is
    /// `[places, taps - 1, channels]`: the inputs before the first row of a sequence at the
    /// one place, and afterwards those before its next one at the other.
    ///
    /// # Errors
    /// When a tensor has the wrong size, and as [`delta_rows_ready`](Self::delta_rows_ready).
    /// Nothing is recorded then. The other calls fail for the same reasons.
    pub fn delta_conv(
        &self,
        ctx: &WgpuContext,
        rows: &StateRows,
        (dims, taps): (DeltaDims, usize),
        (x, weight): (&UnifiedTensor, &UnifiedTensor),
        state: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        DeltaShape::of(dims, taps)?;
        let channels = dims
            .checked_channels()
            .ok_or_else(|| "delta_conv channel count overflows".to_string())?;
        self.ple_conv_rows(ctx, rows, (taps, 1, channels), (x, weight), state, out)
    }

    /// Multi-sequence causal dilated depthwise convolution of every channel of `x`
    /// (`[rows, channels]`), then silu:
    /// `out[t][c] = silu(sum_k weight[k][c] x[t - (taps - 1 - k) * dilation][c])`,
    /// with `weight` of shape `[taps, channels]` and `state` of shape
    /// `[places, (taps - 1) * dilation, channels]`.
    ///
    /// # Errors
    /// When `channels` is zero or not a multiple of 4, when a tensor has the wrong size,
    /// and as [`ple_conv_rows_ready`](Self::ple_conv_rows_ready).
    pub fn ple_conv_rows(
        &self,
        ctx: &WgpuContext,
        rows: &StateRows,
        (taps, dilation, channels): (usize, usize, usize),
        (x, weight): (&UnifiedTensor, &UnifiedTensor),
        state: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        if channels == 0 || !channels.is_multiple_of(4) {
            return Err(format!(
                "the dilated convolution needs channels in multiples of 4, got {channels}"
            ));
        }
        let shape = PleConvShape::of(taps, dilation)?;
        let (rows_elems, weight_elems, state_elems) =
            ple_conv_sizes(rows.rows, taps, dilation, channels)?;
        holds("the dilated convolution's input", x, rows_elems)?;
        holds("the dilated convolution's weight", weight, weight_elems)?;
        holds("the dilated convolution's output", out, rows_elems)?;
        rows.reach("the dilated convolution's state", state, state_elems)?;
        check_no_alias(
            "ple_conv_rows",
            &[("x", x), ("weight", weight)],
            &[("state", state), ("out", out)],
        )?;
        ctx.check_storage_buffer(x.buffer(), "the dilated convolution's input")?;
        ctx.check_storage_buffer(weight.buffer(), "the dilated convolution's weight")?;
        ctx.check_storage_buffer(state.buffer(), "the dilated convolution's state")?;
        ctx.check_storage_buffer(out.buffer(), "the dilated convolution's output")?;
        ctx.check_storage_buffer(rows.table.buffer(), "state row table")?;
        let max_wg = ctx.device.limits().max_compute_workgroups_per_dimension;
        let groups = check_workgroups(
            (to_u32(channels.div_ceil(256))?, to_u32(rows.sequences)?, 1),
            max_wg,
        )?;
        let kernel = self.ple_conv_kernel(ctx, shape.taps as usize, shape.dilation as usize)?;
        let params = uniform(ctx, bytemuck::cast_slice(&[to_u32(channels / 4)?, 0, 0, 0]));
        self.run(
            ctx,
            &kernel,
            &[
                (0, x.buffer()),
                (1, weight.buffer()),
                (2, state.buffer()),
                (3, out.buffer()),
                (4, rows.table.buffer()),
                (5, &params),
            ],
            groups,
        );
        Ok(())
    }

    /// The gated delta rule for the rows of `qkv` (`[rows, channels]`: the queries of the
    /// key heads, their keys, the values of the value heads), which runs through the rows
    /// of every sequence in order. `ba` (`[rows, 2 * value heads]`) steers how much of the
    /// new value is taken and how much of the state goes; `heads` (`[2, value heads]`) has
    /// `exp(A_log)` and `dt_bias`. `state` is `[places, value heads, value_dim, key_dim]`
    /// and `out` `[rows, value heads, value_dim]`.
    ///
    /// # Errors
    /// As [`delta_conv`](Self::delta_conv).
    pub fn delta_rule(
        &self,
        ctx: &WgpuContext,
        rows: &StateRows,
        (dims, taps): (DeltaDims, usize),
        (qkv, ba, heads): (&UnifiedTensor, &UnifiedTensor, &UnifiedTensor),
        state: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        let (n, width) = (dims.value_heads, dims.value_dim);
        let channels = dims
            .checked_channels()
            .ok_or_else(|| "delta_rule channel count overflows".to_string())?;
        let qkv_elems = rows
            .rows
            .checked_mul(channels)
            .ok_or_else(|| "delta_rule qkv element count overflows".to_string())?;
        let two_n = n
            .checked_mul(2)
            .ok_or_else(|| "delta_rule head gate count overflows".to_string())?;
        let ba_elems = rows
            .rows
            .checked_mul(two_n)
            .ok_or_else(|| "delta_rule gate element count overflows".to_string())?;
        let out_elems = rows
            .rows
            .checked_mul(n)
            .and_then(|v| v.checked_mul(width))
            .ok_or_else(|| "delta_rule output element count overflows".to_string())?;
        let state_each = n
            .checked_mul(width)
            .and_then(|v| v.checked_mul(dims.key_dim))
            .ok_or_else(|| "delta_rule state element count overflows".to_string())?;
        holds("the queries, keys and values", qkv, qkv_elems)?;
        holds("the gates", ba, ba_elems)?;
        holds("the constants of the heads", heads, two_n)?;
        holds("the output", out, out_elems)?;
        rows.reach("the recurrent state", state, state_each)?;
        check_no_alias(
            "delta_rule",
            &[("qkv", qkv), ("ba", ba), ("heads", heads)],
            &[("state", state), ("out", out)],
        )?;
        ctx.check_storage_buffer(qkv.buffer(), "the queries, keys and values")?;
        ctx.check_storage_buffer(ba.buffer(), "the gates")?;
        ctx.check_storage_buffer(heads.buffer(), "the constants of the heads")?;
        ctx.check_storage_buffer(state.buffer(), "the recurrent state")?;
        ctx.check_storage_buffer(out.buffer(), "the output")?;
        ctx.check_storage_buffer(rows.table.buffer(), "state row table")?;
        let gx = n
            .checked_mul(width.div_ceil(64))
            .ok_or_else(|| "delta_rule dispatch width overflows".to_string())?;
        let max_wg = ctx.device.limits().max_compute_workgroups_per_dimension;
        let groups = check_workgroups((to_u32(gx)?, to_u32(rows.sequences)?, 1), max_wg)?;
        let kernels = self.delta_row_kernels(ctx, dims, taps)?;
        let scale = 1.0 / (dims.key_dim as f32).sqrt();
        let words = [to_u32(n)?, to_u32(dims.key_heads)?, scale.to_bits(), 0];
        let params = uniform(ctx, bytemuck::cast_slice(&[words, [0; 4]]));
        self.run(
            ctx,
            &kernels.rule,
            &[
                (0, qkv.buffer()),
                (1, ba.buffer()),
                (2, heads.buffer()),
                (3, state.buffer()),
                (4, out.buffer()),
                (5, rows.table.buffer()),
                (6, &params),
            ],
            groups,
        );
        Ok(())
    }

    /// The norm of every head of `x` (`[rows, value heads, value_dim]`) with the weights
    /// `weight` (`[value_dim]`), times `act(z)`: `weight x / sqrt(mean(x^2) + eps) * act(z)`.
    ///
    /// # Errors
    /// As [`delta_conv`](Self::delta_conv).
    pub fn delta_norm(
        &self,
        ctx: &WgpuContext,
        rows: &StateRows,
        (dims, taps): (DeltaDims, usize),
        (x, z): (&UnifiedTensor, &UnifiedTensor),
        (weight, eps, act): (&UnifiedTensor, f32, GateAct),
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        let all = rows
            .rows
            .checked_mul(dims.value_heads)
            .and_then(|v| v.checked_mul(dims.value_dim))
            .ok_or_else(|| "delta_norm element count overflows".to_string())?;
        holds("the norm's input", x, all)?;
        holds("the norm's gate", z, all)?;
        holds("the norm's weight", weight, dims.value_dim)?;
        holds("the norm's output", out, all)?;
        check_no_alias(
            "delta_norm",
            &[("x", x), ("z", z), ("weight", weight)],
            &[("out", out)],
        )?;
        ctx.check_storage_buffer(x.buffer(), "the norm's input")?;
        ctx.check_storage_buffer(z.buffer(), "the norm's gate")?;
        ctx.check_storage_buffer(weight.buffer(), "the norm's weight")?;
        ctx.check_storage_buffer(out.buffer(), "the norm's output")?;
        let heads = to_u32(dims.value_heads)?;
        let max_wg = ctx.device.limits().max_compute_workgroups_per_dimension;
        let groups = check_workgroups((heads, to_u32(rows.rows)?, 1), max_wg)?;
        let kernels = self.delta_row_kernels(ctx, dims, taps)?;
        let gate_act = match act {
            GateAct::Silu => 0u32,
            GateAct::Sigmoid => 1u32,
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[heads, eps.to_bits(), gate_act, 0]),
        );
        self.run(
            ctx,
            &kernels.norm,
            &[
                (0, x.buffer()),
                (1, z.buffer()),
                (2, weight.buffer()),
                (3, out.buffer()),
                (4, &params),
            ],
            groups,
        );
        Ok(())
    }
}

impl DeltaDims {
    /// Checked channel count for [`Self::channels`].
    #[must_use]
    pub fn checked_channels(&self) -> Option<usize> {
        let k = self.key_heads.checked_mul(self.key_dim)?.checked_mul(2)?;
        let v = self.value_heads.checked_mul(self.value_dim)?;
        k.checked_add(v)
    }

    /// The channels of the convolution: the queries, keys and values of a row.
    /// Saturates on overflow; use [`checked_channels`](Self::checked_channels)
    /// when validating untrusted dimensions.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.checked_channels().unwrap_or(usize::MAX)
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::*;

    fn validate_wgsl(src: &str) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(module) => module,
            Err(e) => panic!("{}", e.emit_to_string(src)),
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::IMMEDIATES,
        );
        if let Err(e) = validator.validate(&module) {
            panic!("{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn the_kernels_are_valid_with_and_without_immediates() {
        let dims = |key_dim, value_dim| DeltaDims {
            key_heads: 2,
            value_heads: 4,
            key_dim,
            value_dim,
        };
        for (key, value, taps) in [(128, 128, 4), (8, 12, 2), (252, 64, 5)] {
            let Ok(shape) = DeltaShape::of(dims(key, value), taps) else {
                panic!("no shape for {key} and {value}");
            };
            assert!(64 * key + 64 <= 16_384);
            for src in [shape.source(), immediate_params(&shape.source())] {
                assert!(!src.contains("%DR_"), "a placeholder is left");
                validate_wgsl(&src);
            }
        }
        assert!(DeltaShape::of(dims(130, 128), 4).is_err());
        assert!(DeltaShape::of(dims(256, 64), 5).is_err());
        assert!(DeltaShape::of(dims(512, 128), 4).is_err());
        let huge = DeltaDims {
            key_heads: usize::MAX / 2,
            value_heads: usize::MAX / 2,
            key_dim: 4,
            value_dim: 4,
        };
        assert_eq!(huge.checked_channels(), None);
        assert_eq!(huge.channels(), usize::MAX);
        assert!(WgpuContext::check_storage_binding_limit(132 << 20, 128 << 20, "state").is_err());
        assert!(WgpuContext::check_storage_binding_limit(128 << 20, 128 << 20, "state").is_ok());
    }

    #[test]
    fn ple_conv_rows_validates_with_and_without_immediates() {
        for (taps, dilation) in [(4, 3), (4, 1), (2, 5)] {
            let Ok(shape) = PleConvShape::of(taps, dilation) else {
                panic!("no shape for {taps} taps and dilation {dilation}");
            };
            for src in [shape.source(), immediate_params(&shape.source())] {
                assert!(!src.contains("%PC_"), "a placeholder is left");
                validate_wgsl(&src);
            }
        }
        assert!(PleConvShape::of(1, 3).is_err());
        assert!(PleConvShape::of(4, 0).is_err());
        assert!(PleConvShape::of(20, 8).is_err());
    }

    #[test]
    fn ple_conv_rejects_overflowing_dimensions_before_multiplying() {
        let huge_taps = usize::MAX / 4 + 1;
        assert!(PleConvShape::of(huge_taps, 1).is_err());
        assert!(ple_conv_sizes(1, huge_taps, 1, 4).is_err());
        assert!(ple_conv_sizes(usize::MAX / 2 + 1, 4, 3, 4).is_err());
        // DeltaShape validates taps against MAX_PLE_SPAN and excludes taps from cache key.
        let dims = DeltaDims {
            key_heads: 2,
            value_heads: 4,
            key_dim: 16,
            value_dim: 16,
        };
        assert!(DeltaShape::of(dims, MAX_PLE_SPAN + 2).is_err());
        assert!(DeltaShape::of(dims, 2).is_ok());
        assert_eq!(DeltaShape::of(dims, 2), DeltaShape::of(dims, 5));
        // Workgroup per-dimension cap enforced cleanly.
        assert!(check_workgroups((4, 65_536, 1), 65_535).is_err());
        assert!(check_workgroups((65_536, 1, 1), 65_535).is_err());
        assert_eq!(check_workgroups((4, 65_535, 1), 65_535), Ok((4, 65_535, 1)));
    }
}
