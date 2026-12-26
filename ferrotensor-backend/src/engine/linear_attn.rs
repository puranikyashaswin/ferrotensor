//! Decode-step kernels of Qwen4's Gated DeltaNet layer, hyper-connections and
//! n-gram embedding layer (see linear_attn.wgsl). Each method runs one token,
//! or the tokens of a prompt chunk when its tensors hold several rows.

use super::act16::no_f16;
use super::{groups64, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{UnifiedTensor, WgpuContext};

/// Why a linear-attention kernel was not dispatched: a size that does not
/// match the others, or a device that cannot build the kernels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearAttnError(pub String);

impl std::fmt::Display for LinearAttnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LinearAttnError {}

/// The activation a gated RMSNorm applies to its gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateAct {
    /// `x / (1 + e^-x)`.
    Silu,
    /// `1 / (1 + e^-x)`, the `output_gate_type` of Qwen4.
    Sigmoid,
}

/// The shape of a Gated DeltaNet layer's recurrence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaDims {
    /// Heads of q and k.
    pub key_heads: usize,
    /// Heads of v, and so of the state; a multiple of `key_heads`.
    pub value_heads: usize,
    /// Width of a q and k head.
    pub key_dim: usize,
    /// Width of a v head.
    pub value_dim: usize,
}

/// The WGSL of the module, which is one of its own.
pub(super) fn source() -> String {
    include_str!("../shaders/linear_attn.wgsl").to_string()
}

/// The kernels of one engine.
pub(super) struct LinearAttnKernels {
    conv_step: Kernel,
    conv_step_split: Kernel,
    delta_step: Kernel,
    gated_rms_norm: Kernel,
    group_rms_norm: Kernel,
    hc_mix: Kernel,
    hc_combine: Kernel,
    group_scale: Kernel,
    ple_gate: Kernel,
}

impl LinearAttnKernels {
    /// Compiles the module, or returns why the device refused it. Like the f16
    /// kernels, the module is its own: a shader error costs this route and
    /// not the engine.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module =
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "linear_attn", src))?;
        ctx.catch_errors(|| Self {
            conv_step: Kernel::new(ctx, &module, "conv_step"),
            conv_step_split: Kernel::new(ctx, &module, "conv_step_split"),
            delta_step: Kernel::new(ctx, &module, "delta_step"),
            gated_rms_norm: Kernel::new(ctx, &module, "gated_rms_norm"),
            group_rms_norm: Kernel::new(ctx, &module, "group_rms_norm"),
            hc_mix: Kernel::new(ctx, &module, "hc_mix"),
            hc_combine: Kernel::new(ctx, &module, "hc_combine"),
            group_scale: Kernel::new(ctx, &module, "group_scale"),
            ple_gate: Kernel::new(ctx, &module, "ple_gate"),
        })
    }
}

fn len(t: &UnifiedTensor) -> usize {
    t.shape.iter().product()
}

/// Refuses an f16 operand: every binding of this module is f32.
fn read_as_f32(name: &str, t: &UnifiedTensor) -> Result<(), LinearAttnError> {
    no_f16("linear_attn", [(name, t)]).map_err(LinearAttnError)
}

fn need(name: &str, t: &UnifiedTensor, expected: usize) -> Result<(), LinearAttnError> {
    read_as_f32(name, t)?;
    if len(t) == expected {
        Ok(())
    } else {
        Err(LinearAttnError(format!(
            "{name} has {} elements, the kernel needs {expected}",
            len(t)
        )))
    }
}

/// The rows `t` holds when one row is `row` values: the tokens of a call.
fn rows_of(name: &str, t: &UnifiedTensor, row: usize) -> Result<usize, LinearAttnError> {
    read_as_f32(name, t)?;
    if row > 0 && len(t) >= row && len(t).is_multiple_of(row) {
        Ok(len(t) / row)
    } else {
        Err(LinearAttnError(format!(
            "{name} has {} elements, the kernel needs rows of {row}",
            len(t)
        )))
    }
}

fn to_u32(what: &str, n: usize) -> Result<u32, LinearAttnError> {
    u32::try_from(n).map_err(|_| LinearAttnError(format!("{what} {n} does not fit in a u32")))
}

/// The most workgroups a per-row kernel here runs: it reads only the x
/// index of its workgroup.
const MAX_ROWS: usize = 65_535;

impl ComputeEngine {
    /// The kernels, compiled on the first call.
    fn linear_attn_kernels(
        &self,
        ctx: &WgpuContext,
    ) -> Result<&LinearAttnKernels, LinearAttnError> {
        self.linear_attn
            .get_or_init(|| LinearAttnKernels::compile(ctx, self.immediates))
            .as_ref()
            .map_err(|e| {
                LinearAttnError(format!("the linear-attention kernels failed to build: {e}"))
            })
    }

    /// One token of a causal depthwise convolution with a carried state, then
    /// silu: `out[c] = silu(sum_k w[c, k] * x[t - (taps - 1 - k) * dilation, c])`.
    ///
    /// `x` and `out` hold `channels` values, `weight` is `[channels, taps]` and
    /// `state` is `[(taps - 1) * dilation, channels]`, the earlier inputs with
    /// the oldest first (zeros before the first token). The call shifts the
    /// state by one row and appends `x`. With `rows * channels` values in `x`
    /// and `out` the call runs that many tokens in order, with the result of
    /// as many calls.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size or the
    /// device cannot build the kernels; nothing is dispatched then.
    pub fn conv_step(
        &self,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        state: &UnifiedTensor,
        weight: &UnifiedTensor,
        out: &UnifiedTensor,
        (taps, dilation): (usize, usize),
    ) -> Result<(), LinearAttnError> {
        let channels = len(weight) / taps.max(1);
        self.conv_check(channels, state, weight, taps, dilation)?;
        let rows = rows_of("x", x, channels)?;
        need("out", out, rows * channels)?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("channels", channels)?,
                to_u32("taps", taps)?,
                to_u32("dilation", dilation)?,
                0,
                to_u32("rows", rows)?,
                0,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.conv_step,
            &[
                (0, x.buffer()),
                (1, state.buffer()),
                (2, weight.buffer()),
                (3, out.buffer()),
                (5, &params),
            ],
            groups64(channels),
        );
        Ok(())
    }

    /// [`conv_step`](Self::conv_step) that writes the first `lo.len()` elements
    /// of the result to `lo` and the rest to `hi`, the q and k channels of a
    /// Gated DeltaNet layer apart from the v channels.
    ///
    /// # Errors
    /// As [`conv_step`](Self::conv_step); `lo` and `hi` must hold `split` and
    /// `channels - split` elements for each row of `x`.
    pub fn conv_step_split(
        &self,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        state: &UnifiedTensor,
        weight: &UnifiedTensor,
        (lo, hi): (&UnifiedTensor, &UnifiedTensor),
        (taps, dilation): (usize, usize),
    ) -> Result<(), LinearAttnError> {
        let channels = len(weight) / taps.max(1);
        self.conv_check(channels, state, weight, taps, dilation)?;
        let rows = rows_of("x", x, channels)?;
        if !len(lo).is_multiple_of(rows) || len(lo) / rows > channels {
            return Err(LinearAttnError(format!(
                "lo has {} elements for {rows} rows of at most {channels} channels",
                len(lo)
            )));
        }
        let split = len(lo) / rows;
        read_as_f32("lo", lo)?;
        need("hi", hi, rows * (channels - split))?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("channels", channels)?,
                to_u32("taps", taps)?,
                to_u32("dilation", dilation)?,
                to_u32("split", split)?,
                to_u32("rows", rows)?,
                0,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.conv_step_split,
            &[
                (0, x.buffer()),
                (1, state.buffer()),
                (2, weight.buffer()),
                (3, lo.buffer()),
                (4, hi.buffer()),
                (5, &params),
            ],
            groups64(channels),
        );
        Ok(())
    }

    fn conv_check(
        &self,
        channels: usize,
        state: &UnifiedTensor,
        weight: &UnifiedTensor,
        taps: usize,
        dilation: usize,
    ) -> Result<(), LinearAttnError> {
        if channels == 0 || taps == 0 || dilation == 0 {
            return Err(LinearAttnError(
                "a convolution step needs channels, taps and a dilation above 0".to_string(),
            ));
        }
        need("state", state, (taps - 1) * dilation * channels)?;
        need("weight", weight, channels * taps)
    }

    /// One token of the gated delta rule for every value head, in f32, from
    /// the l2-normalised `qk` (q of all key heads, then k of all key heads),
    /// `v`, the per-head `decay` (already `exp(g)`) and `beta`. `state` is
    /// `[value_heads, key_dim, value_dim]`, updated in place; `out` is
    /// `[value_heads * value_dim]`. `q_scale` multiplies every output; the
    /// model passes `1 / sqrt(key_dim)`. When `v` holds several tokens, so do
    /// `qk`, `decay`, `beta` and `out`, one token after the other, and the
    /// call runs them in order with the result of as many calls.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size, when
    /// `value_heads` is not a multiple of `key_heads`, or when the device
    /// cannot build the kernels.
    #[expect(
        clippy::too_many_arguments,
        reason = "the six tensors and the sizes of one recurrence step have no natural grouping"
    )]
    pub fn delta_step(
        &self,
        ctx: &WgpuContext,
        dims: DeltaDims,
        qk: &UnifiedTensor,
        v: &UnifiedTensor,
        (decay, beta): (&UnifiedTensor, &UnifiedTensor),
        state: &UnifiedTensor,
        out: &UnifiedTensor,
        q_scale: f32,
    ) -> Result<(), LinearAttnError> {
        let DeltaDims {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
        } = dims;
        if key_heads == 0
            || value_heads == 0
            || key_dim == 0
            || value_dim == 0
            || value_heads % key_heads != 0
        {
            return Err(LinearAttnError(format!(
                "a delta step needs value heads that are a multiple of key heads, got {dims:?}"
            )));
        }
        if value_heads > MAX_ROWS {
            return Err(LinearAttnError(format!("{value_heads} heads are too many")));
        }
        let rows = rows_of("v", v, value_heads * value_dim)?;
        need("qk", qk, rows * 2 * key_heads * key_dim)?;
        need("decay", decay, rows * value_heads)?;
        need("beta", beta, rows * value_heads)?;
        need("state", state, value_heads * key_dim * value_dim)?;
        need("out", out, rows * value_heads * value_dim)?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("value heads", value_heads)?,
                to_u32("key dim", key_dim)?,
                to_u32("value dim", value_dim)?,
                to_u32("head ratio", value_heads / key_heads)?,
                q_scale.to_bits(),
                to_u32("rows", rows)?,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.delta_step,
            &[
                (0, qk.buffer()),
                (1, v.buffer()),
                (2, decay.buffer()),
                (3, beta.buffer()),
                (4, state.buffer()),
                (5, out.buffer()),
                (6, &params),
            ],
            (value_heads as u32, 1, 1),
        );
        Ok(())
    }

    /// RMSNorm with a gate over rows of `size` values:
    /// `out = w * x * rsqrt(mean(x^2) + eps) * act(z)`, with `(size, eps)` as
    /// the last-but-one argument. `weight` holds `size`
    /// values and is used as it is (no `1 +`).
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size, the
    /// rows are too many, or the device cannot build the kernels.
    pub fn gated_rms_norm(
        &self,
        ctx: &WgpuContext,
        (x, z): (&UnifiedTensor, &UnifiedTensor),
        weight: &UnifiedTensor,
        out: &UnifiedTensor,
        (size, eps): (usize, f32),
        act: GateAct,
    ) -> Result<(), LinearAttnError> {
        read_as_f32("x", x)?;
        if size == 0 || !len(x).is_multiple_of(size) {
            return Err(LinearAttnError(format!(
                "x has {} elements, not a multiple of the row size {size}",
                len(x)
            )));
        }
        let rows = len(x) / size;
        if rows > MAX_ROWS {
            return Err(LinearAttnError(format!("{rows} rows are too many")));
        }
        need("z", z, len(x))?;
        need("weight", weight, size)?;
        need("out", out, len(x))?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let mode = match act {
            GateAct::Silu => 0,
            GateAct::Sigmoid => 1,
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("size", size)?,
                to_u32("rows", rows)?,
                eps.to_bits(),
                mode,
            ]),
        );
        self.run(
            ctx,
            &kernels.gated_rms_norm,
            &[
                (0, x.buffer()),
                (1, z.buffer()),
                (2, weight.buffer()),
                (3, out.buffer()),
                (4, &params),
            ],
            (rows as u32, 1, 1),
        );
        Ok(())
    }

    /// The RMSNorm of Qwen4's hyper-connections: each row of `size` values
    /// becomes `x * rsqrt(mean(x^2) + eps) * (1 + w)`. Row `r` reads the
    /// weights `w[(r % groups) * size ..]`, so `weight` holds `groups * size`
    /// values.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size, the
    /// rows are too many, or the device cannot build the kernels.
    pub fn group_rms_norm(
        &self,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        weight: &UnifiedTensor,
        out: &UnifiedTensor,
        (size, groups): (usize, usize),
        eps: f32,
    ) -> Result<(), LinearAttnError> {
        read_as_f32("x", x)?;
        if size == 0 || groups == 0 || !len(x).is_multiple_of(size) {
            return Err(LinearAttnError(format!(
                "x has {} elements, not a multiple of the row size {size}",
                len(x)
            )));
        }
        let rows = len(x) / size;
        if rows > MAX_ROWS {
            return Err(LinearAttnError(format!("{rows} rows are too many")));
        }
        need("weight", weight, groups * size)?;
        need("out", out, len(x))?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("size", size)?,
                to_u32("rows", rows)?,
                eps.to_bits(),
                to_u32("groups", groups)?,
            ]),
        );
        self.run(
            ctx,
            &kernels.group_rms_norm,
            &[
                (0, x.buffer()),
                (1, weight.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            (rows as u32, 1, 1),
        );
        Ok(())
    }

    /// The hyper-connection mix:
    /// `out[i] = mean over g of up[g, i] * normed[g, i]`, for `up` and
    /// `normed` of `streams * hidden` values and `out` of `hidden`, or of
    /// that many for each row of `out`.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size or the
    /// device cannot build the kernels.
    pub fn hc_mix(
        &self,
        ctx: &WgpuContext,
        up: &UnifiedTensor,
        normed: &UnifiedTensor,
        out: &UnifiedTensor,
        (hidden, streams): (usize, usize),
    ) -> Result<(), LinearAttnError> {
        if hidden == 0 || streams == 0 {
            return Err(LinearAttnError(
                "hc_mix needs a hidden size and streams".to_string(),
            ));
        }
        let rows = rows_of("out", out, hidden)?;
        need("up", up, rows * hidden * streams)?;
        need("normed", normed, rows * hidden * streams)?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("hidden", hidden)?,
                to_u32("streams", streams)?,
                to_u32("rows", rows)?,
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.hc_mix,
            &[
                (0, up.buffer()),
                (1, normed.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            groups64(rows * hidden),
        );
        Ok(())
    }

    /// The hyper-connection combine:
    /// `out[g, i] = res[g, i] + scale * coef[g] * block[i]`, for `res` and
    /// `out` of `streams * hidden` values, `block` of `hidden` and `coef` of
    /// `streams`, or of that many for each row of `block`. The model passes
    /// `scale = 2` and the sigmoid of the injection projection as `coef`.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size or the
    /// device cannot build the kernels.
    pub fn hc_combine(
        &self,
        ctx: &WgpuContext,
        (res, block, coef): (&UnifiedTensor, &UnifiedTensor, &UnifiedTensor),
        out: &UnifiedTensor,
        (hidden, streams): (usize, usize),
        scale: f32,
    ) -> Result<(), LinearAttnError> {
        if hidden == 0 || streams == 0 {
            return Err(LinearAttnError(
                "hc_combine needs a hidden size and streams".to_string(),
            ));
        }
        let rows = rows_of("block", block, hidden)?;
        need("res", res, rows * hidden * streams)?;
        need("coef", coef, rows * streams)?;
        need("out", out, rows * hidden * streams)?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("hidden", hidden)?,
                to_u32("streams", streams)?,
                scale.to_bits(),
                to_u32("rows", rows)?,
            ]),
        );
        self.run(
            ctx,
            &kernels.hc_combine,
            &[
                (0, res.buffer()),
                (1, block.buffer()),
                (2, coef.buffer()),
                (3, out.buffer()),
                (4, &params),
            ],
            groups64(rows * hidden * streams),
        );
        Ok(())
    }

    /// `out[g, i] = scale * coef[g] * block[i]`: one vector scaled by a
    /// coefficient per stream, which is how the n-gram layer gates its value.
    /// `block` may hold several rows, each with its own `streams` coefficients.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size or the
    /// device cannot build the kernels.
    pub fn group_scale(
        &self,
        ctx: &WgpuContext,
        (block, coef): (&UnifiedTensor, &UnifiedTensor),
        out: &UnifiedTensor,
        (hidden, streams): (usize, usize),
        scale: f32,
    ) -> Result<(), LinearAttnError> {
        if hidden == 0 || streams == 0 {
            return Err(LinearAttnError(
                "group_scale needs a hidden size and streams".to_string(),
            ));
        }
        let rows = rows_of("block", block, hidden)?;
        need("coef", coef, rows * streams)?;
        need("out", out, rows * hidden * streams)?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("hidden", hidden)?,
                to_u32("streams", streams)?,
                scale.to_bits(),
                to_u32("rows", rows)?,
            ]),
        );
        self.run(
            ctx,
            &kernels.group_scale,
            &[
                (0, block.buffer()),
                (1, coef.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            groups64(rows * hidden * streams),
        );
        Ok(())
    }

    /// The n-gram gate before its sigmoid:
    /// `s(sum_i key[g, i] * query[g, i] / divisor)` per stream `g`, where
    /// `s(x) = sqrt(max(|x|, 1e-6)) * sign(x)`. The model's divisor is
    /// `sqrt(hidden)`. `out` may hold the `streams` gates of several tokens.
    ///
    /// # Errors
    /// Returns a [`LinearAttnError`] when a tensor has the wrong size, the
    /// streams are too many, or the device cannot build the kernels.
    pub fn ple_gate(
        &self,
        ctx: &WgpuContext,
        (key, query): (&UnifiedTensor, &UnifiedTensor),
        out: &UnifiedTensor,
        (hidden, streams): (usize, usize),
        divisor: f32,
    ) -> Result<(), LinearAttnError> {
        if hidden == 0 || streams == 0 {
            return Err(LinearAttnError(
                "ple_gate needs a hidden size and streams".to_string(),
            ));
        }
        // The streams of every token: the kernel takes each as one more stream.
        let streams = rows_of("out", out, streams)? * streams;
        if streams > MAX_ROWS {
            return Err(LinearAttnError(format!("{streams} streams are too many")));
        }
        need("key", key, hidden * streams)?;
        need("query", query, hidden * streams)?;
        let kernels = self.linear_attn_kernels(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32("hidden", hidden)?,
                to_u32("streams", streams)?,
                divisor.to_bits(),
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.ple_gate,
            &[
                (0, key.buffer()),
                (1, query.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            (streams as u32, 1, 1),
        );
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::source;

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("linear_attn: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "linear_attn: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    #[test]
    fn the_shader_validates() {
        validate(&source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(&src, naga::valid::Capabilities::IMMEDIATES);
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
        };
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            super::super::IMMEDIATE_BYTES
        );
    }
}
