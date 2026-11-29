//! The split kernels of the fused decode projections (see fused_decode.wgsl):
//! one splits the output of the fused q, k and v matmul while it rotates q and
//! k, the other splits the output of the fused gate and up matmul while it
//! applies SwiGLU.

use super::{groups64, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, RopeFreqs, UnifiedTensor, WgpuContext};

/// The WGSL of the split kernels, which is a module of its own.
pub(super) fn source() -> String {
    include_str!("../shaders/fused_decode.wgsl").to_string()
}

/// The split kernels of one engine.
pub(super) struct FusedDecodeKernels {
    rope_qkv: Kernel,
    silu_gate: Kernel,
}

impl FusedDecodeKernels {
    /// Compiles both kernels, or returns why the device refused them.
    // Like the f16 cache kernels, the module is its own: a shader error costs
    // the fused decode route and not the engine. `catch_errors` opens the
    // scopes for both a validation and an internal (translation) error.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module =
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "fused_decode", src))?;
        ctx.catch_errors(|| Self {
            rope_qkv: Kernel::new(ctx, &module, "rope_qkv_split"),
            silu_gate: Kernel::new(ctx, &module, "silu_gate_split"),
        })
    }
}

/// What [`ComputeEngine::rope_qkv_split`] needs to know about the rows it
/// splits.
#[derive(Clone, Copy)]
pub struct QkvSplit<'a> {
    /// Values of one head vector (even).
    pub head_dim: usize,
    /// Width of the query part of a row, a multiple of `head_dim`.
    pub q_width: usize,
    /// Width of the key part, which is also the width of the value part, a
    /// multiple of `head_dim`.
    pub kv_width: usize,
    /// Rows to split; row `r` is at position `pos + r`.
    pub rows: usize,
    /// Position of the first row.
    pub pos: usize,
    /// RoPE base frequency.
    pub theta: f32,
    /// Inverse frequencies of scaled RoPE; `None` derives them from `theta`.
    pub inv_freq: Option<&'a RopeFreqs>,
    /// A bias of the whole row (`[q_width + 2 * kv_width]`, f32) added before
    /// the rotation.
    pub bias: Option<&'a UnifiedTensor>,
}

/// Number of values in a tensor of `shape`.
fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl ComputeEngine {
    /// The split kernels, compiled on the first call, or `None` when this
    /// device cannot build them.
    fn fused_decode_kernels(&self, ctx: &WgpuContext) -> Option<&FusedDecodeKernels> {
        self.fused_decode
            .get_or_init(|| match FusedDecodeKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("the fused decode projections are off: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Whether the split kernels of the fused decode projections run on this
    /// device. Compiles them on the first call.
    pub fn fused_decode_ready(&self, ctx: &WgpuContext) -> bool {
        self.fused_decode_kernels(ctx).is_some()
    }

    /// Splits `qkv` (`[rows, q_width + 2 * kv_width]`, f32) into `q`
    /// (`[rows, q_width]`), `k` and `v` (`[rows, kv_width]`), adding the bias
    /// first and rotating `q` and `k` as [`rope_freqs`](Self::rope_freqs)
    /// does, in one dispatch. The values equal those of three projections
    /// followed by two rotations.
    ///
    /// # Errors
    ///
    /// Returns an error when a tensor is not f32, when a size does not match
    /// `split`, when `head_dim` is zero or odd or does not divide the widths,
    /// when the table does not fit `head_dim`, when a size does not fit in a
    /// `u32`, and when this device cannot build the kernel.
    pub fn rope_qkv_split(
        &self,
        ctx: &WgpuContext,
        qkv: &UnifiedTensor,
        split: &QkvSplit<'_>,
        (q, k, v): (&UnifiedTensor, &UnifiedTensor, &UnifiedTensor),
    ) -> Result<(), String> {
        let QkvSplit {
            head_dim,
            q_width,
            kv_width,
            rows,
            pos,
            theta,
            inv_freq,
            bias,
        } = *split;
        if head_dim == 0
            || !head_dim.is_multiple_of(2)
            || !q_width.is_multiple_of(head_dim)
            || !kv_width.is_multiple_of(head_dim)
        {
            return Err(format!(
                "head_dim {head_dim} must be even and divide the widths {q_width} and {kv_width}"
            ));
        }
        let width = q_width + 2 * kv_width;
        for (name, t, want) in [
            ("qkv", qkv, rows * width),
            ("q", q, rows * q_width),
            ("k", k, rows * kv_width),
            ("v", v, rows * kv_width),
        ] {
            if t.dtype != DType::FP32 {
                return Err(format!("{name} must be f32, not {:?}", t.dtype));
            }
            if numel(&t.shape) != want {
                return Err(format!(
                    "{name} has {} values, the split needs {want}",
                    numel(&t.shape)
                ));
            }
        }
        if let Some(b) = bias {
            if b.dtype != DType::FP32 || numel(&b.shape) != width {
                return Err(format!(
                    "the bias must be {width} f32 values, got {:?} {:?}",
                    b.dtype, b.shape
                ));
            }
        }
        if let Some(table) = inv_freq {
            table.check(head_dim).map_err(|e| e.to_string())?;
        }
        let kernels = self
            .fused_decode_kernels(ctx)
            .ok_or_else(|| "this device cannot build the fused decode kernels".to_string())?;
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"));
        let threads = rows * (q_width / 2) + rows * (kv_width / 2) + rows * kv_width;
        if threads == 0 {
            return Ok(());
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(head_dim)?,
                to_u32(q_width)?,
                to_u32(kv_width)?,
                to_u32(rows)?,
                to_u32(pos)?,
                theta.to_bits(),
                u32::from(inv_freq.is_some()),
                u32::from(bias.is_some()),
            ]),
        );
        to_u32(threads)?;
        // The kernel declares the table and the bias always; an unused one
        // gets the engine's stub, a plain buffer, so the dispatch keeps its
        // cached bind group.
        let stub = self.rope_stub(ctx);
        let table = inv_freq.map_or(stub, |f| f.device.buffer());
        let bias = bias.map_or(stub, UnifiedTensor::buffer);
        self.run(
            ctx,
            &kernels.rope_qkv,
            &[
                (0, qkv.buffer()),
                (1, bias),
                (2, table),
                (3, q.buffer()),
                (4, k.buffer()),
                (5, v.buffer()),
                (6, &params),
            ],
            groups64(threads),
        );
        Ok(())
    }

    /// Writes `silu(gate) * up` into `out` (`[rows, inter]`, f32) from `gu`
    /// (`[rows, 2 * inter]`, f32), whose first `inter` columns are the gate
    /// and the others the up projection, in one dispatch. The values equal
    /// those of [`silu_gate_fused`](Self::silu_gate_fused) on the two halves.
    ///
    /// # Errors
    ///
    /// Returns an error when a tensor is not f32, when a size does not match
    /// `rows` and `inter`, when a size does not fit in a `u32`, and when this
    /// device cannot build the kernel.
    pub fn silu_gate_split(
        &self,
        ctx: &WgpuContext,
        gu: &UnifiedTensor,
        out: &UnifiedTensor,
        (rows, inter): (usize, usize),
    ) -> Result<(), String> {
        for (name, t, want) in [
            ("gate and up", gu, rows * 2 * inter),
            ("out", out, rows * inter),
        ] {
            if t.dtype != DType::FP32 {
                return Err(format!("{name} must be f32, not {:?}", t.dtype));
            }
            if numel(&t.shape) != want {
                return Err(format!(
                    "{name} has {} values, the split needs {want}",
                    numel(&t.shape)
                ));
            }
        }
        let kernels = self
            .fused_decode_kernels(ctx)
            .ok_or_else(|| "this device cannot build the fused decode kernels".to_string())?;
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"));
        let elements = rows * inter;
        if elements == 0 {
            return Ok(());
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[to_u32(inter)?, to_u32(elements)?, 0, 0]),
        );
        self.run(
            ctx,
            &kernels.silu_gate,
            &[(0, gu.buffer()), (1, out.buffer()), (2, &params)],
            groups64(elements),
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
            Err(e) => panic!("fused decode: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "fused decode: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    #[test]
    fn the_split_shader_validates() {
        validate(&source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_split_shader_validates_with_immediates() {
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
