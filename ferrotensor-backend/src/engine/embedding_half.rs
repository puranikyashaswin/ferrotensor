//! Embedding lookup from an f16 or 4-bit table (see embedding_half.wgsl), and
//! the check that a table of a given type can be gathered on the GPU.

use super::{groups64, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};

/// The WGSL of the f16 and 4-bit lookups, which is a module of its own.
pub(super) fn source() -> String {
    include_str!("../shaders/embedding_half.wgsl").replace("\r\n", "\n")
}

/// The f16 and 4-bit lookup kernels of one engine.
pub(super) struct EmbeddingHalfKernel {
    gather_f16: Kernel,
    gather_q4: Kernel,
}

impl EmbeddingHalfKernel {
    /// Compiles the kernels, or returns why the device refused them.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module = ctx.catch_errors(|| {
            ctx.shader_checks()
                .module(&ctx.device, "embedding_half", src)
        })?;
        ctx.catch_errors(|| Self {
            gather_f16: Kernel::new(ctx, &module, "embedding_gather_f16"),
            gather_q4: Kernel::new(ctx, &module, "embedding_gather_q4"),
        })
    }
}

impl ComputeEngine {
    /// The lookup kernels, compiled on the first call, or `None` when this
    /// device cannot build them.
    fn embedding_half_kernel(&self, ctx: &WgpuContext) -> Option<&EmbeddingHalfKernel> {
        self.embedding_half
            .get_or_init(
                || match EmbeddingHalfKernel::compile(ctx, self.immediates) {
                    Ok(kernel) => Some(kernel),
                    Err(e) => {
                        log::warn!(
                            "the packed embedding lookup is off, the host looks rows up: {e}"
                        );
                        None
                    }
                },
            )
            .as_ref()
    }

    /// Whether [`embedding_gather_table`](Self::embedding_gather_table) can
    /// read a table stored as `dtype` on this device. Compiles the packed
    /// kernels on the first call that asks about them.
    pub fn embedding_gather_ready(&self, ctx: &WgpuContext, dtype: DType) -> bool {
        match dtype {
            DType::FP32 => true,
            DType::FP16 | DType::Q4 => self.embedding_half_kernel(ctx).is_some(),
            DType::Q8 => false,
        }
    }

    /// [`embedding_gather`](Self::embedding_gather) for a table that is f32,
    /// f16 (`[vocab, hidden]`) or 4-bit (`[hidden, vocab]` logical shape,
    /// stored in `[vocab, hidden]` row order): writes into `out`
    /// (`[n, hidden]`, f32) the rows of `table` named by `ids`, `n` ids stored
    /// as `u32`s. An id outside the table gives a row of zeros.
    ///
    /// # Errors
    ///
    /// Returns an error when `table` has an unsupported storage layout, when
    /// `out` is not f32, when a size does not fit in a `u32`, and when this
    /// device cannot build the kernel.
    pub fn embedding_gather_table(
        &self,
        ctx: &WgpuContext,
        table: &UnifiedTensor,
        ids: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        if out.dtype != DType::FP32 {
            return Err(format!("the lookup writes f32, not {:?}", out.dtype));
        }
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"));
        match table.dtype {
            DType::FP32 => {
                self.embedding_gather(ctx, table, ids, out);
                Ok(())
            }
            DType::FP16 => {
                if table.shape.len() != 2 {
                    return Err(format!(
                        "an f16 embedding table must be 2-D, got {:?}",
                        table.shape
                    ));
                }
                let kernel = self
                    .embedding_half_kernel(ctx)
                    .ok_or_else(|| "this device cannot build the f16 lookup kernel".to_string())?;
                let (vocab, hidden) = (table.shape[0], table.shape[1]);
                let elements = out.shape.iter().product::<usize>();
                if elements == 0 || hidden == 0 {
                    return Ok(());
                }
                let words = [
                    [to_u32(hidden)?, to_u32(vocab)?, to_u32(elements)?, 0],
                    [0; 4],
                ];
                let params = uniform(ctx, bytemuck::cast_slice(&words));
                self.run(
                    ctx,
                    &kernel.gather_f16,
                    &[
                        (0, table.buffer()),
                        (1, ids.buffer()),
                        (2, out.buffer()),
                        (3, &params),
                    ],
                    groups64(elements),
                );
                Ok(())
            }
            DType::Q4 => {
                if table.q4_in_blocks() || table.shape.len() != 2 {
                    return Err(format!(
                        "a 4-bit embedding table must be row-packed 2-D [hidden, vocab], got {:?}",
                        table.shape
                    ));
                }
                let group = table
                    .q4_group()
                    .ok_or_else(|| "a 4-bit embedding table lacks its group size".to_string())?;
                let kernel = self.embedding_half_kernel(ctx).ok_or_else(|| {
                    "this device cannot build the 4-bit lookup kernel".to_string()
                })?;
                let (hidden, vocab) = (table.shape[0], table.shape[1]);
                let elements = out.shape.iter().product::<usize>();
                if elements == 0 || hidden == 0 {
                    return Ok(());
                }
                let total = hidden
                    .checked_mul(vocab)
                    .ok_or_else(|| "4-bit embedding table size overflows".to_string())?;
                let g = group.size();
                let groups = total.div_ceil(g);
                let nib_words = groups
                    .checked_mul(g / 8)
                    .ok_or_else(|| "4-bit embedding code word count overflows".to_string())?;
                let words = [
                    [
                        to_u32(hidden)?,
                        to_u32(vocab)?,
                        to_u32(elements)?,
                        g.trailing_zeros(),
                    ],
                    [to_u32(nib_words)?, 0, 0, 0],
                ];
                let params = uniform(ctx, bytemuck::cast_slice(&words));
                self.run(
                    ctx,
                    &kernel.gather_q4,
                    &[
                        (0, table.buffer()),
                        (1, ids.buffer()),
                        (2, out.buffer()),
                        (3, &params),
                    ],
                    groups64(elements),
                );
                Ok(())
            }
            DType::Q8 => Err("the lookup does not read an 8-bit table".to_string()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::source;

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("embedding: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "embedding: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    // The unpack is gated by this capability in naga 30; wgpu grants it from
    // the adapter's `SHADER_F16_IN_F32` downlevel flag.
    #[test]
    fn the_lookup_shader_validates() {
        validate(
            &source(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
    }

    #[test]
    fn the_lookup_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(
            &src,
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::IMMEDIATES,
        );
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
