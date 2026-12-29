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
        if ids.dtype != DType::FP32 {
            return Err(format!(
                "the lookup ids must be 32-bit u32 storage (DType::FP32), got {:?}",
                ids.dtype
            ));
        }
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"));
        let check_output_and_ids = |elements: usize, hidden: usize, ids_len: usize| {
            if hidden == 0 {
                return Ok(());
            }
            if !elements.is_multiple_of(hidden) {
                return Err(format!(
                    "embedding output has {elements} elements, not a multiple of hidden {hidden}"
                ));
            }
            let rows = elements / hidden;
            if ids_len < rows {
                return Err(format!(
                    "embedding lookup needs at least {rows} ids, got {ids_len}"
                ));
            }
            Ok(())
        };
        let ids_len = super::delta_rows::checked_product("embedding ids", &ids.shape)?;
        let elements = super::delta_rows::checked_product("embedding output", &out.shape)?;
        if table.shape.len() != 2 {
            return Err(format!(
                "embedding table must be 2-D, got {:?} {:?}",
                table.dtype, table.shape
            ));
        }
        if table.dtype == DType::FP32 {
            let hidden = table.shape[1];
            check_output_and_ids(elements, hidden, ids_len)?;
            ctx.check_storage_buffer(table.buffer(), "embedding table")?;
            ctx.check_storage_buffer(ids.buffer(), "embedding ids")?;
            ctx.check_storage_buffer(out.buffer(), "embedding output")?;
            self.embedding_gather(ctx, table, ids, out);
            return Ok(());
        }
        if table.dtype == DType::Q8 {
            return Err("the lookup does not read an 8-bit table".to_string());
        }
        let kernels = self
            .embedding_half_kernel(ctx)
            .ok_or_else(|| "this device cannot build the packed lookup kernel".to_string())?;
        let (kernel, vocab, hidden, extra_a, extra_b) = match table.dtype {
            DType::FP16 => {
                let (vocab, hidden) = (table.shape[0], table.shape[1]);
                let total = vocab
                    .checked_mul(hidden)
                    .ok_or_else(|| "f16 embedding table size overflows".to_string())?;
                to_u32(total)?;
                (&kernels.gather_f16, vocab, hidden, 0u32, 0u32)
            }
            DType::Q4 => {
                let g = table
                    .q4_group()
                    .ok_or_else(|| "a 4-bit embedding table lacks its group size".to_string())?
                    .size();
                let (hidden, vocab) = (table.shape[0], table.shape[1]);
                let total = hidden
                    .checked_mul(vocab)
                    .ok_or_else(|| "4-bit embedding table size overflows".to_string())?;
                to_u32(total)?;
                let nib_words = total
                    .div_ceil(g)
                    .checked_mul(g / 8)
                    .ok_or_else(|| "4-bit embedding code word count overflows".to_string())?;
                (
                    &kernels.gather_q4,
                    vocab,
                    hidden,
                    g.trailing_zeros(),
                    to_u32(nib_words)?,
                )
            }
            _ => unreachable!(),
        };
        if elements == 0 || hidden == 0 {
            return Ok(());
        }
        check_output_and_ids(elements, hidden, ids_len)?;
        ctx.check_storage_buffer(table.buffer(), "embedding table")?;
        ctx.check_storage_buffer(ids.buffer(), "embedding ids")?;
        ctx.check_storage_buffer(out.buffer(), "embedding output")?;
        let words = [
            [to_u32(hidden)?, to_u32(vocab)?, to_u32(elements)?, extra_a],
            [extra_b, 0, 0, 0],
        ];
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        self.run(
            ctx,
            kernel,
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
