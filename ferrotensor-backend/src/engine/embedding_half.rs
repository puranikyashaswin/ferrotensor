//! The embedding lookup from an f16 table (see embedding_half.wgsl), and the
//! check that a table of a given type can be gathered on the GPU.

use super::{groups64, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};

/// The WGSL of the f16 lookup, which is a module of its own.
pub(super) fn source() -> String {
    include_str!("../shaders/embedding_half.wgsl").to_string()
}

/// The f16 lookup kernel of one engine.
pub(super) struct EmbeddingHalfKernel {
    gather: Kernel,
}

impl EmbeddingHalfKernel {
    /// Compiles the kernel, or returns why the device refused it.
    // Like the f16 cache kernels, the module is its own: a shader error costs
    // this route and not the engine. `catch_errors` opens the scopes for both
    // a validation and an internal (translation) error.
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
            gather: Kernel::new(ctx, &module, "embedding_gather_f16"),
        })
    }
}

impl ComputeEngine {
    /// The f16 lookup kernel, compiled on the first call, or `None` when this
    /// device cannot build it.
    fn embedding_half_kernel(&self, ctx: &WgpuContext) -> Option<&EmbeddingHalfKernel> {
        self.embedding_half
            .get_or_init(
                || match EmbeddingHalfKernel::compile(ctx, self.immediates) {
                    Ok(kernel) => Some(kernel),
                    Err(e) => {
                        log::warn!("the f16 embedding lookup is off, the host looks rows up: {e}");
                        None
                    }
                },
            )
            .as_ref()
    }

    /// Whether [`embedding_gather_table`](Self::embedding_gather_table) can
    /// read a table stored as `dtype` on this device. Compiles the f16
    /// kernel on the first call that asks about it.
    pub fn embedding_gather_ready(&self, ctx: &WgpuContext, dtype: DType) -> bool {
        match dtype {
            DType::FP32 => true,
            DType::FP16 => self.embedding_half_kernel(ctx).is_some(),
            DType::Q4 | DType::Q8 => false,
        }
    }

    /// [`embedding_gather`](Self::embedding_gather) for a table that is f32
    /// or f16: writes into `out` (`[n, hidden]`, f32) the rows of `table`
    /// (`[vocab, hidden]`) named by `ids`, `n` ids stored as `u32`s. An f16
    /// row is widened exactly. An id outside the table gives a row of zeros.
    ///
    /// # Errors
    ///
    /// Returns an error when `table` is neither f32 nor f16, when `out` is not
    /// f32, when a size does not fit in a `u32`, and when this device cannot
    /// build the f16 kernel.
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
        match table.dtype {
            DType::FP32 => {
                self.embedding_gather(ctx, table, ids, out);
                Ok(())
            }
            DType::FP16 => {
                let kernel = self
                    .embedding_half_kernel(ctx)
                    .ok_or_else(|| "this device cannot build the f16 lookup kernel".to_string())?;
                let (vocab, hidden) = (table.shape[0], table.shape[1]);
                let elements = out.shape.iter().product::<usize>();
                if elements == 0 || hidden == 0 {
                    return Ok(());
                }
                let to_u32 =
                    |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"));
                let _ = vocab
                    .checked_mul(hidden)
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| format!("{vocab} * {hidden} does not fit in a u32"))?;
                let params = uniform(
                    ctx,
                    bytemuck::cast_slice(&[to_u32(hidden)?, to_u32(vocab)?, to_u32(elements)?, 0]),
                );
                self.run(
                    ctx,
                    &kernel.gather,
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
            DType::Q4 | DType::Q8 => {
                Err("the lookup does not read a 4-bit or 8-bit table".to_string())
            }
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
