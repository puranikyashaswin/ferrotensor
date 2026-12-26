//! The norm pass of a Muon step: a matrix divided by its Frobenius norm on the
//! GPU, so that the step needs no readback (see muon.wgsl).

use super::{groups64, immediate_params, uniform, ComputeEngine, Kernel, SUM_SQUARES_CHUNK};
use crate::{DType, UnifiedTensor, WgpuContext};

/// The WGSL of the norm pass, a module of its own.
fn source() -> String {
    include_str!("../shaders/muon.wgsl").to_string()
}

/// The kernels that divide a matrix by its Frobenius norm without reading
/// anything back.
// The module is compiled apart from the engine's, so a device that refuses it
// costs Muon and nothing else.
pub struct MuonKernels {
    inverse_norm: Kernel,
    scale_by: Kernel,
}

impl MuonKernels {
    /// Compiles the kernels for `engine` on `ctx`.
    ///
    /// # Errors
    ///
    /// When the device refuses the shader.
    pub fn new(engine: &ComputeEngine, ctx: &WgpuContext) -> Result<Self, String> {
        let mut src = source();
        if engine.immediates {
            src = immediate_params(&src);
        }
        let module = ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "muon", src))?;
        ctx.catch_errors(|| Self {
            inverse_norm: Kernel::new(ctx, &module, "muon_inverse_norm"),
            scale_by: Kernel::new(ctx, &module, "muon_scale_by"),
        })
    }

    /// Records `x /= ||x||_F + eps` for the f32 tensor `x`. A matrix of zeros
    /// stays zero.
    ///
    /// # Errors
    ///
    /// When `x` is not f32 or has more than `u32::MAX` elements.
    pub fn normalize(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        eps: f32,
    ) -> Result<(), String> {
        if x.dtype != DType::FP32 {
            return Err(format!("Muon normalises f32 matrices, not {:?}", x.dtype));
        }
        let elements = x.shape.iter().product::<usize>();
        let count = u32::try_from(elements)
            .map_err(|_| format!("{elements} elements do not fit in a u32"))?;
        if elements == 0 {
            return Ok(());
        }
        let sums = UnifiedTensor::empty(ctx, &[elements.div_ceil(SUM_SQUARES_CHUNK)]);
        let chunks = engine.sum_squares_partial(ctx, x, &sums, 0) as u32;
        let inverse = UnifiedTensor::empty(ctx, &[1]);
        let params = uniform(ctx, bytemuck::cast_slice(&[chunks, eps.to_bits(), 0, 0]));
        engine.run(
            ctx,
            &self.inverse_norm,
            &[(0, sums.buffer()), (1, inverse.buffer()), (2, &params)],
            (1, 1, 1),
        );
        let params = uniform(ctx, bytemuck::cast_slice(&[count, 0u32, 0, 0]));
        engine.run(
            ctx,
            &self.scale_by,
            &[(0, inverse.buffer()), (1, x.buffer()), (2, &params)],
            groups64(elements),
        );
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{immediate_params, source};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) -> naga::Module {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("muon: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!("muon: WGSL validation error:\n{}", e.emit_to_string(src));
        }
        module
    }

    #[test]
    fn the_norm_shader_validates() {
        validate(&source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_norm_shader_validates_with_immediates() {
        let src = immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        let module = validate(&src, naga::valid::Capabilities::IMMEDIATES);
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            super::super::IMMEDIATE_BYTES
        );
    }
}
