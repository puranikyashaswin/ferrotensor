//! The fused AdamW step: gradient scaling, both moments and the weight in one
//! dispatch per parameter tensor (`shaders/adamw_fused_step.wgsl`).

use std::cell::Cell;

use super::training::bias_correction_reciprocals;
use super::{groups64, uniform, ComputeEngine};
use crate::{AdamParams, DType, UnifiedTensor, WgpuContext};

/// The WGSL uniform of the fused kernel.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct FusedParams {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    grad_scale: f32,
    start: u32,
    end: u32,
    /// `1 - beta1` and `1 - beta2`, for the reason the shader gives.
    one_minus_beta1: f32,
    one_minus_beta2: f32,
}

/// An open [`with_fused_adamw`] scope.
#[derive(Clone, Copy)]
struct Scope {
    grad_scale: f32,
    updates: usize,
}

thread_local! {
    static SCOPE: Cell<Option<Scope>> = const { Cell::new(None) };
}

/// Puts the outer scope back when dropped, also when the closure panics.
struct Restore(Option<Scope>);

impl Drop for Restore {
    fn drop(&mut self) {
        SCOPE.set(self.0);
    }
}

/// Runs `f` with every AdamW update this thread issues inside it
/// ([`ComputeEngine::adamw_update`] and
/// [`ComputeEngine::adamw_update_range`]) done by the fused kernel, which
/// multiplies the gradient by `grad_scale` as it reads it.
///
/// Returns what `f` returned and the number of updates the kernel took, so a
/// caller can tell whether an optimizer sends all of them through it.
pub fn with_fused_adamw<R>(grad_scale: f32, f: impl FnOnce() -> R) -> (R, usize) {
    let _restore = Restore(SCOPE.replace(Some(Scope {
        grad_scale,
        updates: 0,
    })));
    let result = f();
    let updates = SCOPE.get().map_or(0, |scope| scope.updates);
    (result, updates)
}

/// Counts one update for the open scope and returns its gradient scale, or
/// `None` outside a scope.
pub(super) fn claim_update() -> Option<f32> {
    let mut scope = SCOPE.get()?;
    scope.updates += 1;
    SCOPE.set(Some(scope));
    Some(scope.grad_scale)
}

impl ComputeEngine {
    /// One AdamW step of `weight` in one dispatch: the gradient is multiplied
    /// by `grad_scale` as it is read, then `weight`, `m` and `v` are updated in
    /// place as [`adamw_update`](Self::adamw_update) updates them. No
    /// temporary buffer is made and `grad` is not written.
    ///
    /// # Errors
    /// When a tensor is not f32, the four differ in element count, or the
    /// count does not fit the kernel's 32-bit index. Nothing is dispatched
    /// then.
    #[expect(
        clippy::too_many_arguments,
        reason = "the four buffers, the settings and the gradient scale of one kernel"
    )]
    pub fn adamw_fused_step(
        &self,
        ctx: &WgpuContext,
        weight: &UnifiedTensor,
        grad: &UnifiedTensor,
        m: &UnifiedTensor,
        v: &UnifiedTensor,
        params: &AdamParams,
        grad_scale: f32,
    ) -> Result<(), String> {
        let len: usize = weight.shape.iter().product();
        for (name, tensor) in [("weight", weight), ("grad", grad), ("m", m), ("v", v)] {
            if tensor.dtype != DType::FP32 {
                return Err(format!(
                    "the fused AdamW step needs f32 tensors, {name} is {:?}",
                    tensor.dtype
                ));
            }
            let elements: usize = tensor.shape.iter().product();
            if elements != len {
                return Err(format!(
                    "the fused AdamW step needs tensors of one size: {name} has {elements} \
                     elements, weight has {len}"
                ));
            }
        }
        let end = u32::try_from(len).map_err(|_| {
            format!("{len} elements do not fit the 32-bit index of the fused AdamW kernel")
        })?;
        self.dispatch_adamw_fused(ctx, [weight, grad, m, v], params, grad_scale, (0, end), len);
        Ok(())
    }

    /// Runs the fused kernel on the elements from `bounds.0` up to `bounds.1`
    /// or the end of the weight, with a grid for `elements` threads.
    pub(super) fn dispatch_adamw_fused(
        &self,
        ctx: &WgpuContext,
        [weight, grad, m, v]: [&UnifiedTensor; 4],
        params: &AdamParams,
        grad_scale: f32,
        bounds: (u32, u32),
        elements: usize,
    ) {
        let (inv_bc1, inv_bc2) = bias_correction_reciprocals(params.beta1, params.beta2, params.t);
        // The kernel binds whole pooled buffers, so `end` is what stops it at
        // the last element of the weight.
        let len = u32::try_from(weight.shape.iter().product::<usize>()).unwrap_or(u32::MAX);
        let kernel_params = FusedParams {
            lr: params.lr,
            beta1: params.beta1,
            beta2: params.beta2,
            eps: params.eps,
            weight_decay: params.weight_decay,
            inv_bc1,
            inv_bc2,
            grad_scale,
            start: bounds.0,
            end: bounds.1.min(len),
            one_minus_beta1: 1.0 - params.beta1,
            one_minus_beta2: 1.0 - params.beta2,
        };
        let params_buf = uniform(ctx, bytemuck::bytes_of(&kernel_params));
        self.run(
            ctx,
            &self.adamw_fused,
            &[
                (0, weight.buffer()),
                (1, grad.buffer()),
                (3, m.buffer()),
                (4, v.buffer()),
                (5, &params_buf),
            ],
            groups64(elements),
        );
    }
}
