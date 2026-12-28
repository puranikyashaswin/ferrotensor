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

/// Elements of each tensor of the exactness probe: many rounding cases, with
/// the last workgroup partly filled.
const PROBE_LEN: usize = 1000;

/// A factor whose products round, so where it is multiplied shows in the bits.
const PROBE_SCALE: f32 = 0.37;

/// Values in [-1, 1) that use the whole mantissa, the same on every run.
fn noise(len: usize, seed: u32) -> Vec<f32> {
    // xorshift32 from an odd state, which never reaches zero.
    let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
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
/// [`ComputeEngine::adamw_update_range`]) taking its gradient multiplied by
/// `grad_scale`, in one dispatch of the fused kernel, which multiplies as it
/// reads. Where that does not give the bits of scaling first
/// ([`ComputeEngine::fused_adamw_is_exact`]), each update scales a copy of
/// the gradient in its own dispatch and runs the standard kernel on the copy.
/// The gradient itself is not written either way.
///
/// Returns what `f` returned and the number of updates the scope took, so a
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

    /// Whether [`adamw_fused_step`](Self::adamw_fused_step) gives, bit for
    /// bit, the weights and moments of
    /// [`gradient_scale`](Self::gradient_scale) then
    /// [`adamw_update`](Self::adamw_update) on this device. The kernel passes
    /// the scaled gradient through workgroup memory for that, and a shader
    /// compiler could still treat the two differently, so the first call
    /// measures it on random tensors and the engine keeps the answer. `false`
    /// also when the measurement cannot be read back, which is logged.
    /// [`with_fused_adamw`] asks before its first update.
    pub fn fused_adamw_is_exact(&self, ctx: &WgpuContext) -> bool {
        *self
            .fused_adamw_exact
            .get_or_init(|| match self.probe_fused_adamw(ctx) {
                Ok(true) => true,
                Ok(false) => {
                    log::warn!(
                        "one fused AdamW dispatch does not give the bits of the standard step \
                         on this device; keeping two dispatches"
                    );
                    false
                }
                Err(e) => {
                    log::warn!("{e}; keeping two dispatches for AdamW with a gradient scale");
                    false
                }
            })
    }

    /// Makes [`fused_adamw_is_exact`](Self::fused_adamw_is_exact) answer
    /// `false` without measuring, so that the tests run the two-dispatch route
    /// on a device that does not need it. No effect once it has answered.
    #[doc(hidden)]
    pub fn keep_two_adamw_dispatches(&self) {
        self.fused_adamw_exact.get_or_init(|| false);
    }

    /// One step of random tensors, fused and as two dispatches, compared.
    fn probe_fused_adamw(&self, ctx: &WgpuContext) -> Result<bool, String> {
        // An open scope would send the two-dispatch side to the fused kernel.
        let _outside = Restore(SCOPE.replace(None));
        let params = AdamParams {
            lr: 1e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.1,
            t: 3.0,
            _pad: [0.0; 2],
        };
        let tensor = |values: &[f32]| UnifiedTensor::new(ctx, values, &[PROBE_LEN]);
        let [weight, grad, m, v] = [1, 2, 3, 4].map(|seed| noise(PROBE_LEN, seed));
        // The second moment is a mean of squares.
        let v: Vec<f32> = v.iter().map(|x| x * x).collect();
        let one = [tensor(&weight), tensor(&m), tensor(&v)];
        let two = [tensor(&weight), tensor(&m), tensor(&v)];
        self.adamw_fused_step(
            ctx,
            &one[0],
            &tensor(&grad),
            &one[1],
            &one[2],
            &params,
            PROBE_SCALE,
        )?;
        let scaled = tensor(&grad);
        self.gradient_scale(ctx, &scaled, PROBE_SCALE);
        self.adamw_update(ctx, &two[0], &scaled, &two[1], &two[2], &params);
        let bits = |tensor: &UnifiedTensor| -> Result<Vec<u32>, String> {
            let values = pollster::block_on(tensor.to_vec(ctx))
                .map_err(|e| format!("reading the fused AdamW probe back: {e}"))?;
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        for (one, two) in one.iter().zip(&two) {
            if bits(one)? != bits(two)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// A copy of `grad` multiplied by `scale`, for the two-dispatch route.
    pub(super) fn scaled_gradient(
        &self,
        ctx: &WgpuContext,
        grad: &UnifiedTensor,
        scale: f32,
    ) -> UnifiedTensor {
        let copy = UnifiedTensor::empty(ctx, &grad.shape);
        self.copy_into_flat(ctx, grad, &copy, 0);
        self.gradient_scale(ctx, &copy, scale);
        copy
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
