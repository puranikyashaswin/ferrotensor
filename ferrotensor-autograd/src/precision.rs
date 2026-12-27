//! The dtype of activations on the tape, and what watches them.
//!
//! An op's output is f16 when one of its activation inputs is f16, and f32
//! otherwise; a gradient is stored in the dtype of the tensor it belongs to.
//! Parameters stay f32: one that meets an f16 activation in a general op
//! passes through [`Tensor::cast`], whose backward casts the gradient back.
//! An op with no 16-bit kernel casts its inputs to f32 and returns f32.

use crate::{AutogradNode, Tensor};
use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

/// The dtype of activations and gradients that go with `data`: f16 for f16,
/// f32 for everything else (4-bit and 8-bit store weights only).
pub(crate) fn activation_dtype(data: &UnifiedTensor) -> DType {
    if data.dtype == DType::FP16 {
        DType::FP16
    } else {
        DType::FP32
    }
}

/// An uninitialized buffer of `shape` for values that go with `like`.
pub(crate) fn empty_like(
    ctx: &WgpuContext,
    shape: &[usize],
    like: &UnifiedTensor,
) -> UnifiedTensor {
    UnifiedTensor::empty_with_dtype(ctx, shape, activation_dtype(like))
}

/// [`empty_like`], filled with zeros.
pub(crate) fn zeros_like(
    ctx: &WgpuContext,
    shape: &[usize],
    like: &UnifiedTensor,
) -> UnifiedTensor {
    match activation_dtype(like) {
        DType::FP16 => UnifiedTensor::zeros_f16(ctx, shape),
        _ => UnifiedTensor::zeros(ctx, shape),
    }
}

/// `data` stored as `dtype` (f32 or f16): `data` itself when it already is,
/// else a cast into a new buffer.
#[expect(
    clippy::expect_used,
    reason = "a cast between f32 and f16 fails only without SHADER_F16, where no f16 tensor is made"
)]
pub(crate) fn as_dtype(
    engine: &ComputeEngine,
    ctx: &WgpuContext,
    data: &UnifiedTensor,
    dtype: DType,
) -> UnifiedTensor {
    if data.dtype == dtype {
        return data.clone();
    }
    let out = UnifiedTensor::empty_with_dtype(ctx, &data.shape, dtype);
    match dtype {
        DType::FP16 => engine.cast_to_f16(ctx, data, &out),
        _ => engine.cast_to_f32(ctx, data, &out),
    }
    .expect("cast between f32 and f16");
    out
}

/// `a` and `b` stored alike, for an op that reads both as activations: when
/// either is f16, the other is cast to f16.
pub(crate) fn unify(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> (Tensor, Tensor) {
    if a.data.dtype == DType::FP16 || b.data.dtype == DType::FP16 {
        (
            Tensor::cast(a, DType::FP16, engine),
            Tensor::cast(b, DType::FP16, engine),
        )
    } else {
        (a.clone(), b.clone())
    }
}

/// `x` in f32 for an op with no 16-bit kernel: an f16 activation is cast,
/// anything else is returned as it is.
pub(crate) fn fallback_f32(x: &Tensor, engine: &ComputeEngine) -> Tensor {
    if x.data.dtype == DType::FP16 {
        Tensor::cast(x, DType::FP32, engine)
    } else {
        x.clone()
    }
}

/// Backward node of [`Tensor::cast`].
pub struct CastNode {
    /// The tensor before the cast; holds no values.
    pub input: Tensor,
}

impl AutogradNode for CastNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    /// The gradient in the dtype of the input.
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let dtype = activation_dtype(&self.input.data);
        vec![as_dtype(engine, &self.input.ctx, grad, dtype)]
    }
}

impl Tensor {
    /// `input`'s values stored as `dtype`, f32 or f16: the boundary between
    /// f32 parameters and f16 activations. A value outside the f16 range is
    /// stored as infinity. The gradient is cast back to the input's dtype. A
    /// tensor already stored as `dtype` is returned as it is, and the cast of
    /// one that needs no gradient records no node, so it does not keep its
    /// input alive.
    ///
    /// # Panics
    ///
    /// If `dtype` or the input's is 4-bit or 8-bit, or on a device without
    /// `SHADER_F16` when the two differ.
    pub fn cast(input: &Tensor, dtype: DType, engine: &ComputeEngine) -> Tensor {
        if input.data.dtype == dtype {
            return input.clone();
        }
        let out = as_dtype(engine, &input.ctx, &input.data, dtype);
        let node = CastNode {
            input: input.without_values(),
        };
        if !input.requires_grad && crate::grad_enabled() {
            report(&node, &out, false);
            return Tensor::frozen(input.ctx.clone(), out);
        }
        Tensor::with_creator(input.ctx.clone(), out, Arc::new(node))
    }
}

/// One value the tape wrote, as [`watch_stores`] reports it.
pub struct Stored<'a> {
    /// The node of the op, such as `MatMulNode`.
    pub op: &'static str,
    /// The inputs of the op.
    pub inputs: &'a [Tensor],
    /// The output of the op in forward; in backward, the gradient of that
    /// output.
    pub values: &'a UnifiedTensor,
    /// Whether `values` is a gradient.
    pub gradient: bool,
}

type Watcher = Rc<RefCell<dyn FnMut(Stored<'_>)>>;

thread_local! {
    static WATCHER: RefCell<Option<Watcher>> = const { RefCell::new(None) };
}

/// Run `f` with every value the tape writes on this thread reported to
/// `seen`: each op's output in forward, and in backward each op output's
/// gradient as it is propagated. Meant for diagnostics, such as naming the
/// op whose values left the f16 range.
///
/// Calls nest, and the previous watcher is restored when `f` returns or
/// panics. Ops that `seen` itself runs are not reported.
pub fn watch_stores<R>(seen: impl FnMut(Stored<'_>) + 'static, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Watcher>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            WATCHER.with(|watcher| *watcher.borrow_mut() = previous);
        }
    }
    let watcher: Watcher = Rc::new(RefCell::new(seen));
    let _restore = Restore(WATCHER.with(|slot| slot.replace(Some(watcher))));
    f()
}

/// Tells the watcher, if there is one, that `creator`'s op wrote `values`.
pub(crate) fn report(creator: &dyn AutogradNode, values: &UnifiedTensor, gradient: bool) {
    let Some(watcher) = WATCHER.with(|watcher| watcher.borrow().clone()) else {
        return;
    };
    let Ok(mut seen) = watcher.try_borrow_mut() else {
        return;
    };
    let name = creator.op_name();
    let inputs = creator.inputs();
    seen(Stored {
        op: name.rsplit("::").next().unwrap_or(name),
        inputs: &inputs,
        values,
        gradient,
    });
}
