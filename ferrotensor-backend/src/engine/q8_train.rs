//! The 8-bit training copy of a weight: [`Q8Train`] redraws it from the f32
//! master by stochastic rounding (q8_train.wgsl) and multiplies with it
//! (matmul_q8_train.wgsl). A fused AdamW update (adamw_q8_train.wgsl) draws
//! the next copy as it writes the master. The copy is a [`DType::Q8`] tensor
//! in the format of [`crate::q8`], so the kernels that read frozen 8-bit
//! weights read it too.

use super::coop::LoaderKind;
use super::training::bias_correction_reciprocals;
use super::{immediate_params, uniform, AdamParams, ComputeEngine, Epilogue, Kernel};
use crate::q8::{self, Q8Error};
use crate::{DType, UnifiedTensor, WgpuContext};

const ADAM: &str = concat!(
    include_str!("../shaders/q8_train.wgsl"),
    include_str!("../shaders/adamw_q8_train.wgsl")
);

/// Which way round the f32 master of a weight of logical shape `[k, n]`
/// (`k` inputs, `n` outputs) is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q8Order {
    /// `[k, n]`, as [`ComputeEngine::matmul`] reads it: a linear layer's
    /// weight.
    InputsFirst,
    /// `[n, k]`, as [`ComputeEngine::matmul_bt`] reads it: a tied head.
    OutputsFirst,
}

impl Q8Order {
    fn master_shape(self, k: usize, n: usize) -> [usize; 2] {
        match self {
            Self::InputsFirst => [k, n],
            Self::OutputsFirst => [n, k],
        }
    }
}

/// One draw of the rounding noise: the same master and the same noise give the
/// same codes on every device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Q8Noise {
    /// The run's seed.
    pub seed: u64,
    /// The optimiser step.
    pub step: u32,
    /// The weight's id, so that no two weights share their noise.
    pub stream: u32,
}

/// The kernels of the 8-bit training copy.
///
/// A training step keeps the f32 master for the optimiser, redraws the copy
/// after each update ([`quantize`](Self::quantize)), computes the forward and
/// the input gradient from the copy ([`matmul`](Self::matmul),
/// [`input_grad`](Self::input_grad)) and passes the weight gradient straight
/// through to the master ([`weight_grad`](Self::weight_grad)). A training
/// scope asks for these through [`train_product`](Self::train_product) and
/// [`train_weight_grad`](Self::train_weight_grad), which may run on the
/// cooperative matrices of the run's mixed precision, and
/// [`try_adamw`](Self::try_adamw) folds the redraw into the update.
pub struct Q8Train {
    quantize: Kernel,
    dequantize: Kernel,
    forward: Kernel,
    input_grad: Kernel,
    adam: Option<Kernel>,
}

impl Q8Train {
    /// Compiles the portable kernels, which need neither f16 nor cooperative
    /// matrices. The fused update is left out, with a warning, on a device
    /// that refuses it or has fewer than five storage buffers per stage.
    ///
    /// # Errors
    ///
    /// The device's message when it refuses a required shader or pipeline.
    pub fn new(ctx: &WgpuContext, engine: &ComputeEngine) -> Result<Self, String> {
        let immediates = engine.uses_immediates();
        let [quantize, dequantize] = compile(
            ctx,
            immediates,
            "q8_train",
            include_str!("../shaders/q8_train.wgsl"),
            ["q8t_quantize", "q8t_dequantize"],
        )?;
        let [forward, input_grad] = compile(
            ctx,
            immediates,
            "matmul_q8_train",
            include_str!("../shaders/matmul_q8_train.wgsl"),
            ["mqt_forward", "mqt_input_grad"],
        )?;
        let adam = (ctx.device.limits().max_storage_buffers_per_shader_stage >= 5)
            .then(|| optional(ctx, immediates, ADAM, ["q8t_adamw"]))
            .flatten()
            .map(|[kernel]| kernel);
        Ok(Self {
            adam,
            quantize,
            dequantize,
            forward,
            input_grad,
        })
    }

    /// Update `[master, gradient (read only), first moment, second moment, copy]`
    /// in one dispatch, folding the gradient multiplier into the read.
    /// False means no writes: the caller must use ordinary AdamW and redraw.
    pub fn try_adamw(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        [master, grad, m, v, copy]: [&UnifiedTensor; 5],
        order: Q8Order,
        noise: Q8Noise,
        (p, factor): (&AdamParams, f32),
    ) -> bool {
        let (Some(kernel), Ok((k, n))) = (&self.adam, copy_shape(copy)) else {
            return false;
        };
        let (Ok(cols), Ok(blocks)) = (workgroups(n, 32), workgroups(k, 32)) else {
            return false;
        };
        if [master, grad, m, v]
            .iter()
            .any(|t| t.dtype != DType::FP32 || t.shape != order.master_shape(k, n))
        {
            return false;
        }
        let (bc1, bc2) = bias_correction_reciprocals(p.beta1, p.beta2, p.t);
        let words = [
            k as u32,
            n as u32,
            u32::from(order == Q8Order::OutputsFirst),
            0,
            noise.seed as u32,
            (noise.seed >> 32) as u32,
            noise.step,
            noise.stream,
            p.lr.to_bits(),
            p.beta1.to_bits(),
            p.beta2.to_bits(),
            p.eps.to_bits(),
            p.weight_decay.to_bits(),
            bc1.to_bits(),
            bc2.to_bits(),
            factor.to_bits(),
        ];
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        engine.run(
            ctx,
            kernel,
            &[
                (0, master.buffer()),
                (1, grad.buffer()),
                (2, m.buffer()),
                (3, v.buffer()),
                (4, copy.buffer()),
                (5, &params),
            ],
            (cols, blocks, 1),
        );
        true
    }

    /// Training forward or input gradient (transposed weight). Only callers
    /// with loss scaling may opt into f16 cooperative staging.
    ///
    /// # Errors
    /// As for the corresponding exact product.
    pub fn train_product(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        [a, copy, out]: [&UnifiedTensor; 3],
        transpose: bool,
        scaled: bool,
        ep: Epilogue,
    ) -> Result<(), String> {
        let (k, n) = copy_shape(copy)?;
        let (k, n) = if transpose { (n, k) } else { (k, n) };
        let m = rows("input", a, k)?;
        expect_f32("out", out, [m, n])?;
        let dims = (m as u32, k as u32, n as u32);
        // Use the mixed training shape policy independently of the frozen
        // quantized weight opt-in. matmul_coop picks its loader from copy.dtype.
        if scaled
            && engine.coop_routes(DType::FP16, dims)
            && engine.matmul_coop(
                ctx,
                (transpose, LoaderKind::Plain),
                dims,
                [a, copy, out],
                ep,
            )
        {
            return Ok(());
        }
        if transpose {
            // Each reduction term has a different weight scale.
            return self.input_grad(ctx, engine, a, copy, out, ep);
        }
        self.matmul(ctx, engine, a, copy, out, ep)
    }

    /// Straight-through training gradient. Inputs are the original f32
    /// operands; no gradient is propagated through the rounding function.
    ///
    /// # Errors
    /// As for the exact weight gradient.
    pub fn train_weight_grad(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        [a, grad, out]: [&UnifiedTensor; 3],
        order: Q8Order,
        scaled: bool,
        ep: Epilogue,
    ) -> Result<(), String> {
        let (x, dy) = match order {
            Q8Order::InputsFirst => (a, grad),
            Q8Order::OutputsFirst => (grad, a),
        };
        let (&[k, m], &[_, n]) = (x.shape.as_slice(), dy.shape.as_slice()) else {
            return Err("weight gradient needs two matrices".into());
        };
        expect_f32("left", x, [k, m])?;
        expect_f32("right", dy, [k, n])?;
        expect_f32("out", out, [m, n])?;
        if scaled && engine.coop_weight_gradient_active() {
            engine.matmul_at_mixed_into(ctx, x, dy, out, ep);
        } else {
            engine.matmul_at_into(ctx, x, dy, out, ep);
        }
        Ok(())
    }

    /// A zeroed [`DType::Q8`] tensor of logical shape `[k, n]`: the copy that
    /// [`quantize`](Self::quantize) fills, once per weight.
    ///
    /// # Errors
    ///
    /// As [`UnifiedTensor::from_q8_words`].
    pub fn empty_copy(ctx: &WgpuContext, k: usize, n: usize) -> Result<UnifiedTensor, Q8Error> {
        UnifiedTensor::from_q8_words(ctx, &vec![0; q8::packed_words(k, n)], [k, n])
    }

    /// Redraws `copy`, a `[k, n]` tensor from [`empty_copy`](Self::empty_copy),
    /// from the f32 `master` stored as `order` says, by stochastic rounding
    /// with `noise`.
    ///
    /// # Errors
    ///
    /// When a dtype or shape does not fit; nothing is dispatched then.
    pub fn quantize(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        master: &UnifiedTensor,
        copy: &UnifiedTensor,
        order: Q8Order,
        noise: Q8Noise,
    ) -> Result<(), String> {
        self.dispatch_quantize(ctx, engine, master, copy, order, Some(noise))
    }

    /// [`quantize`](Self::quantize) rounding to nearest, ties away from zero:
    /// the same scales, and codes that the master alone fixes.
    ///
    /// # Errors
    ///
    /// As [`quantize`](Self::quantize).
    pub fn quantize_nearest(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        master: &UnifiedTensor,
        copy: &UnifiedTensor,
        order: Q8Order,
    ) -> Result<(), String> {
        self.dispatch_quantize(ctx, engine, master, copy, order, None)
    }

    /// Without `noise` the codes are rounded to nearest.
    fn dispatch_quantize(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        master: &UnifiedTensor,
        copy: &UnifiedTensor,
        order: Q8Order,
        noise: Option<Q8Noise>,
    ) -> Result<(), String> {
        let (k, n) = copy_shape(copy)?;
        expect_f32("master", master, order.master_shape(k, n))?;
        let groups = (workgroups(n, 64)?, workgroups(k, 32)?, 1);
        let nearest = u32::from(noise.is_none());
        let (seed, step, stream) = noise.map_or((0, 0, 0), |x| (x.seed, x.step, x.stream));
        let params = [
            k as u32,
            n as u32,
            u32::from(order == Q8Order::OutputsFirst),
            nearest,
            seed as u32,
            (seed >> 32) as u32,
            step,
            stream,
        ];
        let params = uniform(ctx, bytemuck::cast_slice(&params));
        engine.run(
            ctx,
            &self.quantize,
            &[(0, master.buffer()), (1, copy.buffer()), (2, &params)],
            groups,
        );
        Ok(())
    }

    /// Writes the copy's weights, code times scale (exact in f32), to `out`,
    /// stored as `order` says.
    ///
    /// # Errors
    ///
    /// As [`quantize`](Self::quantize).
    pub fn dequantize(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        copy: &UnifiedTensor,
        out: &UnifiedTensor,
        order: Q8Order,
    ) -> Result<(), String> {
        let (k, n) = copy_shape(copy)?;
        expect_f32("out", out, order.master_shape(k, n))?;
        let groups = (workgroups(n, 64)?, workgroups(k, 32)?, 1);
        let n_major = u32::from(order == Q8Order::OutputsFirst);
        let params = [k as u32, n as u32, n_major, 0, 0, 0, 0, 0];
        let params = uniform(ctx, bytemuck::cast_slice(&params));
        engine.run(
            ctx,
            &self.dequantize,
            &[(2, &params), (3, copy.buffer()), (4, out.buffer())],
            groups,
        );
        Ok(())
    }

    /// `out[m, n] = alpha * a[m, k] @ W + beta * out`, with `W` the `[k, n]`
    /// copy and f32 sums (`ep` holds alpha and beta).
    ///
    /// # Errors
    ///
    /// When a dtype or shape does not fit; nothing is dispatched then.
    pub fn matmul(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        a: &UnifiedTensor,
        copy: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) -> Result<(), String> {
        let (k, n) = copy_shape(copy)?;
        let m = rows("a", a, k)?;
        expect_f32("out", out, [m, n])?;
        let groups = (workgroups(n, 64)?, workgroups(m, 64)?, 1);
        let params = product_params([m, k, n], ep);
        let params = uniform(ctx, bytemuck::cast_slice(&params));
        engine.run(
            ctx,
            &self.forward,
            &[
                (0, a.buffer()),
                (1, copy.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            groups,
        );
        Ok(())
    }

    /// The input gradient of [`matmul`](Self::matmul):
    /// `out[m, k] = alpha * grad[m, n] @ W^T + beta * out`.
    ///
    /// # Errors
    ///
    /// As [`matmul`](Self::matmul).
    pub fn input_grad(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        grad: &UnifiedTensor,
        copy: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) -> Result<(), String> {
        let (k, n) = copy_shape(copy)?;
        let m = rows("grad", grad, n)?;
        expect_f32("out", out, [m, k])?;
        let groups = (workgroups(k, 64)?, workgroups(m, 64)?, 1);
        let params = product_params([m, k, n], ep);
        let params = uniform(ctx, bytemuck::cast_slice(&params));
        engine.run(
            ctx,
            &self.input_grad,
            &[
                (0, grad.buffer()),
                (1, copy.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            groups,
        );
        Ok(())
    }

    /// The weight gradient of [`matmul`](Self::matmul), passed straight
    /// through to the f32 master: `out = alpha * a[m, k]^T @ grad[m, n] + beta
    /// * out`, stored as `order` says. It reads no weight, so it is the f32
    /// kernel of [`ComputeEngine::matmul_at_into`].
    ///
    /// # Errors
    ///
    /// When a dtype or shape does not fit; nothing is dispatched then.
    #[expect(
        clippy::too_many_arguments,
        reason = "one product: its context, operands, layout and epilogue"
    )]
    pub fn weight_grad(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        a: &UnifiedTensor,
        grad: &UnifiedTensor,
        out: &UnifiedTensor,
        order: Q8Order,
        ep: Epilogue,
    ) -> Result<(), String> {
        let &[m, k] = a.shape.as_slice() else {
            return Err(format!("a is {:?}, not [m, k]", a.shape));
        };
        let &[_, n] = grad.shape.as_slice() else {
            return Err(format!("grad is {:?}, not [m, n]", grad.shape));
        };
        expect_f32("a", a, [m, k])?;
        expect_f32("grad", grad, [m, n])?;
        expect_f32("out", out, order.master_shape(k, n))?;
        match order {
            Q8Order::InputsFirst => engine.matmul_at_into(ctx, a, grad, out, ep),
            Q8Order::OutputsFirst => engine.matmul_at_into(ctx, grad, a, out, ep),
        }
        Ok(())
    }
}

fn optional<const N: usize>(
    ctx: &WgpuContext,
    immediates: bool,
    src: &str,
    entries: [&'static str; N],
) -> Option<[Kernel; N]> {
    compile(ctx, immediates, entries[0], src, entries)
        .inspect_err(|e| log::warn!("{} unavailable: {e}", entries[0]))
        .ok()
}

/// The entry points of `src`, or why the device refused them.
fn compile<const N: usize>(
    ctx: &WgpuContext,
    immediates: bool,
    label: &str,
    src: &str,
    entries: [&'static str; N],
) -> Result<[Kernel; N], String> {
    let src = if immediates {
        immediate_params(src)
    } else {
        src.to_string()
    };
    let module = ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, label, src))?;
    ctx.catch_errors(|| entries.map(|entry| Kernel::new(ctx, &module, entry)))
}

/// `[M, K, N, 0]` then `[alpha, beta, 0, 0]`, the params of both products.
fn product_params([m, k, n]: [usize; 3], ep: Epilogue) -> [u32; 8] {
    let (alpha, beta) = (ep.alpha.to_bits(), ep.beta.to_bits());
    [m as u32, k as u32, n as u32, 0, alpha, beta, 0, 0]
}

/// The `(k, n)` of a training copy.
fn copy_shape(copy: &UnifiedTensor) -> Result<(usize, usize), String> {
    match (copy.dtype, copy.shape.as_slice()) {
        (DType::Q8, &[k, n]) if k > 0 && n > 0 => Ok((k, n)),
        _ => Err(format!(
            "the copy is {:?} {:?}, not a non-empty Q8 [k, n]",
            copy.dtype, copy.shape
        )),
    }
}

/// The row count of an f32 `[m, cols]` operand.
fn rows(what: &str, t: &UnifiedTensor, cols: usize) -> Result<usize, String> {
    let m = t.shape.first().copied().unwrap_or(0);
    expect_f32(what, t, [m, cols])?;
    Ok(m)
}

fn expect_f32(what: &str, t: &UnifiedTensor, shape: [usize; 2]) -> Result<(), String> {
    if t.dtype == DType::FP32 && t.shape == shape {
        Ok(())
    } else {
        Err(format!(
            "{what} is {:?} {:?}, not f32 {shape:?}",
            t.dtype, t.shape
        ))
    }
}

/// Workgroups of `per` elements that cover `len`, within one dispatch.
fn workgroups(len: usize, per: usize) -> Result<u32, String> {
    u32::try_from(len.div_ceil(per))
        .ok()
        .filter(|groups| (1..=65535).contains(groups))
        .ok_or_else(|| format!("{len} elements do not fit one dispatch"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic)]

    use super::immediate_params;

    /// Validated with the capabilities of a device without any 16-bit float
    /// feature.
    fn validate(src: &str, what: &str, immediates: bool) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut caps = naga::valid::Capabilities::empty();
        if immediates {
            caps |= naga::valid::Capabilities::IMMEDIATES;
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                crate::engine::IMMEDIATE_BYTES,
                "{what}"
            );
        }
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
        if let Err(e) = validator.validate(&module) {
            panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn the_shaders_validate_without_a_16_bit_float_feature() {
        for (what, src) in [
            ("q8_train", include_str!("../shaders/q8_train.wgsl")),
            ("q8t_adamw", super::ADAM),
            (
                "matmul_q8_train",
                include_str!("../shaders/matmul_q8_train.wgsl"),
            ),
        ] {
            assert!(!src.contains("enable f16"), "{what}");
            validate(src, what, false);
            let immediate = immediate_params(src);
            assert!(!immediate.contains("var<uniform>"), "{what}");
            validate(&immediate, what, true);
        }
    }
}
