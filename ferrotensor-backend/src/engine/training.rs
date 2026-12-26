//! Losses, optimisers and gradient utilities.

use super::act16::{assert_no_f16, no_f16};
use super::{grid, groups64, uniform, ComputeEngine};
use crate::{UnifiedTensor, WgpuContext};

/// Target id that excludes a row from [`ComputeEngine::masked_cross_entropy`].
pub const MASKED_CE_SKIP: u32 = u32::MAX;

/// Elements summed by one workgroup of
/// [`ComputeEngine::sum_squares_partial`].
pub const SUM_SQUARES_CHUNK: usize = 4096;

/// Most elements one flat buffer of a [`FlatLayout`] may hold: 64 MiB of
/// `f32`, under wgpu's default 128 MiB limit on one storage binding.
pub const FLAT_MAX_ELEMS: usize = 1 << 24;

/// A run of `f32` values that [`ComputeEngine::copy_ranges`] copies between
/// two tensors. Places and lengths count values.
#[derive(Clone, Copy)]
pub struct CopyRange<'a> {
    /// Where the values come from.
    pub from: &'a UnifiedTensor,
    /// The first value read.
    pub from_at: usize,
    /// Where they go.
    pub to: &'a UnifiedTensor,
    /// The first value written.
    pub to_at: usize,
    /// How many there are.
    pub values: usize,
}

/// Where each of a list of `f32` tensors starts in one flat buffer.
///
/// Every tensor starts on a [`SUM_SQUARES_CHUNK`] boundary and the gap after
/// it stays zero. A sum of squares over the flat buffer then fills the same
/// chunks, with the same elements in each, as one run per tensor, so its
/// partial sums are bit-equal to theirs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatLayout {
    offsets: Vec<usize>,
    sizes: Vec<usize>,
    total: usize,
}

impl FlatLayout {
    /// The layout of tensors with `sizes` elements, or `None` when the flat
    /// buffer would hold more than [`FLAT_MAX_ELEMS`] elements.
    pub fn new(sizes: &[usize]) -> Option<Self> {
        let mut offsets = Vec::with_capacity(sizes.len());
        let mut end = 0usize;
        for &n in sizes {
            offsets.push(end);
            let padded = n
                .div_ceil(SUM_SQUARES_CHUNK)
                .checked_mul(SUM_SQUARES_CHUNK)?;
            end = end.checked_add(padded)?;
            if end > FLAT_MAX_ELEMS {
                return None;
            }
        }
        Some(Self {
            offsets,
            sizes: sizes.to_vec(),
            total: end,
        })
    }

    /// Element offset of tensor `i`, or 0 when there is no such tensor.
    pub fn offset(&self, i: usize) -> usize {
        self.offsets.get(i).copied().unwrap_or(0)
    }

    /// Elements of each tensor, as given to [`new`](Self::new).
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// Elements of the flat buffer: a multiple of [`SUM_SQUARES_CHUNK`].
    pub fn total(&self) -> usize {
        self.total
    }
}

/// Hyper-parameters for [`ComputeEngine::adamw_update`]; laid out to match
/// the WGSL uniform.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AdamParams {
    /// Learning rate.
    pub lr: f32,
    /// First-moment decay.
    pub beta1: f32,
    /// Second-moment decay.
    pub beta2: f32,
    /// Denominator epsilon.
    pub eps: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    /// 1-based step number, used for bias correction.
    pub t: f32,
    /// Padding to a 16-byte multiple; set to zero.
    // The engine writes the element range of the dispatch over these eight bytes.
    pub _pad: [f32; 2],
}

/// `x` as the 32-bit element index of the AdamW kernel; `what` names the
/// bound in the error.
fn kernel_word(what: &str, x: usize) -> Result<u32, String> {
    u32::try_from(x).map_err(|_| {
        format!("the {what} of the element range, {x}, does not fit the 32-bit index of the AdamW kernel")
    })
}

/// The WGSL uniform of the AdamW kernel: hyper-parameters with host-precomputed
/// bias-correction reciprocals and the element range.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct AdamKernelParams {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    start: u32,
    end: u32,
    _pad: [u32; 3],
}

/// Host-precomputed AdamW bias-correction reciprocals `1 / (1 - beta^t)` in f64.
fn bias_correction_reciprocals(beta1: f32, beta2: f32, t: f32) -> (f32, f32) {
    let step = f64::from(t);
    let inv_bc1 = (1.0 / (1.0 - f64::from(beta1).powf(step))) as f32;
    let inv_bc2 = (1.0 / (1.0 - f64::from(beta2).powf(step))) as f32;
    (inv_bc1, inv_bc2)
}

impl ComputeEngine {
    /// In-place SGD step: `weight -= lr * grad`.
    pub fn sgd_update(
        &self,
        ctx: &WgpuContext,
        weight: &UnifiedTensor,
        grad: &UnifiedTensor,
        lr: f32,
    ) {
        assert_no_f16("sgd_update", [("weight", weight), ("grad", grad)]);
        let lr_buf = uniform(ctx, bytemuck::cast_slice(&[lr]));
        self.run(
            ctx,
            &self.sgd,
            &[(0, weight.buffer()), (1, grad.buffer()), (2, &lr_buf)],
            groups64(weight.shape.iter().product()),
        );
    }

    /// In-place AdamW step, updating `weight` and the moment buffers `m`
    /// and `v`.
    pub fn adamw_update(
        &self,
        ctx: &WgpuContext,
        weight: &UnifiedTensor,
        grad: &UnifiedTensor,
        m: &UnifiedTensor,
        v: &UnifiedTensor,
        params: &AdamParams,
    ) {
        // The kernel stops at the end of the weight buffer, so the whole
        // tensor needs no element count in its 32-bit range.
        self.adamw_dispatch(
            ctx,
            [weight, grad, m, v],
            params,
            (0, u32::MAX),
            weight.shape.iter().product(),
        );
    }

    /// [`adamw_update`](Self::adamw_update) on the elements `range` of the buffers alone; the
    /// others are not read or written.
    ///
    /// # Errors
    /// When the start or the end of `range` does not fit the 32-bit element
    /// index of the kernel. Nothing is dispatched then.
    // A flat buffer of several tensors takes one dispatch per run of tensors that share `params`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the five buffers and the settings of one kernel, plus the range"
    )]
    pub fn adamw_update_range(
        &self,
        ctx: &WgpuContext,
        weight: &UnifiedTensor,
        grad: &UnifiedTensor,
        m: &UnifiedTensor,
        v: &UnifiedTensor,
        params: &AdamParams,
        range: std::ops::Range<usize>,
    ) -> Result<(), String> {
        no_f16(
            "adamw_update_range",
            [("weight", weight), ("grad", grad), ("m", m), ("v", v)],
        )?;
        let bounds = (
            kernel_word("start", range.start)?,
            kernel_word("end", range.end)?,
        );
        self.adamw_dispatch(ctx, [weight, grad, m, v], params, bounds, range.len());
        Ok(())
    }

    /// Runs the AdamW kernel on the elements from `bounds.0` up to `bounds.1`
    /// (the kernel also stops at the end of the weight buffer) with a grid
    /// for `elements` threads.
    fn adamw_dispatch(
        &self,
        ctx: &WgpuContext,
        [weight, grad, m, v]: [&UnifiedTensor; 4],
        params: &AdamParams,
        bounds: (u32, u32),
        elements: usize,
    ) {
        assert_no_f16(
            "adamw_update",
            [("weight", weight), ("grad", grad), ("m", m), ("v", v)],
        );
        let (inv_bc1, inv_bc2) = bias_correction_reciprocals(params.beta1, params.beta2, params.t);
        let kernel_params = AdamKernelParams {
            lr: params.lr,
            beta1: params.beta1,
            beta2: params.beta2,
            eps: params.eps,
            weight_decay: params.weight_decay,
            inv_bc1,
            inv_bc2,
            start: bounds.0,
            end: bounds.1,
            _pad: [0; 3],
        };
        let params_buf = uniform(ctx, bytemuck::bytes_of(&kernel_params));
        self.run(
            ctx,
            &self.adamw,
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

    /// Copies all of `src` into the flat buffer `flat` at element `offset`.
    pub fn copy_into_flat(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        flat: &UnifiedTensor,
        offset: usize,
    ) {
        assert_no_f16("copy_into_flat", [("src", src), ("flat", flat)]);
        self.copy_tensor(ctx, src, flat, offset * 4);
    }

    /// Fills all of `dst` from the flat buffer `flat`, starting at element
    /// `offset`.
    pub fn copy_from_flat(
        &self,
        ctx: &WgpuContext,
        flat: &UnifiedTensor,
        offset: usize,
        dst: &UnifiedTensor,
    ) {
        assert_no_f16("copy_from_flat", [("flat", flat), ("dst", dst)]);
        self.copy_tensor_slice(ctx, flat, offset * 4, dst, 0, dst.size_in_bytes() as usize);
    }

    /// Copies all of `ranges`, in order. They share one stretch of copies: a
    /// copy between two kernels ends their compute pass, so many of them cost
    /// more than the bytes they move.
    ///
    /// # Panics
    /// When a range passes the end of one of its tensors, or both are the same
    /// buffer.
    pub fn copy_ranges(&self, ctx: &WgpuContext, ranges: &[CopyRange<'_>]) {
        if ranges.is_empty() {
            return;
        }
        assert_no_f16(
            "copy_ranges",
            ranges.iter().flat_map(|r| [("from", r.from), ("to", r.to)]),
        );
        let bytes = |values: usize| (values * 4) as u64;
        ctx.record(|encoder| {
            for range in ranges {
                encoder.copy_buffer_to_buffer(
                    range.from.buffer(),
                    bytes(range.from_at),
                    range.to.buffer(),
                    bytes(range.to_at),
                    bytes(range.values),
                );
            }
        });
    }

    /// Per-element squared error `out = 0.5 * (pred - target)^2` (not reduced).
    pub fn mse_loss(
        &self,
        ctx: &WgpuContext,
        pred: &UnifiedTensor,
        target: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        let store = self.store(&[pred, target], &[out]);
        self.run_act(
            ctx,
            store,
            &self.mse_loss,
            &[(0, pred.buffer()), (1, target.buffer()), (2, out.buffer())],
            Some(out.shape.iter().product()),
            groups64(pred.shape.iter().product()),
        );
    }

    /// Gradient of [`mse_loss`](Self::mse_loss): `grad_in = pred - target`.
    pub fn mse_loss_backward(
        &self,
        ctx: &WgpuContext,
        pred: &UnifiedTensor,
        target: &UnifiedTensor,
        grad_in: &UnifiedTensor,
    ) {
        let store = self.store(&[pred, target, grad_in], &[]);
        let count = pred.shape.iter().product();
        self.run_act(
            ctx,
            store,
            &self.mse_loss_bw,
            &[
                (0, pred.buffer()),
                (1, target.buffer()),
                (3, grad_in.buffer()),
            ],
            Some(count),
            groups64(count),
        );
    }

    /// Cross-entropy loss of one logits vector: `loss_out[0] = -log(softmax(logits)[target])`.
    pub fn cross_entropy_loss(
        &self,
        ctx: &WgpuContext,
        logits: &UnifiedTensor,
        target: u32,
        loss_out: &UnifiedTensor,
    ) {
        let vocab_size = logits.shape.iter().product::<usize>() as u32;
        let store = self.store(&[logits], &[loss_out]);
        let params = uniform(ctx, bytemuck::cast_slice(&[target, vocab_size, 0, 0]));
        self.run_act(
            ctx,
            store,
            &self.ce_loss,
            &[(0, logits.buffer()), (1, loss_out.buffer()), (2, &params)],
            None,
            (1, 1, 1),
        );
    }

    /// Cross-entropy loss backward: gradient = softmax(logits) - one_hot(target)
    pub fn cross_entropy_backward(
        &self,
        ctx: &WgpuContext,
        logits: &UnifiedTensor,
        target: u32,
        grad_out: &UnifiedTensor,
    ) {
        let vocab_size = logits.shape.iter().product::<usize>() as u32;
        let store = self.store(&[logits, grad_out], &[]);
        let params = uniform(ctx, bytemuck::cast_slice(&[target, vocab_size, 0, 0]));
        self.run_act(
            ctx,
            store,
            &self.ce_loss_bw,
            &[(0, logits.buffer()), (1, grad_out.buffer()), (2, &params)],
            None,
            (1, 1, 1),
        );
    }

    /// Compute squared elements (for gradient norm computation)
    pub fn gradient_norm_squared(
        &self,
        ctx: &WgpuContext,
        input: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        assert_no_f16("gradient_norm_squared", [("input", input), ("out", out)]);
        self.run(
            ctx,
            &self.grad_norm,
            &[(0, input.buffer()), (1, out.buffer())],
            groups64(input.shape.iter().product()),
        );
    }

    /// Clip gradients by scaling: grad *= min(1.0, max_norm / actual_norm)
    pub fn clip_grad_by_norm(&self, ctx: &WgpuContext, grad: &UnifiedTensor, scale: f32) {
        self.gradient_scale(ctx, grad, scale);
    }

    /// Gradient accumulation: accum_grad += new_grad
    /// Essential for micro-batching on memory-constrained devices
    pub fn gradient_accumulate(
        &self,
        ctx: &WgpuContext,
        accum_grad: &UnifiedTensor,
        new_grad: &UnifiedTensor,
    ) {
        assert_no_f16(
            "gradient_accumulate",
            [("accum_grad", accum_grad), ("new_grad", new_grad)],
        );
        self.run(
            ctx,
            &self.grad_accum,
            &[(0, accum_grad.buffer()), (1, new_grad.buffer())],
            groups64(accum_grad.shape.iter().product()),
        );
    }

    /// Gradient scaling: grad *= scale_factor
    /// Used to average gradients after accumulation. `grad` is an f32
    /// gradient or the f16 gradient of an activation.
    pub fn gradient_scale(&self, ctx: &WgpuContext, grad: &UnifiedTensor, scale: f32) {
        let store = self.store(&[grad], &[]);
        let count = grad.shape.iter().product::<usize>();
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[scale.to_bits(), count as u32, 0, 0]),
        );
        self.run_act(
            ctx,
            store,
            &self.grad_scale,
            &[(0, grad.buffer()), (1, &params)],
            None,
            groups64(count),
        );
    }

    /// Masked cross-entropy of `logits` (`[rows, vocab]`, any leading
    /// dimensions) against one target id per row, without leaving the GPU.
    ///
    /// `targets` holds `rows` `u32` ids; [`MASKED_CE_SKIP`] leaves a row out.
    /// Writes each row's loss (log-sum-exp minus the target logit, 0 for a
    /// skipped row) to `row_loss` (`[rows]`) and `(softmax - onehot) * inv`
    /// (zero for a skipped row) to `grad` (the shape of `logits`). With
    /// `inv = 1 / supervised rows` the gradient is that of the mean loss.
    pub fn masked_cross_entropy(
        &self,
        ctx: &WgpuContext,
        logits: &UnifiedTensor,
        targets: &UnifiedTensor,
        inv: f32,
        grad: &UnifiedTensor,
        row_loss: &UnifiedTensor,
    ) {
        let vocab = *logits.shape.last().unwrap_or(&1);
        let rows = logits.shape.iter().product::<usize>() / vocab.max(1);
        let weights = UnifiedTensor::new(ctx, &vec![inv; rows.max(1)], &[rows.max(1)]);
        self.masked_cross_entropy_weighted(ctx, logits, targets, &weights, grad, row_loss);
    }

    /// [`masked_cross_entropy`](Self::masked_cross_entropy) with a weight per
    /// row instead of one `inv`: row `r`'s gradient is
    /// `(softmax - onehot) * weights[r]`. Giving each row `1 / supervised
    /// rows of its own sequence` makes a batch of sequences produce the sum
    /// of their per-sequence mean-loss gradients.
    pub fn masked_cross_entropy_weighted(
        &self,
        ctx: &WgpuContext,
        logits: &UnifiedTensor,
        targets: &UnifiedTensor,
        weights: &UnifiedTensor,
        grad: &UnifiedTensor,
        row_loss: &UnifiedTensor,
    ) {
        let vocab = *logits.shape.last().unwrap_or(&1);
        let rows = logits.shape.iter().product::<usize>() / vocab.max(1);
        if rows == 0 || vocab == 0 {
            return;
        }
        let store = self.store(&[logits, grad], &[weights, row_loss]);
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[vocab as u32, rows as u32, 0, 0]),
        );
        self.run_act(
            ctx,
            store,
            &self.masked_ce,
            &[
                (0, logits.buffer()),
                (1, targets.buffer()),
                (2, grad.buffer()),
                (3, row_loss.buffer()),
                (4, &params),
                (5, weights.buffer()),
            ],
            None,
            grid(rows as u32),
        );
    }

    /// Sums the squares of `input` in chunks of [`SUM_SQUARES_CHUNK`]
    /// elements, writing chunk `b`'s sum to `out[offset + b]`. Returns the
    /// number of chunks written; adding them up gives the squared L2 norm.
    pub fn sum_squares_partial(
        &self,
        ctx: &WgpuContext,
        input: &UnifiedTensor,
        out: &UnifiedTensor,
        offset: usize,
    ) -> usize {
        assert_no_f16("sum_squares_partial", [("input", input), ("out", out)]);
        let n = input.shape.iter().product::<usize>();
        let chunks = n.div_ceil(SUM_SQUARES_CHUNK);
        if chunks == 0 {
            return 0;
        }
        let params = uniform(ctx, bytemuck::cast_slice(&[n as u32, offset as u32, 0, 0]));
        self.run(
            ctx,
            &self.sum_squares,
            &[(0, input.buffer()), (1, out.buffer()), (2, &params)],
            grid(chunks as u32),
        );
        chunks
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::{
        bias_correction_reciprocals, kernel_word, FlatLayout, FLAT_MAX_ELEMS, SUM_SQUARES_CHUNK,
    };

    #[test]
    fn bias_correction_reciprocals_match_f64_formula() {
        for &(b1, b2, t) in &[
            (0.9f32, 0.999f32, 1.0f32),
            (0.9, 0.999, 10.0),
            (0.9, 0.999, 1000.0),
            (0.9, 0.999, 100_000.0),
        ] {
            let (ib1, ib2) = bias_correction_reciprocals(b1, b2, t);
            let want1 = (1.0 / (1.0 - f64::from(b1).powf(f64::from(t)))) as f32;
            let want2 = (1.0 / (1.0 - f64::from(b2).powf(f64::from(t)))) as f32;
            assert_eq!(ib1, want1);
            assert_eq!(ib2, want2);
        }
    }

    #[test]
    fn kernel_word_refuses_an_index_that_does_not_fit_a_u32() {
        assert_eq!(kernel_word("start", 0), Ok(0));
        assert_eq!(kernel_word("end", u32::MAX as usize), Ok(u32::MAX));
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            kernel_word("end", u32::MAX as usize + 1),
            Err("the end of the element range, 4294967296, does not fit the 32-bit index of the AdamW kernel".to_string())
        );
    }

    #[test]
    fn flat_layout_starts_every_tensor_on_a_chunk_boundary() {
        let layout = FlatLayout::new(&[5000, 7, 4096, 0, 4097]).expect("fits");
        assert_eq!(layout.offset(0), 0);
        assert_eq!(layout.offset(1), 8192);
        assert_eq!(layout.offset(2), 12288);
        assert_eq!(layout.offset(3), 16384);
        assert_eq!(layout.offset(4), 16384);
        assert_eq!(layout.total(), 16384 + 8192);
        assert_eq!(layout.sizes(), &[5000, 7, 4096, 0, 4097]);
        assert_eq!(layout.total() % SUM_SQUARES_CHUNK, 0);
        // An index past the end has no tensor.
        assert_eq!(layout.offset(5), 0);
    }

    #[test]
    fn flat_layout_refuses_more_than_the_element_cap() {
        let half = FLAT_MAX_ELEMS / 2;
        assert!(FlatLayout::new(&[half, half]).is_some());
        assert!(FlatLayout::new(&[half, half + 1]).is_none());
        assert!(FlatLayout::new(&[usize::MAX]).is_none());
    }
}
