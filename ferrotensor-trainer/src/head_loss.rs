//! `lm_head` and the masked cross-entropy over chunks of rows.
//!
//! The logits of a long sequence over a large vocabulary are the biggest
//! buffers of a training step: 2,048 rows over Qwen's 151,936 classes are
//! 1.2 GB as f32, and the kernel writes a gradient of the same size. This
//! module forms them for one chunk of rows at a time. For each chunk it
//! projects the chunk's hidden states, runs the loss kernel, runs backward
//! through the head (adding into the gradients of the head's weight, bias
//! and LoRA adapter, which are not chunk-sized), keeps the gradient of the
//! chunk's hidden states and drops the chunk's logits before the next chunk
//! starts. The result is one loss node on the full hidden states, which
//! carries the collected gradient into the rest of the model.
//!
//! The head's own gradients are therefore added when the chunks run, not
//! when `backward` is called on the loss.

use crate::{
    ce_kernel, ce_loss_tensor, masked_ce_rows, BatchLoss, CeRows, GpuCrossEntropy, HeadRows,
    TrainError, MASKED_CE_SKIP,
};
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{ComputeEngine, DType, MemoryCategory, UnifiedTensor, WgpuContext};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::Linear;

/// Bytes the loss kernel holds per logit: the f32 logits and their f32
/// gradient.
pub const HEAD_LOGIT_BYTES_PER_VALUE: u64 = 8;

/// The least the default bound on the logits of a head and their gradient
/// (`rows * vocab * 8` bytes) is: 128 MiB (see [`default_head_memory_limit`]).
/// A head with more rows than its bound holds runs over chunks that fit. At
/// SmolLM2's 49,152 classes 128 MiB hold 341 rows, and each of the two buffers
/// (64 MiB) is inside the 128 MiB that every WebGPU device can bind.
pub const HEAD_CHUNK_MIN_BYTES: u64 = 128 << 20;

/// Rows the default bound holds at least, however large the vocabulary: the
/// head of a micro-batch of up to this many rows is formed whole. Chunks of
/// 110 and 128 rows made the measured steps at 151,936 classes 12% to 31%
/// slower on a software GPU.
pub const HEAD_CHUNK_FLOOR_ROWS: usize = 256;

/// Rows per chunk at most when the head is chunked: a chunk of 512 rows is
/// already a matmul with enough rows to fill the GPU, so a larger bound only
/// lets more rows stay whole.
pub const HEAD_CHUNK_ROWS: usize = 512;

/// The head memory bound of a run that sets none, for a head over `vocab`
/// classes: [`HEAD_CHUNK_MIN_BYTES`], or the bytes of
/// [`HEAD_CHUNK_FLOOR_ROWS`] rows when those are more (above 65,536 classes).
/// A device that cannot bind buffers that large lowers it, as it lowers a
/// bound the caller sets.
pub fn default_head_memory_limit(vocab: usize) -> u64 {
    (HEAD_CHUNK_FLOOR_ROWS as u64)
        .saturating_mul(vocab as u64)
        .saturating_mul(HEAD_LOGIT_BYTES_PER_VALUE)
        .max(HEAD_CHUNK_MIN_BYTES)
}

/// [`head_chunk_rows_within`] the default bound of a head over `vocab`
/// classes, [`default_head_memory_limit`].
pub fn head_chunk_rows(rows: usize, vocab: usize) -> Option<usize> {
    head_chunk_rows_within(rows, vocab, default_head_memory_limit(vocab))
}

/// Rows of output the tile matmul kernel computes at a time. It computes a
/// whole tile whether the product has those rows or not, so a chunk of a
/// multiple of this many rows costs no matmul work beyond its rows.
const MATMUL_TILE_ROWS: usize = 64;

/// Rows per chunk for a head of `rows` rows over `vocab` classes whose logits
/// and gradient may take `limit` bytes: `None` when all `rows` fit and are
/// formed whole, else as many as fit, at most [`HEAD_CHUNK_ROWS`] and at
/// least one. From 128 rows up the number is rounded down to a multiple of 64,
/// the row count of a matmul output tile; below that the rounding would cut a
/// chunk by up to half.
pub fn head_chunk_rows_within(rows: usize, vocab: usize, limit: u64) -> Option<usize> {
    let whole = max_whole_head_rows_within(vocab, limit);
    (rows > whole).then(|| {
        let most = whole.min(HEAD_CHUNK_ROWS);
        if most < 2 * MATMUL_TILE_ROWS {
            most
        } else {
            most - most % MATMUL_TILE_ROWS
        }
    })
}

/// [`max_whole_head_rows_within`] the default bound of a head over `vocab`
/// classes, [`default_head_memory_limit`].
pub fn max_whole_head_rows(vocab: usize) -> usize {
    max_whole_head_rows_within(vocab, default_head_memory_limit(vocab))
}

/// The most rows of a head over `vocab` classes whose logits and gradient fit
/// `limit` bytes, at least one. [`head_chunk_rows_within`] the same bound
/// leaves this many unchunked, and the logits of a head never hold more rows
/// than this at once. A planner that does not know how many rows the trainer
/// gathers (the supervised rows of a micro-batch, at most all of its
/// positions) counts this many at most.
pub fn max_whole_head_rows_within(vocab: usize, limit: u64) -> usize {
    let per_row = (vocab as u64)
        .saturating_mul(HEAD_LOGIT_BYTES_PER_VALUE)
        .max(1);
    usize::try_from(limit / per_row)
        .unwrap_or(usize::MAX)
        .max(1)
}

/// `limit`, lowered when the device cannot bind a logits buffer that large.
pub(crate) fn head_bytes_bound(ctx: &WgpuContext, limit: u64) -> u64 {
    head_bytes_within_binding(limit, ctx.device.limits().max_storage_buffer_binding_size)
}

/// The head memory bound `limit` as the trainer applies it on a device that
/// binds at most `max_binding` bytes of one storage buffer. The logits and
/// their gradient are a buffer each, so no more than twice that is used.
pub fn head_bytes_within_binding(limit: u64, max_binding: u64) -> u64 {
    limit.min(max_binding.saturating_mul(2))
}

/// The error for a model that cannot give the hidden states `lm_head` takes.
pub(crate) fn no_head_input() -> TrainError {
    TrainError("the model gave no hidden states for the chunked head".into())
}

/// The width of `hidden`, the number of classes of `head` and the number of
/// rows of `hidden`, or the reason the head cannot run over chunks of
/// `chunk_rows` rows of `hidden`.
fn head_dims(
    head: &Linear,
    hidden: &Tensor,
    chunk_rows: usize,
) -> Result<(usize, usize, usize), TrainError> {
    let width = hidden.data.shape.last().copied().unwrap_or(0);
    let vocab = head.out_features();
    if chunk_rows == 0 {
        return Err(TrainError("a chunk needs at least one row".into()));
    }
    if width == 0 || head.in_features() != width {
        return Err(TrainError(format!(
            "hidden states of width {width} do not fit a head of shape {:?}",
            head.weight.data.shape
        )));
    }
    if hidden.data.dtype != DType::FP32 {
        return Err(TrainError(
            "the chunked head needs f32 hidden states".into(),
        ));
    }
    let rows = hidden.data.shape.iter().product::<usize>() / width;
    Ok((width, vocab, rows))
}

/// Whether `rows` rows of a head over `vocab` classes make up `sequences`
/// equally long sequences. A caller that has passed this knows that a
/// `None` from [`masked_ce_rows`] means that no row is supervised.
pub(crate) fn check_row_split(
    rows: usize,
    vocab: usize,
    sequences: usize,
) -> Result<(), TrainError> {
    if vocab == 0 {
        return Err(TrainError("the head has no classes".into()));
    }
    if sequences == 0 || !rows.is_multiple_of(sequences) {
        return Err(TrainError(format!(
            "{rows} rows do not split into {sequences} equally long sequences"
        )));
    }
    Ok(())
}

/// Runs `head` (with post-head `logits_scale`; `1.0` skips scaling) and the
/// weighted cross-entropy `spec` over chunks of `chunk_rows` rows of `hidden`
/// (`[.., width]`, f32, one row per entry of `spec`). The returned `grad` is
/// `d loss / d hidden`, shaped like `hidden` (a one-element placeholder when
/// `hidden` needs no gradient), and `row_loss` holds every row's loss. The
/// head's trainable tensors have had the gradient of every chunk added.
///
/// A chunk whose rows are all left out of the loss is skipped: its gradient
/// is zero.
///
/// # Errors
/// If `spec` does not have one target and one weight for each row of
/// `hidden`.
pub(crate) fn run_chunked_head(
    head: &Linear,
    hidden: &Tensor,
    spec: CeRows,
    chunk_rows: usize,
    logits_scale: f32,
    engine: &ComputeEngine,
) -> Result<GpuCrossEntropy, TrainError> {
    let ctx = &hidden.ctx;
    let width = hidden.data.shape.last().copied().unwrap_or(1).max(1);
    let rows = hidden.data.shape.iter().product::<usize>() / width;
    if spec.targets.len() != rows || spec.weights.len() != rows {
        return Err(TrainError(format!(
            "{} targets and {} weights for {rows} rows of hidden states",
            spec.targets.len(),
            spec.weights.len()
        )));
    }
    let chunk_rows = chunk_rows.max(1);
    // Everything but a chunk's logits and their gradient is scratch: the
    // memory report then shows the logits alone as loss.
    let _scratch = ctx.memory().scope(MemoryCategory::BackwardScratch);
    let table = hidden.data.reshaped(&[rows, width]);
    let grad = if hidden.requires_grad {
        UnifiedTensor::zeros_on_gpu(ctx, &hidden.data.shape)
    } else {
        UnifiedTensor::empty(ctx, &[1])
    };
    let row_loss = UnifiedTensor::zeros_on_gpu(ctx, &[rows]);
    let mut start = 0;
    while start < rows {
        let end = (start + chunk_rows).min(rows);
        if spec.targets[start..end]
            .iter()
            .any(|&t| t != MASKED_CE_SKIP)
        {
            // The logits are dropped at the end of the chunk.
            let (input, logits) = forward_rows(
                head,
                &table,
                hidden.requires_grad,
                start..end,
                logits_scale,
                engine,
            );
            let (chunk_grad, chunk_loss) = backward_rows(
                &input,
                &logits,
                (&spec.targets[start..end], &spec.weights[start..end]),
                engine,
            );
            let f32_bytes = std::mem::size_of::<f32>();
            if let Some(g) = chunk_grad {
                engine.copy_tensor(ctx, &g, &grad, start * width * f32_bytes);
            }
            engine.copy_tensor(ctx, &chunk_loss, &row_loss, start * f32_bytes);
        }
        start = end;
    }
    Ok(GpuCrossEntropy {
        grad,
        row_loss,
        ranges: spec.ranges,
        tokens: spec.tokens,
    })
}

/// The rows `rows` of `table` (`[all rows, width]`) through `head` (scaled by
/// `logits_scale`; `1.0` skips scaling): a leaf that holds a copy of them,
/// which takes a gradient when `needs_grad`, and their logits. Backward
/// through the logits stops at the leaf.
pub(crate) fn forward_rows(
    head: &Linear,
    table: &UnifiedTensor,
    needs_grad: bool,
    rows: std::ops::Range<usize>,
    logits_scale: f32,
    engine: &ComputeEngine,
) -> (Tensor, Tensor) {
    let ctx = &head.weight.ctx;
    let width = table.shape.last().copied().unwrap_or(1);
    let n = rows.len();
    let f32_bytes = std::mem::size_of::<f32>();
    let part = UnifiedTensor::empty(ctx, &[n, width]);
    engine.copy_tensor_slice(
        ctx,
        table,
        rows.start * width * f32_bytes,
        &part,
        0,
        n * width * f32_bytes,
    );
    // A leaf of its own: backward through the head stops here, and the rest
    // of the model's graph waits for the loss node of the whole head.
    let input = if needs_grad {
        Tensor::new(ctx.clone(), part)
    } else {
        Tensor::frozen(ctx.clone(), part)
    };
    let logits = {
        let _forward = ctx.memory().scope(MemoryCategory::Activations);
        let mut logits = head.forward(engine, &input);
        if logits_scale != 1.0 {
            logits = Tensor::scale(&logits, logits_scale, engine);
        }
        logits
    };
    logits.data.set_memory_category(MemoryCategory::Loss);
    (input, logits)
}

/// The loss of `logits` for `(targets, weights)` and backward from them
/// through the head to `input`, their leaf from [`forward_rows`]. Returns the
/// gradient of the leaf (when it takes one) and the loss of each row.
pub(crate) fn backward_rows(
    input: &Tensor,
    logits: &Tensor,
    (targets, weights): (&[u32], &[f32]),
    engine: &ComputeEngine,
) -> (Option<UnifiedTensor>, UnifiedTensor) {
    let ctx = &logits.ctx;
    let (logits_grad, row_loss) = ce_kernel(logits, targets, weights, engine);
    logits_grad.set_memory_category(MemoryCategory::Loss);
    // The weights already carry the seed, so the loss node returns its
    // gradient as it is (the value of the seed is not read).
    let value = UnifiedTensor::new(ctx, &[0.0], &[1]);
    let loss = ce_loss_tensor(logits, logits_grad, value, Some(1.0));
    // No `backward_release`: the next chunk, and backward from the hidden
    // states, may need the ops that made the head's weight.
    loss.backward(engine);
    let grad = input.grad.borrow_mut().take();
    (grad, row_loss)
}

/// Mean cross-entropy of `head` applied to `hidden` (`[.., width]`, f32)
/// against `target_ids` where `loss_mask` is 1, for `sequences` equally long
/// sequences, as [`masked_cross_entropy_batch`](crate::masked_cross_entropy_batch)
/// gives it for the logits `head.forward(hidden)`, but with the logits formed
/// `chunk_rows` rows at a time.
///
/// The loss and every gradient equal the unchunked ones to rounding. The
/// gradients of the head's weight, bias and LoRA adapter are added to their
/// `grad` slots by this call, whatever happens to the returned tensor; call
/// `backward` on it (with its default seed of 1) to send the gradient on to
/// `hidden`. Returns `Ok(None)` when no position is supervised.
///
/// # Errors
/// If `chunk_rows` is 0, `hidden` is not f32 or does not match the head's
/// width, or the rows do not split into `sequences`.
#[expect(
    clippy::expect_used,
    reason = "a readback fails only on device loss, and the caller has no error path"
)]
pub fn chunked_head_cross_entropy(
    head: &Linear,
    hidden: &Tensor,
    target_ids: &[u32],
    loss_mask: &[u8],
    sequences: usize,
    chunk_rows: usize,
    engine: &ComputeEngine,
) -> Result<Option<BatchLoss>, TrainError> {
    let (_, vocab, rows) = head_dims(head, hidden, chunk_rows)?;
    check_row_split(rows, vocab, sequences)?;
    let Some(spec) = masked_ce_rows(rows, vocab, target_ids, loss_mask, sequences, 1.0) else {
        return Ok(None);
    };
    let ce = run_chunked_head(head, hidden, spec, chunk_rows, 1.0, engine)?;
    let ctx = &hidden.ctx;
    let losses =
        pollster::block_on(ce.row_loss.to_vec(ctx)).expect("GPU device lost during readback");
    let per_sequence = ce.per_sequence(&losses);
    let total: f32 = per_sequence.iter().map(|&(l, _)| l).sum();
    let data = UnifiedTensor::new(ctx, &[total], &[1]);
    let tensor = ce_loss_tensor(hidden, ce.grad, data, Some(1.0));
    Ok(Some(BatchLoss {
        tensor,
        per_sequence,
    }))
}

/// Average cross-entropy of `head` applied to `hidden` (`[.., width]`, f32)
/// against `target_ids` where `loss_mask` is not 0, with no gradient and
/// the logits formed `chunk_rows` rows at a time: the loss of
/// [`masked_cross_entropy_from_logits`](crate::masked_cross_entropy_from_logits)
/// for the logits `head.forward(hidden)`, without the whole logits on the
/// GPU or on the host. Returns the mean and the number of supervised rows,
/// or `Ok(None)` when no row is supervised.
///
/// # Errors
/// If `chunk_rows` is 0, or `hidden` is not f32 or does not match the
/// head's width.
///
/// A chunk whose rows are all left out is skipped. The kernel still writes
/// a gradient for the rows of a chunk, which is dropped with it.
pub fn chunked_head_loss(
    head: &Linear,
    hidden: &Tensor,
    target_ids: &[u32],
    loss_mask: &[u8],
    chunk_rows: usize,
    engine: &ComputeEngine,
) -> Result<Option<(f32, usize)>, TrainError> {
    chunked_head_loss_scaled(head, hidden, target_ids, loss_mask, chunk_rows, 1.0, engine)
}

/// [`chunked_head_loss`] with logits scaled by `logits_scale` (`1.0` skips scaling).
#[expect(
    clippy::expect_used,
    reason = "a readback fails only on device loss, and the caller has no error path"
)]
fn chunked_head_loss_scaled(
    head: &Linear,
    hidden: &Tensor,
    target_ids: &[u32],
    loss_mask: &[u8],
    chunk_rows: usize,
    logits_scale: f32,
    engine: &ComputeEngine,
) -> Result<Option<(f32, usize)>, TrainError> {
    let (_, vocab, rows) = head_dims(head, hidden, chunk_rows)?;
    check_row_split(rows, vocab, 1)?;
    let ctx = &hidden.ctx;
    let Some(spec) = masked_ce_rows(rows, vocab, target_ids, loss_mask, 1, 1.0) else {
        return Ok(None);
    };
    let row_loss = chunked_row_losses(
        head,
        hidden,
        &spec.targets,
        chunk_rows,
        logits_scale,
        engine,
    )?;
    let losses = pollster::block_on(row_loss.to_vec(ctx)).expect("GPU device lost during readback");
    let tokens: usize = spec.tokens.iter().sum();
    let sum: f64 = losses.iter().map(|&l| f64::from(l)).sum();
    Ok(Some(((sum / tokens as f64) as f32, tokens)))
}

/// The loss of each row of `hidden` (`[.., width]`, f32) under `head` (scaled
/// by `logits_scale`; `1.0` skips scaling) against `targets`
/// ([`MASKED_CE_SKIP`] leaves a row out, with loss 0), with no gradient and
/// the logits formed `chunk_rows` rows at a time. A chunk whose rows are all
/// left out is skipped.
///
/// # Errors
/// If `chunk_rows` is 0, `hidden` is not f32 or does not match the head's
/// width, or `targets` does not have one entry per row.
pub(crate) fn chunked_row_losses(
    head: &Linear,
    hidden: &Tensor,
    targets: &[u32],
    chunk_rows: usize,
    logits_scale: f32,
    engine: &ComputeEngine,
) -> Result<UnifiedTensor, TrainError> {
    let (width, _, rows) = head_dims(head, hidden, chunk_rows)?;
    if targets.len() != rows {
        return Err(TrainError(format!(
            "{} targets for {rows} rows of hidden states",
            targets.len()
        )));
    }
    let ctx = &hidden.ctx;
    let table = hidden.data.reshaped(&[rows, width]);
    let row_loss = UnifiedTensor::zeros_on_gpu(ctx, &[rows]);
    let f32_bytes = std::mem::size_of::<f32>();
    // Only the losses are read, and they do not depend on the weights.
    let weights = vec![0.0; chunk_rows.min(rows)];
    for (i, chunk) in targets.chunks(chunk_rows).enumerate() {
        if chunk.iter().all(|&t| t == MASKED_CE_SKIP) {
            continue;
        }
        let (start, n) = (i * chunk_rows, chunk.len());
        let part = UnifiedTensor::empty(ctx, &[n, width]);
        engine.copy_tensor_slice(
            ctx,
            &table,
            start * width * f32_bytes,
            &part,
            0,
            n * width * f32_bytes,
        );
        let chunk_loss = no_grad(|| {
            let mut logits = head.forward(engine, &Tensor::frozen(ctx.clone(), part));
            if logits_scale != 1.0 {
                logits = Tensor::scale(&logits, logits_scale, engine);
            }
            logits.data.set_memory_category(MemoryCategory::Loss);
            let (grad, loss) = ce_kernel(&logits, chunk, &weights[..n], engine);
            grad.set_memory_category(MemoryCategory::Loss);
            loss
        });
        engine.copy_tensor(ctx, &chunk_loss, &row_loss, start * f32_bytes);
    }
    Ok(row_loss)
}

/// The loss of `model` on one sequence, with no gradient: the mean
/// cross-entropy over the positions where `loss_mask` is not 0, as
/// [`masked_cross_entropy_from_logits`](crate::masked_cross_entropy_from_logits)
/// gives it for the whole logits, and their number. Only those positions reach
/// `lm_head`, which runs over chunks of rows whose logits and gradient stay
/// within `head_memory_limit` bytes (see [`head_chunk_rows_within`]), so
/// neither the whole logits nor a host copy of them exist. `Ok(None)` when no
/// position is supervised.
///
/// # Errors
/// If the model cannot give its hidden states for the head.
pub fn supervised_head_loss(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    input_ids: &[u32],
    target_ids: &[u32],
    loss_mask: &[u8],
    head_memory_limit: u64,
) -> Result<Option<(f32, usize)>, TrainError> {
    let vocab = model.lm_head.out_features();
    let len = input_ids.len().min(target_ids.len()).min(loss_mask.len());
    let Some(scored) = HeadRows::scored(&target_ids[..len], &loss_mask[..len], 1, vocab) else {
        return Ok(None);
    };
    let rows = scored.positions.len();
    if rows == 0 {
        return Ok(None);
    }
    let hidden =
        no_grad(|| model.forward_head_input(engine, input_ids, None, Some(&scored.positions)))
            .ok_or_else(no_head_input)?;
    let limit = head_bytes_bound(&hidden.ctx, head_memory_limit);
    let chunk_rows = head_chunk_rows_within(rows, vocab, limit).unwrap_or(rows);
    chunked_head_loss_scaled(
        &model.lm_head,
        &hidden,
        &scored.targets,
        &vec![1; rows],
        chunk_rows,
        model.logits_scale,
        engine,
    )
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use ferrotensor_backend::WgpuContext;
    use std::sync::Arc;

    fn leaf(ctx: &Arc<WgpuContext>, data: &[f32], shape: &[usize], trainable: bool) -> Tensor {
        let data = UnifiedTensor::new(ctx, data, shape);
        if trainable {
            Tensor::new(ctx.clone(), data)
        } else {
            Tensor::frozen(ctx.clone(), data)
        }
    }

    /// A spec with a number of targets or weights other than the number of
    /// rows is an error, so that `loss_and_step` cannot take it for a step
    /// with no supervised token.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_spec_that_does_not_fit_the_rows_is_an_error() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let head = Linear::new(leaf(&ctx, &[0.1; 6], &[2, 3], false));
        let hidden = leaf(&ctx, &[0.5; 8], &[4, 2], true);
        let spec = |targets: usize, weights: usize| CeRows {
            targets: vec![1; targets],
            weights: vec![0.25; weights],
            ranges: std::iter::once(0..4).collect(),
            tokens: vec![4],
        };
        for (targets, weights) in [(3, 4), (4, 3), (5, 4), (4, 5), (0, 0)] {
            let result = run_chunked_head(&head, &hidden, spec(targets, weights), 2, 1.0, &engine);
            assert!(
                result.is_err(),
                "{targets} targets and {weights} weights for 4 rows"
            );
        }
        let ce =
            run_chunked_head(&head, &hidden, spec(4, 4), 2, 1.0, &engine).expect("a fitting spec");
        assert_eq!(ce.tokens, [4]);
    }

    /// A bound above what the device can bind is lowered to two buffers of
    /// the largest binding, the logits and their gradient.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_head_bound_fits_the_device_binding() {
        let ctx = pollster::block_on(WgpuContext::new());
        let bindable = ctx.device.limits().max_storage_buffer_binding_size;
        assert_eq!(head_bytes_bound(&ctx, u64::MAX), bindable.saturating_mul(2));
        assert_eq!(head_bytes_bound(&ctx, 1 << 20), 1 << 20);
    }

    /// The ops that made the head's weight run backward for every chunk, and
    /// once more for hidden states computed from the same tensor.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_computed_head_weight_trains_what_it_was_made_from() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let values = |n: usize| -> Vec<f32> { (0..n).map(|i| (i as f32 * 0.7).cos()).collect() };
        let gradients = |chunk_rows: Option<usize>| {
            let inner = leaf(&ctx, &values(4), &[2, 2], true);
            let table = leaf(&ctx, &values(6), &[2, 3], true);
            let shared = Tensor::scale(&inner, 0.5, &engine);
            let head = Linear::new(Tensor::matmul(&shared, &table, &engine));
            let inputs = leaf(&ctx, &values(8), &[4, 2], false);
            let hidden = Tensor::matmul(&inputs, &shared, &engine);
            let (targets, mask) = ([0, 2, 1, 2], [1; 4]);
            let loss = if let Some(rows) = chunk_rows {
                chunked_head_cross_entropy(&head, &hidden, &targets, &mask, 1, rows, &engine)
                    .expect("valid arguments")
            } else {
                let logits = head.forward(&engine, &hidden);
                crate::masked_cross_entropy_batch(&logits, &targets, &mask, 1, &engine)
            };
            let loss = loss.expect("supervised rows");
            loss.tensor.backward(&engine);
            [inner, table].map(|leaf| {
                let grad = leaf.grad.borrow().clone().expect("a gradient");
                pollster::block_on(grad.to_vec(&ctx)).expect("GPU readback")
            })
        };
        let whole = gradients(None);
        let largest = whole
            .each_ref()
            .map(|g| g.iter().fold(0.0, |m, v| v.abs().max(m)));
        assert!(largest.iter().all(|&m| m > 1e-2), "{whole:?}");
        for rows in [4, 3, 1] {
            let chunked = gradients(Some(rows));
            for (got, want) in chunked.iter().flatten().zip(whole.iter().flatten()) {
                assert!((got - want).abs() <= 1e-6, "{chunked:?} for {whole:?}");
            }
        }
    }

    /// With a bias on `lm_head`, the chunked head loss and gradients match
    /// the whole head, and `chunked_head_loss` gives the same mean loss.
    #[test]
    #[ignore = "needs a GPU"]
    fn chunked_head_matches_the_whole_head_with_a_bias() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let values = |n: usize, phase: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (i as f32 * 0.7 + phase).cos() * 0.5)
                .collect()
        };
        let bias_vals = [0.4f32, -0.7, 0.5, 0.1, -0.3];
        let targets = [0u32, 3, 2, 4, 1];
        let mask = [1u8, 0, 1, 1, 1];
        let run = |chunk_rows: Option<usize>| {
            let mut head = Linear::new(leaf(&ctx, &values(15, 0.2), &[3, 5], true));
            head.bias = Some(leaf(&ctx, &bias_vals, &[5], true));
            let hidden = leaf(&ctx, &values(15, 1.1), &[5, 3], true);
            let loss = if let Some(rows) = chunk_rows {
                chunked_head_cross_entropy(&head, &hidden, &targets, &mask, 1, rows, &engine)
                    .expect("valid arguments")
            } else {
                let logits = head.forward(&engine, &hidden);
                crate::masked_cross_entropy_batch(&logits, &targets, &mask, 1, &engine)
            }
            .expect("supervised rows");
            let value = loss.per_sequence.iter().map(|&(l, _)| l).sum::<f32>();
            loss.tensor.backward(&engine);
            let bias = head.bias.expect("head bias");
            let grads = [head.weight, bias, hidden].map(|t| {
                let grad = t.grad.borrow().clone().expect("a gradient");
                pollster::block_on(grad.to_vec(&ctx)).expect("GPU readback")
            });
            (value, grads)
        };
        let (whole_loss, whole_grads) = run(None);
        for (name, grad) in ["weight", "bias", "hidden"].into_iter().zip(&whole_grads) {
            let largest = grad.iter().fold(0.0f32, |m, v| v.abs().max(m));
            assert!(largest > 1e-2, "{name} gradient too small: {grad:?}");
        }
        let zero_bias_loss = {
            let head = Linear::new(leaf(&ctx, &values(15, 0.2), &[3, 5], false));
            let hidden = leaf(&ctx, &values(15, 1.1), &[5, 3], false);
            let logits = head.forward(&engine, &hidden);
            let loss = crate::masked_cross_entropy_batch(&logits, &targets, &mask, 1, &engine)
                .expect("supervised rows");
            loss.per_sequence.iter().map(|&(l, _)| l).sum::<f32>()
        };
        assert!(
            (whole_loss - zero_bias_loss).abs() > 1e-2,
            "bias did not move loss: {whole_loss} vs {zero_bias_loss}"
        );
        let mut eval_head = Linear::new(leaf(&ctx, &values(15, 0.2), &[3, 5], false));
        eval_head.bias = Some(leaf(&ctx, &bias_vals, &[5], false));
        let eval_hidden = leaf(&ctx, &values(15, 1.1), &[5, 3], false);
        for rows in [5, 2, 1] {
            let (chunked_loss, chunked_grads) = run(Some(rows));
            assert!(
                (chunked_loss - whole_loss).abs() <= 1e-6,
                "rows {rows}: {chunked_loss} vs {whole_loss}"
            );
            for (got, want) in chunked_grads
                .iter()
                .flatten()
                .zip(whole_grads.iter().flatten())
            {
                assert!(
                    (got - want).abs() <= 1e-6,
                    "rows {rows}: {chunked_grads:?} vs {whole_grads:?}"
                );
            }
            let (eval_loss, count) =
                chunked_head_loss(&eval_head, &eval_hidden, &targets, &mask, rows, &engine)
                    .expect("valid arguments")
                    .expect("supervised rows");
            assert_eq!(count, 4);
            assert!(
                (eval_loss - whole_loss).abs() <= 1e-6,
                "eval rows {rows}: {eval_loss} vs {whole_loss}"
            );
        }
    }
}
