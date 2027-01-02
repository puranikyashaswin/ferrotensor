//! Direct Preference Optimization (Rafailov et al., 2023) for LoRA adapters.
//!
//! The policy is the model with its adapters. The reference is the same
//! model with the adapters switched off ([`without_adapters`]) and run under
//! [`no_grad`], so no second copy of the weights is held. A sequence's
//! log-probability is the sum of its target log-probabilities over the
//! response positions (loss mask 1), and the loss of a pair is
//! `-log sigmoid(beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)))`,
//! averaged over the pairs. [`Trainer::train_dpo`] runs it with the
//! trainer's accumulation, clipping, schedule and optimizer, and
//! [`eval_dpo`] scores held-out pairs. Both run `lm_head` on the response
//! positions alone, over chunks of rows whose logits and gradient stay within
//! the head memory bound (see [`Trainer::with_head_memory_limit`]).

use crate::data::PreferencePair;
use crate::head_loss::{
    backward_rows, chunked_row_losses, default_head_memory_limit, forward_rows, head_bytes_bound,
    no_head_input, run_chunked_head,
};
use crate::{
    backward_pass, ce_kernel, ce_loss_tensor, head_chunk_rows_within, memory, padded_length,
    refuse_q8_trainable, GpuCrossEntropy, HeadRows, StepStats, TrainError, Trainer,
};
use ferrotensor_autograd::{no_grad, without_adapters, AutogradNode, Tensor};
use ferrotensor_backend::{
    ComputeEngine, MemoryCategory, UnifiedTensor, WgpuContext, MASKED_CE_SKIP,
};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::Linear;
use std::ops::Range;
use std::sync::Arc;

/// The DPO temperature used when none is given.
pub const DEFAULT_BETA: f32 = 0.1;

/// The most pairs that run through the model in one forward pass: each pair
/// is two sequences whose activations are kept for backward, so a longer
/// accumulation window is split into passes of this many pairs.
pub const MAX_PAIRS_PER_PASS: usize = 4;

/// Policy logits of one forward pass, with the targets and loss mask of
/// their rows: the input of [`dpo_loss`].
#[derive(Clone, Copy)]
pub struct ScoredRows<'a> {
    /// Logits `[sequences, seq, vocab]` (or `[seq, vocab]` for one sequence).
    pub logits: &'a Tensor,
    /// One target id per row, sequences one after another.
    pub target_ids: &'a [u32],
    /// One entry per row: 1 for a response position, 0 to ignore.
    pub loss_mask: &'a [u8],
    /// Number of sequences in `logits`.
    pub sequences: usize,
}

/// The kernel's target per row ([`MASKED_CE_SKIP`] where a row is not
/// scored) and the scored rows of each sequence.
struct Rows {
    targets: Vec<u32>,
    tokens: Vec<usize>,
    seq_len: usize,
}

fn scored_rows(
    shape: &[usize],
    target_ids: &[u32],
    loss_mask: &[u8],
    sequences: usize,
) -> Result<Rows, TrainError> {
    let vocab = shape.last().copied().unwrap_or(0);
    let rows = shape.iter().product::<usize>() / vocab.max(1);
    if vocab == 0 || sequences == 0 || !rows.is_multiple_of(sequences) {
        return Err(TrainError(format!(
            "{rows} rows of logits do not split into {sequences} sequences"
        )));
    }
    let seq_len = rows / sequences;
    let mut targets = Vec::with_capacity(rows);
    let mut tokens = vec![0usize; sequences];
    for r in 0..rows {
        let scored = r < target_ids.len()
            && r < loss_mask.len()
            && loss_mask[r] != 0
            && (target_ids[r] as usize) < vocab;
        if scored {
            targets.push(target_ids[r]);
            tokens[r / seq_len] += 1;
        } else {
            targets.push(MASKED_CE_SKIP);
        }
    }
    Ok(Rows {
        targets,
        tokens,
        seq_len,
    })
}

/// The gradient weight of each row: row `r` of a sequence with
/// `d loss / d logp = g` gets weight `-g`, because the gradient of `logp`
/// with respect to the row's logits is `-(softmax - onehot)`. A row that is
/// not scored gets 0. `first` is the index of the first sequence of `rows`
/// in `d_log_prob`.
fn row_weights(rows: &Rows, d_log_prob: &[f64], first: usize) -> Vec<f32> {
    rows.targets
        .iter()
        .enumerate()
        .map(|(r, &t)| {
            if t == MASKED_CE_SKIP {
                0.0
            } else {
                -d_log_prob[first + r / rows.seq_len] as f32
            }
        })
        .collect()
}

/// Runs the masked cross-entropy kernel on `logits` with one weight per row,
/// writing `(softmax - onehot) * weight` into `grad`, and returns each
/// sequence's log-probability: minus the sum of its rows' cross-entropy.
fn log_probs_and_grad(
    ctx: &WgpuContext,
    logits: &UnifiedTensor,
    rows: &Rows,
    target_buf: &UnifiedTensor,
    weights: &[f32],
    grad: &UnifiedTensor,
    engine: &ComputeEngine,
) -> Result<Vec<f64>, TrainError> {
    let n = rows.targets.len();
    let weight_buf = UnifiedTensor::new(ctx, weights, &[n]);
    let row_loss = UnifiedTensor::empty(ctx, &[n]);
    engine.masked_cross_entropy_weighted(ctx, logits, target_buf, &weight_buf, grad, &row_loss);
    let losses = pollster::block_on(row_loss.to_vec(ctx))
        .map_err(|e| TrainError(format!("reading the log-probabilities failed: {e:?}")))?;
    Ok(losses
        .chunks(rows.seq_len.max(1))
        .map(|seq| -seq.iter().map(|&l| l as f64).sum::<f64>())
        .collect())
}

/// Log-probability of each sequence of `logits` (`[sequences, seq, vocab]`,
/// rows flattened): the sum over the rows where `loss_mask` is 1 of the
/// log-softmax at the target id, with the number of such rows.
///
/// Nothing is recorded for backward.
///
/// # Errors
///
/// If the rows of `logits` do not split into `sequences`, or the readback
/// fails.
pub fn sequence_log_probs(
    logits: &Tensor,
    target_ids: &[u32],
    loss_mask: &[u8],
    sequences: usize,
    engine: &ComputeEngine,
) -> Result<Vec<(f64, usize)>, TrainError> {
    let rows = scored_rows(&logits.data.shape, target_ids, loss_mask, sequences)?;
    let ctx = &logits.ctx;
    let target_buf = UnifiedTensor::from_bytes(
        ctx,
        bytemuck::cast_slice(&rows.targets),
        &[rows.targets.len()],
    );
    let grad = UnifiedTensor::empty(ctx, &logits.data.shape);
    let weights = vec![0.0f32; rows.targets.len()];
    let log_probs = log_probs_and_grad(
        ctx,
        &logits.data,
        &rows,
        &target_buf,
        &weights,
        &grad,
        engine,
    )?;
    Ok(log_probs.into_iter().zip(rows.tokens).collect())
}

/// Log-probability of each of `rows` under `model` as it is now (call it
/// inside [`no_grad`] and, for the reference, [`without_adapters`]).
///
/// `rows` must be equally long; `target_ids` and `loss_mask` hold one entry
/// per row position, rows one after another. An all-attention model runs
/// them as one batch, other models one at a time. Only the scored positions
/// reach `lm_head`, over chunks of rows whose logits and gradient stay within
/// `head_memory_limit` bytes.
fn log_probs_of_rows(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    rows: &[&[u32]],
    target_ids: &[u32],
    loss_mask: &[u8],
    head_memory_limit: u64,
) -> Result<Vec<(f64, usize)>, TrainError> {
    let seq_len = rows.first().map_or(0, |r| r.len());
    if seq_len == 0
        || rows.iter().any(|r| r.len() != seq_len)
        || target_ids.len() != rows.len() * seq_len
        || loss_mask.len() != target_ids.len()
    {
        return Err(TrainError(
            "the rows to score are empty, differ in length or do not match their targets".into(),
        ));
    }
    let per_pass = if rows.len() > 1 && model.supports_batching() {
        rows.len()
    } else {
        1
    };
    let vocab = model.lm_head.out_features();
    let mut out = Vec::with_capacity(rows.len());
    for (i, pass) in rows.chunks(per_pass).enumerate() {
        let span = i * per_pass * seq_len..(i * per_pass + pass.len()) * seq_len;
        let scored = HeadRows::scored(
            &target_ids[span.clone()],
            &loss_mask[span],
            pass.len(),
            vocab,
        )
        .ok_or_else(no_response)?;
        let n = scored.positions.len();
        if n == 0 {
            out.extend(pass.iter().map(|_| (0.0, 0)));
            continue;
        }
        let hidden = scored_hidden(model, engine, pass, None, &scored.positions)?;
        let limit = head_bytes_bound(&hidden.ctx, head_memory_limit);
        let chunk_rows = head_chunk_rows_within(n, vocab, limit).unwrap_or(n);
        let row_loss = chunked_row_losses(
            &model.lm_head,
            &hidden,
            &scored.targets,
            chunk_rows,
            model.logits_scale,
            engine,
        )?;
        let losses = pollster::block_on(row_loss.to_vec(&hidden.ctx))
            .map_err(|e| TrainError(format!("reading the log-probabilities failed: {e:?}")))?;
        out.extend(
            scored
                .ranges
                .iter()
                .map(|r| (log_prob(&losses[r.clone()]), r.len())),
        );
    }
    Ok(out)
}

/// The hidden states `lm_head` takes for the scored `positions` of one forward
/// pass over `rows`: one sequence, or a batch.
fn scored_hidden(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    rows: &[&[u32]],
    dropout_seed: Option<u64>,
    positions: &[u32],
) -> Result<Tensor, TrainError> {
    match rows {
        [row] => model.forward_head_input(engine, row, dropout_seed, Some(positions)),
        _ => model.forward_batch_head_input(engine, rows, dropout_seed, Some(positions)),
    }
    .ok_or_else(no_head_input)
}

/// A sequence's log-probability from the losses of its scored rows.
fn log_prob(losses: &[f32]) -> f64 {
    -losses.iter().map(|&l| f64::from(l)).sum::<f64>()
}

/// Log-probability of each of `rows` under the reference model: `model`
/// with its LoRA adapters switched off, run without recording a graph. The
/// logits of the head are formed in chunks under the default bound,
/// [`default_head_memory_limit`].
///
/// `rows` must be equally long; `target_ids` and `loss_mask` hold one entry
/// per row position, rows one after another.
///
/// # Errors
///
/// If the lengths do not fit, or a readback fails.
pub fn reference_log_probs(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    rows: &[&[u32]],
    target_ids: &[u32],
    loss_mask: &[u8],
) -> Result<Vec<(f64, usize)>, TrainError> {
    reference_within(
        model,
        engine,
        rows,
        target_ids,
        loss_mask,
        default_head_memory_limit(model.lm_head.out_features()),
    )
}

/// [`reference_log_probs`] under the head memory bound `head_memory_limit`.
fn reference_within(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    rows: &[&[u32]],
    target_ids: &[u32],
    loss_mask: &[u8],
    head_memory_limit: u64,
) -> Result<Vec<(f64, usize)>, TrainError> {
    no_grad(|| {
        without_adapters(|| {
            log_probs_of_rows(
                model,
                engine,
                rows,
                target_ids,
                loss_mask,
                head_memory_limit,
            )
        })
    })
}

/// Log-probability of each of `rows` under the policy: `model` with its
/// adapters, run without recording a graph. Arguments as for
/// [`reference_log_probs`].
///
/// # Errors
///
/// As [`reference_log_probs`].
pub fn policy_log_probs(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    rows: &[&[u32]],
    target_ids: &[u32],
    loss_mask: &[u8],
) -> Result<Vec<(f64, usize)>, TrainError> {
    no_grad(|| {
        log_probs_of_rows(
            model,
            engine,
            rows,
            target_ids,
            loss_mask,
            default_head_memory_limit(model.lm_head.out_features()),
        )
    })
}

/// The DPO loss of one pair from its four sequence log-probabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairLoss {
    /// `-log sigmoid(margin)`.
    pub loss: f64,
    /// `beta * (pi_chosen - ref_chosen)`.
    pub chosen_reward: f64,
    /// `beta * (pi_rejected - ref_rejected)`.
    pub rejected_reward: f64,
    /// `chosen_reward - rejected_reward`.
    pub margin: f64,
    /// `d loss / d pi_chosen`, which is `-beta * sigmoid(-margin)`;
    /// `d loss / d pi_rejected` is its negative.
    pub grad_chosen: f64,
}

/// [`PairLoss`] for policy log-probabilities `policy` and reference
/// log-probabilities `reference`, each `(chosen, rejected)`.
pub fn pair_loss(policy: (f64, f64), reference: (f64, f64), beta: f64) -> PairLoss {
    let chosen_reward = beta * (policy.0 - reference.0);
    let rejected_reward = beta * (policy.1 - reference.1);
    let margin = chosen_reward - rejected_reward;
    // -log sigmoid(m) = log(1 + exp(-m)), computed without overflow.
    let loss = if margin >= 0.0 {
        (-margin).exp().ln_1p()
    } else {
        -margin + margin.exp().ln_1p()
    };
    // sigmoid(-m), computed without overflow.
    let sigmoid_neg = if margin >= 0.0 {
        let e = (-margin).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + margin.exp())
    };
    PairLoss {
        loss,
        chosen_reward,
        rejected_reward,
        margin,
        grad_chosen: -beta * sigmoid_neg,
    }
}

/// What [`dpo_loss`] measured for one pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpoPairStats {
    /// The pair's loss and rewards.
    pub loss: PairLoss,
    /// Policy log-probability of the chosen response.
    pub policy_chosen: f64,
    /// Policy log-probability of the rejected response.
    pub policy_rejected: f64,
    /// Scored (response) tokens of both responses.
    pub tokens: usize,
}

/// A differentiable DPO loss, see [`dpo_loss`].
pub struct DpoLoss {
    /// Mean loss over the pairs `[1]`; call `backward` on it.
    pub tensor: Tensor,
    /// The mean loss.
    pub value: f32,
    /// One entry per pair, in order.
    pub pairs: Vec<DpoPairStats>,
}

/// Backward node of [`dpo_loss`]: holds `d loss / d logits` of every
/// forward pass, computed on the GPU with the loss. Backward runs once.
struct DpoNode {
    logits: Vec<Tensor>,
    grads: Vec<UnifiedTensor>,
}

impl AutogradNode for DpoNode {
    fn inputs(&self) -> Vec<Tensor> {
        self.logits.clone()
    }

    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let Some(first) = self.logits.first() else {
            return Vec::new();
        };
        let ctx = &first.ctx;
        let upstream = pollster::block_on(grad.to_vec(ctx))
            .expect("GPU device lost during readback")
            .first()
            .copied()
            .unwrap_or(1.0);
        let unit = (upstream - 1.0).abs() <= f32::EPSILON;
        self.logits
            .iter()
            .zip(&self.grads)
            .map(|(t, g)| {
                if unit && (t.creator.is_some() || !t.requires_grad) {
                    return g.clone();
                }
                let scaled = UnifiedTensor::empty(ctx, &g.shape);
                scaled.set_memory_category(MemoryCategory::Loss);
                engine.copy_tensor(ctx, g, &scaled, 0);
                if !unit {
                    engine.gradient_scale(ctx, &scaled, upstream);
                }
                scaled
            })
            .collect()
    }
}

/// The DPO loss of a batch of preference pairs, as a differentiable scalar:
/// the mean over pairs of `-log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))`.
///
/// `policy` holds the policy logits of one or more forward passes; their
/// sequences, taken in order, alternate chosen and rejected (pair `i` is
/// sequences `2i` and `2i + 1`). `reference` holds the reference
/// log-probability of each sequence in the same order (see
/// [`reference_log_probs`]). The per-row cross-entropy is computed on the
/// GPU, read back and summed per sequence on the host; a second pass of the
/// same kernel writes `d loss / d logits`, which is
/// `-(d loss / d logp) * (softmax - onehot)` on each scored row.
///
/// # Errors
///
/// If the shapes do not fit, the number of sequences is odd or differs
/// from `reference`, a sequence has no scored row, or a readback fails.
// Autograd nodes are shared through `Arc` but used on one thread.
#[allow(clippy::arc_with_non_send_sync)]
pub fn dpo_loss(
    policy: &[ScoredRows<'_>],
    reference: &[f64],
    beta: f32,
    engine: &ComputeEngine,
) -> Result<DpoLoss, TrainError> {
    let ctx = policy
        .first()
        .ok_or_else(|| TrainError("no logits to score".into()))?
        .logits
        .ctx
        .clone();
    let mut passes = Vec::with_capacity(policy.len());
    let mut row_losses = Vec::with_capacity(policy.len());
    let mut tokens: Vec<usize> = Vec::new();
    for p in policy {
        let rows = scored_rows(&p.logits.data.shape, p.target_ids, p.loss_mask, p.sequences)?;
        let n = rows.targets.len();
        let target_buf = UnifiedTensor::from_bytes(&ctx, bytemuck::cast_slice(&rows.targets), &[n]);
        let grad = UnifiedTensor::empty(&ctx, &p.logits.data.shape);
        grad.set_memory_category(MemoryCategory::Loss);
        let weight_buf = UnifiedTensor::zeros(&ctx, &[n]);
        let row_loss = UnifiedTensor::empty(&ctx, &[n]);
        engine.masked_cross_entropy_weighted(
            &ctx,
            &p.logits.data,
            &target_buf,
            &weight_buf,
            &grad,
            &row_loss,
        );
        tokens.extend(&rows.tokens);
        passes.push((rows, target_buf, grad));
        row_losses.push(row_loss);
    }
    let loss_refs: Vec<&UnifiedTensor> = row_losses.iter().collect();
    let all_losses = pollster::block_on(UnifiedTensor::read_many(&ctx, &loss_refs))
        .map_err(|e| TrainError(format!("reading the log-probabilities failed: {e:?}")))?;
    let mut log_probs: Vec<f64> = Vec::new();
    for ((rows, _, _), losses) in passes.iter().zip(all_losses) {
        log_probs.extend(
            losses
                .chunks(rows.seq_len.max(1))
                .map(|seq| -seq.iter().map(|&l| l as f64).sum::<f64>()),
        );
    }
    let (stats, d_log_prob) = score_pairs(&log_probs, &tokens, reference, beta)?;
    let pairs = stats.len();

    let mut first_seq = 0;
    let mut grads = Vec::with_capacity(passes.len());
    for ((p, (rows, target_buf, grad)), row_loss) in policy.iter().zip(passes).zip(row_losses) {
        let weights = row_weights(&rows, &d_log_prob, first_seq);
        let weight_buf = UnifiedTensor::new(&ctx, &weights, &[weights.len()]);
        // Pass 2 only writes `d loss / d logits`; log-probs were read in pass 1,
        // so skip the redundant GPU-to-CPU readback of `row_loss`.
        engine.masked_cross_entropy_weighted(
            &ctx,
            &p.logits.data,
            &target_buf,
            &weight_buf,
            &grad,
            &row_loss,
        );
        first_seq += rows.tokens.len();
        grads.push(grad);
    }

    let value = (stats.iter().map(|s| s.loss.loss).sum::<f64>() / pairs as f64) as f32;
    let node = Arc::new(DpoNode {
        logits: policy.iter().map(|p| p.logits.clone()).collect(),
        grads,
    });
    let tensor = Tensor::with_creator(ctx.clone(), UnifiedTensor::new(&ctx, &[value], &[1]), node);
    Ok(DpoLoss {
        tensor,
        value,
        pairs: stats,
    })
}

/// The stats of each pair from the log-probabilities of the sequences (chosen
/// and rejected alternating) under the policy and the reference, and
/// `d (mean loss) / d logp` of each sequence. `tokens` are the scored
/// positions of each sequence.
fn score_pairs(
    log_probs: &[f64],
    tokens: &[usize],
    reference: &[f64],
    beta: f32,
) -> Result<(Vec<DpoPairStats>, Vec<f64>), TrainError> {
    let sequences = log_probs.len();
    if sequences == 0 || !sequences.is_multiple_of(2) {
        return Err(TrainError(format!(
            "{sequences} sequences do not make up preference pairs"
        )));
    }
    if reference.len() != sequences {
        return Err(TrainError(format!(
            "{} reference log-probabilities for {sequences} sequences",
            reference.len()
        )));
    }
    if tokens.contains(&0) {
        return Err(no_response());
    }

    let pairs = sequences / 2;
    let beta = beta as f64;
    let mut stats = Vec::with_capacity(pairs);
    // d loss / d logp of each sequence, for the mean over pairs.
    let mut d_log_prob = Vec::with_capacity(sequences);
    for i in 0..pairs {
        let (c, r) = (2 * i, 2 * i + 1);
        let loss = pair_loss(
            (log_probs[c], log_probs[r]),
            (reference[c], reference[r]),
            beta,
        );
        d_log_prob.push(loss.grad_chosen / pairs as f64);
        d_log_prob.push(-loss.grad_chosen / pairs as f64);
        stats.push(DpoPairStats {
            loss,
            policy_chosen: log_probs[c],
            policy_rejected: log_probs[r],
            tokens: tokens[c] + tokens[r],
        });
    }
    Ok((stats, d_log_prob))
}

/// The scored positions of each forward pass over `per_pass` sequences of
/// `seq_len` tokens, or the error for a sequence that has none.
fn scored_passes(
    targets: &[u32],
    masks: &[u8],
    seq_len: usize,
    per_pass: usize,
    vocab: usize,
) -> Result<Vec<HeadRows>, TrainError> {
    if seq_len == 0 {
        return Err(no_response());
    }
    let span = per_pass.max(1) * seq_len;
    targets
        .chunks(span)
        .zip(masks.chunks(span))
        .map(|(t, m)| {
            HeadRows::scored(t, m, t.len() / seq_len, vocab)
                .filter(|h| h.ranges.iter().all(|r| !r.is_empty()))
                .ok_or_else(no_response)
        })
        .collect()
}

/// Whether any tensor of `head` takes a gradient.
fn head_trains(head: &Linear) -> bool {
    head.weight.requires_grad
        || head.bias.as_ref().is_some_and(|b| b.requires_grad)
        || head
            .lora
            .as_ref()
            .is_some_and(|l| l.a.requires_grad || l.b.requires_grad)
}

/// Multiplies the rows of each of `ranges` of `grad` (`[rows, width]`) by its
/// weight, in place.
fn scale_rows(
    ctx: &WgpuContext,
    grad: &UnifiedTensor,
    ranges: &[Range<usize>],
    weights: &[f32],
    engine: &ComputeEngine,
) {
    let width = grad.shape.last().copied().unwrap_or(1);
    let row_bytes = width * std::mem::size_of::<f32>();
    for (range, &weight) in ranges.iter().zip(weights) {
        let rows = UnifiedTensor::empty(ctx, &[range.len(), width]);
        let (at, bytes) = (range.start * row_bytes, range.len() * row_bytes);
        engine.copy_tensor_slice(ctx, grad, at, &rows, 0, bytes);
        engine.gradient_scale(ctx, &rows, weight);
        engine.copy_tensor_slice(ctx, &rows, 0, grad, at, bytes);
    }
}

/// The largest stand-in weight of a row: no entry of `(softmax - onehot) *
/// weight` then passes 65,504, the largest f16.
const STAND_IN_WEIGHT_MAX: f32 = 32_768.0;

/// Runs a head that does not train over the rows of one pass, before the
/// weight of any row is known. The gradient of the hidden states is linear in
/// the row weights, so every row takes one stand-in weight and the caller
/// scales each sequence's rows by `weight / stand-in`.
///
/// The stand-in is the largest weight a row can end with, `beta * seed /
/// pairs` (the sigmoid of the pair loss is at most 1), held at
/// [`STAND_IN_WEIGHT_MAX`]. So the logit gradient that the head's backward
/// gets carries the loss scale: a matmul that stores it as f16 then loses no
/// entry that it would keep under the final weights. Returns the pass at the
/// stand-in weight, and that weight.
fn run_frozen_head(
    head: &Linear,
    hidden: &Tensor,
    rows: &HeadRows,
    (beta, seed, pairs): (f32, f32, usize),
    chunk_rows: usize,
    logits_scale: f32,
    engine: &ComputeEngine,
) -> Result<(GpuCrossEntropy, f32), TrainError> {
    let largest = beta * seed / pairs.max(1) as f32;
    // A beta of 0 gives every row the weight 0, and any stand-in serves.
    let stand_in = if largest > 0.0 {
        largest.min(STAND_IN_WEIGHT_MAX)
    } else {
        1.0
    };
    let ce = run_chunked_head(
        head,
        hidden,
        rows.weighted(|_| stand_in),
        chunk_rows,
        logits_scale,
        engine,
    )?;
    Ok((ce, stand_in))
}

/// What `lm_head` did over one pass before the weights of its rows were
/// known.
enum PassRun {
    /// The logits are kept, and the backward through them waits.
    Kept { input: Tensor, logits: Tensor },
    /// A head that does not train ran at a stand-in weight
    /// (`run_frozen_head`), and each sequence's rows are scaled later.
    StoodIn { grad: UnifiedTensor, stand_in: f32 },
    /// Only the losses were read: the head runs again for the gradients.
    Again,
}

/// The stats of the pairs of `passes` (the hidden states and scored positions
/// of each forward pass, whose sequences taken in order alternate chosen and
/// rejected) and `d (seed * mean loss) / d hidden` of each pass. The logits of
/// `lm_head` and their gradient stay within `limit` bytes, and the gradients
/// of a head that trains are added here.
///
/// The weight of a row is known once the log-probabilities of every sequence
/// are. When the rows of all passes fit `limit` together, the head runs once
/// over each pass, and its logits are kept until then. Otherwise it runs over
/// chunks of rows that fit: once for a head that does not train, and twice
/// for one that trains, which adds its own gradients as it runs and so needs
/// the final weights.
fn head_dpo_grads(
    (head, logits_scale): (&Linear, f32),
    passes: &[(Tensor, HeadRows)],
    reference: &[f64],
    beta: f32,
    seed: f32,
    limit: u64,
    engine: &ComputeEngine,
) -> Result<(Vec<DpoPairStats>, Vec<UnifiedTensor>), TrainError> {
    let vocab = head.out_features();
    let chunk_rows = |n: usize| head_chunk_rows_within(n, vocab, limit).unwrap_or(n);
    let all_rows: usize = passes.iter().map(|(_, rows)| rows.positions.len()).sum();
    let whole = head_chunk_rows_within(all_rows, vocab, limit).is_none();
    let trains = head_trains(head);
    let sequences: usize = passes.iter().map(|(_, rows)| rows.ranges.len()).sum();
    let bound = (beta, seed, sequences / 2);
    let ctx = &head.weight.ctx;
    let mut runs = Vec::with_capacity(passes.len());
    let mut row_losses = Vec::with_capacity(passes.len());
    for (hidden, rows) in passes {
        let n = rows.positions.len();
        let (losses, run) = if whole {
            let width = hidden.data.shape.last().copied().unwrap_or(1);
            let table = hidden.data.reshaped(&[n, width]);
            let (input, logits) = forward_rows(
                head,
                &table,
                hidden.requires_grad,
                0..n,
                logits_scale,
                engine,
            );
            // Only the losses are read, and they do not depend on the weights.
            let (grad, losses) = ce_kernel(&logits, &rows.targets, &vec![0.0; n], engine);
            grad.set_memory_category(MemoryCategory::Loss);
            (losses, PassRun::Kept { input, logits })
        } else if trains {
            let losses = chunked_row_losses(
                head,
                hidden,
                &rows.targets,
                chunk_rows(n),
                logits_scale,
                engine,
            )?;
            (losses, PassRun::Again)
        } else {
            let (ce, stand_in) = run_frozen_head(
                head,
                hidden,
                rows,
                bound,
                chunk_rows(n),
                logits_scale,
                engine,
            )?;
            let grad = ce.grad;
            (ce.row_loss, PassRun::StoodIn { grad, stand_in })
        };
        row_losses.push(losses);
        runs.push(run);
    }
    let refs: Vec<&UnifiedTensor> = row_losses.iter().collect();
    let losses = pollster::block_on(UnifiedTensor::read_many(ctx, &refs))
        .map_err(|e| TrainError(format!("reading the log-probabilities failed: {e:?}")))?;
    let mut log_probs = Vec::new();
    let mut tokens = Vec::new();
    for ((_, rows), losses) in passes.iter().zip(&losses) {
        log_probs.extend(rows.ranges.iter().map(|r| log_prob(&losses[r.clone()])));
        tokens.extend(rows.ranges.iter().map(|r| r.len()));
    }
    let (pairs, d_log_prob) = score_pairs(&log_probs, &tokens, reference, beta)?;

    let mut first_seq = 0;
    let mut grads = Vec::with_capacity(passes.len());
    for ((hidden, rows), run) in passes.iter().zip(runs) {
        // The weight of a row is `-d loss / d logp` of its sequence, as in
        // [`row_weights`], times the seed.
        let d_log_prob = &d_log_prob[first_seq..first_seq + rows.ranges.len()];
        first_seq += rows.ranges.len();
        let weight = |s: usize| -d_log_prob[s] as f32 * seed;
        grads.push(match run {
            PassRun::Kept { input, logits } => {
                let spec = rows.weighted(weight);
                let (grad, _) =
                    backward_rows(&input, &logits, (&spec.targets, &spec.weights), engine);
                match grad {
                    Some(grad) => grad.reshaped(&hidden.data.shape),
                    // A placeholder: nothing reads it.
                    None => UnifiedTensor::empty(ctx, &[1]),
                }
            }
            PassRun::StoodIn { grad, stand_in } => {
                if hidden.requires_grad {
                    let weights: Vec<f32> = (0..rows.ranges.len())
                        .map(|s| weight(s) / stand_in)
                        .collect();
                    scale_rows(ctx, &grad, &rows.ranges, &weights, engine);
                }
                grad
            }
            PassRun::Again => {
                let n = rows.positions.len();
                let spec = rows.weighted(weight);
                run_chunked_head(head, hidden, spec, chunk_rows(n), logits_scale, engine)?.grad
            }
        });
    }
    Ok((pairs, grads))
}

/// Result of one preference pair in [`Trainer::train_dpo`] or [`eval_dpo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpoStats {
    /// `-log sigmoid(margin)` of this pair.
    pub loss: f32,
    /// `beta * (pi_chosen - ref_chosen)`.
    pub chosen_reward: f32,
    /// `beta * (pi_rejected - ref_rejected)`.
    pub rejected_reward: f32,
    /// `chosen_reward - rejected_reward`; the pair is ranked correctly when
    /// it is above 0.
    pub margin: f32,
    /// Scored (response) tokens of both responses.
    pub tokens: usize,
    /// Whether the optimizer stepped after this pair.
    pub optimizer_step: bool,
    /// Global gradient norm before clipping, when the optimizer stepped.
    pub grad_norm: Option<f32>,
    /// Learning rate of the optimizer step.
    pub lr: Option<f32>,
}

impl DpoStats {
    fn from_pair(p: &DpoPairStats) -> Self {
        Self {
            loss: p.loss.loss as f32,
            chosen_reward: p.loss.chosen_reward as f32,
            rejected_reward: p.loss.rejected_reward as f32,
            margin: p.loss.margin as f32,
            tokens: p.tokens,
            optimizer_step: false,
            grad_norm: None,
            lr: None,
        }
    }
}

/// Means of [`DpoStats`] over a window of pairs, as logged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpoMeans {
    /// Pairs in the window.
    pub pairs: usize,
    /// Mean loss.
    pub loss: f64,
    /// Mean `beta * log-ratio` of the chosen responses.
    pub rewards_chosen: f64,
    /// Mean `beta * log-ratio` of the rejected responses.
    pub rewards_rejected: f64,
    /// Fraction of pairs whose chosen reward is above the rejected reward.
    pub reward_accuracy: f64,
}

impl DpoMeans {
    /// The means of `stats`, or `None` for an empty window.
    pub fn of(stats: &[DpoStats]) -> Option<Self> {
        if stats.is_empty() {
            return None;
        }
        let n = stats.len() as f64;
        let mean = |f: fn(&DpoStats) -> f32| stats.iter().map(|s| f(s) as f64).sum::<f64>() / n;
        let correct = stats
            .iter()
            .filter(|s| s.chosen_reward > s.rejected_reward)
            .count();
        Some(Self {
            pairs: stats.len(),
            loss: mean(|s| s.loss),
            rewards_chosen: mean(|s| s.chosen_reward),
            rewards_rejected: mean(|s| s.rejected_reward),
            reward_accuracy: correct as f64 / n,
        })
    }
}

/// The chosen and rejected sequences of some pairs, right-padded to one
/// length, as the rows of one forward pass.
struct PaddedPairs {
    inputs: Vec<Vec<u32>>,
    targets: Vec<u32>,
    masks: Vec<u8>,
    padded_len: usize,
}

impl PaddedPairs {
    /// Pair `i` becomes rows `2i` (chosen) and `2i + 1` (rejected). The
    /// padding is excluded from the loss, and causal attention keeps real
    /// tokens from seeing it.
    fn new(chunk: &[PreferencePair], length_bucket: usize) -> Self {
        let seqs: Vec<_> = chunk
            .iter()
            .flat_map(|p| [&p.chosen, &p.rejected])
            .collect();
        let longest = seqs
            .iter()
            .map(|s| s.input_ids.len().min(s.target_ids.len()))
            .max()
            .unwrap_or(0);
        let padded_len = padded_length(longest, seqs.len(), length_bucket);
        let mut inputs = Vec::with_capacity(seqs.len());
        let mut targets = Vec::with_capacity(seqs.len() * padded_len);
        let mut masks = Vec::with_capacity(seqs.len() * padded_len);
        for s in &seqs {
            let len = s.input_ids.len().min(s.target_ids.len());
            let pad = s.input_ids[..len].last().copied().unwrap_or(0);
            let mut row = s.input_ids[..len].to_vec();
            row.resize(padded_len, pad);
            inputs.push(row);
            targets.extend_from_slice(&s.target_ids[..len]);
            targets.resize(targets.len() + padded_len - len, pad);
            masks.extend((0..len).map(|i| s.loss_mask.get(i).copied().unwrap_or(0)));
            masks.resize(masks.len() + padded_len - len, 0);
        }
        Self {
            inputs,
            targets,
            masks,
            padded_len,
        }
    }

    fn rows(&self) -> Vec<&[u32]> {
        self.inputs.iter().map(Vec::as_slice).collect()
    }
}

fn no_response() -> TrainError {
    TrainError("a preference pair has no response token to score".into())
}

/// The DPO loss and rewards of held-out `pairs` under `model` with its
/// adapters, against the same model with them off, without training.
/// Returns one [`DpoStats`] per pair, in order.
///
/// `length_bucket` pads as [`Trainer::length_bucket`] does (0 for the
/// default rule). `pairs_per_pass` pairs run through the model together.
///
/// # Errors
///
/// If a pair has no response token to score, or a readback fails.
pub fn eval_dpo(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    pairs: &[PreferencePair],
    beta: f32,
    length_bucket: usize,
    pairs_per_pass: usize,
) -> Result<Vec<DpoStats>, TrainError> {
    eval_dpo_within(
        model,
        engine,
        pairs,
        beta,
        length_bucket,
        pairs_per_pass,
        default_head_memory_limit(model.lm_head.out_features()),
    )
}

/// [`eval_dpo`] with the logits of `lm_head` and their gradient bounded to
/// `head_memory_limit` bytes (see [`Trainer::with_head_memory_limit`]).
///
/// # Errors
///
/// As [`eval_dpo`].
pub fn eval_dpo_within(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    pairs: &[PreferencePair],
    beta: f32,
    length_bucket: usize,
    pairs_per_pass: usize,
    head_memory_limit: u64,
) -> Result<Vec<DpoStats>, TrainError> {
    let mut out = Vec::with_capacity(pairs.len());
    for chunk in pairs.chunks(pairs_per_pass.max(1)) {
        let padded = PaddedPairs::new(chunk, length_bucket);
        let rows = padded.rows();
        let (targets, masks) = (&padded.targets, &padded.masks);
        let reference = reference_within(model, engine, &rows, targets, masks, head_memory_limit)?;
        let policy =
            no_grad(|| log_probs_of_rows(model, engine, &rows, targets, masks, head_memory_limit))?;
        for (p, r) in policy.chunks(2).zip(reference.chunks(2)) {
            let (Some(pc), Some(pr), Some(rc), Some(rr)) =
                (p.first(), p.get(1), r.first(), r.get(1))
            else {
                return Err(no_response());
            };
            if [pc.1, pr.1].contains(&0) {
                return Err(no_response());
            }
            let loss = pair_loss((pc.0, pr.0), (rc.0, rr.0), beta as f64);
            out.push(DpoStats::from_pair(&DpoPairStats {
                loss,
                policy_chosen: pc.0,
                policy_rejected: pr.0,
                tokens: pc.1 + pr.1,
            }));
        }
    }
    Ok(out)
}

impl Trainer {
    /// Train on preference pairs with the DPO loss at temperature `beta`.
    /// Returns one [`DpoStats`] per pair.
    ///
    /// `grad_accum_steps` counts pairs here: each pair adds
    /// `1 / grad_accum_steps` of its loss gradient, so an optimizer step
    /// applies the gradient of the mean loss over its window. Chosen and
    /// rejected sequences of up to [`MAX_PAIRS_PER_PASS`] pairs run through
    /// the model together on an all-attention model, padded on the right to
    /// a common length; the reference pass runs first, with the adapters off
    /// and nothing recorded.
    ///
    /// # Errors
    ///
    /// If a pair has no response token to score, an 8-bit weight is among
    /// `train_params`, or the optimizer step fails (gradient sync).
    pub fn train_dpo(
        &mut self,
        pairs: &[PreferencePair],
        beta: f32,
        train_params: &[Tensor],
    ) -> Result<Vec<DpoStats>, TrainError> {
        refuse_q8_trainable(train_params)?;
        let mut out = Vec::with_capacity(pairs.len());
        let mut rest = pairs;
        while !rest.is_empty() {
            // Stop each pass at the accumulation boundary.
            let room = self
                .grad_accum_steps
                .saturating_sub(self.step_in_accum)
                .clamp(1, MAX_PAIRS_PER_PASS);
            let (chunk, tail) = rest.split_at(room.min(rest.len()));
            out.extend(self.train_dpo_chunk(chunk, beta, train_params)?);
            rest = tail;
        }
        Ok(out)
    }

    fn train_dpo_chunk(
        &mut self,
        chunk: &[PreferencePair],
        beta: f32,
        train_params: &[Tensor],
    ) -> Result<Vec<DpoStats>, TrainError> {
        self.keep(chunk.len(), || {
            let own = chunk.to_vec();
            Box::new(move |t, params| t.train_dpo_chunk(&own, beta, params).map(drop))
        });
        let padded = PaddedPairs::new(chunk, self.length_bucket);
        let rows = padded.rows();
        let (targets, masks) = (&padded.targets, &padded.masks);
        let per_pass = if rows.len() > 1 && self.model.supports_batching() {
            rows.len()
        } else {
            1
        };
        self.pool_training
            .begin_micro_batch(&self.ctx.device, (per_pass * padded.padded_len) as u64);
        // The head and the loss run on the response positions alone.
        let vocab = self.model.lm_head.out_features();
        let scored = scored_passes(targets, masks, padded.padded_len, per_pass, vocab)?;

        let reference: Vec<f64> = {
            let _tag = self.ctx.memory().scope(MemoryCategory::Activations);
            reference_within(
                &self.model,
                &self.engine,
                &rows,
                targets,
                masks,
                self.head_limit(vocab),
            )?
            .into_iter()
            .map(|(log_prob, _)| log_prob)
            .collect()
        };

        let dropout_seed = Some(self.attention_dropout_seed());
        let passes: Vec<(Tensor, HeadRows)> = {
            let _tag = self.ctx.memory().scope(MemoryCategory::Activations);
            rows.chunks(per_pass)
                .zip(scored)
                .map(|(pass, s)| {
                    let hidden =
                        scored_hidden(&self.model, &self.engine, pass, dropout_seed, &s.positions)?;
                    Ok((hidden, s))
                })
                .collect::<Result<_, TrainError>>()?
        };

        // The loss is the mean over this chunk; the window's update is the
        // mean over grad_accum_steps pairs.
        let mut seed = chunk.len() as f32 / self.grad_accum_steps as f32;
        if let Some(scaler) = self.scaler.as_ref() {
            seed *= scaler.scale_factor();
        }
        let tag = self.ctx.memory().scope(MemoryCategory::Loss);
        let limit = head_bytes_bound(&self.ctx, self.head_limit(vocab));
        let (pairs, grads) = head_dpo_grads(
            (&self.model.lm_head, self.model.logits_scale),
            &passes,
            &reference,
            beta,
            seed,
            limit,
            &self.engine,
        )?;
        {
            let _tag = self.ctx.memory().scope(MemoryCategory::BackwardScratch);
            let weights = self.model.params();
            for ((hidden, _), grad) in passes.iter().zip(grads) {
                // The gradient already carries the seed, and nothing reads the
                // value of the loss node.
                let value = UnifiedTensor::new(&self.ctx, &[0.0], &[1]);
                let root = ce_loss_tensor(hidden, grad, value, Some(1.0));
                backward_pass(&root, &weights, &self.engine)?;
            }
            memory::tag_gradients(train_params);
        }
        drop(tag);

        let mut out: Vec<DpoStats> = pairs.iter().map(DpoStats::from_pair).collect();
        self.losses_finite &= pairs.iter().all(|pair| pair.loss.loss.is_finite());

        self.step_in_accum += chunk.len();
        if self.step_in_accum >= self.grad_accum_steps && !self.running_again {
            let sequences = std::mem::take(&mut self.step_in_accum);
            let mut step = StepStats {
                loss: 0.0,
                tokens: 0,
                optimizer_step: false,
                grad_norm: None,
                lr: None,
            };
            let applied = self.apply_gradients(train_params, sequences, &mut step);
            self.optimizer.zero_grad(train_params);
            applied?;
            if let Some(last) = out.last_mut() {
                last.optimizer_step = step.optimizer_step;
                last.grad_norm = step.grad_norm;
                last.lr = step.lr;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// `-log sigmoid(m)` written the plain way, for moderate `m`.
    fn plain_loss(m: f64) -> f64 {
        -(1.0 / (1.0 + (-m).exp())).ln()
    }

    #[test]
    fn equal_policy_and_reference_give_log_2() {
        let l = pair_loss((-12.0, -9.0), (-12.0, -9.0), 0.1);
        assert_eq!(l.margin, 0.0);
        assert!((l.loss - std::f64::consts::LN_2).abs() < 1e-15, "{l:?}");
        // -beta * sigmoid(0)
        assert!((l.grad_chosen + 0.05).abs() < 1e-15, "{l:?}");
    }

    #[test]
    fn pair_loss_matches_the_formula() {
        // pi_c - ref_c = 2, pi_r - ref_r = -3, beta 0.5: margin 2.5.
        let l = pair_loss((-10.0, -15.0), (-12.0, -12.0), 0.5);
        assert!((l.chosen_reward - 1.0).abs() < 1e-15, "{l:?}");
        assert!((l.rejected_reward + 1.5).abs() < 1e-15, "{l:?}");
        assert!((l.margin - 2.5).abs() < 1e-15, "{l:?}");
        let sigmoid = 1.0 / (1.0 + (-2.5f64).exp());
        assert!((l.loss + sigmoid.ln()).abs() < 1e-14, "{l:?}");
        assert!(
            (l.grad_chosen + 0.5 * (1.0 - sigmoid)).abs() < 1e-14,
            "{l:?}"
        );
    }

    #[test]
    fn pair_loss_gradient_matches_a_central_difference() {
        // d loss / d pi_chosen by differences of the loss in pi_chosen, and
        // d loss / d pi_rejected as its negative, over several betas.
        let reference = (-20.0, -30.0);
        for &beta in &[0.01, 0.1, 0.5, 2.0] {
            for &(c, r) in &[
                (-18.0, -33.0),
                (-25.0, -28.0),
                (-20.0, -30.0),
                (-5.0, -80.0),
            ] {
                let h = 1e-5;
                let at = |c: f64, r: f64| pair_loss((c, r), reference, beta).loss;
                let d_chosen = (at(c + h, r) - at(c - h, r)) / (2.0 * h);
                let d_rejected = (at(c, r + h) - at(c, r - h)) / (2.0 * h);
                let l = pair_loss((c, r), reference, beta);
                assert!(
                    (l.grad_chosen - d_chosen).abs() < 1e-7,
                    "beta {beta} ({c}, {r}): {} vs {d_chosen}",
                    l.grad_chosen
                );
                assert!(
                    (-l.grad_chosen - d_rejected).abs() < 1e-7,
                    "beta {beta} ({c}, {r}): {} vs {d_rejected}",
                    -l.grad_chosen
                );
                assert!((l.loss - plain_loss(l.margin)).abs() < 1e-12, "{l:?}");
            }
        }
    }

    #[test]
    fn beta_zero_gives_no_signal() {
        let l = pair_loss((-3.0, -40.0), (-9.0, -2.0), 0.0);
        assert_eq!(l.chosen_reward, 0.0);
        assert_eq!(l.rejected_reward, 0.0);
        assert_eq!(l.margin, 0.0);
        assert!((l.loss - std::f64::consts::LN_2).abs() < 1e-15, "{l:?}");
        assert_eq!(l.grad_chosen, 0.0);
    }

    #[test]
    fn a_tiny_beta_gives_a_gradient_of_beta_over_two() {
        let l = pair_loss((-3.0, -4.0), (-3.5, -3.0), 1e-9);
        assert!((l.loss - std::f64::consts::LN_2).abs() < 1e-8, "{l:?}");
        assert!((l.grad_chosen + 0.5e-9).abs() < 1e-17, "{l:?}");
    }

    #[test]
    fn pair_loss_is_finite_for_large_margins() {
        let high = pair_loss((0.0, -1e5), (0.0, 0.0), 1.0);
        assert!(high.loss >= 0.0 && high.loss < 1e-30, "{high:?}");
        assert!(high.grad_chosen.abs() < 1e-30, "{high:?}");
        let low = pair_loss((-1e5, 0.0), (0.0, 0.0), 1.0);
        assert!((low.loss - 1e5).abs() < 1e-6, "{low:?}");
        assert!((low.grad_chosen + 1.0).abs() < 1e-15, "{low:?}");
        // A margin beyond what exp overflows on, in both directions.
        let huge = pair_loss((0.0, -1e9), (0.0, 0.0), 10.0);
        assert!(huge.loss.is_finite() && huge.loss == 0.0, "{huge:?}");
        assert_eq!(huge.grad_chosen, 0.0);
        let tiny = pair_loss((-1e9, 0.0), (0.0, 0.0), 10.0);
        assert!(tiny.loss.is_finite() && tiny.loss == 1e10, "{tiny:?}");
        assert_eq!(tiny.grad_chosen, -10.0);
    }

    #[test]
    fn row_weights_follow_the_pair_gradients() {
        // Two sequences of 4 rows: rows 1 and 2 scored in the first, row 3
        // in the second; targets 7 mark nothing special besides the skip.
        let rows = Rows {
            targets: vec![
                MASKED_CE_SKIP,
                7,
                7,
                MASKED_CE_SKIP,
                MASKED_CE_SKIP,
                MASKED_CE_SKIP,
                MASKED_CE_SKIP,
                7,
            ],
            tokens: vec![2, 1],
            seq_len: 4,
        };
        // dL/dlogp of the chosen sequence is -0.05, of the rejected +0.05.
        let w = row_weights(&rows, &[-0.05, 0.05], 0);
        assert_eq!(w, vec![0.0, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, -0.05]);
        // With an offset into the list of sequences.
        let w = row_weights(&rows, &[9.0, 9.0, -0.5, 0.5], 2);
        assert_eq!(w, vec![0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5]);
    }

    #[test]
    fn scored_rows_mask_the_prompt_and_the_padding() {
        // Two sequences of 3 rows over a vocabulary of 10.
        let rows = scored_rows(&[2, 3, 10], &[1, 2, 3, 4, 5, 6], &[0, 1, 1, 1, 0, 0], 2)
            .expect("rows split");
        assert_eq!(rows.seq_len, 3);
        assert_eq!(rows.tokens, vec![2, 1]);
        assert_eq!(
            rows.targets,
            vec![MASKED_CE_SKIP, 2, 3, 4, MASKED_CE_SKIP, MASKED_CE_SKIP]
        );
        // A target outside the vocabulary is not scored.
        let rows = scored_rows(&[1, 2, 4], &[1, 9], &[1, 1], 1).expect("rows split");
        assert_eq!(rows.targets, vec![1, MASKED_CE_SKIP]);
        // Rows that do not split into the sequences are an error.
        assert!(scored_rows(&[2, 3, 10], &[0; 6], &[1; 6], 4).is_err());
        assert!(scored_rows(&[2, 3, 10], &[0; 6], &[1; 6], 0).is_err());
    }

    #[test]
    fn padded_pairs_alternate_chosen_and_rejected() {
        let a = PreferencePair::from_tokens(&[10, 11], &[20, 21], &[30], 16).expect("fits");
        let b = PreferencePair::from_tokens(&[12, 13], &[22], &[32, 33, 34], 16).expect("fits");
        let padded = PaddedPairs::new(&[a, b], 1);
        // The longest input is the last rejected one: 12, 13, 32, 33.
        assert_eq!(padded.padded_len, 4);
        assert_eq!(padded.inputs.len(), 4);
        assert_eq!(padded.targets.len(), 16);
        assert_eq!(padded.masks.len(), 16);
        // Pair 0 chosen: input 10 11 20, target 11 20 21, padded with 20.
        assert_eq!(padded.inputs[0], vec![10, 11, 20, 20]);
        assert_eq!(&padded.targets[..4], &[11, 20, 21, 20]);
        assert_eq!(&padded.masks[..4], &[0, 1, 1, 0]);
        // Pair 0 rejected: input 10 11, target 11 30, padded with 11.
        assert_eq!(padded.inputs[1], vec![10, 11, 11, 11]);
        assert_eq!(&padded.targets[4..8], &[11, 30, 11, 11]);
        assert_eq!(&padded.masks[4..8], &[0, 1, 0, 0]);
        // Pair 1 chosen: input 12 13, target 13 22.
        assert_eq!(padded.inputs[2], vec![12, 13, 13, 13]);
        assert_eq!(&padded.masks[8..12], &[0, 1, 0, 0]);
        // Pair 1 rejected fills the row: input 12 13 32 33, target 13 32 33 34.
        assert_eq!(padded.inputs[3], vec![12, 13, 32, 33]);
        assert_eq!(&padded.targets[12..16], &[13, 32, 33, 34]);
        assert_eq!(&padded.masks[12..16], &[0, 1, 1, 1]);
    }

    #[test]
    fn means_count_a_pair_as_correct_only_when_chosen_wins() {
        let stat = |c: f32, r: f32| DpoStats {
            loss: 0.5,
            chosen_reward: c,
            rejected_reward: r,
            margin: c - r,
            tokens: 4,
            optimizer_step: false,
            grad_norm: None,
            lr: None,
        };
        let m = DpoMeans::of(&[
            stat(1.0, 0.0),
            stat(0.0, 0.0),
            stat(-1.0, 1.0),
            stat(2.0, 1.0),
        ])
        .expect("a window");
        assert_eq!(m.pairs, 4);
        assert_eq!(m.reward_accuracy, 0.5);
        assert!((m.rewards_chosen - 0.5).abs() < 1e-12, "{m:?}");
        assert!((m.rewards_rejected - 0.5).abs() < 1e-12, "{m:?}");
        assert!((m.loss - 0.5).abs() < 1e-12, "{m:?}");
        assert!(DpoMeans::of(&[]).is_none());
    }

    const WIDTH: usize = 16;
    const CLASSES: usize = 50;
    const SEQ_LEN: usize = 13;

    /// Deterministic values in `[-1, 1)`.
    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.5 - 1.0)
            .collect()
    }

    /// A frozen head, or a trained one with a bias and a LoRA adapter.
    fn test_head(ctx: &Arc<WgpuContext>, trains: bool) -> Linear {
        let leaf = |data: Vec<f32>, shape: &[usize]| {
            let data = UnifiedTensor::new(ctx, &data, shape);
            if trains {
                Tensor::new(ctx.clone(), data)
            } else {
                Tensor::frozen(ctx.clone(), data)
            }
        };
        let mut head = Linear::new(leaf(values(WIDTH * CLASSES, 1), &[WIDTH, CLASSES]));
        if trains {
            head.bias = Some(leaf(values(CLASSES, 2), &[CLASSES]));
            head.lora = Some(ferrotensor_graph::LoRAAdapter {
                a: leaf(values(WIDTH * 4, 3), &[WIDTH, 4]),
                b: leaf(values(4 * CLASSES, 4), &[4, CLASSES]),
                alpha: 8.0,
                rank: 4,
            });
        }
        head
    }

    fn grads_of(ctx: &Arc<WgpuContext>, head: &Linear) -> Vec<Vec<f32>> {
        let mut tensors = vec![head.weight.clone()];
        tensors.extend(head.bias.clone());
        if let Some(lora) = &head.lora {
            tensors.extend([lora.a.clone(), lora.b.clone()]);
        }
        tensors
            .iter()
            .filter_map(|t| {
                let grad = t.grad.borrow();
                grad.as_ref()
                    .map(|g| pollster::block_on(g.to_vec(ctx)).expect("readback"))
            })
            .collect()
    }

    /// `got` is `seed * whole` to within 1e-6 of its largest entry.
    fn assert_seeded(got: &[f32], whole: &[f32], seed: f32, what: &str) {
        assert_eq!(got.len(), whole.len(), "{what}: size");
        let largest = whole.iter().fold(0.0f32, |m, &w| m.max((seed * w).abs()));
        let worst = got
            .iter()
            .zip(whole)
            .fold(0.0f32, |m, (&g, &w)| m.max((g - seed * w).abs()));
        assert!(largest > 0.0, "{what} is all zero");
        assert!(
            worst <= 1e-6 * largest,
            "{what} differs by {worst}, its largest entry is {largest}"
        );
    }

    /// `x` stored as f16 and read back, rounding to the nearest, ties to even,
    /// with subnormals kept.
    fn through_f16(x: f32) -> f32 {
        let exponent = ((x.to_bits() >> 23) & 0xff) as i32 - 127;
        let ulp = 2f32.powi(exponent.max(-14) - 10);
        (x / ulp).round_ties_even() * ulp
    }

    /// A frozen head's backward runs before the weight of any row is known.
    /// The logit gradient it gets must still carry the loss scale, as the
    /// unchunked gradient did: a cooperative-matrix kernel stores it as f16,
    /// where an entry under about 3e-8 becomes zero.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_frozen_head_backpropagates_at_the_scale_of_the_loss() {
        const V: usize = 8;
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        // With the identity as the head, the logits are the hidden states and
        // the gradient of the hidden states is what the head's backward got.
        let identity: Vec<f32> = (0..V * V)
            .map(|i| if i % (V + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let identity = UnifiedTensor::new(&ctx, &identity, &[V, V]);
        let head = Linear::new(Tensor::frozen(ctx.clone(), identity));
        // Every row has the logits 0, -4, ..., -28: probabilities down to 7e-13.
        let logits: Vec<f32> = (0..4 * V).map(|i| -4.0 * (i % V) as f32).collect();
        let hidden = Tensor::new(ctx.clone(), UnifiedTensor::new(&ctx, &logits, &[4, V]));
        // A chosen and a rejected sequence of two rows each.
        let targets = [0u32, 3, 1, 2];
        let rows = HeadRows::scored(&targets, &[1; 4], 2, V).expect("two sequences");
        let z: f64 = (0..V).map(|k| (-4.0 * k as f64).exp()).sum();
        let softmax_minus_onehot = |row: usize, k: usize| {
            let onehot = f64::from(u8::from(k == targets[row] as usize));
            (-4.0 * k as f64).exp() / z - onehot
        };

        for (beta, seed) in [(0.5, 4096.0), (0.1, 0.25), (0.5, 262_144.0), (0.0, 1.0)] {
            let largest: f32 = beta * seed;
            let scale = if largest > 0.0 {
                largest.min(32_768.0)
            } else {
                1.0
            };
            for chunk in [1, 3, 4] {
                let what = format!("beta {beta}, seed {seed}, chunks of {chunk}");
                let (ce, stand_in) =
                    run_frozen_head(&head, &hidden, &rows, (beta, seed, 1), chunk, 1.0, &engine)
                        .expect("head");
                let got = pollster::block_on(ce.grad.to_vec(&ctx)).expect("readback");
                let losses = pollster::block_on(ce.row_loss.to_vec(&ctx)).expect("readback");
                let log_probs: Vec<f64> = rows
                    .ranges
                    .iter()
                    .map(|r| log_prob(&losses[r.clone()]))
                    .collect();
                // The weights the unchunked gradient had when the head ran
                // backward.
                let (_, d_log_prob) =
                    score_pairs(&log_probs, &[2, 2], &[0.0, 4.0], beta).expect("pair");

                let mut lost_at_weight_1 = 0;
                for (i, &ours) in got.iter().enumerate() {
                    let (row, k) = (i / V, i % V);
                    let entry = softmax_minus_onehot(row, k);
                    let want = f64::from(scale) * entry;
                    assert!(
                        (f64::from(ours) - want).abs() <= 1e-4 * want.abs(),
                        "{what}: row {row} class {k}: {ours} vs {want}"
                    );
                    let true_weight = -d_log_prob[row / 2] as f32 * seed;
                    let base = true_weight * entry as f32;
                    assert!(ours.abs() <= 65_504.0, "{what}: {ours} is past f16");
                    if through_f16(base) != 0.0 {
                        assert!(
                            through_f16(ours) != 0.0,
                            "{what}: row {row} class {k}: the unchunked gradient {base} \
                             survives f16, ours {ours} does not"
                        );
                        lost_at_weight_1 += usize::from(through_f16(entry as f32) == 0.0);
                    }
                }
                if seed == 4096.0 {
                    assert!(lost_at_weight_1 > 0, "{what}: the case shows nothing");
                }
                assert_eq!(stand_in, scale, "{what}");
            }
        }
    }

    /// A head that trains runs once over each pass when the rows of all
    /// passes fit the bound together, and twice when only each pass does.
    #[test]
    #[ignore = "needs a GPU"]
    fn rows_that_fit_together_run_a_training_head_once() {
        // Two passes of a chosen and a rejected sequence, four rows each.
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let passes: Vec<(Tensor, HeadRows)> = (0..2)
            .map(|p| {
                let data = UnifiedTensor::new(&ctx, &values(4 * WIDTH, p), &[4, WIDTH]);
                let rows = HeadRows::scored(&[1, 2, 3, 4], &[1; 4], 2, CLASSES).expect("rows");
                (Tensor::new(ctx.clone(), data), rows)
            })
            .collect();
        let dispatches = |run: &dyn Fn()| {
            ctx.synchronize();
            let before = ctx.gpu_counters();
            run();
            ctx.synchronize();
            ctx.gpu_counters().since(&before).dispatches
        };
        let step = |rows: usize| {
            // A head of its own, so that no earlier gradients are added to.
            let head = test_head(&ctx, true);
            let limit = (rows * CLASSES) as u64 * crate::HEAD_LOGIT_BYTES_PER_VALUE;
            let reference = [-3.0, -4.0, -5.0, -6.0];
            dispatches(&|| {
                head_dpo_grads((&head, 1.0), &passes, &reference, 0.5, 1.0, limit, &engine)
                    .expect("gradients");
            })
        };
        let head = test_head(&ctx, true);
        let forwards = dispatches(&|| {
            for (hidden, _) in &passes {
                head.forward(&engine, hidden);
            }
        });
        assert!(forwards > 0);
        assert_eq!(step(8) + forwards, step(4));
    }

    /// The chunked head of a DPO step gives the losses of the pairs, the
    /// gradient of the hidden states and those of a head that trains, as the
    /// whole logits of every position give them: for chunks of one row, of 7
    /// and of a whole pass, with a frozen head (one run over the chunks) and
    /// with one that trains (two), and for a bound that holds every row (one
    /// run over each pass).
    #[test]
    #[ignore = "needs a GPU"]
    fn chunked_dpo_grads_equal_those_of_the_whole_logits() {
        // Two passes of a chosen and a rejected sequence each, the sequences
        // scored from these tokens on.
        const FROM: [usize; 4] = [4, 9, 0, 12];
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let hidden = values(4 * SEQ_LEN * WIDTH, 5);
        let targets: Vec<u32> = (0..4 * SEQ_LEN)
            .map(|i| ((i * 7 + 3) % CLASSES) as u32)
            .collect();
        let mask: Vec<u8> = (0..4 * SEQ_LEN)
            .map(|i| u8::from(i % SEQ_LEN >= FROM[i / SEQ_LEN]))
            .collect();
        let reference = [-30.0, -41.0, -55.0, -4.5];
        let (beta, seed) = (0.5, 0.5);
        let span = |pass: usize| pass * 2 * SEQ_LEN..(pass + 1) * 2 * SEQ_LEN;
        let leaf = |data: Vec<f32>| {
            let rows = data.len() / WIDTH;
            Tensor::new(ctx.clone(), UnifiedTensor::new(&ctx, &data, &[rows, WIDTH]))
        };
        let grad = |t: &Tensor| {
            let grad = t.grad.borrow();
            let grad = grad.as_ref().expect("a gradient");
            pollster::block_on(grad.to_vec(&ctx)).expect("readback")
        };

        for trains in [false, true] {
            let head = test_head(&ctx, trains);
            let full: Vec<Tensor> = (0..2)
                .map(|p| leaf(hidden[span(p).start * WIDTH..span(p).end * WIDTH].to_vec()))
                .collect();
            let logits: Vec<Tensor> = full.iter().map(|h| head.forward(&engine, h)).collect();
            let rows: Vec<ScoredRows<'_>> = logits
                .iter()
                .enumerate()
                .map(|(p, logits)| ScoredRows {
                    logits,
                    target_ids: &targets[span(p)],
                    loss_mask: &mask[span(p)],
                    sequences: 2,
                })
                .collect();
            let whole = dpo_loss(&rows, &reference, beta, &engine).expect("loss");
            whole.tensor.backward(&engine);
            let whole_head = grads_of(&ctx, &head);
            assert_eq!(whole_head.len(), if trains { 4 } else { 0 });

            // The last bound holds every row of both passes: the whole path.
            for chunk in [1, 7, 2 * SEQ_LEN, 4 * SEQ_LEN] {
                let head = test_head(&ctx, trains);
                let passes: Vec<(Tensor, HeadRows)> = (0..2)
                    .map(|p| {
                        let scored =
                            HeadRows::scored(&targets[span(p)], &mask[span(p)], 2, CLASSES)
                                .expect("two sequences");
                        let gathered = scored
                            .positions
                            .iter()
                            .flat_map(|&i| {
                                let at = (span(p).start + i as usize) * WIDTH;
                                hidden[at..at + WIDTH].to_vec()
                            })
                            .collect();
                        (leaf(gathered), scored)
                    })
                    .collect();
                let limit = (chunk * CLASSES) as u64 * crate::HEAD_LOGIT_BYTES_PER_VALUE;
                let (pairs, grads) = head_dpo_grads(
                    (&head, 1.0),
                    &passes,
                    &reference,
                    beta,
                    seed,
                    limit,
                    &engine,
                )
                .expect("gradients");
                let what = format!("head trains: {trains}, chunks of {chunk}");

                assert_eq!(pairs.len(), whole.pairs.len(), "{what}");
                for (got, want) in pairs.iter().zip(&whole.pairs) {
                    assert_eq!(got.tokens, want.tokens, "{what}");
                    assert!(
                        (got.loss.loss - want.loss.loss).abs() <= 1e-6 * want.loss.loss,
                        "{what}: loss {} vs {}",
                        got.loss.loss,
                        want.loss.loss
                    );
                }
                for (p, ((_, scored), got)) in passes.iter().zip(&grads).enumerate() {
                    let got = pollster::block_on(got.to_vec(&ctx)).expect("readback");
                    let whole = grad(&full[p]);
                    // A position without a loss has no gradient.
                    let mut at_scored = Vec::new();
                    for (row, chunk) in whole.chunks(WIDTH).enumerate() {
                        if scored.positions.contains(&(row as u32)) {
                            at_scored.extend_from_slice(chunk);
                        } else {
                            assert!(chunk.iter().all(|&g| g == 0.0), "{what}: row {row}");
                        }
                    }
                    assert_seeded(&got, &at_scored, seed, &format!("{what}: hidden {p}"));
                }
                let got_head = grads_of(&ctx, &head);
                assert_eq!(got_head.len(), whole_head.len(), "{what}");
                for (i, (got, whole)) in got_head.iter().zip(&whole_head).enumerate() {
                    assert_seeded(got, whole, seed, &format!("{what}: head tensor {i}"));
                }
            }
        }
    }
}
