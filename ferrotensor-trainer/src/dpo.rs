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
//! [`eval_dpo`] scores held-out pairs.

use crate::data::PreferencePair;
use crate::{memory, padded_length, refuse_q8_trainable, StepStats, TrainError, Trainer};
use ferrotensor_autograd::{no_grad, without_adapters, AutogradNode, Tensor};
use ferrotensor_backend::{
    ComputeEngine, MemoryCategory, UnifiedTensor, WgpuContext, MASKED_CE_SKIP,
};
use ferrotensor_graph::lfm::Lfm2Model;
use std::sync::Arc;

/// The DPO temperature used when none is given.
pub const DEFAULT_BETA: f32 = 0.1;

/// The most pairs that run through the model in one forward pass: each pair
/// is two sequences with full logits, so a longer accumulation window is
/// split into passes of this many pairs.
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
    let grad = UnifiedTensor::empty_with_dtype(ctx, &logits.data.shape, logits.data.dtype);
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
/// them as one batch, other models one at a time.
fn log_probs_of_rows(
    model: &Lfm2Model,
    engine: &ComputeEngine,
    rows: &[&[u32]],
    target_ids: &[u32],
    loss_mask: &[u8],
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
    if rows.len() > 1 && model.supports_batching() {
        let logits = model.forward_batch(engine, rows);
        return sequence_log_probs(&logits, target_ids, loss_mask, rows.len(), engine);
    }
    let mut out = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let span = i * seq_len..(i + 1) * seq_len;
        let logits = model.forward(engine, row, 0, None, None);
        out.extend(sequence_log_probs(
            &logits,
            &target_ids[span.clone()],
            &loss_mask[span],
            1,
            engine,
        )?);
    }
    Ok(out)
}

/// Log-probability of each of `rows` under the reference model: `model`
/// with its LoRA adapters switched off, run without recording a graph.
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
    no_grad(|| without_adapters(|| log_probs_of_rows(model, engine, rows, target_ids, loss_mask)))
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
    no_grad(|| log_probs_of_rows(model, engine, rows, target_ids, loss_mask))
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
                let scaled = UnifiedTensor::empty_with_dtype(ctx, &g.shape, g.dtype);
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
        let logits = &p.logits.data;
        let grad = UnifiedTensor::empty_with_dtype(&ctx, &logits.shape, logits.dtype);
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
        return Err(TrainError(
            "a preference pair has no response token to score".into(),
        ));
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
    let mut out = Vec::with_capacity(pairs.len());
    for chunk in pairs.chunks(pairs_per_pass.max(1)) {
        let padded = PaddedPairs::new(chunk, length_bucket);
        let rows = padded.rows();
        let reference = reference_log_probs(model, engine, &rows, &padded.targets, &padded.masks)?;
        let policy = policy_log_probs(model, engine, &rows, &padded.targets, &padded.masks)?;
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
        let padded = PaddedPairs::new(chunk, self.length_bucket);
        let rows = padded.rows();
        let (targets, masks, padded_len) = (&padded.targets, &padded.masks, padded.padded_len);

        let reference: Vec<f64> = {
            let _tag = self.ctx.memory().scope(MemoryCategory::Activations);
            reference_log_probs(&self.model, &self.engine, &rows, targets, masks)?
                .into_iter()
                .map(|(log_prob, _)| log_prob)
                .collect()
        };

        let dropout_seed = Some(self.attention_dropout_seed());
        self.watched(|trainer| {
            trainer.dpo_step(
                chunk,
                &rows,
                (targets, masks, padded_len),
                &reference,
                beta,
                dropout_seed,
                train_params,
            )
        })
    }

    /// The policy passes of one DPO micro-batch, their backward pass, and an
    /// optimizer step when the window is full.
    #[expect(
        clippy::too_many_arguments,
        reason = "one micro-batch's padded rows, its reference and its settings"
    )]
    fn dpo_step(
        &mut self,
        chunk: &[PreferencePair],
        rows: &[&[u32]],
        (targets, masks, padded_len): (&[u32], &[u8], usize),
        reference: &[f64],
        beta: f32,
        dropout_seed: Option<u64>,
        train_params: &[Tensor],
    ) -> Result<Vec<DpoStats>, TrainError> {
        let batched = rows.len() > 1 && self.model.supports_batching();
        let logits: Vec<Tensor> = {
            let _tag = self.ctx.memory().scope(MemoryCategory::Activations);
            if batched {
                vec![self
                    .model
                    .forward_batch_with_dropout(&self.engine, rows, dropout_seed)]
            } else {
                rows.iter()
                    .map(|row| {
                        self.model.forward_with_dropout(
                            &self.engine,
                            row,
                            0,
                            None,
                            None,
                            dropout_seed,
                        )
                    })
                    .collect()
            }
        };
        for l in &logits {
            memory::tag_loss(l);
        }
        let tag = self.ctx.memory().scope(MemoryCategory::Loss);
        let scored: Vec<ScoredRows<'_>> = if batched {
            vec![ScoredRows {
                logits: &logits[0],
                target_ids: targets,
                loss_mask: masks,
                sequences: rows.len(),
            }]
        } else {
            logits
                .iter()
                .enumerate()
                .map(|(i, l)| ScoredRows {
                    logits: l,
                    target_ids: &targets[i * padded_len..(i + 1) * padded_len],
                    loss_mask: &masks[i * padded_len..(i + 1) * padded_len],
                    sequences: 1,
                })
                .collect()
        };
        let loss = dpo_loss(&scored, reference, beta, &self.engine)?;
        self.window_loss_not_finite |= loss.pairs.iter().any(|p| !p.loss.loss.is_finite());

        // dpo_loss is the mean over this chunk; the window's update is the
        // mean over grad_accum_steps pairs.
        let mut seed = chunk.len() as f32 / self.grad_accum_steps as f32;
        if let Some(scaler) = self.scaler.as_ref() {
            seed *= scaler.scale_factor();
        }
        *loss.tensor.grad.borrow_mut() = Some(UnifiedTensor::new(&self.ctx, &[seed], &[1]));
        {
            let _tag = self.ctx.memory().scope(MemoryCategory::BackwardScratch);
            loss.tensor.backward(&self.engine);
            memory::tag_gradients(train_params);
            for l in &logits {
                memory::tag_loss(l);
            }
        }
        drop(tag);

        let mut out: Vec<DpoStats> = loss.pairs.iter().map(DpoStats::from_pair).collect();

        self.step_in_accum += chunk.len();
        if self.step_in_accum >= self.grad_accum_steps {
            self.step_in_accum = 0;
            let mut step = StepStats {
                loss: 0.0,
                tokens: 0,
                optimizer_step: false,
                grad_norm: None,
                lr: None,
            };
            let applied = self.apply_gradients(train_params, &mut step);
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
}
