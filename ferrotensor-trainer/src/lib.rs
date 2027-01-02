//! Training loop for Ferrotensor language models.
//!
//! [`Trainer`] runs forward, a response-masked cross-entropy loss
//! ([`masked_cross_entropy`]), backward and an optimizer step on an
//! [`Lfm2Model`] (Llama-style or LFM2), with gradient accumulation, global
//! gradient-norm clipping, an optional learning-rate schedule, an optional loss
//! scaler and a prototype of file-based gradient
//! averaging. [`data`] builds SFT and
//! pretraining datasets, [`checkpoint`] saves and restores LoRA adapters and
//! optimizer state, [`peft`] converts adapters to and from the Hugging Face
//! PEFT format, [`merge`] folds an adapter into the base weights, [`gguf`]
//! writes a model as a GGUF file for llama.cpp,
//! [`pissa`] starts an adapter from the top singular triplets of its weight,
//! [`pretrain`] writes a randomly initialised model and exports trained
//! weights as a Hugging Face checkpoint, [`classify`] fine-tunes a decoder with LoRA as a sequence
//! classifier ([`ClassifierTrainer`]), and [`snapshot`] saves a run while it
//! trains and continues it exactly.

use ferrotensor_autograd::{AutogradNode, FlatGrads, LRScheduler, Optimizer, Tensor};
use ferrotensor_backend::pool::PoolTraining;
use ferrotensor_backend::{
    with_fused_adamw, ComputeEngine, DType, MemoryCategory, UnifiedTensor, WgpuContext,
    MASKED_CE_SKIP, SUM_SQUARES_CHUNK,
};
use ferrotensor_graph::lfm::Lfm2Model;
use std::path::PathBuf;
use std::sync::Arc;

use head_loss::{check_row_split, head_bytes_bound, no_head_input, run_chunked_head};

pub mod checkpoint;
pub mod classify;
pub mod data;
pub mod demo;
pub mod digest;
pub mod distributed;
pub mod dpo;
pub mod gguf;
mod head_loss;
pub mod memory;
pub mod merge;
pub mod peft;
pub mod pissa;
pub mod pretrain;
pub mod scaler;
pub mod snapshot;
pub mod stall;

pub use classify::{ClassifierStepStats, ClassifierTrainer};
pub use data::{
    build_sft_example, Batch, DataLoader, Dataset, PreferencePair, PreferenceRecord, SftRow,
    TextDataset, TrainingExample, SFT_ROW_SHAPE,
};
pub use demo::{print_banner, run_demo, DemoConfig};
pub use dpo::{DpoMeans, DpoStats};
pub use scaler::{GradScaler, GradScalerStats};
pub use stall::{StallGuard, DEFAULT_STALL_LIMIT};

pub use distributed::FileGradSyncConfig;
pub use head_loss::{
    chunked_head_cross_entropy, chunked_head_loss, default_head_memory_limit,
    head_bytes_within_binding, head_chunk_rows, head_chunk_rows_within, max_whole_head_rows,
    max_whole_head_rows_within, supervised_head_loss, HEAD_CHUNK_FLOOR_ROWS, HEAD_CHUNK_MIN_BYTES,
    HEAD_CHUNK_ROWS, HEAD_LOGIT_BYTES_PER_VALUE,
};

/// Result of one [`Trainer::train_step_masked`] call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepStats {
    /// Mean cross-entropy over the supervised tokens of this sequence.
    pub loss: f32,
    /// Number of supervised (unmasked) target tokens.
    pub tokens: usize,
    /// Whether this call completed an accumulation window and updated the
    /// parameters (`false` while accumulating or when a loss scaler found
    /// non-finite gradients).
    pub optimizer_step: bool,
    /// Global L2 norm of the gradients before clipping, when the optimizer
    /// stepped.
    pub grad_norm: Option<f32>,
    /// Learning rate used for the optimizer step.
    pub lr: Option<f32>,
}

/// Error from a training step.
#[derive(Debug)]
pub struct TrainError(pub String);

impl std::fmt::Display for TrainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TrainError {}

/// Runs optimization steps on a model.
pub struct Trainer {
    /// The model being trained.
    pub model: Lfm2Model,
    /// Optimizer applied to the trainable parameters.
    pub optimizer: Box<dyn Optimizer>,
    /// GPU context.
    pub ctx: Arc<WgpuContext>,
    /// Kernel engine.
    pub engine: Arc<ComputeEngine>,
    /// Clip the global gradient norm to this value before each step.
    pub clip_grad_norm: Option<f32>,
    /// Micro-batches (sequences) per optimizer step.
    pub grad_accum_steps: usize,
    /// Micro-batches accumulated so far in the current window.
    pub step_in_accum: usize,
    /// Dynamic loss scaler. [`new`](Self::new) sets one where the
    /// cooperative-matrix kernels run: they round gradients to f16, where
    /// small ones vanish. Until the step the gradients carry the scale.
    pub scaler: Option<GradScaler>,
    /// Multi-process gradient averaging through a shared directory.
    pub distributed_grad_sync: Option<FileGradSyncConfig>,
    /// Windows averaged across processes; names each window's directory.
    distributed_sync_count: usize,
    /// Folder joined inside `distributed_grad_sync.sync_dir` for one run,
    /// with the `sync_dir` it belongs to.
    distributed_run_dir: Option<(PathBuf, PathBuf)>,
    /// Learning-rate schedule, advanced once per optimizer step (before it
    /// is read, so step `k` uses the schedule's rate at `k`).
    pub lr_scheduler: Option<Box<dyn LRScheduler>>,
    /// A micro-batch is right-padded to a multiple of this many tokens (with
    /// the padding excluded from the loss). Causal attention keeps real
    /// tokens from seeing the padding, so results are unchanged, but a
    /// coarser bucket makes GPU buffer sizes repeat and reuses them, at the
    /// price of rows that carry nothing. 1 pads to the longest sequence of
    /// the micro-batch and no further. The default, 0, picks per micro-batch
    /// (see [`padded_length`]): a micro-batch of up to
    /// [`SMALL_BATCH_SEQUENCES`] sequences is padded to a multiple of
    /// [`SMALL_BATCH_BUCKET`], because its kernels are cheap enough that
    /// creating buffers of a new size and building their bind groups on
    /// every micro-batch costs more than the padded rows, and a larger
    /// micro-batch is padded to its longest sequence.
    pub length_bucket: usize,
    /// Run `lm_head` and the loss only on the supervised positions, so the
    /// vocab-sized matmul skips prompt and padding rows in forward and
    /// backward (see
    /// [`with_supervised_head_rows`](Self::with_supervised_head_rows)).
    pub head_on_supervised_rows: bool,
    /// Rows per chunk when `lm_head` and the loss run over row chunks:
    /// `Some(rows)` always chunks, `None` (the default) chunks only when the
    /// logits would pass [`head_memory_limit`](Self::head_memory_limit) (see
    /// [`with_head_chunk_rows`](Self::with_head_chunk_rows)).
    pub head_chunk_rows: Option<usize>,
    /// Most bytes of GPU memory the logits of `lm_head` and their gradient
    /// may take, or `None` (the default) for
    /// [`default_head_memory_limit`] of the head's vocabulary (see
    /// [`with_head_memory_limit`](Self::with_head_memory_limit)).
    pub head_memory_limit: Option<u64>,
    /// Run seed for attention dropout. Each forward pass draws its masks
    /// from this seed, the rank, the optimizer step and the position in the
    /// accumulation window (see
    /// [`attention_dropout_seed`](Self::attention_dropout_seed)), so a run is
    /// reproducible and a resumed run (with
    /// [`set_optimizer_steps`](Self::set_optimizer_steps)) draws the same
    /// masks as an uninterrupted one. Has no effect when the model's
    /// attention dropout is 0.
    pub dropout_seed: u64,
    /// Leave each micro-batch's per-row losses on the GPU and read them all
    /// at once when the accumulation window ends (see
    /// [`with_deferred_loss_readback`](Self::with_deferred_loss_readback)).
    pub defer_loss_readback: bool,
    optimizer_step_count: usize,
    /// Stops the run when it can no longer train (see [`StallGuard`]).
    pub stall_guard: StallGuard,
    /// The passes of the open window and their sequences.
    kept: Vec<(usize, Pass)>,
    /// Whether the kept passes run again, so that the last one does not end the window.
    running_again: bool,
    /// Whether the losses of the open window are finite.
    losses_finite: bool,
    /// Optimizer steps skipped in a row with a loss that is not finite.
    skipped_in_a_row: u32,
    /// Whether those skips turned the cooperative-matrix kernels off.
    coop_disabled: bool,
    /// Per-row loss buffers of the current window, not yet read back.
    pending_rows: Vec<UnifiedTensor>,
    /// Stats of the sequences trained so far and not yet returned, in order.
    deferred: Vec<DeferredStats>,
    /// With deferred readback, the submission that ended the previous
    /// micro-batch's backward pass; the next backward waits for it.
    backward_mark: Option<u64>,
    /// The choice of [`with_fused_optim`](Self::with_fused_optim); `None`
    /// follows the accumulation window.
    fused_optim: Option<bool>,
    /// Dropped last, when the tensors of the other fields are back.
    pool_training: PoolTraining,
}

/// A sequence's [`StepStats`], with its loss still on the GPU until `rows`
/// is read.
#[derive(Clone)]
struct DeferredStats {
    stats: StepStats,
    /// The index of the sequence's per-row losses in
    /// `Trainer::pending_rows`, and its rows there.
    rows: Option<(usize, std::ops::Range<usize>)>,
}

/// An optimizer step whose gradient norm is still on the GPU.
struct PendingStep {
    grads: Vec<UnifiedTensor>,
    /// The gradients in one buffer, when the optimizer steps from one.
    packed: Option<FlatGrads>,
    /// The norm's partial sums until they are read; `None` also when there is
    /// no element to sum.
    partials: Option<UnifiedTensor>,
    /// Whether the fused kernel does the updates.
    fused: bool,
}

/// A forward and backward pass of a window, to run it again on the same rows.
type Pass = Box<dyn Fn(&mut Trainer, &[Tensor]) -> Result<(), TrainError>>;

/// Optimizer steps skipped in a row with a loss that is not finite, after
/// which the cooperative-matrix kernels are turned off and training continues
/// on the f32 kernels.
pub const COOP_FALLBACK_SKIPS: u32 = 3;

/// The most sequences in a micro-batch that is padded to a multiple of
/// [`SMALL_BATCH_BUCKET`] when [`Trainer::length_bucket`] is 0.
pub const SMALL_BATCH_SEQUENCES: usize = 2;

/// The bucket a micro-batch of up to [`SMALL_BATCH_SEQUENCES`] sequences is
/// padded to when [`Trainer::length_bucket`] is 0.
pub const SMALL_BATCH_BUCKET: usize = 32;

/// The length a micro-batch whose longest sequence has `longest` tokens and
/// that holds `sequences` sequences is padded to, for a
/// [`Trainer::length_bucket`] of `length_bucket` (0 for the default rule).
pub fn padded_length(longest: usize, sequences: usize, length_bucket: usize) -> usize {
    let bucket = match length_bucket {
        0 if sequences <= SMALL_BATCH_SEQUENCES => SMALL_BATCH_BUCKET,
        0 => 1,
        bucket => bucket,
    };
    longest.div_ceil(bucket) * bucket
}

/// A sequence's mean loss over its `tokens` supervised positions, summed in
/// f64 as [`masked_cross_entropy`] does.
fn mean_loss(per_row: &[f32], tokens: usize) -> f32 {
    let sum: f64 = per_row.iter().map(|&l| l as f64).sum();
    (sum / tokens.max(1) as f64) as f32
}

/// Stats of a step with no supervised tokens.
const EMPTY_STATS: StepStats = StepStats {
    loss: 0.0,
    tokens: 0,
    optimizer_step: false,
    grad_norm: None,
    lr: None,
};

/// The error for an 8-bit weight among the parameters to train. A frozen
/// 8-bit base weight lets the gradient through to the adapters, but has no
/// gradient of its own, so a trainable base cannot be stored at 8 bits.
pub(crate) fn refuse_q8_trainable<'a>(
    params: impl IntoIterator<Item = &'a Tensor>,
) -> Result<(), TrainError> {
    if params.into_iter().any(|p| p.data.dtype == DType::Q8) {
        return Err(TrainError(
            "an 8-bit weight is among the parameters to train: 8-bit base weights are \
             frozen, so train LoRA adapters on them, or load the base weights without 8-bit storage"
                .into(),
        ));
    }
    Ok(())
}

/// Runs backward from the `loss` of a pass over `weights`, and releases the
/// graph on the way unless ops made one of the weights.
///
/// # Errors
///
/// If the pass needs an op that was released before.
pub(crate) fn backward_pass(
    loss: &Tensor,
    weights: &[Tensor],
    engine: &ComputeEngine,
) -> Result<(), TrainError> {
    // Those ops belong to the caller, and the next pass of the accumulation
    // window needs them too.
    if weights.iter().any(|weight| weight.creator.is_some()) {
        loss.backward(engine);
        return Ok(());
    }
    loss.backward_release(engine)
        .map_err(|e| TrainError(e.to_string()))
}

impl Trainer {
    /// A trainer with no clipping, accumulation or schedule, and a
    /// [`scaler`](Self::scaler) only where the kernels need one.
    pub fn new(
        model: Lfm2Model,
        optimizer: Box<dyn Optimizer>,
        ctx: Arc<WgpuContext>,
        engine: Arc<ComputeEngine>,
    ) -> Self {
        Self {
            pool_training: ctx.pool.training(),
            model,
            optimizer,
            ctx,
            scaler: GradScaler::for_engine(&engine),
            engine,
            clip_grad_norm: None,
            grad_accum_steps: 1,
            step_in_accum: 0,
            distributed_grad_sync: None,
            distributed_sync_count: 0,
            distributed_run_dir: None,
            lr_scheduler: None,
            length_bucket: 0,
            head_on_supervised_rows: true,
            head_chunk_rows: None,
            head_memory_limit: None,
            dropout_seed: 0,
            defer_loss_readback: false,
            fused_optim: None,
            optimizer_step_count: 0,
            stall_guard: StallGuard::default(),
            kept: Vec::new(),
            running_again: false,
            losses_finite: true,
            skipped_in_a_row: 0,
            coop_disabled: false,
            pending_rows: Vec::new(),
            deferred: Vec::new(),
            backward_mark: None,
        }
    }

    /// Read the losses of a whole accumulation window back at once, when it
    /// ends, instead of after each micro-batch, so training never waits for
    /// the GPU in between. [`train_batch`](Self::train_batch) then returns
    /// each sequence's stats on the call that ends its window (and none on
    /// the calls before); [`take_deferred_stats`](Self::take_deferred_stats)
    /// returns the rest of an unfinished window, and [`flush`](Self::flush)
    /// also takes its step.
    pub fn with_deferred_loss_readback(mut self) -> Self {
        self.defer_loss_readback = true;
        self
    }

    /// Pad every micro-batch to a multiple of `tokens`, whatever its size
    /// (see [`length_bucket`](Self::length_bucket)); 0 restores the
    /// per-micro-batch default.
    pub fn with_length_bucket(mut self, tokens: usize) -> Self {
        self.length_bucket = tokens;
        self
    }

    /// Run `lm_head` and the loss on every position (`false`) or only on the
    /// supervised ones (`true`, the default). The loss and every gradient are
    /// those of the full computation, whose gradient is zero at the other
    /// positions; only the work of the vocab-sized matmul and the memory of
    /// the logits shrink.
    pub fn with_supervised_head_rows(mut self, enabled: bool) -> Self {
        self.head_on_supervised_rows = enabled;
        self
    }

    /// Run `lm_head` and the loss over chunks of `rows` rows, whatever the
    /// size of the logits, so that only one chunk's logits and their
    /// gradient exist at a time. The loss and every gradient are those of
    /// the unchunked computation; only the memory and the number of
    /// vocab-sized kernel launches change. 0 restores the default, which
    /// chunks by the memory bound of
    /// [`with_head_memory_limit`](Self::with_head_memory_limit).
    pub fn with_head_chunk_rows(mut self, rows: usize) -> Self {
        self.head_chunk_rows = (rows > 0).then_some(rows);
        self
    }

    /// Bound the logits of `lm_head` and their gradient to `bytes` of GPU
    /// memory. A micro-batch whose rows would take more runs the head and the
    /// loss over chunks of rows (at most [`HEAD_CHUNK_ROWS`], at least one),
    /// with one chunk's logits alive at a time; the loss and every gradient
    /// are those of the unchunked computation. A bound above what the device
    /// can bind is lowered to it. Without one the bound is
    /// [`default_head_memory_limit`]: 128 MiB, and never less than 256 rows.
    /// [`with_head_chunk_rows`](Self::with_head_chunk_rows) sets the rows per
    /// chunk instead.
    pub fn with_head_memory_limit(mut self, bytes: u64) -> Self {
        self.head_memory_limit = Some(bytes);
        self
    }

    /// Clip the global gradient L2 norm to `max_norm`.
    pub fn with_clip_grad_norm(mut self, max_norm: f32) -> Self {
        self.clip_grad_norm = Some(max_norm);
        self
    }

    /// Accumulate gradients over `steps` sequences per optimizer step. Each
    /// sequence's loss is divided by `steps`, so the update matches the mean
    /// over the window.
    pub fn with_grad_accum_steps(mut self, steps: usize) -> Self {
        self.grad_accum_steps = steps.max(1);
        self
    }

    /// Choose whether AdamW updates run as the fused step
    /// ([`with_fused_adamw`]): one dispatch per parameter tensor, which
    /// unscales and clips the gradient as it reads it, with no packed copy of
    /// the gradients or weights, and the gradients released after the step.
    /// The default is on when [`grad_accum_steps`](Self::grad_accum_steps)
    /// is 1. It runs at the steps where the optimizer
    /// [`supports_fused_step`](Optimizer::supports_fused_step), as `AdamW`
    /// does; any other gets its gradients unscaled and clipped as with this
    /// off.
    pub fn with_fused_optim(mut self, on: bool) -> Self {
        self.fused_optim = Some(on);
        self
    }

    /// Whether the fused step is on (see
    /// [`with_fused_optim`](Self::with_fused_optim)).
    pub fn uses_fused_optim(&self) -> bool {
        self.fused_optim.unwrap_or(self.grad_accum_steps == 1)
    }

    /// Scale the loss before backward, and run a step whose gradients overflow
    /// again at a lower scale.
    /// Replaces the [`scaler`](Self::scaler) of [`new`](Self::new).
    pub fn with_grad_scaler(mut self, scaler: GradScaler) -> Self {
        self.scaler = Some(scaler);
        self
    }

    /// Stop with an error after `limit` optimizer steps in a row that were
    /// skipped, or that had a non-finite loss (default
    /// [`DEFAULT_STALL_LIMIT`]; 0 never stops).
    pub fn with_stall_limit(mut self, limit: u32) -> Self {
        self.stall_guard = StallGuard::new(limit);
        self
    }

    /// Average gradients across processes before each optimizer step.
    pub fn with_file_grad_sync(mut self, cfg: FileGradSyncConfig) -> Self {
        self.distributed_grad_sync = Some(cfg);
        self
    }

    /// Set the learning rate from `scheduler` before each optimizer step.
    pub fn with_lr_scheduler(mut self, scheduler: Box<dyn LRScheduler>) -> Self {
        self.lr_scheduler = Some(scheduler);
        self
    }

    /// Seed the attention-dropout masks with `seed` (see
    /// [`dropout_seed`](Self::dropout_seed)).
    pub fn with_dropout_seed(mut self, seed: u64) -> Self {
        self.dropout_seed = seed;
        self
    }

    /// The attention-dropout step seed for the next forward pass:
    /// [`derive_seed`](ferrotensor_graph::dropout::derive_seed) of the run
    /// seed, this process's rank, the optimizer step and the position in the
    /// accumulation window. Layers derive their own seeds from it.
    pub fn attention_dropout_seed(&self) -> u64 {
        let rank = self.distributed_grad_sync.as_ref().map_or(0, |c| c.rank);
        ferrotensor_graph::dropout::derive_seed(&[
            self.dropout_seed,
            rank as u64,
            self.optimizer_step_count as u64,
            self.step_in_accum as u64,
        ])
    }

    /// Optimizer steps taken so far.
    pub fn optimizer_steps(&self) -> usize {
        self.optimizer_step_count
    }

    /// Restore the optimizer-step counter (and advance the LR schedule to
    /// match) when resuming from a checkpoint.
    pub fn set_optimizer_steps(&mut self, steps: usize) {
        if let Some(s) = self.lr_scheduler.as_mut() {
            while s.current_step() < steps {
                s.step();
            }
        }
        self.optimizer_step_count = steps;
    }

    /// Train on one sequence with every target supervised.
    pub fn train_step(
        &mut self,
        input_ids: &[u32],
        target_ids: &[u32],
        train_params: &[Tensor],
    ) -> Result<StepStats, TrainError> {
        self.train_step_masked(input_ids, target_ids, None, train_params)
    }

    /// Train on one sequence, optionally ignoring target positions via `loss_mask`.
    /// `loss_mask` is aligned with `target_ids` (`1` = include, `0` = ignore).
    ///
    /// Gradients accumulate into `train_params`; every `grad_accum_steps`
    /// calls they are (optionally) synced, clipped and applied, then cleared.
    ///
    /// The loss is read back before this returns, whether or not
    /// [`defer_loss_readback`](Self::defer_loss_readback) is on.
    pub fn train_step_masked(
        &mut self,
        input_ids: &[u32],
        target_ids: &[u32],
        loss_mask: Option<&[u8]>,
        train_params: &[Tensor],
    ) -> Result<StepStats, TrainError> {
        self.train_sequence(input_ids, target_ids, loss_mask, train_params)?;
        // The stats of earlier sequences still deferred stay for
        // `train_batch`; this one's are the last.
        self.read_pending_losses();
        Ok(self.deferred.pop().map_or(EMPTY_STATS, |d| d.stats))
    }

    /// [`train_step_masked`](Self::train_step_masked) with the sequence's
    /// stats left in `self.deferred`.
    fn train_sequence(
        &mut self,
        input_ids: &[u32],
        target_ids: &[u32],
        loss_mask: Option<&[u8]>,
        train_params: &[Tensor],
    ) -> Result<(), TrainError> {
        refuse_q8_trainable(train_params)?;
        let len = input_ids.len().min(target_ids.len());
        let padded_len = padded_length(len, 1, self.length_bucket);
        let mut inputs = input_ids[..len].to_vec();
        let mut targets = target_ids[..len].to_vec();
        let mut mask = match loss_mask {
            Some(mask) => (0..len)
                .map(|i| mask.get(i).copied().unwrap_or(0))
                .collect(),
            None => vec![1u8; len],
        };
        self.keep(1, || {
            let row = (inputs.clone(), targets.clone(), mask.clone());
            Box::new(move |t, params| t.train_sequence(&row.0, &row.1, Some(&row.2), params))
        });
        let pad = inputs.last().copied().unwrap_or(0);
        inputs.resize(padded_len, pad);
        targets.resize(padded_len, pad);
        mask.resize(padded_len, 0);

        self.pool_training
            .begin_micro_batch(&self.ctx.device, padded_len as u64);
        let dropout_seed = Some(self.attention_dropout_seed());
        let head = self.supervised_head_rows(&targets, &mask, 1);
        let out = {
            let _tag = self.ctx.memory().scope(MemoryCategory::Activations);
            self.forward_to_head(
                Tokens::One(&inputs),
                dropout_seed,
                head.as_ref(),
                padded_len,
            )?
        };
        let labels = match &head {
            Some(head) => Labels::Gathered(head),
            None => Labels::Full(targets.as_slice(), mask.as_slice()),
        };
        self.loss_and_step(out, labels, 1, true, train_params)
    }

    /// The supervised positions of `sequences` equally long padded
    /// sequences, when running `lm_head` on those alone saves work: `None`
    /// with the option off, with no supervised position (the full path
    /// records the empty stats), or with every position supervised.
    fn supervised_head_rows(
        &self,
        targets: &[u32],
        masks: &[u8],
        sequences: usize,
    ) -> Option<HeadRows> {
        if !self.head_on_supervised_rows {
            return None;
        }
        let vocab = self.model.lm_head.out_features();
        HeadRows::select(targets, masks, sequences, vocab)
    }

    /// Rows per chunk for a head of `rows` rows over `vocab` classes, or
    /// `None` when the logits are formed whole.
    fn head_chunk(&self, rows: usize, vocab: usize) -> Option<usize> {
        match self.head_chunk_rows {
            Some(chunk) => (rows > chunk).then_some(chunk),
            None => head_chunk_rows_within(
                rows,
                vocab,
                head_bytes_bound(&self.ctx, self.head_limit(vocab)),
            ),
        }
    }

    /// The head memory bound for `vocab` classes: the one set, else the
    /// default.
    fn head_limit(&self, vocab: usize) -> u64 {
        self.head_memory_limit
            .unwrap_or_else(|| default_head_memory_limit(vocab))
    }

    /// The forward pass up to the loss: the logits, or, when the head runs
    /// over row chunks, the hidden states that `lm_head` projects. `head`
    /// picks the rows as in [`forward_head_rows`](Lfm2Model::forward_head_rows);
    /// `positions` is the number of rows without it. The blocks run once:
    /// whether the head is chunked is decided before they do.
    ///
    /// # Errors
    /// If the model cannot give its hidden states for a chunked head, which
    /// [`Lfm2Model::supports_head_input`] rules out before the blocks run.
    fn forward_to_head(
        &self,
        tokens: Tokens<'_>,
        dropout_seed: Option<u64>,
        head: Option<&HeadRows>,
        positions: usize,
    ) -> Result<HeadOut, TrainError> {
        let rows = head.map_or(positions, |h| h.positions.len());
        let vocab = Some(self.model.lm_head.out_features());
        let head_rows = head.map(|h| h.positions.as_slice());
        let chunk_rows = vocab
            .filter(|_| self.model.supports_head_input())
            .and_then(|v| self.head_chunk(rows, v));
        if let Some(chunk_rows) = chunk_rows {
            let hidden = match tokens {
                Tokens::One(ids) => {
                    self.model
                        .forward_head_input(&self.engine, ids, dropout_seed, head_rows)
                }
                Tokens::Batch(batch, lens) => head_rows
                    .and_then(|rows| {
                        self.model.forward_batch_head_input_packed(
                            &self.engine,
                            (batch, lens),
                            dropout_seed,
                            rows,
                        )
                    })
                    .or_else(|| {
                        self.model.forward_batch_head_input(
                            &self.engine,
                            batch,
                            dropout_seed,
                            head_rows,
                        )
                    }),
            };
            let hidden = hidden.ok_or_else(no_head_input)?;
            return Ok(HeadOut::Hidden { hidden, chunk_rows });
        }
        let logits = match (tokens, head_rows) {
            (Tokens::One(ids), Some(rows)) => {
                self.model
                    .forward_head_rows(&self.engine, ids, dropout_seed, rows)
            }
            (Tokens::One(ids), None) => {
                self.model
                    .forward_with_dropout(&self.engine, ids, 0, None, None, dropout_seed)
            }
            (Tokens::Batch(batch, lens), Some(rows)) => self
                .model
                .forward_batch_head_rows_packed(&self.engine, (batch, lens), dropout_seed, rows)
                .unwrap_or_else(|| {
                    self.model
                        .forward_batch_head_rows(&self.engine, batch, dropout_seed, rows)
                }),
            (Tokens::Batch(batch, _), None) => {
                self.model
                    .forward_batch_with_dropout(&self.engine, batch, dropout_seed)
            }
        };
        Ok(HeadOut::Logits(logits))
    }

    /// The loss of a forward pass over `sequences` sequences of `logits`,
    /// its backward pass, and an optimizer step when the window is full.
    /// Each sequence's stats go to `self.deferred` with its loss left on the
    /// GPU; `empty_stats` records zero stats when no token is supervised.
    fn loss_and_step(
        &mut self,
        out: HeadOut,
        labels: Labels<'_>,
        sequences: usize,
        empty_stats: bool,
        train_params: &[Tensor],
    ) -> Result<(), TrainError> {
        if let HeadOut::Logits(logits) = &out {
            memory::tag_loss(logits);
        }
        let tag = self.ctx.memory().scope(MemoryCategory::Loss);
        // Seed backward with d(total)/d(loss): the accumulation average
        // times the loss scale. The kernel applies it to the gradient, so
        // backward never reads it back.
        let mut seed = 1.0 / self.grad_accum_steps as f32;
        if let Some(scaler) = self.scaler.as_ref() {
            seed *= scaler.scale_factor();
        }
        let ce = match (&out, labels) {
            (HeadOut::Logits(logits), Labels::Full(targets, masks)) => {
                masked_ce_on_gpu(logits, targets, masks, sequences, seed, &self.engine)
            }
            (HeadOut::Logits(logits), Labels::Gathered(head)) => {
                head.cross_entropy(logits, seed, &self.engine)
            }
            // The head's own gradients are added here, chunk by chunk; the
            // loss node below carries the hidden states' gradient.
            (HeadOut::Hidden { hidden, chunk_rows }, labels) => {
                let head = &self.model.lm_head;
                let vocab = head.out_features();
                let width = hidden.data.shape.last().copied().unwrap_or(1).max(1);
                let rows = hidden.data.shape.iter().product::<usize>() / width;
                let spec = head_spec(rows, vocab, labels, sequences, seed)?;
                match spec {
                    Some(spec) => Some(run_chunked_head(
                        head,
                        hidden,
                        spec,
                        *chunk_rows,
                        self.model.logits_scale,
                        &self.engine,
                    )?),
                    None => None,
                }
            }
        };
        if let Some(ce) = ce {
            let index = self.pending_rows.len();
            for (range, &tokens) in ce.ranges.iter().zip(&ce.tokens) {
                self.deferred.push(DeferredStats {
                    stats: StepStats {
                        tokens,
                        ..EMPTY_STATS
                    },
                    rows: Some((index, range.clone())),
                });
            }
            self.pending_rows.push(ce.row_loss);
            // Nothing reads the loss tensor's value: only the gradient
            // flows back from it.
            let value = UnifiedTensor::new(&self.ctx, &[0.0], &[1]);
            let loss = ce_loss_tensor(out.input(), ce.grad, value, Some(seed));
            *loss.grad.borrow_mut() = Some(UnifiedTensor::new(&self.ctx, &[seed], &[1]));
            // Without a readback the host can run several micro-batches
            // ahead of a busy GPU, and the pool can trim none of their idle
            // buffers until the GPU catches up. Waiting here for the
            // previous backward pass keeps the host one micro-batch ahead
            // (this forward is already submitted and keeps the GPU busy).
            if let Some(mark) = self.backward_mark.take() {
                self.ctx
                    .try_wait_for_submission(mark)
                    .map_err(|e| TrainError(e.to_string()))?;
            }
            // No op reads the logits in backward, so with the graph as their
            // only owner they make room for the gradients.
            drop(out);
            let _tag = self.ctx.memory().scope(MemoryCategory::BackwardScratch);
            backward_pass(&loss, &self.model.params(), &self.engine)?;
            if self.defer_loss_readback && self.step_in_accum + sequences < self.grad_accum_steps {
                self.backward_mark = Some(self.ctx.submission_mark());
            }
            memory::tag_gradients(train_params);
        } else if empty_stats {
            self.deferred.push(DeferredStats {
                stats: EMPTY_STATS,
                rows: None,
            });
        }
        drop(tag);

        self.step_in_accum += sequences;
        if self.step_in_accum >= self.grad_accum_steps && !self.running_again {
            self.finish_window(train_params)?;
        }
        Ok(())
    }

    /// Whether a window whose gradients overflow may run again. Processes that average their
    /// gradients skip its step instead: each of them knows only its own rows and losses.
    fn may_run_again(&self) -> bool {
        self.scaler.is_some() && self.distributed_grad_sync.is_none()
    }

    /// Keeps the `pass` of the window over `sequences` that begins now.
    fn keep(&mut self, sequences: usize, pass: impl FnOnce() -> Pass) {
        if self.running_again {
            return;
        }
        if self.step_in_accum == 0 {
            self.kept.clear();
            self.losses_finite = true;
        }
        if self.may_run_again() {
            self.kept.push((sequences, pass()));
        }
    }

    /// The gradients of a window of `sequences` and their norm. When that is not finite but the
    /// losses are, the window runs again at a lower loss scale, until it fits or the scale is 1.
    fn window_norm(
        &mut self,
        train_params: &[Tensor],
        sequences: usize,
    ) -> Result<(Option<PendingStep>, f32), TrainError> {
        let kept = std::mem::take(&mut self.kept);
        // A window resumed from a checkpoint is not kept as a whole.
        let whole = kept.iter().map(|(n, _)| n).sum::<usize>() == sequences;
        let before = self.scaler.as_ref().map_or(0, GradScaler::reruns);
        loop {
            let mut pending = self.dispatch_grad_norm(train_params, sequences)?;
            let partials = pending.as_mut().and_then(|step| step.partials.take());
            let norm = self.read_losses_and_norm(partials);
            let again = !norm.is_finite() && self.losses_finite && whole && self.may_run_again();
            if !again || !self.scaler.as_mut().is_some_and(GradScaler::back_off) {
                self.tell_reruns(before);
                return Ok((pending, norm));
            }
            drop(pending);
            self.optimizer.zero_grad(train_params);
            let stats = self.deferred.len();
            self.running_again = true;
            let ran = kept
                .iter()
                .try_for_each(|(_, pass)| pass(self, train_params));
            self.running_again = false;
            self.step_in_accum = 0;
            // The losses are those of the first time.
            self.deferred.truncate(stats);
            ran?;
            self.average_open_window(train_params, sequences);
        }
    }

    /// Says that a step ran again, of `before` reruns in the run: aloud the first time.
    fn tell_reruns(&self, before: u64) {
        let Some(scaler) = self.scaler.as_ref().filter(|s| s.reruns() > before) else {
            return;
        };
        let level = if before == 0 {
            log::Level::Warn
        } else {
            log::Level::Info
        };
        log::log!(
            level,
            "the gradients overflowed: the step ran again on the same rows, {} time(s), and \
             the loss scale is {} now",
            scaler.reruns() - before,
            scaler.scale_factor()
        );
    }

    /// Makes the gradients of a window that ends before it is full the mean of its `sequences`,
    /// each of which added `1 / grad_accum_steps` of its own.
    fn average_open_window(&self, train_params: &[Tensor], sequences: usize) {
        if sequences < self.grad_accum_steps {
            let rescale = self.grad_accum_steps as f32 / sequences as f32;
            for param in train_params {
                if let Some(grad) = param.grad.borrow().as_ref() {
                    self.engine.gradient_scale(&self.ctx, grad, rescale);
                }
            }
        }
    }

    /// Takes the optimizer step of the open window, puts it into the stats of
    /// the window's last sequence, and clears the gradients.
    fn finish_window(&mut self, train_params: &[Tensor]) -> Result<(), TrainError> {
        let sequences = std::mem::take(&mut self.step_in_accum);
        // The norm is dispatched before the losses are read, so one
        // readback brings both and the step waits for the GPU once.
        let window = self.window_norm(train_params, sequences);
        // Still there after an error.
        self.read_pending_losses();
        let mut stats = self.deferred.pop().map_or(EMPTY_STATS, |d| d.stats);
        let applied = window.and_then(|(pending, scaled_norm)| match pending {
            Some(pending) => self.apply_update(train_params, pending, scaled_norm, &mut stats),
            None => Ok(()),
        });
        self.optimizer.zero_grad(train_params);
        self.deferred.push(DeferredStats { stats, rows: None });
        applied
    }

    /// Take the optimizer step of an unfinished window (the last sequences or
    /// pairs of a run), with the mean gradient of those it holds. Returns the
    /// stats not returned before, the last of them with the step (its
    /// `tokens` are 0 when every sequence was returned before), or nothing
    /// when no window is open.
    ///
    /// Processes that average their gradients all have to call it until it
    /// returns nothing: one without sequences takes the steps of the others.
    ///
    /// # Errors
    ///
    /// If the optimizer step or the gradient sync fails.
    pub fn flush(&mut self, train_params: &[Tensor]) -> Result<Vec<StepStats>, TrainError> {
        let sync = self.grad_sync_of_run()?;
        if self.step_in_accum == 0 {
            let Some(cfg) = sync else {
                return Ok(Vec::new());
            };
            let others =
                crate::distributed::others_have_sequences(&cfg, self.distributed_sync_count)
                    .map_err(|e| TrainError(format!("distributed grad sync failed: {e}")))?;
            if !others {
                self.distributed_sync_count += 1;
                return Ok(Vec::new());
            }
            let _tag = self.ctx.memory().scope(MemoryCategory::Gradients);
            for param in train_params {
                let zeros = UnifiedTensor::zeros(&self.ctx, &param.data.shape);
                *param.grad.borrow_mut() = Some(zeros);
            }
        } else if sync.is_none() {
            // Between processes the average makes up for that.
            self.average_open_window(train_params, self.step_in_accum);
        }
        self.finish_window(train_params)?;
        Ok(self.take_read_stats())
    }

    /// Reads the losses still on the GPU into their deferred stats.
    fn read_pending_losses(&mut self) {
        self.read_losses_and_norm(None);
    }

    /// Reads every per-row loss buffer of the window, and the `partials` of a
    /// pending step's gradient norm, in one readback. Fills in the deferred
    /// sequences' mean losses, summed in f64 as [`masked_cross_entropy`] does,
    /// and returns the norm, 0 without partial sums.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn read_losses_and_norm(&mut self, partials: Option<UnifiedTensor>) -> f32 {
        let mut buffers: Vec<&UnifiedTensor> = self.pending_rows.iter().collect();
        buffers.extend(&partials);
        if buffers.is_empty() {
            return 0.0;
        }
        let mut read = pollster::block_on(UnifiedTensor::read_many(&self.ctx, &buffers))
            .expect("GPU device lost during readback");
        self.backward_mark = None;
        // The partial sums came last.
        let norm = partials
            .and_then(|_| read.pop())
            .map_or(0.0, |sums| norm_of_partials(&sums));
        for d in &mut self.deferred {
            if let Some((index, rows)) = d.rows.take() {
                d.stats.loss = mean_loss(&read[index][rows], d.stats.tokens);
                self.losses_finite &= d.stats.loss.is_finite();
            }
        }
        self.pending_rows.clear();
        norm
    }

    /// The stats of every sequence trained and not yet returned, with their
    /// losses read back now: what is left of an unfinished window when
    /// [`defer_loss_readback`](Self::defer_loss_readback) is on.
    pub fn take_deferred_stats(&mut self) -> Vec<StepStats> {
        self.read_pending_losses();
        self.deferred.drain(..).map(|d| d.stats).collect()
    }

    /// The stats whose losses have been read, in order, leaving the rest
    /// (all of them are read first unless the readback is deferred).
    fn take_read_stats(&mut self) -> Vec<StepStats> {
        if !self.defer_loss_readback {
            self.read_pending_losses();
        }
        let read = self
            .deferred
            .iter()
            .position(|d| d.rows.is_some())
            .unwrap_or(self.deferred.len());
        self.deferred.drain(..read).map(|d| d.stats).collect()
    }

    /// Packs `grads` into one buffer when the optimizer can step from one and
    /// they fit in one; the buffer lives for one step.
    fn pack_flat_grads(&self, grads: &[UnifiedTensor]) -> Option<FlatGrads> {
        if grads.len() < 2
            || !self.optimizer.supports_flat_step()
            || grads.iter().any(|g| g.dtype != DType::FP32)
        {
            return None;
        }
        let sizes: Vec<usize> = grads.iter().map(|g| g.shape.iter().product()).collect();
        let _tag = self.ctx.memory().scope(MemoryCategory::OptimizerState);
        let packed = FlatGrads::new(&self.ctx, &sizes)?;
        packed.pack(&self.ctx, &self.engine, grads).ok()?;
        Some(packed)
    }

    /// Counts a skipped optimizer step, and after
    /// [`COOP_FALLBACK_SKIPS`] in a row with a loss that is not finite, or one
    /// at a loss scale that cannot fall further, turns the cooperative-matrix
    /// kernels off. A forward activation past the f16 range overflows whatever
    /// the scale, so every step would be skipped; the f32 kernels have no such
    /// limit. The skipped steps stay counted by the scaler.
    fn note_skipped_step(&mut self) {
        self.skipped_in_a_row = if self.losses_finite {
            0
        } else {
            self.skipped_in_a_row + 1
        };
        if !self.engine.coop_matmul_active() {
            return;
        }
        let at_floor = self
            .scaler
            .as_ref()
            .is_some_and(|s| s.scale_factor() <= 1.0);
        if self.skipped_in_a_row >= COOP_FALLBACK_SKIPS || at_floor {
            self.engine.disable_coop();
            self.coop_disabled = true;
            let why = match self.skipped_in_a_row {
                0 => "the gradients overflow at a loss scale of 1".to_string(),
                n => format!("{n} optimizer steps in a row were skipped for a non-finite loss"),
            };
            log::warn!(
                "{why}; \
                 the f16 cooperative-matrix kernels are off from now on and training \
                 continues on the f32 kernels (set FERROTENSOR_EXPERIMENTAL=0 to start \
                 without them)"
            );
            self.skipped_in_a_row = 0;
        }
    }

    /// Steps the optimizer with its AdamW updates done by the fused kernel,
    /// which multiplies each gradient by `scale`, then releases the gradients.
    fn step_fused(&mut self, train_params: &[Tensor], scale: f32) -> Result<(), TrainError> {
        let (stepped, _) = with_fused_adamw(scale, || self.optimizer.try_step(train_params));
        stepped.map_err(TrainError)?;
        release_updated_gradients(train_params);
        Ok(())
    }

    /// Sync, unscale, clip and apply the accumulated gradients of `sequences`.
    fn apply_gradients(
        &mut self,
        train_params: &[Tensor],
        sequences: usize,
        stats: &mut StepStats,
    ) -> Result<(), TrainError> {
        match self.window_norm(train_params, sequences)? {
            (Some(pending), norm) => self.apply_update(train_params, pending, norm, stats),
            (None, _) => Ok(()),
        }
    }

    /// The sync settings with the folder of this run, which the processes
    /// agree on the first time; `None` in a run of one process.
    fn grad_sync_of_run(&mut self) -> Result<Option<FileGradSyncConfig>, TrainError> {
        let Some(mut cfg) = self
            .distributed_grad_sync
            .clone()
            .filter(FileGradSyncConfig::enabled)
        else {
            return Ok(None);
        };
        let joined = match self.distributed_run_dir.as_ref() {
            Some((sync_dir, run_dir)) if *sync_dir == cfg.sync_dir => run_dir.clone(),
            _ => {
                let run_dir = crate::distributed::join_run_dir(&cfg)
                    .map_err(|e| TrainError(format!("distributed grad sync failed: {e}")))?;
                self.distributed_run_dir = Some((cfg.sync_dir.clone(), run_dir.clone()));
                self.distributed_sync_count = 0;
                run_dir
            }
        };
        cfg.sync_dir = joined;
        Ok(Some(cfg))
    }

    /// Collects the accumulated gradients of `sequences`, averages them across
    /// processes when that is set, and dispatches the partial sums of their
    /// norm. `None` when no parameter has a gradient.
    fn dispatch_grad_norm(
        &mut self,
        train_params: &[Tensor],
        sequences: usize,
    ) -> Result<Option<PendingStep>, TrainError> {
        let mut grads: Vec<UnifiedTensor> = train_params
            .iter()
            .filter_map(|p| p.grad.borrow().clone())
            .collect();
        if grads.is_empty() {
            return Ok(None);
        }

        if let Some(cfg) = self.grad_sync_of_run()? {
            let window = self.distributed_sync_count;
            let loss_scale = self.scaler.as_ref().map_or(1.0, GradScaler::scale_factor);
            self.distributed_sync_count += 1;
            crate::distributed::average_grads_file_sync_scaled(
                &mut grads,
                &self.ctx,
                &cfg,
                window,
                loss_scale,
                (sequences, self.grad_accum_steps),
            )
            .map_err(|e| TrainError(format!("distributed grad sync failed: {e}")))?;
        }

        // The fused step reads each gradient where it lies and scales it
        // there, so it needs no packed copy. It is for an optimizer that says
        // so at this step; it may have been replaced since the last one.
        let fused = self.uses_fused_optim() && self.optimizer.supports_fused_step();
        let packed = if fused {
            None
        } else {
            self.pack_flat_grads(&grads)
        };
        let partials = match &packed {
            Some(packed) => flat_norm_partials(packed, &self.ctx, &self.engine),
            None => grad_norm_partials(&grads, &self.ctx, &self.engine),
        };
        Ok(Some(PendingStep {
            grads,
            packed,
            partials,
            fused,
        }))
    }

    /// Unscales, clips and applies a `pending` step whose gradient norm was
    /// read back as `scaled_norm`.
    fn apply_update(
        &mut self,
        train_params: &[Tensor],
        pending: PendingStep,
        scaled_norm: f32,
        stats: &mut StepStats,
    ) -> Result<(), TrainError> {
        let PendingStep {
            grads,
            packed,
            fused,
            ..
        } = pending;
        // One norm serves the scaler and the clip: the scaled norm tells
        // whether anything overflowed, and the norm over S is the true norm.
        let unscale = match self.scaler.as_mut() {
            Some(scaler) => scaler.unscale_factor(scaled_norm),
            None => scaled_norm.is_finite().then_some(1.0),
        };
        let norm = scaled_norm * unscale.unwrap_or(1.0);
        stats.grad_norm = Some(norm);
        // A window with no supervised tokens has no loss to judge.
        let loss_not_finite = stats.tokens > 0 && !stats.loss.is_finite();
        let Some(unscale) = unscale else {
            log::warn!("gradient norm is {scaled_norm}; skipping optimizer step");
            // The coop fallback (three skips) acts first; the stall guard
            // stops the run only if f32 kernels skip as well.
            self.note_skipped_step();
            return self.stall_guard.record(true, loss_not_finite);
        };
        self.skipped_in_a_row = 0;
        let clip = match self.clip_grad_norm {
            Some(max_norm) if norm > max_norm => max_norm / (norm + 1e-6),
            _ => 1.0,
        };
        let factor = unscale * clip;
        if factor != 1.0 && !fused {
            match &packed {
                Some(packed) => {
                    self.engine
                        .clip_grad_by_norm(&self.ctx, &packed.data, factor);
                }
                None => {
                    for grad in &grads {
                        self.engine.clip_grad_by_norm(&self.ctx, grad, factor);
                    }
                }
            }
        }

        // Step k (1-based) uses the schedule's value at k, so warmup starts
        // above zero and the last step lands on the final rate.
        if let Some(s) = self.lr_scheduler.as_mut() {
            s.step();
            let lr = s.get_lr();
            self.optimizer.set_lr(lr);
            stats.lr = Some(lr);
        }
        {
            let ctx = Arc::clone(&self.ctx);
            let _tag = ctx.memory().scope(MemoryCategory::OptimizerState);
            let _own_sizes = ctx.pool.own_sizes();
            if fused {
                // The step releases them; these clones would keep them alive.
                drop(grads);
                self.step_fused(train_params, factor)?;
            } else {
                let stepped = match &packed {
                    Some(packed) => self.optimizer.step_flat(train_params, packed),
                    None => self.optimizer.try_step(train_params),
                };
                stepped.map_err(TrainError)?;
            }
        }
        // A fused projection reads an f16 copy of each LoRA `A`; it must
        // follow the step. A model without fused groups does nothing here.
        self.model
            .refresh_lora_mirrors(&self.engine)
            .map_err(TrainError)?;
        // Mixed precision: the f16 weight copies must follow the f32 masters
        // the step just changed. A model without copies does nothing here.
        self.model
            .refresh_half_weights(&self.engine)
            .map_err(TrainError)?;
        self.optimizer_step_count += 1;
        stats.optimizer_step = true;
        self.stall_guard.record(false, loss_not_finite)
    }

    /// Train on every sequence of `batch`. Sequences without supervised
    /// tokens are skipped. Returns one [`StepStats`] per trained sequence.
    ///
    /// With an all-attention model ([`Lfm2Model::supports_batching`]) the
    /// sequences run through the model together, one forward and backward
    /// per accumulation chunk; otherwise one at a time. Both give the same
    /// result: each sequence contributes its own mean-loss gradient, and
    /// optimizer steps fall after the same sequences. With attention dropout
    /// on, the two paths draw different (identically distributed) masks.
    pub fn train_batch(
        &mut self,
        batch: &Batch,
        train_params: &[Tensor],
    ) -> Result<Vec<StepStats>, TrainError> {
        let mut seqs: Vec<(&[u32], &[u32], &[u8])> = Vec::with_capacity(batch.batch_size);
        for (((input_ids, target_ids), attn), loss_mask) in batch
            .padded_input_ids
            .iter()
            .zip(&batch.padded_target_ids)
            .zip(&batch.attention_mask)
            .zip(&batch.loss_masks)
        {
            let valid_len = attn.iter().take_while(|&&flag| flag == 1).count();
            let input_ids = &input_ids[..valid_len];
            let target_ids = &target_ids[..valid_len];
            let loss_mask = &loss_mask[..valid_len];
            if input_ids.len() < 2 || target_ids.is_empty() {
                continue;
            }
            if loss_mask.iter().all(|&m| m == 0) {
                continue;
            }
            seqs.push((input_ids, target_ids, loss_mask));
        }

        if !self.model.supports_batching() || seqs.len() < 2 {
            for (input_ids, target_ids, loss_mask) in seqs {
                self.train_sequence(input_ids, target_ids, Some(loss_mask), train_params)?;
            }
            return Ok(self.take_read_stats());
        }
        let mut rest = seqs.as_slice();
        while !rest.is_empty() {
            // Stop each chunk at the accumulation boundary, so the optimizer
            // steps after the same sequence as in the one-at-a-time path.
            let room = self
                .grad_accum_steps
                .saturating_sub(self.step_in_accum)
                .max(1);
            let (chunk, tail) = rest.split_at(room.min(rest.len()));
            self.train_chunk(chunk, train_params)?;
            rest = tail;
        }
        Ok(self.take_read_stats())
    }

    /// One forward and backward over `chunk`, padded on the right to a
    /// common length; then an optimizer step if accumulation is complete.
    /// The sequences' stats go to `self.deferred`.
    fn train_chunk(
        &mut self,
        chunk: &[(&[u32], &[u32], &[u8])],
        train_params: &[Tensor],
    ) -> Result<(), TrainError> {
        self.keep(chunk.len(), || {
            let own = |s: &(&[u32], &[u32], &[u8])| (s.0.to_vec(), s.1.to_vec(), s.2.to_vec());
            let rows: Vec<_> = chunk.iter().map(own).collect();
            Box::new(move |t, params| {
                let rows = rows.iter().map(|r| (&r.0[..], &r.1[..], &r.2[..]));
                t.train_chunk(&rows.collect::<Vec<_>>(), params)
            })
        });
        let longest = chunk
            .iter()
            .map(|s| s.0.len().min(s.1.len()))
            .max()
            .unwrap_or(0);
        let padded_len = padded_length(longest, chunk.len(), self.length_bucket);
        let mut inputs = Vec::with_capacity(chunk.len());
        let mut lens = Vec::with_capacity(chunk.len());
        let mut targets = Vec::with_capacity(chunk.len() * padded_len);
        let mut masks = Vec::with_capacity(chunk.len() * padded_len);
        for &(input_ids, target_ids, loss_mask) in chunk {
            let len = input_ids.len().min(target_ids.len());
            let pad = input_ids[..len].last().copied().unwrap_or(0);
            let mut row = input_ids[..len].to_vec();
            row.resize(padded_len, pad);
            inputs.push(row);
            lens.push(len);
            targets.extend_from_slice(&target_ids[..len]);
            targets.resize(targets.len() + padded_len - len, pad);
            masks.extend((0..len).map(|i| loss_mask.get(i).copied().unwrap_or(0)));
            masks.resize(masks.len() + padded_len - len, 0);
        }
        let rows: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        self.pool_training
            .begin_micro_batch(&self.ctx.device, (chunk.len() * padded_len) as u64);
        let dropout_seed = Some(self.attention_dropout_seed());
        let head = self.supervised_head_rows(&targets, &masks, chunk.len());
        let out = {
            let _tag = self.ctx.memory().scope(MemoryCategory::Activations);
            self.forward_to_head(
                Tokens::Batch(&rows, &lens),
                dropout_seed,
                head.as_ref(),
                padded_len * chunk.len(),
            )?
        };
        let labels = match &head {
            Some(head) => Labels::Gathered(head),
            None => Labels::Full(targets.as_slice(), masks.as_slice()),
        };
        self.loss_and_step(out, labels, chunk.len(), false, train_params)
    }
}

/// Releases the gradients of an optimizer step whose updates have all been
/// recorded. The one place the fused step frees them: a release per parameter,
/// as each update is recorded, replaces this call.
fn release_updated_gradients(train_params: &[Tensor]) {
    for param in train_params {
        param.zero_grad();
    }
}

/// L2 norm over all gradient tensors: partial sums of squares on the GPU,
/// read back once and added up on the host in f64.
#[expect(
    clippy::expect_used,
    reason = "a readback fails only on device loss, and the caller has no error path"
)]
pub(crate) fn global_grad_norm(
    grads: &[UnifiedTensor],
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> f32 {
    grad_norm_partials(grads, ctx, engine).map_or(0.0, |partials| {
        let sums =
            pollster::block_on(partials.to_vec(ctx)).expect("GPU device lost during readback");
        norm_of_partials(&sums)
    })
}

/// Dispatches the partial sums of squares of all gradient tensors, one value
/// per chunk; `None` when there is no element to sum.
fn grad_norm_partials(
    grads: &[UnifiedTensor],
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Option<UnifiedTensor> {
    let chunks: usize = grads
        .iter()
        .map(|g| {
            g.shape
                .iter()
                .product::<usize>()
                .div_ceil(SUM_SQUARES_CHUNK)
        })
        .sum();
    if chunks == 0 {
        return None;
    }
    let partials = UnifiedTensor::empty(ctx, &[chunks]);
    let mut offset = 0;
    for grad in grads {
        offset += engine.sum_squares_partial(ctx, grad, &partials, offset);
    }
    Some(partials)
}

/// [`grad_norm_partials`] over gradients packed into one buffer: one dispatch.
/// Each gradient starts on a chunk boundary, so the partial sums are the same
/// as the per-tensor ones and so is the norm.
fn flat_norm_partials(
    packed_grads: &FlatGrads,
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Option<UnifiedTensor> {
    let chunks = packed_grads.layout.total() / SUM_SQUARES_CHUNK;
    if chunks == 0 {
        return None;
    }
    let partials = UnifiedTensor::empty(ctx, &[chunks]);
    engine.sum_squares_partial(ctx, &packed_grads.data, &partials, 0);
    Some(partials)
}

/// The norm from partial sums of squares, added up in f64.
fn norm_of_partials(sums: &[f32]) -> f32 {
    let sum_sq: f64 = sums.iter().map(|&x| f64::from(x)).sum();
    sum_sq.sqrt() as f32
}

/// A differentiable masked cross-entropy loss, see [`masked_cross_entropy`].
pub struct MaskedLoss {
    /// Scalar loss tensor `[1]`; call `backward` on it.
    pub tensor: Tensor,
    /// The loss value (mean over supervised tokens).
    pub value: f32,
    /// Number of supervised tokens.
    pub tokens: usize,
}

/// Backward node of [`masked_cross_entropy`]: holds `d loss / d input`,
/// computed on the GPU together with the loss. The input is the logits, or
/// the hidden states when the head ran over row chunks.
struct MaskedCrossEntropyNode {
    input: Tensor,
    grad_input: UnifiedTensor,
    /// The factor the kernel already applied to `grad_input`: backward is
    /// then seeded with exactly this value and returns the gradient as it
    /// is, without reading the seed back. `None` reads the seed and scales.
    applied_seed: Option<f32>,
}

impl AutogradNode for MaskedCrossEntropyNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.input.clone()]
    }

    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        if self.applied_seed.is_some() {
            return vec![self.grad_input.clone()];
        }
        let ctx = &self.input.ctx;
        let upstream = pollster::block_on(grad.to_vec(ctx))
            .expect("GPU device lost during readback")
            .first()
            .copied()
            .unwrap_or(1.0);
        if (upstream - 1.0).abs() <= f32::EPSILON
            && (self.input.creator.is_some() || !self.input.requires_grad)
        {
            return vec![self.grad_input.clone()];
        }
        let scaled = UnifiedTensor::empty(ctx, &self.grad_input.shape);
        scaled.set_memory_category(MemoryCategory::Loss);
        engine.copy_tensor(ctx, &self.grad_input, &scaled, 0);
        engine.gradient_scale(ctx, &scaled, upstream);
        vec![scaled]
    }
}

/// The masked cross-entropy of a batch of sequences as the kernel leaves
/// it on the GPU, before anything is read back.
struct GpuCrossEntropy {
    /// `d loss / d logits` (`d loss / d hidden states` when the head ran
    /// over row chunks), times the seed it was computed for.
    grad: UnifiedTensor,
    /// The loss of each row (0 for a row left out).
    row_loss: UnifiedTensor,
    /// The rows of `row_loss` that belong to each sequence.
    ranges: Vec<std::ops::Range<usize>>,
    /// Supervised tokens of each sequence.
    tokens: Vec<usize>,
}

impl GpuCrossEntropy {
    /// Each sequence's mean loss over its supervised tokens, summed in f64
    /// from the per-row losses `losses` (read back from `row_loss`).
    fn per_sequence(&self, losses: &[f32]) -> Vec<(f32, usize)> {
        self.ranges
            .iter()
            .zip(&self.tokens)
            .map(|(range, &t)| {
                let sum: f64 = losses[range.clone()].iter().map(|&l| l as f64).sum();
                ((sum / t.max(1) as f64) as f32, t)
            })
            .collect()
    }
}

/// The targets and gradient weights for the `rows` rows of hidden states of a
/// chunked head over `vocab` classes. A spec that does not fit the rows is an
/// error; after that, `None` means that nothing is supervised.
fn head_spec(
    rows: usize,
    vocab: usize,
    labels: Labels<'_>,
    sequences: usize,
    seed: f32,
) -> Result<Option<CeRows>, TrainError> {
    match labels {
        Labels::Full(targets, masks) => {
            // One row per padded position: the rows split over the sequences.
            check_row_split(rows, vocab, sequences)?;
            Ok(masked_ce_rows(rows, vocab, targets, masks, sequences, seed))
        }
        Labels::Gathered(head_rows) => {
            // The supervised rows of every sequence together: any count is
            // valid, and `ranges` says which rows belong to which sequence.
            if vocab == 0 {
                return Err(TrainError("the head has no classes".into()));
            }
            if head_rows.positions.len() != rows {
                return Err(TrainError(format!(
                    "{} head rows for {rows} rows of hidden states",
                    head_rows.positions.len()
                )));
            }
            Ok(head_rows.ce_rows(rows, seed))
        }
    }
}

/// What a micro-batch's loss is computed against.
enum Labels<'a> {
    /// Logits of every position, with one target and mask entry per row.
    Full(&'a [u32], &'a [u8]),
    /// Logits of the supervised positions alone.
    Gathered(&'a HeadRows),
}

/// The tokens of a forward pass.
#[derive(Clone, Copy)]
enum Tokens<'a> {
    /// One sequence.
    One(&'a [u32]),
    /// Equally long sequences, as for `forward_batch`, and the real length
    /// of each before its padding on the right. With supervised head rows
    /// the blocks run on the real rows only (`forward_batch_head_*_packed`).
    Batch(&'a [&'a [u32]], &'a [usize]),
}

/// What a forward pass leaves for the loss.
enum HeadOut {
    /// The logits, one row per head row.
    Logits(Tensor),
    /// The hidden states `lm_head` projects, when the head and the loss run
    /// over row chunks of `chunk_rows` rows (see [`head_loss`]).
    Hidden { hidden: Tensor, chunk_rows: usize },
}

impl HeadOut {
    /// The tensor the loss node's gradient goes to.
    fn input(&self) -> &Tensor {
        match self {
            Self::Logits(logits) => logits,
            Self::Hidden { hidden, .. } => hidden,
        }
    }
}

/// The supervised positions of a micro-batch, for running `lm_head` on those
/// alone.
struct HeadRows {
    /// Flat position (`sequence * padded_len + token`) of each logits row, in
    /// increasing order.
    positions: Vec<u32>,
    /// The target of each logits row.
    targets: Vec<u32>,
    /// The logits rows of each sequence.
    ranges: Vec<std::ops::Range<usize>>,
}

impl HeadRows {
    /// [`scored`](Self::scored), or `None` when there is no supervised
    /// position, or when all positions are supervised and a gather would save
    /// nothing.
    fn select(targets: &[u32], masks: &[u8], sequences: usize, vocab: usize) -> Option<Self> {
        let total = targets.len().min(masks.len());
        let rows = Self::scored(targets, masks, sequences, vocab)?;
        (!rows.positions.is_empty() && rows.positions.len() != total).then_some(rows)
    }

    /// The supervised positions of `sequences` equally long sequences, with a
    /// target below `vocab` and a non-zero mask as in [`masked_ce_on_gpu`].
    /// `None` when the positions do not split into `sequences`.
    fn scored(targets: &[u32], masks: &[u8], sequences: usize, vocab: usize) -> Option<Self> {
        let total = targets.len().min(masks.len());
        if sequences == 0 || total == 0 || !total.is_multiple_of(sequences) {
            return None;
        }
        let seq_len = total / sequences;
        let mut positions = Vec::new();
        let mut picked = Vec::new();
        let mut ranges = Vec::with_capacity(sequences);
        for s in 0..sequences {
            let start = positions.len();
            for r in s * seq_len..(s + 1) * seq_len {
                if masks[r] != 0 && (targets[r] as usize) < vocab {
                    positions.push(u32::try_from(r).ok()?);
                    picked.push(targets[r]);
                }
            }
            ranges.push(start..positions.len());
        }
        Some(Self {
            positions,
            targets: picked,
            ranges,
        })
    }

    /// The targets and gradient weights of `rows` gathered rows: each row's
    /// weight is `seed / supervised tokens of its sequence`, as in
    /// [`masked_ce_rows`]. `None` when `rows` is not one per position.
    fn ce_rows(&self, rows: usize, seed: f32) -> Option<CeRows> {
        if rows != self.positions.len() {
            return None;
        }
        Some(self.weighted(|s| seed / self.ranges[s].len() as f32))
    }

    /// These rows for the kernel, each gradient weighted by `weight` of its
    /// sequence.
    fn weighted(&self, weight: impl Fn(usize) -> f32) -> CeRows {
        let mut weights = Vec::with_capacity(self.positions.len());
        for (s, range) in self.ranges.iter().enumerate() {
            weights.extend(range.clone().map(|_| weight(s)));
        }
        CeRows {
            targets: self.targets.clone(),
            weights,
            ranges: self.ranges.clone(),
            tokens: self.ranges.iter().map(|r| r.len()).collect(),
        }
    }

    /// The cross-entropy kernel over the gathered `logits`
    /// (`[positions, vocab]`), each row's gradient weighted by
    /// `seed / supervised tokens of its sequence` as in [`masked_ce_on_gpu`].
    /// `None` when `logits` does not have one row per position.
    fn cross_entropy(
        &self,
        logits: &Tensor,
        seed: f32,
        engine: &ComputeEngine,
    ) -> Option<GpuCrossEntropy> {
        let vocab = *logits.data.shape.last()?;
        let rows = logits.data.shape.iter().product::<usize>() / vocab.max(1);
        if vocab == 0 {
            return None;
        }
        let spec = self.ce_rows(rows, seed)?;
        Some(run_ce_kernel(
            logits,
            &spec.targets,
            &spec.weights,
            spec.ranges,
            spec.tokens,
            engine,
        ))
    }
}

/// One target and one gradient weight for each row of a head, and which rows
/// belong to which sequence.
struct CeRows {
    /// The target of each row, [`MASKED_CE_SKIP`] for a row left out.
    targets: Vec<u32>,
    /// The weight of each row's gradient, 0 for a row left out.
    weights: Vec<f32>,
    /// The rows of each sequence.
    ranges: Vec<std::ops::Range<usize>>,
    /// Supervised tokens of each sequence.
    tokens: Vec<usize>,
}

/// Runs the masked cross-entropy kernel over the rows of `logits`, with one
/// target and one gradient weight per row: `(d loss / d logits, loss of each
/// row)`.
fn ce_kernel(
    logits: &Tensor,
    targets: &[u32],
    weights: &[f32],
    engine: &ComputeEngine,
) -> (UnifiedTensor, UnifiedTensor) {
    let rows = targets.len();
    let ctx = &logits.ctx;
    let target_buf = UnifiedTensor::from_bytes(ctx, bytemuck::cast_slice(targets), &[rows]);
    let weight_buf = UnifiedTensor::new(ctx, weights, &[rows]);
    let grad = UnifiedTensor::empty(ctx, &logits.data.shape);
    let row_loss = UnifiedTensor::empty(ctx, &[rows]);
    engine.masked_cross_entropy_weighted(
        ctx,
        &logits.data,
        &target_buf,
        &weight_buf,
        &grad,
        &row_loss,
    );
    (grad, row_loss)
}

/// [`ce_kernel`] as a [`GpuCrossEntropy`] of the sequences `ranges`, with
/// `tokens` supervised tokens each.
fn run_ce_kernel(
    logits: &Tensor,
    targets: &[u32],
    weights: &[f32],
    ranges: Vec<std::ops::Range<usize>>,
    tokens: Vec<usize>,
    engine: &ComputeEngine,
) -> GpuCrossEntropy {
    let (grad, row_loss) = ce_kernel(logits, targets, weights, engine);
    GpuCrossEntropy {
        grad,
        row_loss,
        ranges,
        tokens,
    }
}

/// The targets and gradient weights of `rows` rows of `vocab` classes that
/// make up `sequences` equally long sequences: each supervised row's weight
/// is `seed / supervised tokens of its sequence`, and a row left out gets
/// [`MASKED_CE_SKIP`] and weight 0. Returns `None` when no position is
/// supervised or the rows do not split into `sequences`.
fn masked_ce_rows(
    rows: usize,
    vocab: usize,
    target_ids: &[u32],
    loss_mask: &[u8],
    sequences: usize,
    seed: f32,
) -> Option<CeRows> {
    if vocab == 0 || sequences == 0 || !rows.is_multiple_of(sequences) {
        return None;
    }
    let seq_len = rows / sequences;
    let supervised = |r: usize| {
        r < target_ids.len()
            && r < loss_mask.len()
            && loss_mask[r] != 0
            && (target_ids[r] as usize) < vocab
    };
    let tokens: Vec<usize> = (0..sequences)
        .map(|s| {
            (s * seq_len..(s + 1) * seq_len)
                .filter(|&r| supervised(r))
                .count()
        })
        .collect();
    if tokens.iter().all(|&t| t == 0) {
        return None;
    }
    let mut targets = Vec::with_capacity(rows);
    let mut weights = Vec::with_capacity(rows);
    for r in 0..rows {
        let t = tokens[r / seq_len];
        if supervised(r) {
            targets.push(target_ids[r]);
            weights.push(seed / t as f32);
        } else {
            targets.push(MASKED_CE_SKIP);
            weights.push(0.0);
        }
    }
    let ranges = (0..sequences)
        .map(|s| s * seq_len..(s + 1) * seq_len)
        .collect();
    Some(CeRows {
        targets,
        weights,
        ranges,
        tokens,
    })
}

/// Runs the masked cross-entropy kernel over `sequences` equally long
/// sequences of `logits`, with each supervised row's gradient weighted by
/// `seed / supervised tokens of its sequence`. Returns `None` when no
/// position is supervised or the rows do not split into `sequences`.
fn masked_ce_on_gpu(
    logits: &Tensor,
    target_ids: &[u32],
    loss_mask: &[u8],
    sequences: usize,
    seed: f32,
    engine: &ComputeEngine,
) -> Option<GpuCrossEntropy> {
    let vocab = *logits.data.shape.last()?;
    let rows = logits.data.shape.iter().product::<usize>() / vocab.max(1);
    let spec = masked_ce_rows(rows, vocab, target_ids, loss_mask, sequences, seed)?;
    Some(run_ce_kernel(
        logits,
        &spec.targets,
        &spec.weights,
        spec.ranges,
        spec.tokens,
        engine,
    ))
}

/// The scalar loss tensor `[1]` holding `value`, whose backward gives
/// `grad` to `input` (the logits, or the hidden states of a chunked head);
/// `applied_seed` as in [`MaskedCrossEntropyNode`].
// Autograd nodes are shared through `Arc` but used on one thread.
#[allow(clippy::arc_with_non_send_sync)]
fn ce_loss_tensor(
    input: &Tensor,
    grad: UnifiedTensor,
    value: UnifiedTensor,
    applied_seed: Option<f32>,
) -> Tensor {
    let node = Arc::new(MaskedCrossEntropyNode {
        input: input.clone(),
        grad_input: grad,
        applied_seed,
    });
    Tensor::with_creator(input.ctx.clone(), value, node)
}

/// Mean cross-entropy of `logits` (`[.., seq, vocab]`) against `target_ids`
/// over the positions where `loss_mask` is 1, as a differentiable scalar.
///
/// The loss and its gradient (`(softmax - onehot) / tokens` at supervised
/// positions, zero elsewhere) are computed on the GPU; only the per-position
/// losses are read back. Returns `None` when no position is supervised.
#[expect(
    clippy::expect_used,
    reason = "a readback fails only on device loss, and the caller has no error path"
)]
pub fn masked_cross_entropy(
    logits: &Tensor,
    target_ids: &[u32],
    loss_mask: &[u8],
    engine: &ComputeEngine,
) -> Option<MaskedLoss> {
    let ce = masked_ce_on_gpu(logits, target_ids, loss_mask, 1, 1.0, engine)?;
    let ctx = &logits.ctx;
    let losses =
        pollster::block_on(ce.row_loss.to_vec(ctx)).expect("GPU device lost during readback");
    let (value, tokens) = ce.per_sequence(&losses)[0];
    let data = UnifiedTensor::new(ctx, &[value], &[1]);
    let tensor = ce_loss_tensor(logits, ce.grad, data, None);
    Some(MaskedLoss {
        tensor,
        value,
        tokens,
    })
}

/// Mean cross-entropy of class `logits` (`[batch, classes]`, e.g. from
/// `ferrotensor_graph::ClassifierHead`) against one label per row, as a
/// differentiable scalar computed on the GPU.
///
/// Returns `None` when the number of labels differs from the batch size or
/// a label is not below `classes`, so a bad label cannot be skipped silently.
pub fn classification_loss(
    logits: &Tensor,
    labels: &[u32],
    engine: &ComputeEngine,
) -> Option<MaskedLoss> {
    let (batch, classes) = match logits.data.shape.as_slice() {
        [batch, classes] => (*batch, *classes),
        _ => return None,
    };
    if labels.len() != batch || labels.iter().any(|&l| l as usize >= classes) {
        return None;
    }
    masked_cross_entropy(logits, labels, &vec![1u8; batch], engine)
}

/// The loss of a batch of sequences, see [`masked_cross_entropy_batch`].
pub struct BatchLoss {
    /// Sum of the per-sequence mean losses `[1]`; call `backward` on it.
    pub tensor: Tensor,
    /// `(mean loss, supervised tokens)` of each sequence, in order.
    pub per_sequence: Vec<(f32, usize)>,
}

/// Cross-entropy of `logits` (`[sequences, seq, vocab]`, flattened rows)
/// against `target_ids` where `loss_mask` is 1, for a batch of sequences.
///
/// Each sequence is averaged over its own supervised tokens and the result
/// is the sum of those means, so its gradient equals the sum of
/// [`masked_cross_entropy`] gradients of the sequences taken one at a time.
/// `target_ids` and `loss_mask` hold one entry per row. Returns `None` when
/// no position is supervised.
#[expect(
    clippy::expect_used,
    reason = "a readback fails only on device loss, and the caller has no error path"
)]
pub fn masked_cross_entropy_batch(
    logits: &Tensor,
    target_ids: &[u32],
    loss_mask: &[u8],
    sequences: usize,
    engine: &ComputeEngine,
) -> Option<BatchLoss> {
    let ce = masked_ce_on_gpu(logits, target_ids, loss_mask, sequences, 1.0, engine)?;
    let ctx = &logits.ctx;
    let losses =
        pollster::block_on(ce.row_loss.to_vec(ctx)).expect("GPU device lost during readback");
    let per_sequence = ce.per_sequence(&losses);
    let total: f32 = per_sequence.iter().map(|&(l, _)| l).sum();
    let data = UnifiedTensor::new(ctx, &[total], &[1]);
    let tensor = ce_loss_tensor(logits, ce.grad, data, None);
    Some(BatchLoss {
        tensor,
        per_sequence,
    })
}

/// Average cross-entropy over masked target positions using host logits.
pub fn masked_cross_entropy_from_logits(
    logits: &[f32],
    vocab_size: usize,
    target_ids: &[u32],
    loss_mask: &[u8],
) -> Option<(f32, usize)> {
    if vocab_size == 0 {
        return None;
    }
    let seq_len = logits.len() / vocab_size;
    let positions = seq_len.min(target_ids.len()).min(loss_mask.len());
    let mut loss_sum = 0.0f32;
    let mut count = 0usize;
    for pos in 0..positions {
        if loss_mask[pos] == 0 {
            continue;
        }
        let target = target_ids[pos] as usize;
        if target >= vocab_size {
            continue;
        }
        let start = pos * vocab_size;
        let end = start + vocab_size;
        if end > logits.len() {
            break;
        }
        let slice = &logits[start..end];
        let max_logit = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = slice.iter().map(|x| (x - max_logit).exp()).sum();
        let log_softmax = slice[target] - max_logit - exp_sum.ln();
        loss_sum += -log_softmax;
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some((loss_sum / count as f32, count))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::{head_spec, masked_cross_entropy_from_logits, padded_length, HeadRows, Labels};
    use crate::data::TrainingExample;

    #[test]
    fn default_bucket_pads_up_to_two_sequences_to_32_and_more_to_the_longest() {
        assert_eq!(padded_length(61, 1, 0), 64);
        assert_eq!(padded_length(64, 1, 0), 64);
        assert_eq!(padded_length(1, 1, 0), 32);
        assert_eq!(padded_length(61, 2, 0), 64);
        assert_eq!(padded_length(61, 3, 0), 61);
        assert_eq!(padded_length(61, 4, 0), 61);
        assert_eq!(padded_length(214, 8, 0), 214);
    }

    /// Two sequences of 2,048 positions whose supervised positions (the
    /// response tokens) number 600 and 413, so the gathered head has 1,013
    /// rows: more than a Qwen-sized head forms whole, and odd.
    #[test]
    fn gathered_head_rows_need_no_even_split_over_the_sequences() {
        let (seq_len, supervised) = (2_048_usize, [600_usize, 413]);
        let vocab = 151_936;
        let mut masks = vec![0u8; 2 * seq_len];
        for (s, &count) in supervised.iter().enumerate() {
            // The response is the tail of the real tokens, which end at 1,500.
            masks[s * seq_len + 1_500 - count..s * seq_len + 1_500].fill(1);
        }
        let targets = vec![5u32; 2 * seq_len];
        let head = HeadRows::select(&targets, &masks, 2, vocab).expect("some rows are supervised");
        assert_eq!(head.positions.len(), 1_013);
        let spec = head_spec(1_013, vocab, Labels::Gathered(&head), 2, 1.0)
            .expect("a gathered head with an odd row count is valid")
            .expect("rows are supervised");
        assert_eq!(spec.tokens, vec![600, 413]);
        assert_eq!(spec.ranges, vec![0..600, 600..1_013]);
        // Each row's weight is seed over the supervised tokens of its sequence.
        assert_eq!(spec.weights[0], 1.0 / 600.0);
        assert_eq!(spec.weights[1_012], 1.0 / 413.0);
    }

    #[test]
    fn full_head_rows_must_split_over_the_sequences() {
        let targets = vec![5u32; 7];
        let masks = vec![1u8; 7];
        let err = head_spec(7, 10, Labels::Full(&targets, &masks), 2, 1.0)
            .err()
            .expect("7 rows are not 2 sequences");
        assert_eq!(
            err.to_string(),
            "7 rows do not split into 2 equally long sequences"
        );
        let spec = head_spec(8, 10, Labels::Full(&[5; 8], &[1; 8]), 2, 1.0)
            .expect("8 rows split")
            .expect("rows are supervised");
        assert_eq!(spec.tokens, vec![4, 4]);
    }

    #[test]
    fn explicit_bucket_applies_to_every_micro_batch_size() {
        assert_eq!(padded_length(61, 1, 1), 61);
        assert_eq!(padded_length(61, 8, 16), 64);
        assert_eq!(padded_length(61, 1, 16), 64);
        assert_eq!(padded_length(0, 4, 0), 0);
    }

    #[test]
    fn sft_mask_excludes_prompt_from_host_loss() {
        // tiny fake logits: two positions, vocab=2
        // pos0 targets token 1 with logit preference; will be masked out
        // pos1 targets token 0
        let logits = vec![
            0.0, 5.0, // pos0
            5.0, 0.0, // pos1
        ];
        let targets = [1u32, 0u32];
        let mask = [0u8, 1u8];
        let (loss, count) =
            masked_cross_entropy_from_logits(&logits, 2, &targets, &mask).expect("loss");
        assert_eq!(count, 1);
        assert!(loss < 0.1, "expected near-zero loss, got {loss}");
    }

    #[test]
    fn sft_training_example_mask_length_matches_targets() {
        let example = TrainingExample::from_sft_prompt_response(vec![1, 2, 3], vec![4, 5]);
        assert_eq!(example.loss_mask.len(), example.target_ids.len());
        assert!(example.loss_mask.contains(&0));
        assert!(example.loss_mask.contains(&1));
    }

    /// Averaging N micro-batches then summing should match one large batch
    /// mean when each micro-batch contributes the same token count.
    #[test]
    fn grad_accum_mean_matches_larger_batch_within_tolerance() {
        // Four positions, vocab=2. Token preference is always correct.
        let logits = vec![
            5.0, 0.0, // 0
            5.0, 0.0, // 1
            5.0, 0.0, // 2
            5.0, 0.0, // 3
        ];
        let targets = [0u32, 0, 0, 0];
        let full_mask = [1u8, 1, 1, 1];
        let (full_loss, full_count) =
            masked_cross_entropy_from_logits(&logits, 2, &targets, &full_mask).expect("loss");
        assert_eq!(full_count, 4);

        // Simulate grad-accum of 2 microbatches of 2 tokens each.
        let micro_a =
            masked_cross_entropy_from_logits(&logits[..4], 2, &targets[..2], &full_mask[..2])
                .expect("loss");
        let micro_b =
            masked_cross_entropy_from_logits(&logits[4..], 2, &targets[2..], &full_mask[2..])
                .expect("loss");
        let accum_mean = (micro_a.0 + micro_b.0) / 2.0;
        assert!((accum_mean - full_loss).abs() < 1e-5);
    }

    #[test]
    fn batch_size_invariance_of_token_mean_loss() {
        // Same two token predictions evaluated as batch=1 twice vs batch=2 once.
        let logits_a = vec![3.0, 0.0];
        let logits_b = vec![0.0, 4.0];
        let (loss_a, _) = masked_cross_entropy_from_logits(&logits_a, 2, &[0], &[1]).expect("loss");
        let (loss_b, _) = masked_cross_entropy_from_logits(&logits_b, 2, &[1], &[1]).expect("loss");
        let mean_bs1 = (loss_a + loss_b) / 2.0;

        let logits_bs2 = [logits_a, logits_b].concat();
        let (mean_bs2, count) =
            masked_cross_entropy_from_logits(&logits_bs2, 2, &[0, 1], &[1, 1]).expect("loss");
        assert_eq!(count, 2);
        assert!((mean_bs1 - mean_bs2).abs() < 1e-5);
    }

    #[test]
    fn pretrain_full_mask_equals_unmasked_host_loss() {
        let logits = vec![1.0, 0.0, 0.0, 2.0];
        let targets = [0u32, 1u32];
        let mask = [1u8, 1u8];
        let (masked, _) =
            masked_cross_entropy_from_logits(&logits, 2, &targets, &mask).expect("loss");
        // Same as ignoring nothing.
        let (unmasked, _) =
            masked_cross_entropy_from_logits(&logits, 2, &targets, &[1, 1]).expect("loss");
        assert!((masked - unmasked).abs() < 1e-6);
    }
}
