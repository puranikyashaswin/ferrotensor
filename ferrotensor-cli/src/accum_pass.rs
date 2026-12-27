//! Several loader batches in one forward and backward pass.
//!
//! With `--grad-accum a` an optimizer step ran `a` passes of one loader batch
//! each. Here up to `k` batches of the same epoch run as one pass, so a step
//! takes `a / k` passes, rounded up. What the step means does not change: the
//! trainer weights every sequence by one over the sequences of a step
//! whichever pass it is in, and splits a pass at the step boundary. Only
//! attention dropout draws other masks, with the same probability.
//!
//! `k` is chosen once, before the first step, from the planner's memory bound
//! at the largest pass the run's own data order can form. A checkpoint records
//! it, and a resumed run takes it, so it repeats the run it continues.
//!
//! A pass of more batches keeps more activations. Unless the memory hint asks
//! for speed, the choice holds the estimated peak near that of one batch per
//! pass, turning block checkpointing on where a pass needs it, and the head
//! of a merged pass runs in chunks of one batch's rows.

use crate::dpo::Micro;
use crate::plan::{self, BudgetArgs, BudgetSource, Checkpointing, ModelShape, TrainConfig};
use crate::pretrain_plan::{estimate_pretrain, margin_for, needed_budget_mib};
use crate::{Loaded, Result, Task, TrainArgs};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::adapters::{self, AdapterReport};
use ferrotensor_backend::{WgpuContext, MEMORY_HINT_ENV};
use ferrotensor_loader::Lfm2Config;
use ferrotensor_trainer::data::shuffled_indices;
use ferrotensor_trainer::dpo::MAX_PAIRS_PER_PASS;
use ferrotensor_trainer::pretrain::LlamaSize;
use ferrotensor_trainer::{
    max_whole_head_rows, padded_length, Batch, DataLoader, Dataset, PreferencePair, TextDataset,
    Trainer, HEAD_CHUNK_ROWS, HEAD_LOGIT_BYTES_PER_VALUE,
};
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MIB: u64 = 1024 * 1024;

/// The share of the planner's growth from a one-batch pass to a larger one
/// that the card needs. On an L4, SmolLM2-1.7B's measured peak grew by 0.34
/// to 0.67 of what the planner counts at 2, 4 and 8 batches per pass (0.81
/// with cooperative matrices off, over 3 steps). With 0.7 every one of those
/// peaks is at least 1.2 times under the estimate, before the margin.
const INCREMENT_FACTOR: f64 = 0.7;

/// Under the memory hint, the estimated peak of the passes `auto` takes is at
/// most this many times that of one batch per pass.
const PEAK_BOUND: f64 = 1.1;

/// Under the memory hint `auto` turns block checkpointing on only for passes
/// of at least this many batches, and only while one batch holds at most
/// [`CHECKPOINT_MAX_TOKENS`] real tokens. The recompute costs time on every
/// token, which only merged passes of small batches win back.
const CHECKPOINT_MIN_BATCHES: usize = 4;
const CHECKPOINT_MAX_TOKENS: usize = 512;

/// Sequences (pairs for DPO) the walk over the data order looks at before it
/// gives up and bounds the pass from the longest sequences alone.
const WALK_LIMIT: usize = 2_000_000;

/// `--batches-per-pass`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PerPass {
    /// The most batches the free memory holds.
    Auto,
    /// This many, at most `--grad-accum`.
    Fixed(usize),
    /// One, in a run that starts again because its first step with more
    /// failed; no command line gives it.
    AfterFailure,
}

/// `auto` or a whole number above 0.
pub(crate) fn parse_per_pass(text: &str) -> std::result::Result<PerPass, String> {
    if text.eq_ignore_ascii_case("auto") {
        return Ok(PerPass::Auto);
    }
    match text.parse::<usize>() {
        Ok(n) if n > 0 => Ok(PerPass::Fixed(n)),
        _ => Err(format!(
            "expected auto or a whole number above 0, got {text}"
        )),
    }
}

/// `first` and the batches that follow it in `rest`: at most `per_pass`
/// batches, and no more once the pass holds the `room` sequences left before
/// the next optimizer step.
pub(crate) fn gather(
    first: Micro,
    rest: &mut impl Iterator<Item = Micro>,
    per_pass: usize,
    room: usize,
    pad_token_id: u32,
) -> Result<Micro> {
    let mut joined = first;
    for _ in 1..per_pass {
        let held = match &joined {
            Micro::Text(batch) => batch.batch_size,
            Micro::Pairs(pairs) => pairs.len(),
        };
        if held >= room {
            break;
        }
        let Some(next) = rest.next() else {
            break;
        };
        match (&mut joined, next) {
            (Micro::Text(batch), Micro::Text(next)) => append(batch, *next, pad_token_id),
            (Micro::Pairs(pairs), Micro::Pairs(next)) => pairs.extend(next),
            _ => {
                return Err("internal error: a pass mixes text batches and preference pairs".into())
            }
        }
    }
    Ok(joined)
}

/// The rows of `next` after those of `batch`, all padded on the right to the
/// longer of the two, as one loader batch of them would be.
fn append(batch: &mut Batch, next: Batch, pad_token_id: u32) {
    let width = batch.max_seq_len.max(next.max_seq_len);
    batch.input_ids.extend(next.input_ids);
    batch.target_ids.extend(next.target_ids);
    batch.padded_input_ids.extend(next.padded_input_ids);
    batch.padded_target_ids.extend(next.padded_target_ids);
    batch.attention_mask.extend(next.attention_mask);
    batch.loss_masks.extend(next.loss_masks);
    batch.batch_size += next.batch_size;
    batch.max_seq_len = width;
    let ids = batch
        .padded_input_ids
        .iter_mut()
        .chain(&mut batch.padded_target_ids);
    for row in ids {
        row.resize(width, pad_token_id);
    }
    let masks = batch.attention_mask.iter_mut().chain(&mut batch.loss_masks);
    for row in masks {
        row.resize(width, 0);
    }
}

/// The rows a set of sequences adds to a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Shape {
    rows: usize,
    real: usize,
    longest: usize,
}

impl Shape {
    fn row(len: usize) -> Self {
        Self {
            rows: 1,
            real: len,
            longest: len,
        }
    }

    fn add(&mut self, other: Shape) {
        self.rows += other.rows;
        self.real += other.real;
        self.longest = self.longest.max(other.longest);
    }
}

/// The size of one pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Pass {
    /// Its sequences.
    rows: usize,
    /// The rows the decoder blocks keep activations for.
    active: usize,
    /// Every row padded to the pass's length.
    padded: usize,
}

impl Pass {
    /// A pass of `shape`. With `packed` the blocks run a batch of unequal
    /// lengths on its real rows only; a single sequence runs padded.
    fn of(shape: Shape, packed: bool, length_bucket: usize) -> Self {
        if shape.rows == 0 {
            return Self::default();
        }
        let padded = padded_length(shape.longest, shape.rows, length_bucket) * shape.rows;
        let active = if packed && shape.rows > 1 && shape.real < padded {
            shape.real
        } else {
            padded
        };
        Self {
            rows: shape.rows,
            active,
            padded,
        }
    }

    fn largest(self, other: Self) -> Self {
        Self {
            rows: self.rows.max(other.rows),
            active: self.active.max(other.active),
            padded: self.padded.max(other.padded),
        }
    }
}

/// The largest pass of at most 1, 2, ... `cap` batches that the run's own
/// order forms until `needed` sequences (pairs for DPO) are trained: entry `i`
/// bounds a pass of `i + 1` batches or fewer. A pass never crosses an epoch.
/// `None` past [`WALK_LIMIT`].
fn walk_passes(
    cap: usize,
    batch: usize,
    needed: usize,
    mut order: impl FnMut(u64) -> Vec<usize>,
    row: impl Fn(usize) -> Shape,
    packed: bool,
    length_bucket: usize,
) -> Option<Vec<Pass>> {
    let mut worst = vec![Pass::default(); cap];
    let mut window = VecDeque::with_capacity(cap);
    let (mut trained, mut seen) = (0usize, 0usize);
    for epoch in 0u64.. {
        let before = trained;
        window.clear();
        for examples in order(epoch).chunks(batch.max(1)) {
            let mut micro = Shape::default();
            for &i in examples {
                let shape = row(i);
                trained += usize::from(shape.rows > 0);
                micro.add(shape);
            }
            seen += examples.len();
            if window.len() == cap {
                window.pop_front();
            }
            window.push_back(micro);
            let mut joined = Shape::default();
            for (largest, &micro) in worst.iter_mut().zip(window.iter().rev()) {
                joined.add(micro);
                *largest = largest.largest(Pass::of(joined, packed, length_bucket));
            }
            if trained >= needed {
                return Some(running_largest(worst));
            }
            if seen >= WALK_LIMIT {
                return None;
            }
        }
        if trained == before {
            break;
        }
    }
    Some(running_largest(worst))
}

fn running_largest(mut passes: Vec<Pass>) -> Vec<Pass> {
    let mut so_far = Pass::default();
    for pass in &mut passes {
        so_far = so_far.largest(*pass);
        *pass = so_far;
    }
    passes
}

/// The bound without the order: every pass made of the longest sequences,
/// `rows_per_batch` of them to a batch.
fn longest_passes(
    cap: usize,
    rows_per_batch: usize,
    mut lengths: Vec<usize>,
    packed: bool,
    length_bucket: usize,
) -> Vec<Pass> {
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    (1..=cap)
        .map(|k| {
            let rows = &lengths[..(k * rows_per_batch).min(lengths.len())];
            let shape = Shape {
                rows: rows.len(),
                real: rows.iter().sum(),
                longest: rows.first().copied().unwrap_or(0),
            };
            Pass::of(shape, packed, length_bucket)
        })
        .collect()
}

/// The row of SFT or pretraining sample `i`, empty when `train_batch` leaves
/// it out: under two tokens, or nothing supervised.
fn text_row(dataset: &TextDataset, i: usize) -> Shape {
    let len = dataset.sequence_len(i);
    let trains = len >= 2
        && dataset
            .get_loss_mask(i)
            .is_none_or(|mask| mask.iter().take(len).any(|&m| m != 0));
    if trains {
        Shape::row(len)
    } else {
        Shape::default()
    }
}

/// The chosen and the rejected row of one preference pair.
fn pair_row(pair: &PreferencePair) -> Shape {
    let mut shape = Shape::default();
    for side in [&pair.chosen, &pair.rejected] {
        shape.add(Shape::row(side.input_ids.len().min(side.target_ids.len())));
    }
    shape
}

/// What the choice reads of a run.
pub(crate) struct Run<'a> {
    /// The batches per pass of the run this one resumes from.
    pub(crate) resumed: Option<usize>,
    pub(crate) args: &'a TrainArgs,
    pub(crate) base: &'a Loaded,
    pub(crate) trainer: &'a Trainer,
    /// The trained tensors.
    pub(crate) params: &'a HashMap<String, Tensor>,
    /// The text samples; empty for DPO.
    pub(crate) dataset: &'a TextDataset,
    /// The preference pairs; empty unless DPO.
    pub(crate) pairs: &'a [PreferencePair],
    pub(crate) total_steps: usize,
    /// Passes are held near the memory of one batch per pass: the memory
    /// hint does not ask for speed ([`bounded_by_memory_hint`]).
    pub(crate) bounded: bool,
}

/// Whether the memory of passes is held near that of one batch per pass:
/// unless `FERROTENSOR_MEMORY_HINT=performance` asks for speed.
pub(crate) fn bounded_by_memory_hint() -> bool {
    bounded(std::env::var(MEMORY_HINT_ENV).ok().as_deref())
}

/// [`bounded_by_memory_hint`] for the value `hint` of the variable.
fn bounded(hint: Option<&str>) -> bool {
    hint.map(str::trim) != Some("performance")
}

/// The largest pass of 1 to `cap` batches the run can form. `loader` is left
/// at another epoch; the training loop sets and resets it before each one.
fn largest_passes(run: &Run<'_>, loader: &mut DataLoader<TextDataset>, cap: usize) -> Vec<Pass> {
    let args = run.args;
    let bucket = run.trainer.length_bucket;
    let batch = args.batch_size.max(1);
    let needed = run.total_steps.saturating_mul(batch * args.grad_accum);
    if args.data.task == Task::Dpo {
        // A DPO pass runs both rows of its pairs padded.
        let pairs = run.pairs;
        let order = |epoch| shuffled_indices(pairs.len(), args.seed, epoch);
        let row = |i: usize| pair_row(&pairs[i]);
        return walk_passes(cap, batch, needed, order, row, false, bucket).unwrap_or_else(|| {
            let lengths = pairs
                .iter()
                .flat_map(|pair| [&pair.chosen, &pair.rejected])
                .map(|side| side.input_ids.len().min(side.target_ids.len()))
                .collect();
            longest_passes(cap, 2 * batch, lengths, false, bucket)
        });
    }
    let model = &run.trainer.model;
    let packed = model.supports_batching() && model.supports_head_input();
    let dataset = run.dataset;
    let order = |epoch| {
        loader.set_epoch(epoch);
        loader.reset();
        loader.order().to_vec()
    };
    let row = |i: usize| text_row(dataset, i);
    walk_passes(cap, batch, needed, order, row, packed, bucket).unwrap_or_else(|| {
        let lengths = (0..dataset.len())
            .map(|i| text_row(dataset, i).longest)
            .filter(|&len| len > 0)
            .collect();
        longest_passes(cap, batch, lengths, packed, bucket)
    })
}

/// The report of the adapter the model runs on.
fn adapter_report(ctx: &WgpuContext) -> Option<AdapterReport> {
    let info = ctx.adapter.get_info();
    let backend = format!("{:?}", info.backend);
    adapters::list_adapters()
        .into_iter()
        .find(|a| a.name == info.name && a.backend == backend)
}

/// Query and key/value widths of the attention.
fn attention_widths(config: &Lfm2Config) -> (usize, usize) {
    let heads = config.num_attention_heads.max(1);
    let head_dim = config.head_dim.unwrap_or(config.hidden_size / heads);
    (
        heads * head_dim,
        config.num_key_value_heads.unwrap_or(heads) * head_dim,
    )
}

/// The estimated peak of a run at some pass size, and the memory it needs
/// with the margin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Need {
    pub(crate) peak: u64,
    pub(crate) budget: u64,
}

/// The planner's memory bound for this run.
struct Estimator<'a> {
    args: &'a TrainArgs,
    config: &'a Lfm2Config,
    size: LlamaSize,
    /// The embedding table is also the output head.
    tied: bool,
    lora: bool,
    precision: plan::Precision,
    /// The trained tensors with their gradients and AdamW moments.
    adapter_mib: u64,
    /// Values per token the LoRA planner leaves out: the adapters outside the
    /// attention projections, output, scaled output and sum of each.
    extra_values: usize,
    margin: f64,
    /// The largest buffer one kernel can bind.
    binding_limit: u64,
    /// The most workgroups one dispatch dimension may have.
    group_limit: usize,
    /// Rows per chunk of the head in merged passes, when the choice sets it.
    head_rows: Option<usize>,
}

impl<'a> Estimator<'a> {
    fn new(run: &Run<'a>, adapter: Option<&AdapterReport>) -> Self {
        let (args, base) = (run.args, run.base);
        let config = &base.config;
        let precision = if base.q8 {
            plan::Precision::Q8
        } else if base.q4.is_some() {
            plan::Precision::Q4
        } else if base.f16_weights {
            plan::Precision::F16
        } else {
            plan::Precision::F32
        };
        let elements: usize = run
            .params
            .values()
            .map(|t| t.data.shape.iter().product::<usize>())
            .sum();
        let extra_values = run
            .params
            .iter()
            .filter(|(name, _)| name.ends_with("lora_B.weight") && !name.contains(".self_attn."))
            .map(|(_, t)| 3 * t.data.shape.last().copied().unwrap_or(0))
            .sum();
        let limits = base.ctx.device.limits();
        let model = &run.trainer.model;
        Self {
            args,
            config,
            size: LlamaSize {
                layers: config.num_hidden_layers,
                hidden: config.hidden_size,
                heads: config.num_attention_heads,
                mlp_hidden: config.intermediate_size,
                context: config.max_position_embeddings.unwrap_or(0),
                vocab: config.vocab_size,
            },
            tied: Arc::ptr_eq(&model.lm_head.weight.data, &model.embed_tokens.data),
            lora: args.train_modules.eq_ignore_ascii_case("lora"),
            precision,
            // f32 value, gradient and the two moments.
            adapter_mib: (elements as u64 * 16).div_ceil(MIB),
            extra_values,
            margin: margin_for(adapter),
            binding_limit: limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size),
            // Metal and DX12 allow 65535; a driver that allows more is held
            // to the same.
            group_limit: limits.max_compute_workgroups_per_dimension.min(65_535) as usize,
            head_rows: None,
        }
    }

    /// The most rows of logits a pass of `rows` supervised rows at most forms
    /// at once, with the head chunked at `chunk` rows.
    fn logit_rows(&self, rows: usize, chunk: Option<usize>) -> usize {
        let whole = rows.min(max_whole_head_rows(self.config.vocab_size));
        chunk.map_or(whole, |chunk| whole.min(chunk))
    }

    /// The planner's peak of a run whose passes are as large as `pass`, with
    /// `passes` of them per optimizer step, block checkpointing on with
    /// `checkpoint`, and the head in chunks of `chunk` rows.
    fn estimate_mib(
        &self,
        pass: Pass,
        passes: usize,
        checkpoint: bool,
        chunk: Option<usize>,
    ) -> u64 {
        let (args, config) = (self.args, self.config);
        let blocks = config.num_hidden_layers.max(1);
        let overlap = if passes > 1 {
            1.0 + plan::ACCUMULATION_OVERLAP
        } else {
            1.0
        };
        let (q, kv) = attention_widths(config);
        // The packed pass lays queries, keys, values and the attention output
        // out padded again, which the count of its real rows misses.
        let scattered = if pass.padded > pass.active {
            let held = if checkpoint { 1 } else { blocks };
            (pass.padded * held * 3 * (q + kv)) as f64 * 4.0 * overlap
        } else {
            0.0
        };
        // A DPO pass forms the logits of every padded row.
        let pair_logits = if args.data.task == Task::Dpo {
            let rows = pass
                .padded
                .saturating_sub(max_whole_head_rows(config.vocab_size));
            (rows * config.vocab_size) as f64 * 8.0
        } else {
            0.0
        };
        // The planners count the logits of every token of a pass, up to the
        // rows the head forms whole; a chunked head holds fewer.
        let unformed = self.logit_rows(pass.active, None) - self.logit_rows(pass.active, chunk);
        let saved = (unformed * config.vocab_size) as u64 * HEAD_LOGIT_BYTES_PER_VALUE / MIB;
        let peak = if self.lora {
            let checkpointing = if checkpoint {
                Checkpointing::Blocks
            } else {
                Checkpointing::Off
            };
            let estimate = plan::estimate_peak_mib(
                &ModelShape::from_config(String::new(), config),
                &TrainConfig {
                    batch_size: 1,
                    grad_accum: passes,
                    seq_len: pass.active,
                    padded_len: pass.active,
                    lora_rank: args.lora_rank,
                    precision: self.precision,
                    checkpointing,
                },
            );
            let held = if checkpoint { blocks } else { 1 };
            let extra = (self.extra_values / held * pass.active) as f64 * 4.0 * overlap;
            estimate.peak_mib - estimate.adapters_mib
                + estimate.adapters_mib.max(self.adapter_mib)
                + (extra / MIB as f64).ceil() as u64
        } else {
            estimate_pretrain(
                &self.size,
                self.tied,
                1,
                pass.active,
                args.precision,
                args.optimizer,
                checkpoint,
            )
        };
        (peak + ((scattered + pair_logits) / MIB as f64).ceil() as u64).saturating_sub(saved)
    }

    /// The bytes of the largest buffer a pass binds, with the head in chunks
    /// of `chunk` rows.
    fn largest_binding(&self, pass: Pass, chunk: Option<usize>) -> u64 {
        let config = self.config;
        let (q, kv) = attention_widths(config);
        let per_token = config
            .hidden_size
            .max(q + 2 * kv)
            .max(2 * config.intermediate_size);
        let logit_rows = if self.args.data.task == Task::Dpo {
            pass.padded
        } else {
            self.logit_rows(pass.padded, chunk)
        };
        4 * (pass.active as u64 * per_token as u64)
            .max(pass.padded as u64 * q.max(kv) as u64)
            .max(logit_rows as u64 * config.vocab_size as u64)
    }

    /// Attention dispatches one workgroup per sequence and head in one
    /// dimension: an error when a pass of `k` batches needs more than that
    /// dimension may have. One batch per pass is what a run does anyway.
    fn dispatch_fits(&self, worst: &[Pass], k: usize) -> std::result::Result<(), String> {
        let (rows, heads) = (worst[k - 1].rows, self.config.num_attention_heads);
        let groups = rows.saturating_mul(heads);
        if k > 1 && groups > self.group_limit {
            return Err(format!(
                "at {k} per pass one attention dispatch takes {groups} workgroups ({rows} \
                 sequences of {heads} heads), over the {} it may",
                self.group_limit
            ));
        }
        Ok(())
    }

    /// An error when a pass of `k` batches has a dispatch or a buffer too
    /// large for the GPU. One batch per pass is what a run does anyway.
    fn fits(&self, worst: &[Pass], k: usize) -> std::result::Result<(), String> {
        self.dispatch_fits(worst, k)?;
        let bytes = self.largest_binding(worst[k - 1], self.head_rows.filter(|_| k > 1));
        if k > 1 && bytes > self.binding_limit {
            return Err(format!(
                "{k} per pass need a {} MiB buffer, this GPU binds at most {} MiB",
                bytes.div_ceil(MIB),
                self.binding_limit / MIB
            ));
        }
        Ok(())
    }

    /// `n` batches per pass, or when such a pass does not fit the GPU, the
    /// largest smaller count that does, with why `n` does not.
    fn at_most(&self, worst: &[Pass], n: usize) -> (usize, Option<String>) {
        match self.fits(worst, n) {
            Ok(()) => (n, None),
            Err(why) => {
                let smaller = candidates(self.args.grad_accum, n)
                    .into_iter()
                    .find(|&k| self.fits(worst, k).is_ok());
                (smaller.unwrap_or(1), Some(why))
            }
        }
    }

    /// What passes of `k` batches need, from the largest passes of the run,
    /// with block checkpointing on with `checkpoint`; an error when such a
    /// pass does not fit the GPU. Only merged passes chunk the head.
    fn need(
        &self,
        worst: &[Pass],
        k: usize,
        checkpoint: bool,
    ) -> std::result::Result<Need, String> {
        self.fits(worst, k)?;
        let accum = self.args.grad_accum;
        let (one, pass) = (worst[0], worst[k - 1]);
        let chunk = self.head_rows.filter(|_| k > 1);
        let base = self.estimate_mib(one, accum, checkpoint, chunk);
        let merged = self.estimate_mib(pass, accum.div_ceil(k), checkpoint, chunk);
        let growth = merged.saturating_sub(base) as f64 * INCREMENT_FACTOR;
        let peak = base + growth.ceil() as u64;
        let budget = if self.lora {
            (peak as f64 / (1.0 - self.margin)).ceil() as u64
        } else {
            needed_budget_mib(peak, &self.size, self.tied, self.margin)
        };
        Ok(Need { peak, budget })
    }

    /// The estimated peak the memory hint holds merged passes to.
    fn bound(&self, worst: &[Pass]) -> Option<u64> {
        let one = self.need(worst, 1, self.args.checkpoint_blocks).ok()?;
        Some((one.peak as f64 * PEAK_BOUND) as u64)
    }

    /// Whether the choice may turn block checkpointing on for passes of `k`
    /// batches.
    fn may_checkpoint(&self, worst: &[Pass], k: usize) -> bool {
        !self.args.checkpoint_blocks
            && k >= CHECKPOINT_MIN_BATCHES
            && worst[0].active <= CHECKPOINT_MAX_TOKENS
    }

    /// Whether passes of `k` batches taken by the run a run resumes take
    /// block checkpointing: they do where `auto` would not take them without
    /// it.
    fn needs_checkpoint(
        &self,
        worst: &[Pass],
        k: usize,
        allowed: std::result::Result<(u64, &str), String>,
    ) -> bool {
        let need = |k, checkpoint| self.need(worst, k, checkpoint);
        self.may_checkpoint(worst, k)
            && pick(&[(k, false)], allowed, self.bound(worst), need)
                .0
                .is_none()
    }

    /// What `auto` takes of the passes of at most `cap` batches within
    /// `allowed`: the batches per pass and whether block checkpointing is on,
    /// or `None` for one batch per pass; and why. With `bounded` the
    /// estimated peak also stays under [`bound`](Self::bound).
    fn auto(
        &self,
        worst: &[Pass],
        cap: usize,
        allowed: std::result::Result<(u64, &str), String>,
        bounded: bool,
    ) -> (Option<(usize, bool)>, String) {
        let asked = self.args.checkpoint_blocks;
        let mut options = Vec::new();
        for k in candidates(self.args.grad_accum, cap) {
            options.push((k, asked));
            if bounded && self.may_checkpoint(worst, k) {
                options.push((k, true));
            }
        }
        let bound = self.bound(worst).filter(|_| bounded);
        pick(&options, allowed, bound, |k, checkpoint| {
            self.need(worst, k, checkpoint)
        })
    }
}

/// The memory figures the automatic choice reads, in MiB.
#[derive(Clone, Debug)]
struct Memory {
    /// `--memory-mib` or `--vram-mib`.
    user: Option<u64>,
    /// The planner's budget for the device, when it could measure one.
    device: Option<u64>,
    /// Free now, or why that cannot be read.
    free: std::result::Result<u64, String>,
    /// What this process already holds on the GPU.
    held: u64,
}

impl Memory {
    fn read(run: &Run<'_>, adapter: Option<&AdapterReport>) -> Self {
        let planned = plan::budget(
            &BudgetArgs {
                memory_mib: None,
                vram_mib: None,
            },
            adapter,
            plan::total_ram_mib(),
            plan::nvidia_smi_total_mib,
        );
        // Processes of one run share the memory.
        let processes = run.args.world_size.max(1) as u64;
        let bus_id = run.base.ctx.adapter.get_info().device_pci_bus_id;
        let free = match adapter {
            Some(adapter) => free_mib(adapter, &bus_id).map(|free| free / processes),
            None => Err("the GPU is not among the listed adapters".into()),
        };
        Self {
            user: run.args.memory_budget_mib,
            device: (planned.source == BudgetSource::Measured).then_some(planned.mib),
            free,
            held: run.base.ctx.memory().live_bytes() / MIB,
        }
    }

    /// MiB the run may hold and where the figure comes from: the free memory
    /// and what the process holds already, and never more than the budget
    /// given, or without one the device's.
    fn allowed(&self) -> std::result::Result<(u64, &'static str), String> {
        let available = self.free.clone().map(|free| free + self.held);
        match (self.user, available) {
            (Some(user), Ok(available)) if available < user => Ok((available, "free")),
            (Some(user), _) => Ok((user, "in the budget given")),
            (None, Ok(available)) => Ok(match self.device {
                Some(device) if device < available => (device, "in the planner's budget"),
                _ => (available, "free"),
            }),
            (None, Err(why)) => Err(why),
        }
    }
}

/// Free MiB of the adapter's memory: the system's for a GPU that shares it and
/// for the software one, else what nvidia-smi or the Linux driver reports.
/// `bus_id` is the adapter's PCI address, empty when the graphics API gives none.
fn free_mib(adapter: &AdapterReport, bus_id: &str) -> std::result::Result<u64, String> {
    if plan::shares_system_memory(adapter) || adapter.device_type == "Cpu" {
        if cfg!(target_os = "linux") {
            let meminfo = std::fs::read_to_string("/proc/meminfo")
                .map_err(|e| format!("/proc/meminfo: {e}"))?;
            parse_meminfo_available_mib(&meminfo)
        } else if cfg!(target_os = "macos") {
            parse_vm_stat_free_mib(&stdout_of("vm_stat", &[])?)
        } else {
            Err("this system has no reading of its free memory".into())
        }
    } else if adapter.vendor == "NVIDIA" {
        let query = ["--query-gpu=memory.free", "--format=csv,noheader,nounits"];
        plan::parse_nvidia_smi_total_mib(&stdout_of("nvidia-smi", &query)?)
    } else if cfg!(target_os = "linux") {
        driver_free_mib(Path::new("/sys/class/drm"), bus_id)
    } else {
        Err("this system has no reading of this GPU's free memory".into())
    }
}

fn stdout_of(program: &str, args: &[&str]) -> std::result::Result<String, String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    if !out.status.success() {
        return Err(format!("{program} exited with {}", out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// `MemAvailable` from the text of /proc/meminfo, in MiB.
fn parse_meminfo_available_mib(meminfo: &str) -> std::result::Result<u64, String> {
    let kib: u64 = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| rest.split_whitespace().next())
        .ok_or("no MemAvailable in /proc/meminfo")?
        .parse()
        .map_err(|e| format!("/proc/meminfo MemAvailable: {e}"))?;
    Ok(kib / 1024)
}

/// Free, inactive and speculative pages of `vm_stat` output, in MiB.
fn parse_vm_stat_free_mib(text: &str) -> std::result::Result<u64, String> {
    let page: u64 = text
        .split_once("page size of ")
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .ok_or("no page size in the vm_stat output")?
        .parse()
        .map_err(|e| format!("vm_stat page size: {e}"))?;
    let mut pages = 0u64;
    for name in ["Pages free:", "Pages inactive:", "Pages speculative:"] {
        let count: u64 = text
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .ok_or_else(|| format!("no {name} line in the vm_stat output"))?
            .trim()
            .trim_end_matches('.')
            .parse()
            .map_err(|e| format!("vm_stat {name} {e}"))?;
        pages += count;
    }
    Ok(pages * page / MIB)
}

/// Free memory of a discrete GPU whose Linux driver reports it (amdgpu): that
/// of the card at `bus_id` under `cards`. Another card's figure is never taken,
/// since it says nothing about the memory of this one.
fn driver_free_mib(cards: &Path, bus_id: &str) -> std::result::Result<u64, String> {
    if bus_id.is_empty() {
        return Err("the graphics API gives no PCI address for this GPU".into());
    }
    let bytes = |path: &Path| -> std::result::Result<u64, String> {
        std::fs::read_to_string(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .trim()
            .parse()
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let at_bus_id = |device: &Path| {
        std::fs::read_to_string(device.join("uevent")).is_ok_and(|uevent| {
            uevent
                .lines()
                .filter_map(|line| line.strip_prefix("PCI_SLOT_NAME="))
                .any(|slot| slot.eq_ignore_ascii_case(bus_id))
        })
    };
    let listed = std::fs::read_dir(cards).map_err(|e| {
        format!(
            "this GPU's free memory is not reported: {}: {e}",
            cards.display()
        )
    })?;
    for card in listed {
        let device = card
            .map_err(|e| format!("{}: {e}", cards.display()))?
            .path()
            .join("device");
        if !at_bus_id(&device) {
            continue;
        }
        let total = device.join("mem_info_vram_total");
        let used = device.join("mem_info_vram_used");
        if !total.exists() || !used.exists() {
            return Err("this GPU's driver does not report its free memory".into());
        }
        return Ok(bytes(&total)?.saturating_sub(bytes(&used)?) / MIB);
    }
    Err(format!(
        "no card under {} has this GPU's PCI address {bus_id}",
        cards.display()
    ))
}

/// The batches per pass worth trying, largest first: for every count of passes
/// per step, the fewest batches that give it, at most `cap`.
fn candidates(accum: usize, cap: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (1..=accum)
        .map(|passes| accum.div_ceil(passes))
        .filter(|&k| k > 1 && k <= cap)
        .collect();
    out.dedup();
    out
}

/// The first of `options` (batches per pass, block checkpointing) whose need
/// fits `allowed` and whose estimated peak is at most `bound`, or `None` for
/// one batch per pass; and why.
fn pick(
    options: &[(usize, bool)],
    allowed: std::result::Result<(u64, &str), String>,
    bound: Option<u64>,
    need: impl Fn(usize, bool) -> std::result::Result<Need, String>,
) -> (Option<(usize, bool)>, String) {
    let (allowed, figure) = match allowed {
        Ok(allowed) => allowed,
        Err(why) => {
            let line = format!("free memory unknown, {why}; --batches-per-pass N sets it by hand");
            return (None, line);
        }
    };
    let mut refused = String::from("no other size to try");
    for &(k, checkpoint) in options {
        match need(k, checkpoint) {
            Ok(n) if n.budget > allowed => {
                refused = format!(
                    "{k} per pass would need {} MiB with the margin, {allowed} MiB {figure}",
                    n.budget
                );
            }
            Ok(n) if bound.is_some_and(|bound| n.peak > bound) => {
                refused = format!(
                    "{k} per pass would peak at an estimated {} MiB, over {PEAK_BOUND} times one \
                     batch per pass; {MEMORY_HINT_ENV}=performance allows it",
                    n.peak
                );
            }
            Ok(n) => {
                let line = format!(
                    "estimated peak {} MiB, {} MiB with the margin, {allowed} MiB {figure}",
                    n.peak, n.budget
                );
                return (Some((k, checkpoint)), line);
            }
            Err(why) => refused = why,
        }
    }
    (None, refused)
}

/// What the passes of a run take.
pub(crate) struct Chosen {
    /// Loader batches in each pass.
    pub(crate) per_pass: usize,
    /// The planner's figures for such passes, when they take more than one.
    pub(crate) need: Option<Need>,
    /// Block checkpointing the choice turns on.
    pub(crate) checkpoint: bool,
    /// Rows per chunk of the head, `None` to leave it to the trainer.
    pub(crate) head_rows: Option<usize>,
}

impl Chosen {
    const ONE: Self = Self {
        per_pass: 1,
        need: None,
        checkpoint: false,
        head_rows: None,
    };

    /// `trainer` with what the choice needs beside the batches per pass.
    pub(crate) fn apply(&self, mut trainer: Trainer) -> Trainer {
        if self.checkpoint {
            trainer.model = trainer.model.with_block_checkpointing(true);
        }
        match self.head_rows {
            Some(rows) => trainer.with_head_chunk_rows(rows),
            None => trainer,
        }
    }
}

/// The batches each pass of this run takes, chosen before its first step; the
/// choice and its reason go to the log.
pub(crate) fn choose(run: &Run<'_>, loader: &mut DataLoader<TextDataset>) -> Chosen {
    let args = run.args;
    let accum = args.grad_accum;
    if accum <= 1 {
        return Chosen::ONE;
    }
    let say = |k: usize, why: &str| eprintln!("batches per pass: {k} ({why})");
    // A number that is not this run's to choose: asked for, or taken by the
    // run it resumes, which it then repeats. With it, why it is taken and what
    // to call it when it does not fit.
    let set = match args.batches_per_pass {
        PerPass::Fixed(n) => Some((
            n,
            "set with --batches-per-pass",
            "asked with --batches-per-pass",
        )),
        PerPass::AfterFailure => Some((1, "the first step with more failed", "")),
        PerPass::Auto => run
            .resumed
            .map(|n| (n, "as the resumed run took", "taken by the resumed run")),
    };
    if let Some((1, why, _)) = set {
        say(1, why);
        return Chosen::ONE;
    }
    if !run.trainer.model.supports_batching() {
        say(1, "this model runs its sequences one at a time");
        return Chosen::ONE;
    }
    let cap = if args.data.task == Task::Dpo {
        accum.min((MAX_PAIRS_PER_PASS / args.batch_size.max(1)).max(1))
    } else {
        accum
    };
    if cap == 1 {
        say(1, "a DPO pass takes at most 4 pairs");
        return Chosen::ONE;
    }
    let adapter = adapter_report(&run.base.ctx);
    let mut estimator = Estimator::new(run, adapter.as_ref());
    let worst = largest_passes(run, loader, cap);
    // A DPO pass forms the logits of every row, and only a model that hands
    // out its hidden states can run its head over chunks.
    let chunks = args.data.task != Task::Dpo && run.trainer.model.supports_head_input();
    estimator.head_rows =
        (run.bounded && chunks).then(|| worst[0].padded.clamp(1, HEAD_CHUNK_ROWS));
    let asked = args.checkpoint_blocks;
    // What the choice says of the settings it adds to merged passes.
    let added = |checkpoint: bool| {
        let mut out = String::new();
        if checkpoint && !asked {
            out.push_str("; block checkpointing on");
        }
        if let Some(rows) = estimator.head_rows {
            out.push_str(&format!("; the head in chunks of {rows} rows"));
        }
        out
    };
    let (k, checkpoint) = match set {
        Some((n, why, name)) => {
            let n = n.min(cap);
            let (k, refused) = estimator.at_most(&worst, n);
            // A resumed run is held to the bound as the run it continues was;
            // a number asked for by hand is taken as it is.
            let resumed = run.bounded && args.batches_per_pass == PerPass::Auto;
            let checkpoint = resumed && {
                let memory = Memory::read(run, adapter.as_ref());
                estimator.needs_checkpoint(&worst, k, memory.allowed())
            };
            let added = if k > 1 {
                added(checkpoint)
            } else {
                String::new()
            };
            match refused {
                None => say(k, &format!("{why}{added}")),
                Some(refused) => say(k, &format!("{n} {name}, but {refused}{added}")),
            }
            if let Some(user) = args.memory_budget_mib {
                match estimator.need(&worst, k, checkpoint || asked) {
                    Ok(need) if need.budget > user => eprintln!(
                        "warning: {k} batches per pass are estimated to need {} MiB, over the \
                         {user} MiB budget",
                        need.budget
                    ),
                    Ok(_) => {}
                    Err(why) => eprintln!("warning: {why}"),
                }
            }
            (k, checkpoint)
        }
        None => {
            let memory = Memory::read(run, adapter.as_ref());
            let (taken, why) = estimator.auto(&worst, cap, memory.allowed(), run.bounded);
            let (k, checkpoint) = taken.unwrap_or((1, asked));
            let added = if k > 1 {
                added(checkpoint)
            } else {
                String::new()
            };
            say(k, &format!("{why}{added}"));
            (k, checkpoint && !asked)
        }
    };
    if k == 1 {
        return Chosen::ONE;
    }
    Chosen {
        per_pass: k,
        need: estimator.need(&worst, k, checkpoint || asked).ok(),
        checkpoint,
        head_rows: estimator.head_rows,
    }
}

/// A first optimizer step in merged passes that the GPU could not run: an
/// allocation failed or the device was lost. The run can start again with one
/// batch per pass, which needs the memory a run needed without merging.
#[derive(Debug)]
pub(crate) struct FirstPassFailed {
    per_pass: usize,
    why: String,
}

impl std::fmt::Display for FirstPassFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { per_pass, why } = self;
        write!(
            f,
            "the first step with {per_pass} batches per pass failed: {why}"
        )
    }
}

impl std::error::Error for FirstPassFailed {}

/// Runs `pass`, one pass of the run's first optimizer step. With merged passes
/// (`per_pass`), a failure for want of GPU memory or a lost device comes back
/// as [`FirstPassFailed`]. Any other failure, and a stalled GPU, goes on as it
/// would.
pub(crate) fn guard_first_step<T>(
    ctx: &WgpuContext,
    per_pass: Option<usize>,
    pass: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some(per_pass) = per_pass else {
        return pass();
    };
    // wgpu reports a lost device to this callback and not as an error.
    let lost = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&lost);
    ctx.device
        .set_device_lost_callback(move |_, _| flag.store(true, Ordering::SeqCst));
    let stalled = ferrotensor_backend::gpu_stalled();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        #[cfg(test)]
        tests::inject_fault(ctx);
        pass()
    }));
    let lost = || lost.load(Ordering::SeqCst);
    let memory = |message: &str| lost() || crate::looks_like_gpu_memory_loss(message);
    let device_lost = || "the GPU device was lost".to_string();
    let why = match outcome {
        Ok(Ok(value)) if !lost() => return Ok(value),
        Ok(Ok(_)) => device_lost(),
        Ok(Err(e)) if memory(&e.to_string()) => e.to_string(),
        Ok(Err(e)) => return Err(e),
        Err(payload) => {
            let message = crate::panic_message(&*payload);
            if (!stalled && ferrotensor_backend::gpu_stalled()) || !memory(message) {
                resume_unwind(payload);
            }
            // After a loss wgpu panics over whatever it could not make.
            if lost() {
                device_lost()
            } else {
                message.trim().to_string()
            }
        }
    };
    Err(FirstPassFailed { per_pass, why }.into())
}

/// Cuts `metrics.jsonl` back to its `rows` bytes from before a run that is
/// about to start again. Several `processes` share the file, so then nothing is
/// cut: the others' rows stay, and an `eval before` row of the failed try.
pub(crate) fn cut_rows_of_failed_run(
    metrics: &Path,
    rows: u64,
    processes: usize,
) -> std::io::Result<()> {
    if processes > 1 {
        return Ok(());
    }
    std::fs::OpenOptions::new()
        .write(true)
        .open(metrics)?
        .set_len(rows)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
