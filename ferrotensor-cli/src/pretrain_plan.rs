//! The memory plan of `ferrotensor pretrain`: an estimate of the GPU memory a
//! training run holds at its peak, and the choice of micro-batch,
//! accumulation and block checkpointing that fits a budget.
//!
//! The estimate counts the buffers Ferrotensor tracks (live tensors plus the
//! idle buffers of the pool, as `--memory-report` shows them) and is fitted
//! to the measured peaks of 13 runs of five shapes on one NVIDIA A10G, ten of
//! them without checkpointing
//! (`notes/scale-2026-12-09/DESIGN-PRETRAIN-PLAN.md`, section 3). The driver
//! and the allocator hold more than the tracked bytes; [`needed_budget_mib`]
//! adds a margin for that.

use crate::plan::{shares_system_memory, Budget, BudgetSource};
use crate::pretrain::{
    parameter_count, shape_for, training_floor_bytes, with_commas, OptimizerKind, Precision,
};
use ferrotensor_backend::adapters::AdapterReport;
use ferrotensor_trainer::pretrain::LlamaSize;
use ferrotensor_trainer::{max_whole_head_rows_within, HEAD_LOGIT_BYTES_PER_VALUE};

const MIB: f64 = 1024.0 * 1024.0;
const MIB_BYTES: u64 = 1024 * 1024;

/// Measured activation bytes over the counted ones (`28 h + 12 f` per token and block).
// Fitted by least squares to the ten runs without checkpointing; the three runs with
// checkpointing check it.
const KEPT_SCALE: f64 = 1.05;
/// Bytes per parameter of scratch beyond the counted terms.
// Fitted with `KEPT_SCALE`. The likely sources are one matrix's gradient before it is added
// and the rounding of buffers to size classes; neither is proven.
const PER_PARAM_BYTES: f64 = 1.0;
/// Idle bytes counted for the buffer pool: its default cap in the measured runs.
// The default is now `ferrotensor_backend::pool::DEFAULT_MAX_POOLED_BYTES`, 128 MiB. The
// estimate has not been fitted again, so it keeps 512.
const POOL_MIB: f64 = 512.0;
/// MiB of driver and allocator memory that Ferrotensor does not count, at the least.
// The measured gap of every flat run up to 370M parameters was 260 to 409 MiB.
pub(crate) const UNTRACKED_MIB: u64 = 400;
/// Share of the estimate added for the untracked memory that grows with the model.
// It is above the largest measured gap: 3% over a 15% margin at 1B.
pub(crate) const MARGIN: f64 = 0.15;
/// The margin on a backend or a GPU the estimate was not measured on:
/// Metal and DX12, or a GPU that shares system memory.
pub(crate) const UNMEASURED_MARGIN: f64 = 0.25;
/// Share of the gradient bytes added to the allowance once they are larger than
/// [`POOL_CAP_BYTES`].
// Before the pool kept the gradients, the peak of a 1B run grew over 50 steps by 1,527 MiB of
// untracked memory. This stays until a run on the final build shows the peak flat for a
// second shape.
pub(crate) const GRADIENT_ALLOWANCE: f64 = 0.25;
/// The pool cap of the measured runs in bytes; gradients above it add [`GRADIENT_ALLOWANCE`].
const POOL_CAP_BYTES: u64 = 512 * 1024 * 1024;
/// Tokens per sequence the estimate is calibrated for; no other length was
/// measured.
pub(crate) const MEASURED_SEQ_LEN: usize = 512;
/// The shortest `--seq-len` the refusal message suggests.
const MIN_SEQ_LEN: usize = 16;

/// The `--params` presets, largest first.
const PRESETS: [(&str, usize); 5] = [
    ("2b", 2_000_000_000),
    ("1b", 1_000_000_000),
    ("350m", 350_000_000),
    ("100m", 100_000_000),
    ("10m", 10_000_000),
];

/// Estimated tracked GPU memory in MiB of training `size` at micro-batch `batch` and sequence
/// length `seq`, with every weight trained. With `tied` the embedding table is also the output
/// head.
// Weights, gradients and optimizer state are [`training_floor_bytes`]. Activations kept for
// backward are `layers x tokens x (28 h + 12 f)` bytes (`tokens = batch x seq`), or with
// `checkpoint` the input of every block plus one block: `tokens x (4 layers h + 28 h + 12 f)`.
// The logits and their gradient are 8 bytes per value over at most the rows that
// `head_bytes` holds (`--head-memory-mib`). The pool adds [`POOL_MIB`] and each parameter
// [`PER_PARAM_BYTES`].
#[expect(
    clippy::too_many_arguments,
    reason = "the model and the settings of one run, each a plain value"
)]
pub(crate) fn estimate_pretrain_within(
    size: &LlamaSize,
    tied: bool,
    batch: usize,
    seq: usize,
    precision: Precision,
    optimizer: OptimizerKind,
    checkpoint: bool,
    head_bytes: u64,
) -> u64 {
    let (layers, h, f) = (
        size.layers as f64,
        size.hidden as f64,
        size.mlp_hidden as f64,
    );
    let tokens = (batch * seq) as f64;
    let per_block = 28.0 * h + 12.0 * f;
    let kept = if checkpoint {
        tokens * (4.0 * layers * h + per_block)
    } else {
        layers * tokens * per_block
    };
    let rows = (batch * seq).min(max_whole_head_rows_within(size.vocab, head_bytes)) as f64;
    let logits = HEAD_LOGIT_BYTES_PER_VALUE as f64 * size.vocab as f64 * rows;
    let fixed = training_floor_bytes(size, tied, optimizer, precision) as f64;
    let scratch = PER_PARAM_BYTES * parameter_count(size, tied) as f64;
    let bytes = fixed + KEPT_SCALE * kept + logits + scratch;
    (bytes / MIB + POOL_MIB).round() as u64
}

/// Bytes of f32 gradients of `size`.
fn gradient_bytes(size: &LlamaSize, tied: bool) -> u64 {
    4 * parameter_count(size, tied) as u64
}

/// The smallest budget in MiB on which an estimate of `estimate_mib` fits.
// It is the estimate times `1 + margin`, plus [`UNTRACKED_MIB`], plus a quarter of the gradient
// bytes when they are larger than [`POOL_CAP_BYTES`].
pub(crate) fn needed_budget_mib(
    estimate_mib: u64,
    size: &LlamaSize,
    tied: bool,
    margin: f64,
) -> u64 {
    let gradients = gradient_bytes(size, tied);
    let allowance = if gradients > POOL_CAP_BYTES {
        GRADIENT_ALLOWANCE * gradients as f64 / MIB
    } else {
        0.0
    };
    (estimate_mib as f64 * (1.0 + margin) + UNTRACKED_MIB as f64 + allowance).ceil() as u64
}

/// What the user fixed on the command line; the plan keeps it.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pinned {
    /// `--batch-size` or `--grad-accum` given: the micro-batch is not changed.
    pub(crate) batch_size: Option<usize>,
    /// `--batch-size` was given.
    pub(crate) batch_flag: bool,
    /// `--grad-accum` was given.
    pub(crate) accum_flag: bool,
    /// `--checkpoint-blocks` given: checkpointing stays on.
    pub(crate) checkpoint_blocks: bool,
}

/// The inputs of [`plan_pretrain`] that do not change while it searches.
#[derive(Copy, Clone, Debug)]
pub(crate) struct PretrainRun<'a> {
    pub(crate) size: &'a LlamaSize,
    /// Whether the embedding table is also the output head.
    pub(crate) tied: bool,
    /// The `--params` that picked `size`, when one did and the tie can still be chosen.
    pub(crate) params: Option<usize>,
    pub(crate) seq_len: usize,
    pub(crate) precision: Precision,
    pub(crate) optimizer: OptimizerKind,
    /// Most bytes for the logits of lm_head and their gradient.
    pub(crate) head_bytes: u64,
    /// Sequences per optimizer step: micro-batch times accumulation.
    pub(crate) sequences_per_step: usize,
    pub(crate) budget_mib: u64,
    /// [`MARGIN`], or [`UNMEASURED_MARGIN`].
    pub(crate) margin: f64,
    pub(crate) pinned: Pinned,
}

/// A chosen configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PretrainPlan {
    pub(crate) batch_size: usize,
    pub(crate) grad_accum: usize,
    pub(crate) checkpoint_blocks: bool,
    /// What [`estimate_pretrain_within`] gives for it.
    pub(crate) estimate_mib: u64,
    /// [`needed_budget_mib`] of it.
    pub(crate) needed_budget_mib: u64,
    /// Whether `needed_budget_mib` is within the budget. When it is not,
    /// the plan is the smallest configuration: the smallest micro-batch with
    /// checkpointing.
    pub(crate) fits: bool,
}

/// The micro-batches that divide `sequences`, largest first.
fn divisors_descending(sequences: usize) -> Vec<usize> {
    (1..=sequences.max(1))
        .rev()
        .filter(|b| sequences.max(1).is_multiple_of(*b))
        .collect()
}

/// Picks the micro-batch, accumulation and checkpointing for `run`.
// The largest micro-batch that divides the sequences per step and fits wins, without
// checkpointing first. Checkpointing recomputes the forward pass of every block in backward,
// which cost 29% of the step time at the 1B shape (0.589 against 0.458 s at batch 1), more
// than the 10% that batch 2 gains there. So it turns on only when no micro-batch fits without
// it, again with the largest micro-batch that fits. A pinned micro-batch is the only one
// tried, and a pinned checkpointing keeps it on. When nothing fits the plan is the smallest
// configuration, with `fits` false and the budget that would hold it.
pub(crate) fn plan_pretrain(run: &PretrainRun<'_>) -> PretrainPlan {
    let sequences = run.sequences_per_step.max(1);
    let batches = match run.pinned.batch_size {
        Some(b) => vec![b.max(1)],
        None => divisors_descending(sequences),
    };
    let checkpointings: &[bool] = if run.pinned.checkpoint_blocks {
        &[true]
    } else {
        &[false, true]
    };
    let plan_of = |batch: usize, checkpoint: bool| {
        let estimate = estimate_pretrain_within(
            run.size,
            run.tied,
            batch,
            run.seq_len,
            run.precision,
            run.optimizer,
            checkpoint,
            run.head_bytes,
        );
        let needed = needed_budget_mib(estimate, run.size, run.tied, run.margin);
        PretrainPlan {
            batch_size: batch,
            grad_accum: (sequences / batch).max(1),
            checkpoint_blocks: checkpoint,
            estimate_mib: estimate,
            needed_budget_mib: needed,
            fits: needed <= run.budget_mib,
        }
    };
    for &checkpoint in checkpointings {
        for &batch in &batches {
            let plan = plan_of(batch, checkpoint);
            if plan.fits {
                return plan;
            }
        }
    }
    plan_of(batches.last().copied().unwrap_or(1), true)
}

/// The biggest `--params` preset that fits `run`'s budget at micro-batch 1 with checkpointing.
// The vocabulary, sequence length, precision and optimizer are `run`'s. A preset that cannot
// be built at this vocabulary is not offered.
pub(crate) fn largest_fitting_preset(run: &PretrainRun<'_>) -> Option<(&'static str, usize)> {
    PRESETS.iter().find_map(|&(name, target)| {
        let Ok(shape) = shape_for(target, run.size.vocab, run.tied) else {
            return None;
        };
        let size = shape.size(run.size.context, run.size.vocab);
        let estimate = estimate_pretrain_within(
            &size,
            run.tied,
            1,
            run.seq_len,
            run.precision,
            run.optimizer,
            true,
            run.head_bytes,
        );
        (needed_budget_mib(estimate, &size, run.tied, run.margin) <= run.budget_mib)
            .then(|| (name, parameter_count(&size, run.tied)))
    })
}

/// The largest sequence length below `run`'s at which `plan`'s micro-batch
/// and checkpointing fit, found by halving, or `None`.
pub(crate) fn largest_fitting_seq_len(run: &PretrainRun<'_>, plan: &PretrainPlan) -> Option<usize> {
    let mut seq = run.seq_len / 2;
    while seq >= MIN_SEQ_LEN {
        let estimate = estimate_pretrain_within(
            run.size,
            run.tied,
            plan.batch_size,
            seq,
            run.precision,
            run.optimizer,
            plan.checkpoint_blocks,
            run.head_bytes,
        );
        if needed_budget_mib(estimate, run.size, run.tied, run.margin) <= run.budget_mib {
            return Some(seq);
        }
        seq /= 2;
    }
    None
}

/// Why a run is refused.
pub(crate) enum Cause<'a> {
    /// The weights, gradients and optimizer state alone do not fit.
    Floor {
        parameters: usize,
        floor_mib: u64,
        /// The budget and where it came from, as text.
        budget: String,
    },
    /// No micro-batch, accumulation and checkpointing fit; this is the smallest.
    Plan(&'a PretrainPlan),
}

/// The settings that fit when the flags that pin the micro-batch are
/// released, when those flags are the reason that `plan` does not fit.
fn released_plan(run: &PretrainRun<'_>) -> Option<PretrainPlan> {
    run.pinned.batch_size?;
    let released = plan_pretrain(&PretrainRun {
        pinned: Pinned {
            batch_size: None,
            batch_flag: false,
            accum_flag: false,
            ..run.pinned
        },
        ..*run
    });
    released.fits.then_some(released)
}

/// The model that the same `--params` builds with a head of its own, as its parameter count and
/// plan, when `run` is tied, `--params` picked its shape and that model fits the same flags.
// A tied `--params` shape can have one block more than the untied one (1b at vocabulary 8192:
// 28 against 27), and then it needs more memory.
fn untied_fit(run: &PretrainRun<'_>) -> Option<(usize, PretrainPlan)> {
    if !run.tied {
        return None;
    }
    let size = shape_for(run.params?, run.size.vocab, false)
        .ok()?
        .size(run.size.context, run.size.vocab);
    let plan = plan_pretrain(&PretrainRun {
        size: &size,
        tied: false,
        ..*run
    });
    plan.fits.then_some((parameter_count(&size, false), plan))
}

/// The text of the exit-code-2 refusal of `pretrain` and of `plan`.
// It gives the cause, the flag that is the reason when one is, `--no-tie-embeddings` when the
// same `--params` fits with it, the largest `--params` that fits, and a shorter `--seq-len` when
// one fits.
pub(crate) fn refusal_message(run: &PretrainRun<'_>, cause: &Cause<'_>) -> String {
    let untied = match untied_fit(run) {
        Some((parameters, plan)) => format!(
            "; with --no-tie-embeddings the same --params builds a model of {} parameters that \
             fits this budget ({} MiB needed)",
            with_commas(parameters),
            with_commas(plan.needed_budget_mib as usize),
        ),
        None => String::new(),
    };
    // Beside that model, the largest preset below is the largest tied one.
    let kind = if untied.is_empty() { "" } else { "tied " };
    let shape = match largest_fitting_preset(run) {
        Some((name, parameters)) => format!(
            "; the largest {kind}shape that fits is --params {name} ({} parameters)",
            with_commas(parameters)
        ),
        None => String::new(),
    };
    match cause {
        Cause::Floor {
            parameters,
            floor_mib,
            budget,
        } => format!(
            "a model of {} parameters needs at least {} MiB on the GPU for its weights, \
             gradients and optimizer state alone, and the memory budget is {budget}{untied}{shape}; \
             pass --force to train anyway, or --memory-mib to set the budget",
            with_commas(*parameters),
            with_commas(*floor_mib as usize),
        ),
        Cause::Plan(plan) => {
            let seq = match largest_fitting_seq_len(run, plan) {
                Some(seq) => format!("; --seq-len {seq} would fit this shape"),
                None => String::new(),
            };
            let checkpointing = if plan.checkpoint_blocks {
                " with --checkpoint-blocks"
            } else {
                ""
            };
            let released = match (released_plan(run), run.pinned.batch_size) {
                (Some(released), Some(batch)) => {
                    let (flags, verb, pronoun) =
                        match (run.pinned.batch_flag, run.pinned.accum_flag) {
                            (true, true) => (
                                format!(
                                    "--batch-size {batch} and --grad-accum {}",
                                    run.sequences_per_step / batch.max(1)
                                ),
                                "are",
                                "them",
                            ),
                            (false, true) => (
                                format!("--grad-accum {}", run.sequences_per_step / batch.max(1)),
                                "is",
                                "it",
                            ),
                            _ => (format!("--batch-size {batch}"), "is", "it"),
                        };
                    format!(
                        "; {flags} {verb} the reason: without {pronoun}, micro-batch {} x \
                         accumulation {}{} fits and needs a budget of {} MiB",
                        released.batch_size,
                        released.grad_accum,
                        if released.checkpoint_blocks {
                            " with --checkpoint-blocks"
                        } else {
                            ""
                        },
                        with_commas(released.needed_budget_mib as usize),
                    )
                }
                _ => String::new(),
            };
            format!(
                "no configuration fits the {} MiB budget; the smallest (--batch-size {}{checkpointing}) \
                 needs {} MiB, which fits a budget of {} MiB or more{released}{untied}{shape}{seq}; \
                 pass --force to train anyway",
                with_commas(run.budget_mib as usize),
                plan.batch_size,
                with_commas(plan.estimate_mib as usize),
                with_commas(plan.needed_budget_mib as usize),
            )
        }
    }
}

/// What `pretrain` does with a plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Train with `plan`; `note` is a line for stderr, when there is one.
    Run {
        plan: PretrainPlan,
        note: Option<String>,
    },
    /// The budget is a guess, so the settings are the ones asked for and
    /// `plan` only reports whether they fit; `note` says so.
    Assumed { plan: PretrainPlan, note: String },
    /// Exit with code 2 and this message.
    Refuse { message: String },
}

/// The margin to use on `adapter`.
// [`MARGIN`] is for Vulkan with memory of its own, the one the estimate was measured on.
// Every other backend, a GPU that shares system memory and an unknown adapter get
// [`UNMEASURED_MARGIN`].
pub(crate) fn margin_for(adapter: Option<&AdapterReport>) -> f64 {
    match adapter {
        Some(a) if a.backend == "Vulkan" && !shares_system_memory(a) => MARGIN,
        _ => UNMEASURED_MARGIN,
    }
}

/// What the command line asks for.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Request {
    pub(crate) batch_size: usize,
    pub(crate) grad_accum: usize,
    pub(crate) checkpoint_blocks: bool,
    /// `--batch-size` was given.
    pub(crate) batch_given: bool,
    /// `--grad-accum` was given.
    pub(crate) accum_given: bool,
}

/// The model, the budget and the fixed flags of a run.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Setup<'a> {
    pub(crate) size: &'a LlamaSize,
    /// Whether the embedding table is also the output head.
    pub(crate) tied: bool,
    /// The `--params` that picked `size`, when one did and the tie can still be chosen.
    pub(crate) params: Option<usize>,
    pub(crate) seq_len: usize,
    pub(crate) precision: Precision,
    pub(crate) optimizer: OptimizerKind,
    pub(crate) budget: &'a Budget,
    pub(crate) margin: f64,
    /// Most bytes for the logits of lm_head and their gradient.
    pub(crate) head_bytes: u64,
}

impl<'a> Setup<'a> {
    fn run(&self, request: &Request) -> PretrainRun<'a> {
        // A flag the user gave is kept: the micro-batch and the accumulation
        // stay as given, and only checkpointing may be added. With neither
        // flag, the sequences per step stay and the split changes.
        let given = request.batch_given || request.accum_given;
        PretrainRun {
            size: self.size,
            tied: self.tied,
            params: self.params,
            seq_len: self.seq_len,
            precision: self.precision,
            optimizer: self.optimizer,
            head_bytes: self.head_bytes,
            sequences_per_step: request.batch_size.max(1) * request.grad_accum.max(1),
            budget_mib: self.budget.mib,
            margin: self.margin,
            pinned: Pinned {
                batch_size: given.then_some(request.batch_size.max(1)),
                batch_flag: request.batch_given,
                accum_flag: request.accum_given,
                checkpoint_blocks: request.checkpoint_blocks,
            },
        }
    }

    /// Runs the request as it is when it fits, else the plan. An assumed
    /// budget is a guess: the request is kept, whether it fits or not.
    pub(crate) fn decide(&self, request: &Request) -> Decision {
        if self.budget.source == BudgetSource::Assumed {
            let plan = self.asked_plan(request);
            let note = format!(
                "budget {} MiB is {}; the settings are kept as asked, since a guess never changes a \
                 run: micro-batch {} x accumulation {}, checkpoint-blocks {}, needs {} MiB, so it {} \
                 this budget",
                with_commas(self.budget.mib as usize),
                self.budget.reason,
                plan.batch_size,
                plan.grad_accum,
                if plan.checkpoint_blocks { "on" } else { "off" },
                with_commas(plan.needed_budget_mib as usize),
                if plan.fits { "fits" } else { "does not fit" },
            );
            return Decision::Assumed { plan, note };
        }
        if let Some(message) = self.floor_refusal(request) {
            return Decision::Refuse { message };
        }
        let run = self.run(request);
        let plan = plan_pretrain(&run);
        if plan.fits {
            Decision::Run { plan, note: None }
        } else {
            Decision::Refuse {
                message: refusal_message(&run, &Cause::Plan(&plan)),
            }
        }
    }

    /// The refusal when the weights, gradients and optimizer state alone are
    /// more than a known budget, whatever the settings.
    pub(crate) fn floor_refusal(&self, request: &Request) -> Option<String> {
        if self.budget.source == BudgetSource::Assumed {
            return None;
        }
        let floor = training_floor_bytes(self.size, self.tied, self.optimizer, self.precision);
        if floor <= self.budget.mib.saturating_mul(MIB_BYTES) {
            return None;
        }
        let cause = Cause::Floor {
            parameters: parameter_count(self.size, self.tied),
            floor_mib: floor.div_ceil(MIB_BYTES),
            budget: format!(
                "{} MiB ({}: {})",
                with_commas(self.budget.mib as usize),
                self.budget.source.as_str(),
                self.budget.reason
            ),
        };
        Some(refusal_message(&self.run(request), &cause))
    }

    /// The request as it is, with the estimate and the budget it needs.
    fn asked_plan(&self, request: &Request) -> PretrainPlan {
        let batch = request.batch_size.max(1);
        let estimate = estimate_pretrain_within(
            self.size,
            self.tied,
            batch,
            self.seq_len,
            self.precision,
            self.optimizer,
            request.checkpoint_blocks,
            self.head_bytes,
        );
        let needed = needed_budget_mib(estimate, self.size, self.tied, self.margin);
        PretrainPlan {
            batch_size: batch,
            grad_accum: request.grad_accum.max(1),
            checkpoint_blocks: request.checkpoint_blocks,
            estimate_mib: estimate,
            needed_budget_mib: needed,
            fits: needed <= self.budget.mib,
        }
    }

    /// The plan for the request, whether it fits or not.
    pub(crate) fn plan(&self, request: &Request) -> PretrainPlan {
        plan_pretrain(&self.run(request))
    }

    /// The budget in MiB that the request as given needs.
    pub(crate) fn needed_for(&self, request: &Request) -> u64 {
        let estimate = estimate_pretrain_within(
            self.size,
            self.tied,
            request.batch_size.max(1),
            self.seq_len,
            self.precision,
            self.optimizer,
            request.checkpoint_blocks,
            self.head_bytes,
        );
        needed_budget_mib(estimate, self.size, self.tied, self.margin)
    }
}

/// The `chosen` key of the JSON of `pretrain` and of `plan --task pretrain`.
#[derive(serde::Serialize, Debug, PartialEq, Eq)]
pub(crate) struct Chosen {
    pub(crate) batch_size: usize,
    pub(crate) seq_len: usize,
    pub(crate) precision: &'static str,
    pub(crate) checkpoint_blocks: bool,
}

/// The keys the plan adds to the JSON summary of `pretrain`.
#[derive(serde::Serialize, Debug, PartialEq, Eq)]
pub(crate) struct PlanSummary {
    pub(crate) chosen: Chosen,
    pub(crate) grad_accum: usize,
    pub(crate) budget_mib: u64,
    pub(crate) estimated_peak_mib: u64,
    pub(crate) fits: bool,
}

impl PlanSummary {
    pub(crate) fn new(setup: &Setup<'_>, plan: &PretrainPlan) -> Self {
        Self {
            chosen: Chosen {
                batch_size: plan.batch_size,
                seq_len: setup.seq_len,
                precision: setup.precision.as_str(),
                checkpoint_blocks: plan.checkpoint_blocks,
            },
            grad_accum: plan.grad_accum,
            budget_mib: setup.budget.mib,
            estimated_peak_mib: plan.estimate_mib,
            fits: plan.fits,
        }
    }
}

/// The one stderr line that says what was chosen and why.
pub(crate) fn settings_line(
    setup: &Setup<'_>,
    request: &Request,
    plan: &PretrainPlan,
    requested_needed_mib: u64,
) -> String {
    let asked = plan.batch_size == request.batch_size.max(1)
        && plan.grad_accum == request.grad_accum.max(1)
        && plan.checkpoint_blocks == request.checkpoint_blocks;
    let why = if asked {
        "as asked".to_string()
    } else {
        format!(
            "planned: micro-batch {} x accumulation {} without the change needs {} MiB",
            request.batch_size,
            request.grad_accum,
            with_commas(requested_needed_mib as usize)
        )
    };
    format!(
        "micro-batch {} x accumulation {}, checkpoint-blocks {}, estimated peak {} MiB of budget {} MiB ({why})",
        plan.batch_size,
        plan.grad_accum,
        if plan.checkpoint_blocks { "on" } else { "off" },
        with_commas(plan.estimate_mib as usize),
        with_commas(setup.budget.mib as usize),
    )
}

#[cfg(test)]
#[allow(clippy::panic, clippy::expect_used)]
mod tests {
    use super::*;
    use ferrotensor_trainer::HEAD_CHUNK_MIN_BYTES;

    /// The head bound of the measured runs, which formed up to 1 GiB of
    /// logits and gradient whole.
    const MEASURED_HEAD_BYTES: u64 = 1 << 30;

    /// [`estimate_pretrain_within`] the bound of the measured runs, which the
    /// peaks and the design table below were taken at.
    fn estimate_pretrain(
        size: &LlamaSize,
        tied: bool,
        batch: usize,
        seq: usize,
        precision: Precision,
        optimizer: OptimizerKind,
        checkpoint: bool,
    ) -> u64 {
        estimate_pretrain_within(
            size,
            tied,
            batch,
            seq,
            precision,
            optimizer,
            checkpoint,
            MEASURED_HEAD_BYTES,
        )
    }

    /// A shape of the measured runs: 8,192 tokens, 512 positions, kv heads as
    /// many as query heads (the only model `pretrain` builds).
    fn shape(layers: usize, hidden: usize, mlp_hidden: usize) -> LlamaSize {
        LlamaSize {
            layers,
            hidden,
            heads: hidden / 64,
            mlp_hidden,
            context: 512,
            vocab: 8192,
        }
    }

    fn a() -> LlamaSize {
        shape(13, 768, 2048)
    }
    fn b() -> LlamaSize {
        shape(30, 576, 1536)
    }
    fn c() -> LlamaSize {
        shape(32, 960, 2560)
    }
    fn d() -> LlamaSize {
        shape(28, 1728, 4608)
    }
    fn e() -> LlamaSize {
        shape(10, 832, 2240)
    }
    /// The `--params 1b` shape at vocabulary 8192 (995,865,408 parameters).
    fn one_billion() -> LlamaSize {
        shape(27, 1728, 4608)
    }
    /// The `--params 2b` shape at vocabulary 8192 (2,041,743,360 parameters).
    /// The `--params 2b` shape at vocabulary 8192, as the flag builds it.
    fn two_billion() -> LlamaSize {
        shape_for_params(2_000_000_000, 8192)
            .expect("2b has a shape")
            .size(512, 8192)
    }

    /// [`shape_for`] for a model with a head of its own.
    fn shape_for_params(target: usize, vocab: usize) -> Result<crate::pretrain::Shape, String> {
        shape_for(target, vocab, false)
    }

    use OptimizerKind::Adamw;
    use Precision::{F16Mixed, F32};

    /// One measured run: the tracked peak of `--memory-report` on the A10G
    /// (BASELINE.md, INT.md, LANE-C1.md, PROFILE.md, and the box runs of the
    /// design) and the estimate the design table gives for it.
    struct Measured {
        name: &'static str,
        size: LlamaSize,
        batch: usize,
        precision: Precision,
        checkpoint: bool,
        peak: u64,
        table: u64,
    }

    fn measured() -> Vec<Measured> {
        let run = |name, size, batch, precision, checkpoint, peak, table| Measured {
            name,
            size,
            batch,
            precision,
            checkpoint,
            peak,
            table,
        };
        vec![
            run("A-b8", a(), 8, F32, false, 4660, 4921),
            run("A-b16", a(), 16, F32, false, 7447, 7634),
            run("A-b32", a(), 32, F32, false, 13321, 13060),
            run("A-b8-ckpt", a(), 8, F32, true, 2599, 2817),
            run("A-b8-f16", a(), 8, F16Mixed, false, 4847, 5109),
            run("A-b16-f16", a(), 16, F16Mixed, false, 7790, 7822),
            run("B-b8", b(), 8, F32, false, 6709, 7110),
            run("C-b4", c(), 4, F32, false, 10652, 10414),
            run("D-b1", d(), 1, F32, false, 18749, 18759),
            run("D-b1-ckpt", d(), 1, F32, true, 17389, 17423),
            run("D-b2-ckpt", d(), 2, F32, true, 17946, 17607),
            run("E-b8", e(), 8, F32, false, 4158, 4403),
            run("E-b16-f16", e(), 16, F16Mixed, false, 6934, 6889),
        ]
    }

    #[test]
    fn the_parameter_counts_are_those_of_the_measured_runs() {
        assert_eq!(a().parameters(), 104_616_192);
        assert_eq!(b().parameters(), 128_911_680);
        assert_eq!(c().parameters(), 369_685_440);
        assert_eq!(d().parameters(), 1_031_700_672);
        assert_eq!(e().parameters(), 97_248_320);
        assert_eq!(one_billion().parameters(), 995_865_408);
        assert_eq!(two_billion().parameters(), 1_991_538_688);
    }

    #[test]
    fn every_measured_peak_is_within_ten_percent_over_and_five_under() {
        for m in measured() {
            let estimate = estimate_pretrain(
                &m.size,
                false,
                m.batch,
                512,
                m.precision,
                Adamw,
                m.checkpoint,
            );
            let error = estimate as f64 / m.peak as f64 - 1.0;
            assert!(
                (-0.05..=0.10).contains(&error),
                "{}: estimate {estimate} against measured {} is {:+.1}%",
                m.name,
                m.peak,
                error * 100.0
            );
        }
    }

    #[test]
    fn the_estimate_equals_the_design_table_to_one_mib() {
        for m in measured() {
            let estimate = estimate_pretrain(
                &m.size,
                false,
                m.batch,
                512,
                m.precision,
                Adamw,
                m.checkpoint,
            );
            assert!(
                estimate.abs_diff(m.table) <= 1,
                "{}: estimate {estimate}, table {}",
                m.name,
                m.table
            );
        }
        // The five values the design names.
        let value = |size: &LlamaSize, batch, precision, checkpoint| {
            estimate_pretrain(size, false, batch, 512, precision, Adamw, checkpoint)
        };
        assert_eq!(value(&a(), 8, F32, false), 4921);
        assert_eq!(value(&c(), 4, F32, false), 10414);
        assert_eq!(value(&d(), 1, F32, false), 18759);
        assert_eq!(value(&d(), 1, F32, true), 17423);
        assert_eq!(value(&e(), 16, F16Mixed, false), 6889);
    }

    /// The design table lists 18,996 for D at batch 2 without checkpointing,
    /// which no term of its own formula gives: the activations of the second
    /// sequence alone are 1,488 MiB (tracked 18,749 at batch 1). The model
    /// gives 20,279, and that run ran out of memory (smi 22,577 at step 24).
    #[test]
    fn d_at_batch_two_without_checkpointing_is_over_one_gigabyte_above_batch_one() {
        let b1 = estimate_pretrain(&d(), false, 1, 512, F32, Adamw, false);
        let b2 = estimate_pretrain(&d(), false, 2, 512, F32, Adamw, false);
        assert_eq!(b2, 20279);
        // L x 512 tokens x (28 x 1728 + 12 x 4608) bytes x 1.05, plus the
        // logits of 512 more rows (8 x 8192 x 512 bytes = 32 MiB).
        let kept = 28.0 * 512.0 * (28.0 * 1728.0 + 12.0 * 4608.0) * 1.05 / MIB;
        assert!(
            (b2 - b1).abs_diff((kept + 32.0).round() as u64) <= 1,
            "{b1} {b2}"
        );
    }

    #[test]
    fn muon_takes_four_bytes_less_per_block_projection_value() {
        // 1B shape: floor of 11,506 MiB against 15,196 MiB with AdamW
        // (FIX-C.md); the other terms are the same.
        let adamw = estimate_pretrain(&one_billion(), false, 1, 512, F32, Adamw, false);
        let muon = estimate_pretrain(
            &one_billion(),
            false,
            1,
            512,
            F32,
            OptimizerKind::Muon,
            false,
        );
        assert!(
            (adamw - muon).abs_diff(15_196 - 11_506) <= 1,
            "{adamw} {muon}"
        );
    }

    #[test]
    fn the_logits_stop_growing_at_the_rows_the_head_forms_whole() {
        // 8 x 8192 x 2,048 rows = 128 MiB, the default bound: past 4
        // sequences of 512 tokens the head works in chunks and the logits no
        // longer grow.
        let at = |batch| {
            estimate_pretrain_within(
                &e(),
                false,
                batch,
                512,
                F32,
                Adamw,
                true,
                HEAD_CHUNK_MIN_BYTES,
            )
        };
        let step_4_to_8 = at(8) - at(4);
        let kept_per_sequence = 512.0 * (4.0 * 10.0 * 832.0 + 28.0 * 832.0 + 12.0 * 2240.0) * 1.05;
        let expected = (4.0 * kept_per_sequence / MIB).round() as u64;
        assert!(
            step_4_to_8.abs_diff(expected) <= 1,
            "{step_4_to_8} {expected}"
        );
    }

    fn run<'a>(size: &'a LlamaSize, precision: Precision, budget_mib: u64) -> PretrainRun<'a> {
        PretrainRun {
            size,
            tied: false,
            params: None,
            seq_len: 512,
            precision,
            optimizer: Adamw,
            head_bytes: MEASURED_HEAD_BYTES,
            sequences_per_step: 8,
            budget_mib,
            margin: MARGIN,
            pinned: Pinned::default(),
        }
    }

    #[test]
    fn the_budget_needed_is_the_estimate_plus_fifteen_percent_plus_the_allowance() {
        // D at batch 1: 18,759 x 1.15 + 400 = 21,972.85, and a quarter of the
        // 3,935.5 MiB of gradients: 983.9.
        assert_eq!(needed_budget_mib(18_759, &d(), false, MARGIN), 22_957);
        // 100M: gradients (371 MiB) are under `POOL_CAP_BYTES`, no allowance.
        assert_eq!(needed_budget_mib(4403, &e(), false, MARGIN), 5_464);
        // The wider margin of an unmeasured backend.
        assert_eq!(
            needed_budget_mib(4403, &e(), false, UNMEASURED_MARGIN),
            5_904
        );
    }

    #[test]
    fn the_1b_shape_on_a_23028_mib_budget_runs_batch_one_without_checkpointing() {
        let size = one_billion();
        let plan = plan_pretrain(&run(&size, F32, 23_028));
        assert_eq!(
            plan,
            PretrainPlan {
                batch_size: 1,
                grad_accum: 8,
                checkpoint_blocks: false,
                estimate_mib: 18_125,
                needed_budget_mib: 22_194,
                fits: true,
            }
        );
    }

    #[test]
    fn shape_d_on_a_23028_mib_budget_is_the_design_case() {
        let size = d();
        let plan = plan_pretrain(&run(&size, F32, 23_028));
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (1, 8, false)
        );
        assert_eq!(
            (plan.estimate_mib, plan.needed_budget_mib),
            (18_759, 22_957)
        );
        assert!(plan.fits);
    }

    #[test]
    fn a_pinned_batch_of_two_on_shape_d_gets_checkpointing_because_it_ran_out_of_memory() {
        let size = d();
        let mut r = run(&size, F32, 23_028);
        r.pinned.batch_size = Some(2);
        let plan = plan_pretrain(&r);
        // Without checkpointing it needs 20,279 x 1.15 + 400 + 984 = 24,705.
        assert_eq!(
            estimate_pretrain(&size, false, 2, 512, F32, Adamw, false),
            20_279
        );
        assert_eq!(needed_budget_mib(20_279, &size, false, MARGIN), 24_705);
        assert_eq!(
            plan,
            PretrainPlan {
                batch_size: 2,
                grad_accum: 4,
                checkpoint_blocks: true,
                estimate_mib: 17_607,
                needed_budget_mib: 21_632,
                fits: true,
            }
        );
    }

    #[test]
    fn the_1b_shape_in_f16_mixed_needs_checkpointing() {
        let size = one_billion();
        let plan = plan_pretrain(&run(&size, F16Mixed, 23_028));
        assert_eq!(
            plan,
            PretrainPlan {
                batch_size: 1,
                grad_accum: 8,
                checkpoint_blocks: true,
                estimate_mib: 18_711,
                needed_budget_mib: 22_868,
                fits: true,
            }
        );
        // Without checkpointing it is 19,997 MiB, needing 24,347.
        assert_eq!(
            needed_budget_mib(
                estimate_pretrain(&size, false, 1, 512, F16Mixed, Adamw, false),
                &size,
                false,
                MARGIN
            ),
            24_347
        );
    }

    #[test]
    fn the_100m_shape_takes_the_whole_step_as_one_micro_batch() {
        let size = e();
        let mut r = run(&size, F32, 23_028);
        r.sequences_per_step = 16;
        let plan = plan_pretrain(&r);
        assert_eq!(
            plan,
            PretrainPlan {
                batch_size: 16,
                grad_accum: 1,
                checkpoint_blocks: false,
                estimate_mib: 6_717,
                needed_budget_mib: 8_125,
                fits: true,
            }
        );
        // On 3,000 MiB it halves the micro-batch and turns checkpointing on
        // once even batch 1 without it does not fit.
        r.budget_mib = 3_000;
        let plan = plan_pretrain(&r);
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (2, 8, true)
        );
        assert!(plan.fits);
        assert!(plan.needed_budget_mib <= 3_000);
    }

    #[test]
    fn a_pinned_checkpointing_stays_on() {
        let size = e();
        let mut r = run(&size, F32, 23_028);
        r.pinned.checkpoint_blocks = true;
        let plan = plan_pretrain(&r);
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (8, 1, true)
        );
        assert_eq!(plan.estimate_mib, 2_687);
    }

    #[test]
    fn the_2b_shape_is_refused_and_the_message_names_the_largest_preset_that_fits() {
        let size = two_billion();
        let r = run(&size, F32, 23_028);
        let plan = plan_pretrain(&r);
        assert!(!plan.fits);
        // The smallest configuration: micro-batch 1 with checkpointing.
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (1, 8, true)
        );
        assert_eq!(
            (plan.estimate_mib, plan.needed_budget_mib),
            (33_058, 40_316)
        );
        assert_eq!(
            refusal_message(&r, &Cause::Plan(&plan)),
            "no configuration fits the 23,028 MiB budget; the smallest (--batch-size 1 with \
             --checkpoint-blocks) needs 33,058 MiB, which fits a budget of 40,316 MiB or more; \
             the largest shape that fits is --params 1b (995,865,408 parameters); pass --force \
             to train anyway"
        );
    }

    #[test]
    fn a_budget_so_small_that_nothing_fits_names_no_shape() {
        let size = e();
        let mut r = run(&size, F32, 1_000);
        r.sequences_per_step = 16;
        let plan = plan_pretrain(&r);
        assert!(!plan.fits);
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (1, 16, true)
        );
        assert_eq!((plan.estimate_mib, plan.needed_budget_mib), (2_163, 2_888));
        assert_eq!(largest_fitting_preset(&r), None);
        assert_eq!(
            refusal_message(&r, &Cause::Plan(&plan)),
            "no configuration fits the 1,000 MiB budget; the smallest (--batch-size 1 with \
             --checkpoint-blocks) needs 2,163 MiB, which fits a budget of 2,888 MiB or more; \
             pass --force to train anyway"
        );
    }

    #[test]
    fn shape_d_on_3000_mib_does_not_fit_and_names_the_smallest_need() {
        let size = d();
        let r = run(&size, F32, 3_000);
        let plan = plan_pretrain(&r);
        assert!(!plan.fits);
        assert_eq!(
            (plan.estimate_mib, plan.needed_budget_mib),
            (17_423, 21_421)
        );
        // 100M at batch 1 with checkpointing needs 2,974 MiB: it fits.
        assert_eq!(largest_fitting_preset(&r), Some(("100m", 97_248_320)));
        assert!(refusal_message(&r, &Cause::Plan(&plan))
            .contains("which fits a budget of 21,421 MiB or more"));
    }

    const ASSUMED: &str =
        "assumed, not measured: wgpu does not report the memory of a discrete GPU; pass --vram-mib or --memory-mib";

    fn assumed_note_and_plan(size: &LlamaSize, request: &Request) -> (PretrainPlan, String) {
        let mut budget = budget(4_096, BudgetSource::Assumed);
        budget.reason = ASSUMED.to_string();
        let Decision::Assumed { plan, note } = setup(size, 512, &budget).decide(request) else {
            panic!("an assumed budget must keep the asked settings");
        };
        (plan, note)
    }

    #[test]
    fn an_assumed_budget_keeps_the_asked_settings_even_when_they_do_not_fit() {
        // Shape D at batch 8 needs far more than the assumed 4,096 MiB, but
        // the budget is a guess, so nothing changes.
        let size = d();
        let (plan, note) = assumed_note_and_plan(&size, &DEFAULTS);
        assert_eq!(
            (
                plan.batch_size,
                plan.grad_accum,
                plan.checkpoint_blocks,
                plan.fits
            ),
            (8, 1, false, false)
        );
        for part in [
            "4,096 MiB",
            "assumed",
            "--vram-mib",
            "--memory-mib",
            "kept as asked",
        ] {
            assert!(note.contains(part), "{part:?} missing from: {note}");
        }
    }

    #[test]
    fn an_assumed_budget_keeps_a_given_split_and_checkpointing() {
        let size = d();
        let request = Request {
            batch_size: 2,
            grad_accum: 4,
            checkpoint_blocks: true,
            batch_given: true,
            accum_given: true,
        };
        let (plan, _) = assumed_note_and_plan(&size, &request);
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (2, 4, true)
        );
    }

    #[test]
    fn an_assumed_budget_reports_fits_as_computed() {
        let size = LlamaSize {
            layers: 2,
            hidden: 64,
            heads: 1,
            mlp_hidden: 256,
            context: 128,
            vocab: 512,
        };
        let (plan, note) = assumed_note_and_plan(&size, &DEFAULTS);
        assert!(plan.fits);
        assert!(note.contains("fits"), "{note}");
    }

    #[test]
    fn a_known_budget_that_does_not_fit_refuses_for_every_source() {
        let size = d();
        for source in [BudgetSource::Measured, BudgetSource::User] {
            let budget = budget(4_096, source);
            let Decision::Refuse { message } = setup(&size, 512, &budget).decide(&DEFAULTS) else {
                panic!("{source:?} must refuse");
            };
            assert!(
                message.contains("the memory budget is 4,096 MiB"),
                "{message}"
            );
        }
    }

    #[test]
    fn a_known_budget_that_fits_runs_without_a_note() {
        let size = one_billion();
        let budget = budget(23_028, BudgetSource::Measured);
        let Decision::Run { plan, note } = setup(&size, 512, &budget).decide(&DEFAULTS) else {
            panic!("it fits");
        };
        assert_eq!((plan.batch_size, plan.checkpoint_blocks), (1, false));
        assert_eq!(note, None);
    }

    #[test]
    fn micro_batches_are_the_divisors_of_the_sequences_per_step() {
        assert_eq!(divisors_descending(8), vec![8, 4, 2, 1]);
        assert_eq!(divisors_descending(12), vec![12, 6, 4, 3, 2, 1]);
        assert_eq!(divisors_descending(7), vec![7, 1]);
        assert_eq!(divisors_descending(0), vec![1]);
    }

    fn budget(mib: u64, source: BudgetSource) -> Budget {
        Budget {
            mib,
            source,
            reason: "assumed, not measured".to_string(),
        }
    }

    fn setup<'a>(size: &'a LlamaSize, seq_len: usize, budget: &'a Budget) -> Setup<'a> {
        Setup {
            size,
            seq_len,
            precision: F32,
            optimizer: Adamw,
            budget,
            margin: MARGIN,
            tied: false,
            params: None,
            head_bytes: MEASURED_HEAD_BYTES,
        }
    }

    /// The defaults: batch 8, accumulation 1, nothing given.
    const DEFAULTS: Request = Request {
        batch_size: 8,
        grad_accum: 1,
        checkpoint_blocks: false,
        batch_given: false,
        accum_given: false,
    };

    fn planned(decision: Decision) -> PretrainPlan {
        match decision {
            Decision::Run { plan, .. } | Decision::Assumed { plan, .. } => plan,
            Decision::Refuse { message } => panic!("refused: {message}"),
        }
    }

    /// The kit run: 4 layers of 256, vocabulary 2048, 128 tokens, batch 32.
    #[test]
    fn the_kit_command_that_fits_runs_as_asked() {
        let size = LlamaSize {
            layers: 4,
            hidden: 256,
            heads: 4,
            mlp_hidden: 1024,
            context: 128,
            vocab: 2048,
        };
        let budget = budget(23_028, BudgetSource::Measured);
        let setup = setup(&size, 128, &budget);
        for given in [true, false] {
            let request = Request {
                batch_size: 32,
                batch_given: given,
                ..DEFAULTS
            };
            let plan = planned(setup.decide(&request));
            assert_eq!(
                (
                    plan.batch_size,
                    plan.grad_accum,
                    plan.checkpoint_blocks,
                    plan.fits
                ),
                (32, 1, false, true)
            );
        }
    }

    /// The default run of `--params 100m` (batch 8, accumulation 1, no
    /// checkpointing): the plan leaves it as it is, with and without flags.
    #[test]
    fn the_100m_preset_with_the_defaults_runs_as_asked() {
        let size = shape_for_params(100_000_000, 8192)
            .expect("100m is reachable")
            .size(512, 8192);
        let budget = budget(23_028, BudgetSource::Measured);
        let setup = setup(&size, 512, &budget);
        let plan = planned(setup.decide(&DEFAULTS));
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (8, 1, false)
        );
        let given = Request {
            batch_given: true,
            accum_given: true,
            ..DEFAULTS
        };
        assert_eq!(planned(setup.decide(&given)), plan);
    }

    /// With no batch flag the 1b preset takes batch 1 x accumulation 8, so the
    /// optimizer step still has 8 sequences.
    #[test]
    fn the_1b_preset_with_no_batch_flag_splits_the_step_and_keeps_the_sequences() {
        let size = one_billion();
        let budget = budget(23_028, BudgetSource::Measured);
        let plan = planned(setup(&size, 512, &budget).decide(&DEFAULTS));
        assert_eq!(
            plan,
            PretrainPlan {
                batch_size: 1,
                grad_accum: 8,
                checkpoint_blocks: false,
                estimate_mib: 18_125,
                needed_budget_mib: 22_194,
                fits: true,
            }
        );
    }

    /// A given `--batch-size` is kept, and only checkpointing is added.
    #[test]
    fn a_given_batch_size_and_accumulation_are_kept() {
        let size = one_billion();
        let budget = budget(23_028, BudgetSource::Measured);
        let setup = setup(&size, 512, &budget);
        let request = Request {
            batch_size: 4,
            grad_accum: 2,
            batch_given: true,
            accum_given: true,
            ..DEFAULTS
        };
        let plan = planned(setup.decide(&request));
        assert_eq!(
            plan,
            PretrainPlan {
                batch_size: 4,
                grad_accum: 2,
                checkpoint_blocks: true,
                estimate_mib: 17_381,
                needed_budget_mib: 21_338,
                fits: true,
            }
        );
        // The asked batch of 8 needs 34,004 MiB as asked (estimate 28,395),
        // so checkpointing is added: 22,170 MiB.
        let eight = Request {
            batch_given: true,
            ..DEFAULTS
        };
        let plan = planned(setup.decide(&eight));
        assert_eq!(
            (plan.batch_size, plan.grad_accum, plan.checkpoint_blocks),
            (8, 1, true)
        );
        assert_eq!(setup.needed_for(&eight), 34_004);
        assert_eq!(plan.needed_budget_mib, 22_170);
    }

    #[test]
    fn a_known_budget_that_nothing_fits_refuses_and_names_a_smaller_params() {
        let size = two_billion();
        let budget = budget(23_028, BudgetSource::User);
        let Decision::Refuse { message } = setup(&size, 512, &budget).decide(&DEFAULTS) else {
            panic!("2b must be refused on 23,028 MiB");
        };
        assert!(message.contains("--params 1b"), "{message}");
        assert!(message.contains("--force"), "{message}");
    }

    /// A pinned micro-batch of 64 on shape E needs 7,129 MiB at 512 tokens
    /// with checkpointing, 5,555 MiB at 256 and 3,491 MiB at 64.
    #[test]
    fn the_refusal_names_a_shorter_seq_len_when_one_fits() {
        let size = e();
        let mut r = run(&size, F32, 6_000);
        r.sequences_per_step = 64;
        r.pinned.batch_size = Some(64);
        let plan = plan_pretrain(&r);
        assert!(!plan.fits);
        assert_eq!(plan.needed_budget_mib, 7_129);
        assert_eq!(largest_fitting_seq_len(&r, &plan), Some(256));
        let message = refusal_message(&r, &Cause::Plan(&plan));
        assert!(message.contains("--seq-len 256 would fit"), "{message}");
        r.budget_mib = 1_000;
        assert_eq!(largest_fitting_seq_len(&r, &plan), None);
    }

    #[test]
    fn the_margin_is_fifteen_percent_on_a_discrete_vulkan_gpu_and_twenty_five_elsewhere() {
        let adapter = |backend: &str, vendor: &str, device_type: &str| AdapterReport {
            name: "t".into(),
            vendor: vendor.into(),
            device_type: device_type.into(),
            backend: backend.into(),
            driver: String::new(),
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 27,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_storage_size: 16384,
            shader_f16: false,
            kernel_timing: None,
            cooperative_matrix: Vec::new(),
            selected: true,
        };
        assert_eq!(
            margin_for(Some(&adapter("Vulkan", "NVIDIA", "DiscreteGpu"))),
            0.15
        );
        assert_eq!(
            margin_for(Some(&adapter("Metal", "Apple", "IntegratedGpu"))),
            0.25
        );
        assert_eq!(
            margin_for(Some(&adapter("Vulkan", "AMD", "IntegratedGpu"))),
            0.25
        );
        assert_eq!(
            margin_for(Some(&adapter("Dx12", "NVIDIA", "DiscreteGpu"))),
            0.25
        );
        assert_eq!(margin_for(None), 0.25);
    }

    #[test]
    fn the_settings_line_says_what_was_chosen_and_why() {
        let size = one_billion();
        let budget = budget(23_028, BudgetSource::Measured);
        let setup = setup(&size, 512, &budget);
        let plan = planned(setup.decide(&DEFAULTS));
        let line = settings_line(&setup, &DEFAULTS, &plan, setup.needed_for(&DEFAULTS));
        assert_eq!(
            line,
            "micro-batch 1 x accumulation 8, checkpoint-blocks off, estimated peak 18,125 MiB of \
             budget 23,028 MiB (planned: micro-batch 8 x accumulation 1 without the change needs \
             34,004 MiB)"
        );
        let size = e();
        let setup = self::setup(&size, 512, &budget);
        let plan = planned(setup.decide(&DEFAULTS));
        assert!(settings_line(&setup, &DEFAULTS, &plan, 0).ends_with("(as asked)"));
    }

    #[test]
    fn the_json_keys_hold_the_chosen_settings() {
        let size = one_billion();
        let budget = budget(23_028, BudgetSource::Measured);
        let setup = setup(&size, 512, &budget);
        let plan = planned(setup.decide(&DEFAULTS));
        let json = serde_json::to_value(PlanSummary::new(&setup, &plan)).expect("serialize");
        assert_eq!(
            json,
            serde_json::json!({
                "chosen": {
                    "batch_size": 1, "seq_len": 512, "precision": "f32",
                    "checkpoint_blocks": false,
                },
                "grad_accum": 8,
                "budget_mib": 23_028,
                "estimated_peak_mib": 18_125,
                "fits": true,
            })
        );
    }

    fn refusal_at(size: &LlamaSize, budget_mib: u64, request: &Request) -> String {
        let budget = budget(budget_mib, BudgetSource::User);
        match setup(size, 512, &budget).decide(request) {
            Decision::Refuse { message } => message,
            other => panic!("not refused: {other:?}"),
        }
    }

    /// The 1b preset at vocabulary 8192 needs 22,170 MiB at micro-batch 8 with
    /// checkpointing, 20,922 MiB at micro-batch 2 and 20,713 MiB at 1. On
    /// 21,000 MiB micro-batch 2 x accumulation 4 fits, so a given
    /// `--batch-size 8` is the reason for the refusal.
    #[test]
    fn a_given_batch_size_is_named_with_the_settings_that_fit_without_it() {
        let size = one_billion();
        let request = Request {
            batch_given: true,
            ..DEFAULTS
        };
        let message = refusal_at(&size, 21_000, &request);
        assert_eq!(
            message,
            "no configuration fits the 21,000 MiB budget; the smallest (--batch-size 8 with \
             --checkpoint-blocks) needs 18,104 MiB, which fits a budget of 22,170 MiB or more; \
             --batch-size 8 is the reason: without it, micro-batch 2 x accumulation 4 with \
             --checkpoint-blocks fits and needs a budget of 20,922 MiB; the largest shape that \
             fits is --params 1b (995,865,408 parameters); --seq-len 128 would fit this shape; \
             pass --force to train anyway"
        );
    }

    #[test]
    fn a_given_accumulation_or_both_flags_are_named() {
        let size = one_billion();
        let accum = Request {
            grad_accum: 2,
            accum_given: true,
            ..DEFAULTS
        };
        let message = refusal_at(&size, 21_000, &accum);
        assert!(
            message.contains("--grad-accum 2 is the reason: without it, micro-batch 2 x accumulation 8 with --checkpoint-blocks fits"),
            "{message}"
        );
        let both = Request {
            batch_given: true,
            accum_given: true,
            ..DEFAULTS
        };
        let message = refusal_at(&size, 21_000, &both);
        assert!(
            message.contains("--batch-size 8 and --grad-accum 1 are the reason: without them, micro-batch 2 x accumulation 4 with --checkpoint-blocks fits"),
            "{message}"
        );
    }

    #[test]
    fn no_flag_is_named_when_the_flags_are_not_the_reason() {
        let size = one_billion();
        // Without a given flag, or when nothing fits even with the flags
        // released, no flag is the reason.
        let message = refusal_at(&size, 20_000, &DEFAULTS);
        assert!(!message.contains("is the reason"), "{message}");
        let given = Request {
            batch_given: true,
            ..DEFAULTS
        };
        let message = refusal_at(&size, 20_000, &given);
        assert!(!message.contains("is the reason"), "{message}");
        // Nor at a micro-batch of 1, which no flag held back.
        let one = Request {
            batch_size: 1,
            grad_accum: 8,
            batch_given: true,
            accum_given: true,
            checkpoint_blocks: true,
        };
        let message = refusal_at(&size, 20_000, &one);
        assert!(!message.contains("is the reason"), "{message}");
    }

    /// The floor refusal and the planner refusal both name the largest
    /// `--params` that fits.
    #[test]
    fn both_refusals_name_the_largest_shape_that_fits() {
        let size = one_billion();
        // 12,000 MiB is under the 15,196 MiB floor of the 1b shape.
        let floor = refusal_at(&size, 12_000, &DEFAULTS);
        assert!(
            floor.starts_with("a model of 995,865,408 parameters needs at least 15,196 MiB"),
            "{floor}"
        );
        assert!(
            floor.contains("the largest shape that fits is --params "),
            "{floor}"
        );
        assert!(floor.ends_with("pass --force to train anyway, or --memory-mib to set the budget"));
        // 100m is the largest preset at 12,000 MiB or more: check the name.
        let plan = refusal_at(&size, 20_000, &DEFAULTS);
        assert!(
            plan.contains("the largest shape that fits is --params "),
            "{plan}"
        );
    }

    #[test]
    fn the_floor_refusal_is_exact_at_the_budget_in_bytes() {
        let size = e();
        let floor = training_floor_bytes(&size, false, Adamw, F32);
        let mib = floor.div_ceil(MIB_BYTES);
        let fits = budget(mib, BudgetSource::User);
        assert_eq!(setup(&size, 512, &fits).floor_refusal(&DEFAULTS), None);
        let under = budget(mib - 1, BudgetSource::User);
        assert!(setup(&size, 512, &under).floor_refusal(&DEFAULTS).is_some());
    }

    /// A given `--checkpoint-blocks` keeps checkpointing on, and the planner
    /// still lowers the micro-batch: 1b at micro-batch 8 with checkpointing
    /// needs 22,170 MiB, which 21,000 MiB do not hold.
    #[test]
    fn a_given_checkpointing_alone_keeps_it_on_and_still_lowers_the_micro_batch() {
        let size = one_billion();
        let budget = budget(21_000, BudgetSource::User);
        let request = Request {
            checkpoint_blocks: true,
            ..DEFAULTS
        };
        let plan = planned(setup(&size, 512, &budget).decide(&request));
        assert!(plan.fits);
        assert!(plan.checkpoint_blocks);
        assert!(plan.batch_size < 8, "{plan:?}");
        assert_eq!(plan.batch_size * plan.grad_accum, 8);
    }

    /// `--force` takes the smallest configuration when nothing fits.
    #[test]
    fn force_takes_the_smallest_configuration_when_nothing_fits() {
        let size = one_billion();
        let budget = budget(20_000, BudgetSource::User);
        let setup = setup(&size, 512, &budget);
        assert!(matches!(setup.decide(&DEFAULTS), Decision::Refuse { .. }));
        let plan = setup.plan(&DEFAULTS);
        assert_eq!(
            (
                plan.batch_size,
                plan.grad_accum,
                plan.checkpoint_blocks,
                plan.fits
            ),
            (1, 8, true, false)
        );
    }

    /// The tied `--params` shape at vocabulary 8192, as the flag builds it.
    fn tied_preset(target: usize) -> LlamaSize {
        shape_for(target, 8192, true)
            .expect("the preset has a shape")
            .size(512, 8192)
    }

    // Tied 100m: 11 layers of 832, MLP 2240. One layer is 4 x 832^2 +
    // 3 x 832 x 2240 + 2 x 832 = 8,361,600, so the model is 11 layers, one
    // table of 8192 x 832 = 6,815,744 and the norm of 832: 98,794,176.
    // At batch 8 of 512 tokens (4,096), in bytes:
    //   weights, gradients, moments   16 x 98,794,176            1,580,706,816
    //   kept   1.05 x 11 x 4096 x (28 x 832 + 12 x 2240)         2,373,766,349
    //   logits 8 x 8192 x 4096                                     268,435,456
    //   scratch 1 per parameter                                     98,794,176
    // 4,321,702,797 bytes are 4,121.5 MiB; with the 512 MiB pool, 4,633.
    // The gradients (377 MiB) are under `POOL_CAP_BYTES`, so the budget needed is
    // 4,633 x 1.15 + 400 = 5,727.95, or x 1.25 + 400 = 6,191.25.
    #[test]
    fn a_tied_100m_shape_is_estimated_without_a_head() {
        let size = tied_preset(100_000_000);
        assert_eq!((size.layers, size.hidden, size.mlp_hidden), (11, 832, 2240));
        assert_eq!(parameter_count(&size, true), 98_794_176);
        assert_eq!(
            estimate_pretrain(&size, true, 8, 512, F32, Adamw, false),
            4_633
        );
        assert_eq!(needed_budget_mib(4_633, &size, true, MARGIN), 5_728);
        assert_eq!(
            needed_budget_mib(4_633, &size, true, UNMEASURED_MARGIN),
            6_192
        );
    }

    // Tied 1b: 28 layers of 1728, MLP 4608, 1,017,544,896 parameters. At
    // batch 1 (512 tokens): weights 16,280,718,336; kept 1.05 x 28 x 512 x
    // 103,680 = 1,560,674,304; logits 33,554,432; scratch 1,017,544,896.
    // 18,892,491,968 bytes are 18,017.3 MiB, with the pool 18,529. A quarter
    // of the 3,881.6 MiB of gradients is 970.4: 18,529 x 1.15 + 400 + 970.4 =
    // 22,678.8. At batch 2 the kept and logit bytes double: 20,050 MiB,
    // needing 24,428, over 23,028.
    #[test]
    fn a_tied_1b_shape_on_a_23028_mib_budget_runs_batch_one() {
        let size = tied_preset(1_000_000_000);
        let mut r = run(&size, F32, 23_028);
        r.tied = true;
        assert_eq!(
            plan_pretrain(&r),
            PretrainPlan {
                batch_size: 1,
                grad_accum: 8,
                checkpoint_blocks: false,
                estimate_mib: 18_529,
                needed_budget_mib: 22_679,
                fits: true,
            }
        );
        assert_eq!(
            estimate_pretrain(&size, true, 2, 512, F32, Adamw, false),
            20_050
        );
        assert_eq!(needed_budget_mib(20_050, &size, true, MARGIN), 24_428);
    }

    // f16-mixed adds the copies of the projections and of the table,
    // 2,034,892,800 bytes (1,940.6 MiB). With checkpointing at batch 1 the
    // kept bytes are 1.05 x 512 x (4 x 28 x 1728 + 103,680) = 159,783,322, so
    // the f32 estimate is 17,193.3 MiB and the f16 one 19,134. It needs
    // 19,134 x 1.15 + 400 + 970.4 = 23,374.5 MiB: more than 23,028.
    #[test]
    fn a_tied_1b_shape_in_f16_mixed_does_not_fit_23028_mib() {
        let size = tied_preset(1_000_000_000);
        let mut r = run(&size, F16Mixed, 23_028);
        r.tied = true;
        r.params = Some(1_000_000_000);
        let plan = plan_pretrain(&r);
        assert_eq!(
            (plan.estimate_mib, plan.needed_budget_mib, plan.fits),
            (19_134, 23_375, false)
        );
        // With a head of its own `--params 1b` is 27 layers, 995,865,408
        // parameters. At batch 1 with checkpointing its estimate is 18,711 and
        // it needs 18,711 x 1.15 + 400 + 949.7 = 22,867.4 (23,075 at batch 2).
        assert_eq!(
            refusal_message(&r, &Cause::Plan(&plan)),
            "no configuration fits the 23,028 MiB budget; the smallest (--batch-size 1 with \
             --checkpoint-blocks) needs 19,134 MiB, which fits a budget of 23,375 MiB or more; \
             with --no-tie-embeddings the same --params builds a model of 995,865,408 \
             parameters that fits this budget (22,868 MiB needed); the largest tied shape that \
             fits is --params 350m (348,621,120 parameters); pass --force to train anyway"
        );
        // A shape given by its own sizes has no other shape to offer.
        r.params = None;
        let message = refusal_message(&r, &Cause::Plan(&plan));
        assert!(!message.contains("--no-tie-embeddings"), "{message}");
    }

    // Tied 2b: 40 layers of 2048, MLP 5440. One layer is 50,204,672, the
    // model 40 x 50,204,672 + 8192 x 2048 + 2048 = 2,024,966,144. The
    // smallest configuration (batch 1, checkpointing): weights
    // 32,399,458,304; kept 1.05 x 512 x (4 x 40 x 2048 + 122,624) =
    // 242,083,430; logits 33,554,432; scratch 2,024,966,144. That is
    // 33,092.6 MiB, with the pool 33,605. A quarter of the 7,724.6 MiB of
    // gradients is 1,931.2: 33,605 x 1.15 + 400 + 1,931.2 = 40,976.9. The
    // weights alone are 32,399,458,304 bytes, 30,899 MiB rounded up.
    #[test]
    fn a_tied_2b_refusal_counts_the_table_once() {
        let size = tied_preset(2_000_000_000);
        assert_eq!(parameter_count(&size, true), 2_024_966_144);
        let mut r = run(&size, F32, 23_028);
        r.tied = true;
        let plan = plan_pretrain(&r);
        assert_eq!(
            refusal_message(&r, &Cause::Plan(&plan)),
            "no configuration fits the 23,028 MiB budget; the smallest (--batch-size 1 with \
             --checkpoint-blocks) needs 33,605 MiB, which fits a budget of 40,977 MiB or more; \
             the largest shape that fits is --params 1b (1,017,544,896 parameters); pass --force \
             to train anyway"
        );
        let budget = budget(23_028, BudgetSource::User);
        let mut setup = setup(&size, 512, &budget);
        setup.tied = true;
        let floor = setup.floor_refusal(&DEFAULTS).expect("over the floor");
        assert!(
            floor.starts_with("a model of 2,024,966,144 parameters needs at least 30,899 MiB"),
            "{floor}"
        );
    }
}
