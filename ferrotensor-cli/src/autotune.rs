//! Trial-step whole-plan auto-optimizer for `ferrotensor finetune --autotune-plan`.

use crate::plan::{self, Checkpointing, LengthProfile, ModelShape, Pinned, TrainConfig};
use crate::tune::{
    apply_flash_choice, env_is_set, env_lookup, flash_calibration, resolve_default_flash_choice,
    resolve_default_fuse_choice, FlashChoice,
};
use crate::{unmet, Result, TrainArgs, MIB};
use ferrotensor_backend::calibrate::{
    calibrate_hardware, AttentionFusionCalibration, CalibrateMode, CalibrateOptions,
    HardwareCalibration,
};
use ferrotensor_backend::{
    ComputeEngine, KernelTiming, MemoryCategory, FLASH_COOP_ENV, FLASH_ROWS_ENV,
};
use ferrotensor_graph::{
    FuseChoice, FuseKind, FuseShape, FuseSwitch, FusedMode, FUSE_GATEUP_ENV, FUSE_QKV_ENV,
};
use ferrotensor_loader::WeightsContext;
use ferrotensor_trainer::{DataLoader, Dataset, TextDataset};
use serde::Serialize;
use std::time::Instant;

/// Maximum wall-clock seconds allowed for trial-step whole-plan search.
pub const MAX_PLAN_SEARCH_BUDGET_SECS: f64 = 300.0;

/// Minimum relative speedup over the default plan required to replace it (`> 3%`).
pub const PLAN_IMPROVEMENT_MARGIN: f64 = 0.03;

/// Number of consecutive optimizer steps timed after one full warmup step per trial candidate.
pub const TRIAL_TIMED_STEPS: usize = 2;

/// Candidate batch sizes explored by the whole-plan searcher.
const SEARCH_BATCH_SIZES: [usize; 4] = [1, 2, 4, 8];

/// One concrete candidate plan explored by the trial-step whole-plan searcher.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlanCandidate {
    /// Micro-batch sequences per forward pass.
    pub batch_size: usize,
    /// Gradient accumulation passes per optimizer step (holds effective tokens fixed).
    pub grad_accum: usize,
    /// Whether decoder block checkpointing is active.
    pub checkpoint_blocks: bool,
    /// Whether fused QKV projections are enabled.
    pub fuse_qkv: bool,
    /// Whether fused GateUp projections are enabled.
    pub fuse_gate_up: bool,
    /// Whether cooperative flash attention is enabled.
    pub flash_coop: bool,
    /// Cooperative flash attention row policy (`0` = auto, `32`, or `64`).
    pub flash_rows: u32,
    /// Analytical peak GPU memory estimate in MiB.
    pub estimated_peak_mib: u64,
    /// Explicit row override from `FERROTENSOR_FLASH_ROWS` only (`0` = shape-scoped/auto).
    #[serde(skip)]
    forced_flash_rows: u32,
    /// Shape-scoped calibration consulted when `forced_flash_rows == 0` and `flash_coop` is active.
    #[serde(skip)]
    calibrated_attention: Option<AttentionFusionCalibration>,
}

impl PlanCandidate {
    /// True when two candidates share identical execution settings, ignoring
    /// analytical memory estimates.
    #[must_use]
    pub fn same_execution_config(&self, other: &Self) -> bool {
        self.batch_size == other.batch_size
            && self.grad_accum == other.grad_accum
            && self.checkpoint_blocks == other.checkpoint_blocks
            && self.fuse_qkv == other.fuse_qkv
            && self.fuse_gate_up == other.fuse_gate_up
            && self.flash_coop == other.flash_coop
            && self.flash_rows == other.flash_rows
            && self.forced_flash_rows == other.forced_flash_rows
    }

    /// Converts this candidate's fusion flags into a [`FuseChoice`].
    #[must_use]
    pub fn fuse_choice(&self) -> FuseChoice {
        FuseChoice {
            qkv: if self.fuse_qkv {
                FuseSwitch::On
            } else {
                FuseSwitch::Off
            },
            gate_up: if self.fuse_gate_up {
                FuseSwitch::On
            } else {
                FuseSwitch::Off
            },
        }
    }

    /// Converts this candidate's attention flags into a [`FlashChoice`].
    #[must_use]
    pub(crate) fn flash_choice(&self) -> FlashChoice {
        FlashChoice {
            coop: self.flash_coop,
            rows: self.forced_flash_rows,
            calibrated: self.calibrated_attention.clone(),
        }
    }
}

/// Measured timing and memory footprint of one trial candidate.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CandidateTrialResult {
    /// The candidate configuration tested.
    pub candidate: PlanCandidate,
    /// Measured wall seconds for one complete optimizer step.
    pub step_seconds: f64,
    /// Effective supervised/padded tokens processed per second.
    pub tokens_per_second: f64,
    /// Peak tracked GPU memory during the trial step, in MiB.
    pub measured_peak_mib: u64,
    /// Whether `measured_peak_mib <= budget_mib`.
    pub fits_budget: bool,
    /// Total supervised tokens processed during the timed window (test hook).
    #[serde(skip)]
    pub(crate) timed_tokens: usize,
    /// Mean loss over the final completed optimizer window (test hook).
    #[serde(skip)]
    pub(crate) last_step_loss: f32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TrialStepVerdict {
    Completed(usize),
    SkippedSteps {
        steps_done: usize,
        steps_skipped: usize,
    },
    NoFullWindow,
}

fn classify_trial_steps(steps_done: usize, steps_skipped: usize) -> TrialStepVerdict {
    if steps_skipped > 0 {
        TrialStepVerdict::SkippedSteps {
            steps_done,
            steps_skipped,
        }
    } else if steps_done == 0 {
        TrialStepVerdict::NoFullWindow
    } else {
        TrialStepVerdict::Completed(steps_done)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum TrialRunOutcome {
    Measured(CandidateTrialResult),
    SkippedByScaler {
        steps_done: usize,
        steps_skipped: usize,
    },
}

/// Summary of the whole-plan trial search recorded in `finetune --json`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlanSearchReport {
    /// True when at least one non-default candidate was timed.
    pub searched: bool,
    /// Reason the search was skipped or shortened, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
    /// Baseline configuration selected by the analytical planner.
    pub default_plan: PlanCandidate,
    /// Final winning configuration used for training.
    pub selected_plan: PlanCandidate,
    /// Relative speedup percentage of `selected_plan` over `default_plan` (`0.0` when default stays).
    pub improvement_pct: f64,
    /// Total candidates timed (including the default baseline).
    pub trials_run: usize,
    /// Wall-clock seconds spent running trial steps.
    pub search_seconds: f64,
    /// Individual candidate trial timings.
    pub trials: Vec<CandidateTrialResult>,
}

/// Single helper constructing one [`PlanCandidate`] with calibrated and
/// env-overridden fusion and flash-attention settings.
#[expect(
    clippy::too_many_arguments,
    reason = "single builder replacing three duplicated PlanCandidate blocks"
)]
fn make_plan_candidate(
    shape: &ModelShape,
    batch_size: usize,
    grad_accum: usize,
    seq_len: usize,
    checkpoint_blocks: bool,
    estimated_peak_mib: u64,
    calibration: Option<&HardwareCalibration>,
    flash_default_on: bool,
    coop_refused: bool,
    get_env: &dyn Fn(&str) -> Option<String>,
) -> Option<PlanCandidate> {
    let rows = batch_size.checked_mul(seq_len)?;
    if u32::try_from(rows).is_err() {
        return None;
    }
    let gate_up_width = shape
        .ffn
        .checked_mul(2)
        .filter(|&w| u32::try_from(w).is_ok())?;
    let qkv_width = shape
        .n_kv_heads
        .checked_mul(2)
        .and_then(|kv| shape.n_heads.checked_add(kv))
        .and_then(|heads| heads.checked_mul(shape.head_dim))?;
    let fuse = resolve_default_fuse_choice(get_env, rows, gate_up_width, calibration);
    let flash_cal = flash_calibration(calibration, shape.head_dim);
    let flash = resolve_default_flash_choice(get_env, flash_default_on, coop_refused, flash_cal);
    let effective_flash_rows = if !flash.coop {
        0
    } else if flash.rows != 0 {
        flash.rows
    } else {
        let b = u32::try_from(batch_size).ok();
        let h = u32::try_from(shape.n_heads).ok();
        let s = u32::try_from(seq_len).ok();
        match (flash.calibrated.as_ref(), b, h, s) {
            (Some(af), Some(b), Some(h), Some(s)) => {
                af.recommended_flash_rows(b, h, s, s).unwrap_or(0)
            }
            _ => 0,
        }
    };
    Some(PlanCandidate {
        batch_size,
        grad_accum,
        checkpoint_blocks,
        fuse_qkv: fuse.wants(
            FuseKind::Qkv,
            FuseShape {
                rows,
                hidden: shape.hidden,
                width: qkv_width,
            },
        ),
        fuse_gate_up: fuse.wants(
            FuseKind::GateUp,
            FuseShape {
                rows,
                hidden: shape.hidden,
                width: gate_up_width,
            },
        ),
        flash_coop: flash.coop,
        flash_rows: effective_flash_rows,
        estimated_peak_mib,
        forced_flash_rows: flash.rows,
        calibrated_attention: flash.calibrated,
    })
}

/// Applies winning plan overrides to `train_args` without clobbering explicit
/// `FERROTENSOR_FUSE_*`, `FERROTENSOR_FLASH_COOP`, or `FERROTENSOR_FLASH_ROWS`
/// environment overrides.
pub(crate) fn apply_winner_overrides(train_args: &mut TrainArgs, winner: &PlanCandidate) {
    train_args.batch_size = winner.batch_size;
    train_args.grad_accum = winner.grad_accum;
    train_args.checkpoint_blocks = winner.checkpoint_blocks;

    let qkv_env = env_is_set(&env_lookup, FUSE_QKV_ENV);
    let gu_env = env_is_set(&env_lookup, FUSE_GATEUP_ENV);
    if !qkv_env || !gu_env {
        let mut choice = winner.fuse_choice();
        let env_choice = FuseChoice::from_vars(&env_lookup);
        if qkv_env {
            choice.qkv = env_choice.qkv;
        }
        if gu_env {
            choice.gate_up = env_choice.gate_up;
        }
        train_args.fuse_override = Some(choice);
    }

    if !env_is_set(&env_lookup, FLASH_COOP_ENV) && !env_is_set(&env_lookup, FLASH_ROWS_ENV) {
        train_args.flash_override = Some(winner.flash_choice());
    }
}

/// Lightweight dataset exposing only each sample's length and encoded 64-bit
/// index so [`DataLoader`] itself produces the canonical trial sequence order.
struct IndexProbeDataset(Vec<usize>);

impl Dataset for IndexProbeDataset {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, idx: usize) -> (Vec<u32>, Vec<u32>) {
        let lo = idx as u32;
        let hi = ((idx as u64) >> 32) as u32;
        (vec![lo], vec![hi])
    }

    fn sequence_len(&self, idx: usize) -> usize {
        self.0[idx]
    }
}

/// Draws `steps * effective_seqs` canonical dataset indices once for all trial
/// candidates using [`DataLoader`]'s own seed and length-bucketing shuffle, so
/// every `(batch_size, grad_accum)` candidate is timed on the exact same texts.
#[must_use]
pub(crate) fn trial_sequence_indices<D: Dataset>(
    dataset: &D,
    effective_seqs: usize,
    steps: usize,
    seed: u64,
    length_buckets: bool,
) -> Vec<usize> {
    let needed = steps.saturating_mul(effective_seqs);
    if dataset.is_empty() || effective_seqs == 0 || needed == 0 {
        return Vec::new();
    }
    let lengths: Vec<usize> = (0..dataset.len())
        .map(|i| dataset.sequence_len(i))
        .collect();
    let probe = IndexProbeDataset(lengths);
    let mut loader = DataLoader::new_with_pad_token(probe, effective_seqs, true, 0).with_seed(seed);
    if length_buckets {
        loader = loader.with_length_buckets();
    }
    let mut out = Vec::with_capacity(needed);
    let mut epoch = 0u64;
    while out.len() < needed {
        loader.set_epoch(epoch);
        loader.reset();
        for batch in &mut loader {
            // Skip a short trailing batch when full super-buckets exist so
            // adjacent length buckets never mix across epoch boundaries.
            if dataset.len() >= effective_seqs && batch.batch_size < effective_seqs {
                continue;
            }
            for (in_ids, tgt_ids) in batch.input_ids.iter().zip(&batch.target_ids) {
                let lo = u64::from(in_ids[0]);
                let hi = u64::from(tgt_ids[0]);
                out.push(((hi << 32) | lo) as usize);
                if out.len() == needed {
                    return out;
                }
            }
        }
        epoch = epoch.saturating_add(1);
    }
    out
}

/// Generates memory-feasible candidate plans holding effective sequences per
/// optimizer update fixed at `effective_seqs`.
#[expect(
    clippy::too_many_arguments,
    reason = "pure testable candidate builder taking engine flash state and env lookup"
)]
fn build_plan_candidates_for_engine(
    shape: &ModelShape,
    default_config: &TrainConfig,
    budget_mib: u64,
    pinned: Pinned,
    lengths: Option<&LengthProfile>,
    calibration: Option<&HardwareCalibration>,
    effective_seqs: usize,
    flash_default_on: bool,
    coop_refused: bool,
    get_env: &dyn Fn(&str) -> Option<String>,
) -> Vec<PlanCandidate> {
    if effective_seqs == 0
        || default_config
            .batch_size
            .checked_mul(default_config.grad_accum)
            != Some(effective_seqs)
    {
        return Vec::new();
    }
    let usable = plan::usable_mib(budget_mib);
    let fits_budget = |cfg: &TrainConfig| -> Option<u64> {
        let est = plan::estimate_peak_mib(shape, cfg).peak_mib;
        let longest = TrainConfig {
            padded_len: lengths.map_or(cfg.seq_len, |p| p.longest_len(cfg.seq_len)),
            ..*cfg
        };
        let longest_est = plan::estimate_peak_mib(shape, &longest).peak_mib.max(est);
        (est <= usable && longest_est <= budget_mib).then_some(est)
    };

    let mut candidates = Vec::new();
    if let Some(default_est) = fits_budget(default_config) {
        let Some(default_cand) = make_plan_candidate(
            shape,
            default_config.batch_size,
            default_config.grad_accum,
            default_config.seq_len,
            default_config.checkpointing == Checkpointing::Blocks,
            default_est,
            calibration,
            flash_default_on,
            coop_refused,
            get_env,
        ) else {
            return Vec::new();
        };
        candidates.push(default_cand);
    }

    let batch_options: Vec<usize> = match (pinned.batch_size, pinned.grad_accum) {
        (Some(b), _) => vec![b.get()],
        (None, Some(g)) if effective_seqs.is_multiple_of(g.get()) => {
            vec![effective_seqs / g]
        }
        (None, Some(_)) => Vec::new(),
        (None, None) => SEARCH_BATCH_SIZES
            .into_iter()
            .filter(|&b| b <= effective_seqs && effective_seqs.is_multiple_of(b))
            .collect(),
    };
    let ckpt_options: &[bool] = match pinned.checkpointing {
        Some(Checkpointing::Blocks) => &[true],
        Some(Checkpointing::Off) => &[false],
        None => &[false, true],
    };

    for &batch_size in &batch_options {
        let grad_accum = match pinned.grad_accum {
            Some(g) => g.get(),
            None if batch_size > 0 && effective_seqs.is_multiple_of(batch_size) => {
                effective_seqs / batch_size
            }
            None => continue,
        };
        if batch_size.checked_mul(grad_accum) != Some(effective_seqs) {
            continue;
        }
        for &checkpoint_blocks in ckpt_options {
            let cfg = TrainConfig {
                batch_size,
                grad_accum,
                seq_len: default_config.seq_len,
                padded_len: lengths.map_or(default_config.seq_len, |p| {
                    p.planning_len(default_config.seq_len)
                }),
                lora_rank: default_config.lora_rank,
                precision: default_config.precision,
                checkpointing: if checkpoint_blocks {
                    Checkpointing::Blocks
                } else {
                    Checkpointing::Off
                },
                head_bytes: default_config.head_bytes,
            };
            let Some(est) = fits_budget(&cfg) else {
                continue;
            };
            let Some(cand) = make_plan_candidate(
                shape,
                batch_size,
                grad_accum,
                default_config.seq_len,
                checkpoint_blocks,
                est,
                calibration,
                flash_default_on,
                coop_refused,
                get_env,
            ) else {
                continue;
            };
            if !candidates.iter().any(|c| c.same_execution_config(&cand)) {
                candidates.push(cand);
            }
        }
    }

    candidates
}

/// Decides whether whole-plan trial search should be skipped because the
/// estimated total training time is smaller than the estimated search cost.
#[must_use]
pub fn should_skip_plan_search(
    default_step_secs: f64,
    total_steps: usize,
    remaining_candidates: usize,
    trial_steps_per_candidate: usize,
    budget_secs: f64,
) -> Option<String> {
    if remaining_candidates == 0 {
        return Some("only one candidate fits the memory budget".to_owned());
    }
    if !default_step_secs.is_finite() || default_step_secs <= 0.0 {
        return Some("baseline step duration could not be measured".to_owned());
    }
    if !budget_secs.is_finite() || budget_secs <= 0.0 {
        return Some("no valid trial-search budget remains".to_owned());
    }
    if total_steps == 0 {
        return Some("no training steps remain".to_owned());
    }
    let est_train_secs = default_step_secs * (total_steps as f64);
    let est_search_secs = (default_step_secs
        * (remaining_candidates as f64)
        * (trial_steps_per_candidate.max(1) as f64))
        .min(budget_secs.min(MAX_PLAN_SEARCH_BUDGET_SECS));
    if est_train_secs < est_search_secs {
        return Some(format!(
            "estimated training time ({est_train_secs:.2}s) is below estimated search cost ({est_search_secs:.2}s)"
        ));
    }
    None
}

/// Selects the fastest in-budget candidate that beats `default_trial` by
/// strictly more than `margin` (default `3%`), otherwise keeps the default plan.
#[must_use]
pub fn select_winning_plan(
    default_trial: &CandidateTrialResult,
    trials: &[CandidateTrialResult],
    budget_mib: u64,
    margin: f64,
) -> (PlanCandidate, f64) {
    let base_secs = default_trial.step_seconds;
    let default_invalid = !base_secs.is_finite()
        || base_secs <= 0.0
        || !default_trial.fits_budget
        || default_trial.measured_peak_mib > budget_mib;
    let default_effective = default_trial
        .candidate
        .batch_size
        .checked_mul(default_trial.candidate.grad_accum);
    let best = trials
        .iter()
        .filter(|t| {
            t.fits_budget
                && t.measured_peak_mib <= budget_mib
                && t.step_seconds.is_finite()
                && t.step_seconds > 0.0
                && default_effective.is_some()
                && t.candidate.batch_size.checked_mul(t.candidate.grad_accum) == default_effective
        })
        .min_by(|a, b| a.step_seconds.total_cmp(&b.step_seconds));

    if default_invalid {
        return (
            best.map_or_else(|| default_trial.candidate.clone(), |w| w.candidate.clone()),
            0.0,
        );
    }
    if let Some(winner) = best {
        let improvement = (base_secs - winner.step_seconds) / base_secs;
        if improvement > margin {
            return (winner.candidate.clone(), improvement * 100.0);
        }
    }
    (default_trial.candidate.clone(), 0.0)
}

/// Runs hardware calibration (cached) and trial-step whole-plan search for
/// `ferrotensor finetune --autotune-plan`.
///
/// # Errors
/// Returns an error if the model, dataset, or baseline trial fails.
#[expect(
    clippy::too_many_arguments,
    reason = "carries planned config, pins, budget, and --force policy from finetune"
)]
pub fn search_finetune_plan(
    train_args: &TrainArgs,
    shape: &ModelShape,
    default_config: &TrainConfig,
    budget_mib: u64,
    pinned: Pinned,
    lengths: Option<&LengthProfile>,
    budget_secs: f64,
    force: bool,
) -> Result<(PlanSearchReport, Option<HardwareCalibration>)> {
    let clamped_budget = budget_secs.clamp(1.0, MAX_PLAN_SEARCH_BUDGET_SECS);
    let mut base = pollster::block_on(crate::load_base(&train_args.model, KernelTiming::Off))?;
    base.head_memory = train_args.head_memory_mib.map(crate::head_memory_bytes);
    let dataset = crate::load_dataset(&train_args.data, &base.tokenizer, &base.config)?;
    let weights = base
        .weights
        .take()
        .ok_or("checkpoint weights unavailable for trial-step plan search")?;

    let flash_default_on = base.engine.flash_coop_available();
    let coop_refused = base.engine.coop_refused();
    let search_start = Instant::now();
    let fallback_plan = |cal: Option<&HardwareCalibration>| -> Result<PlanCandidate> {
        let est = plan::estimate_peak_mib(shape, default_config).peak_mib;
        make_plan_candidate(
            shape,
            default_config.batch_size,
            default_config.grad_accum,
            default_config.seq_len,
            default_config.checkpointing == Checkpointing::Blocks,
            est,
            cal,
            flash_default_on,
            coop_refused,
            &env_lookup,
        )
        .ok_or_else(|| unmet("invalid model dimensions for plan candidate"))
    };

    let skipped_report =
        |reason: String, plan: PlanCandidate, trials: Vec<CandidateTrialResult>| PlanSearchReport {
            searched: false,
            skipped_reason: Some(reason),
            default_plan: plan.clone(),
            selected_plan: plan,
            improvement_pct: 0.0,
            trials_run: trials.len(),
            search_seconds: search_start.elapsed().as_secs_f64(),
            trials,
        };

    let calibration = if CalibrateMode::current() == CalibrateMode::Off {
        None
    } else {
        match calibrate_hardware(&base.ctx, &base.engine, &CalibrateOptions::default()) {
            Ok(outcome) => Some(outcome.calibration),
            Err(err) => {
                eprintln!(
                    "autotune-plan: hardware calibration failed ({err}); keeping default plan"
                );
                return Ok((
                    skipped_report(
                        format!("hardware calibration failed: {err}"),
                        fallback_plan(None)?,
                        Vec::new(),
                    ),
                    None,
                ));
            }
        }
    };

    let effective_seqs = train_args
        .batch_size
        .checked_mul(train_args.grad_accum)
        .filter(|&n| n > 0)
        .ok_or_else(|| unmet("batch_size * grad_accum must be positive and fit in usize"))?;
    let total_steps = crate::planned_steps(train_args, dataset.len(), effective_seqs, 0);

    let candidates = build_plan_candidates_for_engine(
        shape,
        default_config,
        budget_mib,
        pinned,
        lengths,
        calibration.as_ref(),
        effective_seqs,
        flash_default_on,
        coop_refused,
        &env_lookup,
    );
    let default_candidate = match candidates.first().cloned() {
        Some(cand) => cand,
        None if force => {
            let reason = format!("no candidate fits the {budget_mib} MiB budget");
            eprintln!("autotune-plan: skipping search ({reason}); keeping --force plan");
            return Ok((
                skipped_report(reason, fallback_plan(calibration.as_ref())?, Vec::new()),
                calibration,
            ));
        }
        None => return Err(unmet("no feasible default plan candidate available")),
    };

    let trial_indices = trial_sequence_indices(
        &dataset,
        effective_seqs,
        1 + TRIAL_TIMED_STEPS,
        train_args.seed,
        crate::length_buckets_on(train_args, false),
    );
    let default_trial = match run_candidate_trial(
        &base,
        &weights,
        &dataset,
        &trial_indices,
        train_args,
        &default_candidate,
        budget_mib,
    )? {
        TrialRunOutcome::Measured(res) => res,
        TrialRunOutcome::SkippedByScaler {
            steps_done,
            steps_skipped,
        } => {
            let reason = format!(
                "loss scaler skipped {steps_skipped} timed step(s) on baseline plan ({steps_done} completed)"
            );
            eprintln!("autotune-plan: skipping search ({reason}); keeping default plan");
            return Ok((
                skipped_report(reason, default_candidate, Vec::new()),
                calibration,
            ));
        }
    };

    let remaining = candidates.len().saturating_sub(1);
    let remaining_budget = (clamped_budget - search_start.elapsed().as_secs_f64()).max(0.0);
    if let Some(reason) = should_skip_plan_search(
        default_trial.step_seconds,
        total_steps,
        remaining,
        1 + TRIAL_TIMED_STEPS,
        remaining_budget,
    ) {
        eprintln!("autotune-plan: skipping search ({reason}); keeping default plan");
        return Ok((
            skipped_report(reason, default_candidate, vec![default_trial]),
            calibration,
        ));
    }

    let mut trials = vec![default_trial.clone()];
    for cand in candidates.iter().skip(1) {
        if search_start.elapsed().as_secs_f64() >= clamped_budget {
            eprintln!(
                "autotune-plan: reached {:.1}s time budget after {} trials",
                clamped_budget,
                trials.len()
            );
            break;
        }
        match run_candidate_trial(
            &base,
            &weights,
            &dataset,
            &trial_indices,
            train_args,
            cand,
            budget_mib,
        ) {
            Ok(TrialRunOutcome::Measured(res)) => {
                eprintln!(
                    "autotune-plan: trial batch={} accum={} ckpt={} qkv={} gu={} flash={}/{} => {:.3}s/step, {} MiB (fits={})",
                    cand.batch_size,
                    cand.grad_accum,
                    cand.checkpoint_blocks,
                    cand.fuse_qkv,
                    cand.fuse_gate_up,
                    cand.flash_coop,
                    cand.flash_rows,
                    res.step_seconds,
                    res.measured_peak_mib,
                    res.fits_budget
                );
                trials.push(res);
            }
            Ok(TrialRunOutcome::SkippedByScaler {
                steps_done,
                steps_skipped,
            }) => {
                eprintln!(
                    "autotune-plan: skipping candidate batch={} accum={} ckpt={}: loss scaler skipped {steps_skipped} timed step(s) ({steps_done} completed)",
                    cand.batch_size, cand.grad_accum, cand.checkpoint_blocks
                );
            }
            Err(err) => {
                eprintln!(
                    "autotune-plan: skipping candidate batch={} accum={} ckpt={}: {err}",
                    cand.batch_size, cand.grad_accum, cand.checkpoint_blocks
                );
            }
        }
    }

    let (selected_plan, improvement_pct) =
        select_winning_plan(&default_trial, &trials, budget_mib, PLAN_IMPROVEMENT_MARGIN);
    if selected_plan != default_candidate {
        eprintln!(
            "autotune-plan: selected batch={} accum={} ckpt={} ({:+.1}% faster than default)",
            selected_plan.batch_size,
            selected_plan.grad_accum,
            selected_plan.checkpoint_blocks,
            improvement_pct
        );
    } else {
        eprintln!("autotune-plan: default plan was already optimal on this device (0.0% gain)");
    }

    Ok((
        PlanSearchReport {
            searched: trials.len() > 1,
            skipped_reason: None,
            default_plan: default_candidate,
            selected_plan,
            improvement_pct,
            trials_run: trials.len(),
            search_seconds: search_start.elapsed().as_secs_f64(),
            trials,
        },
        calibration,
    ))
}

struct TrialFlashGuard<'a> {
    engine: &'a ComputeEngine,
    was_coop: bool,
    was_rows: u32,
}

impl Drop for TrialFlashGuard<'_> {
    fn drop(&mut self) {
        self.engine.set_calibrated_attention(None);
        self.engine.set_flash_rows(self.was_rows);
        self.engine.set_flash_coop(self.was_coop);
    }
}

/// Runs one warmup optimizer step and `TRIAL_TIMED_STEPS` timed optimizer steps
/// on the shared canonical `trial_indices` without writing checkpoints or metrics.
fn run_candidate_trial(
    base: &crate::Loaded,
    weights: &WeightsContext,
    dataset: &TextDataset,
    trial_indices: &[usize],
    train_args: &TrainArgs,
    candidate: &PlanCandidate,
    budget_mib: u64,
) -> Result<TrialRunOutcome> {
    let lora_on = train_args.train_modules.eq_ignore_ascii_case("lora");
    let meta = lora_on.then(|| ferrotensor_trainer::checkpoint::LoraMetadata {
        rank: train_args.lora_rank,
        alpha: crate::lora_variants::stored_alpha(
            train_args.lora_alpha,
            train_args.lora_rank,
            train_args.rslora,
        ),
        target_modules: train_args.lora_targets.clone(),
        trained_modules: None,
        pissa_base: None,
        chat_template: None,
    });

    base.ctx.try_synchronize()?;
    base.ctx.memory().reset_peak();
    let model = {
        let _tag = base.ctx.memory().scope(MemoryCategory::BaseWeights);
        crate::build_model_from_weights(
            base,
            weights,
            meta.as_ref(),
            !lora_on,
            !lora_on && train_args.shared_head,
        )?
    };
    let (model, named_params, train_params) =
        crate::prepare_train_params(model, &train_args.train_modules, lora_on)?;

    let mut model = model.with_block_checkpointing(candidate.checkpoint_blocks);
    let mixed = train_args.precision == crate::pretrain::Precision::F16Mixed;
    if mixed {
        let made = model.enable_half_weights(&base.engine).map_err(unmet)?;
        if made == 0 {
            return Err(unmet(
                "--precision f16-mixed found no trainable f32 weight to keep an f16 copy of",
            ));
        }
    }
    let _flash_guard = TrialFlashGuard {
        engine: &base.engine,
        was_coop: base.engine.flash_coop_active(),
        was_rows: base.engine.flash_rows_override(),
    };
    apply_flash_choice(&base.engine, &candidate.flash_choice());
    if lora_on {
        let rows = candidate.batch_size * train_args.data.seq_len;
        let _groups = model.enable_fused_projections_with(
            &base.engine,
            FusedMode::Auto,
            candidate.fuse_choice(),
            rows,
        )?;
    }

    let micro_per_step = candidate.batch_size * candidate.grad_accum;
    let total_steps = crate::planned_steps(train_args, dataset.len(), micro_per_step, 0);
    let optimizer =
        crate::build_training_optimizer(train_args, base.engine.clone(), &named_params, true)?;
    let mut trainer = crate::configure_trainer(
        model,
        optimizer,
        base.ctx.clone(),
        base.engine.clone(),
        train_args,
        candidate.grad_accum,
        micro_per_step,
        total_steps,
        mixed,
        base.head_memory,
    );

    let mut loader = DataLoader::new_with_indices(
        dataset.clone(),
        candidate.batch_size,
        false,
        base.tokenizer.pad_token_id,
        trial_indices.to_vec(),
    );

    // Warm up one complete optimizer step so AdamW pipelines compile and moment
    // buffers allocate before the timed window begins.
    let mut warmup_micros = 0usize;
    while warmup_micros < candidate.grad_accum {
        let Some(batch) = loader.next() else {
            break;
        };
        let stats = trainer.train_batch(&batch, &train_params)?;
        warmup_micros += 1;
        if stats.iter().any(|s| s.optimizer_step) {
            break;
        }
    }
    base.ctx.try_synchronize()?;
    base.ctx.memory().reset_peak();

    let timed_max_micros = candidate
        .grad_accum
        .saturating_mul(TRIAL_TIMED_STEPS)
        .max(1);
    let step_start = Instant::now();
    let mut micros_run = 0usize;
    let mut steps_done = 0usize;
    let mut steps_skipped = 0usize;
    let mut tokens_seen = 0usize;
    let mut cur_win_loss = 0.0f64;
    let mut cur_win_tokens = 0usize;
    let mut last_win_loss = 0.0f64;
    let mut last_win_tokens = 0usize;
    while micros_run < timed_max_micros && (steps_done + steps_skipped) < TRIAL_TIMED_STEPS {
        let Some(batch) = loader.next() else {
            break;
        };
        let stats = trainer.train_batch(&batch, &train_params)?;
        for s in stats {
            tokens_seen += s.tokens;
            cur_win_loss += f64::from(s.loss) * (s.tokens as f64);
            cur_win_tokens += s.tokens;
            if s.optimizer_step {
                steps_done += 1;
                last_win_loss = cur_win_loss;
                last_win_tokens = cur_win_tokens;
                cur_win_loss = 0.0;
                cur_win_tokens = 0;
            } else if s.grad_norm.is_some() {
                steps_skipped += 1;
                cur_win_loss = 0.0;
                cur_win_tokens = 0;
            }
        }
        micros_run += 1;
    }
    base.ctx.try_synchronize()?;
    match classify_trial_steps(steps_done, steps_skipped) {
        TrialStepVerdict::SkippedSteps {
            steps_done,
            steps_skipped,
        } => Ok(TrialRunOutcome::SkippedByScaler {
            steps_done,
            steps_skipped,
        }),
        TrialStepVerdict::NoFullWindow => Err(unmet(format!(
            "autotune-plan candidate (batch_size={}, grad_accum={}) completed 0 optimizer steps (dataset produced no full batch)",
            candidate.batch_size, candidate.grad_accum
        ))),
        TrialStepVerdict::Completed(done) => {
            let elapsed = step_start.elapsed().as_secs_f64().max(1e-6);
            let step_seconds = elapsed / done as f64;
            let measured_peak_mib = base.ctx.memory().peak_total_bytes().div_ceil(MIB);
            let last_step_loss = (last_win_loss / last_win_tokens.max(1) as f64) as f32;
            Ok(TrialRunOutcome::Measured(CandidateTrialResult {
                candidate: candidate.clone(),
                step_seconds,
                tokens_per_second: tokens_seen as f64 / elapsed,
                measured_peak_mib,
                fits_budget: measured_peak_mib <= budget_mib,
                timed_tokens: tokens_seen,
                last_step_loss,
            }))
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::plan::Precision;
    use std::num::NonZeroUsize;

    fn mock_calibration() -> HardwareCalibration {
        crate::tune::tests::test_calibration()
    }

    fn candidate(batch: usize, accum: usize, ckpt: bool) -> PlanCandidate {
        PlanCandidate {
            batch_size: batch,
            grad_accum: accum,
            checkpoint_blocks: ckpt,
            fuse_qkv: true,
            fuse_gate_up: true,
            flash_coop: true,
            flash_rows: 32,
            estimated_peak_mib: 2500,
            forced_flash_rows: 0,
            calibrated_attention: None,
        }
    }

    #[test]
    fn build_plan_candidates_holds_effective_sequences_fixed_and_respects_budget() {
        let shape = ModelShape::documented()[0].clone();
        let default_cfg = TrainConfig {
            batch_size: 4,
            grad_accum: 2,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
            head_bytes: ferrotensor_trainer::default_head_memory_limit(shape.vocab),
        };
        let cal = mock_calibration();
        let cands = build_plan_candidates_for_engine(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            Some(&cal),
            8,
            true,
            false,
            &env_lookup,
        );
        assert!(cands.len() >= 4, "{cands:?}");
        for c in &cands {
            assert_eq!(c.batch_size * c.grad_accum, 8);
            assert!(c.estimated_peak_mib <= plan::usable_mib(16_000));
        }
    }

    #[test]
    fn trial_step_classification_rejects_partial_or_full_scaler_skips() {
        assert_eq!(classify_trial_steps(2, 0), TrialStepVerdict::Completed(2));
        assert_eq!(
            classify_trial_steps(1, 1),
            TrialStepVerdict::SkippedSteps {
                steps_done: 1,
                steps_skipped: 1
            }
        );
        assert_eq!(
            classify_trial_steps(0, 2),
            TrialStepVerdict::SkippedSteps {
                steps_done: 0,
                steps_skipped: 2
            }
        );
        assert_eq!(classify_trial_steps(0, 0), TrialStepVerdict::NoFullWindow);
    }

    #[test]
    fn skip_check_skips_when_total_training_is_shorter_than_search_cost() {
        assert!(should_skip_plan_search(0.5, 3, 5, 1, 300.0).is_some());
        assert!(should_skip_plan_search(0.5, 40, 5, 1, 300.0).is_none());
        assert!(should_skip_plan_search(0.5, 100, 0, 1, 300.0).is_some());
        assert!(should_skip_plan_search(1.0, 100, usize::MAX, 2, 300.0).is_some());
        assert!(should_skip_plan_search(1.0, 400, usize::MAX, 2, 300.0).is_none());
        assert!(should_skip_plan_search(1.0, 100, 4, 1, 0.0).is_some());
        assert!(should_skip_plan_search(1.0, 100, 4, 1, f64::NAN).is_some());
        assert!(should_skip_plan_search(1.0, 0, 4, 1, 300.0).is_some());
    }

    #[test]
    fn selection_requires_over_three_percent_speedup_and_in_budget_memory() {
        let default = CandidateTrialResult {
            candidate: candidate(4, 2, false),
            step_seconds: 1.000,
            tokens_per_second: 1000.0,
            measured_peak_mib: 3000,
            fits_budget: true,
            timed_tokens: 0,
            last_step_loss: 0.0,
        };
        let marginal = CandidateTrialResult {
            candidate: candidate(8, 1, false),
            step_seconds: 0.975,
            tokens_per_second: 1025.6,
            measured_peak_mib: 3500,
            fits_budget: true,
            timed_tokens: 0,
            last_step_loss: 0.0,
        };
        let (picked, pct) = select_winning_plan(
            &default,
            &[default.clone(), marginal.clone()],
            4096,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, default.candidate);
        assert_eq!(pct, 0.0);

        let oom_fast = CandidateTrialResult {
            candidate: candidate(8, 1, false),
            step_seconds: 0.900,
            tokens_per_second: 1111.1,
            measured_peak_mib: 5000,
            fits_budget: false,
            timed_tokens: 0,
            last_step_loss: 0.0,
        };
        let (picked, _) = select_winning_plan(
            &default,
            &[default.clone(), oom_fast],
            4096,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, default.candidate);

        let valid_fast = CandidateTrialResult {
            candidate: candidate(2, 4, true),
            step_seconds: 0.950,
            tokens_per_second: 1052.6,
            measured_peak_mib: 2600,
            fits_budget: true,
            timed_tokens: 0,
            last_step_loss: 0.0,
        };
        let (picked, pct) = select_winning_plan(
            &default,
            &[default.clone(), marginal, valid_fast.clone()],
            4096,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, valid_fast.candidate);
        assert!((pct - 5.0).abs() < 1e-6);

        let invalid_default = CandidateTrialResult {
            candidate: candidate(4, 2, false),
            step_seconds: f64::NAN,
            tokens_per_second: 0.0,
            measured_peak_mib: 12_000,
            fits_budget: false,
            timed_tokens: 0,
            last_step_loss: 0.0,
        };
        let wrong_eff = CandidateTrialResult {
            candidate: candidate(1, 4, true),
            step_seconds: 0.5,
            tokens_per_second: 900.0,
            measured_peak_mib: 2000,
            fits_budget: true,
            timed_tokens: 0,
            last_step_loss: 0.0,
        };
        let (picked, _) = select_winning_plan(
            &invalid_default,
            &[invalid_default.clone(), valid_fast.clone(), wrong_eff],
            4096,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, valid_fast.candidate);
    }

    #[test]
    fn pinned_grad_accum_and_env_overrides_are_respected() {
        let shape = ModelShape::documented()[0].clone();
        let default_cfg = TrainConfig {
            batch_size: 4,
            grad_accum: 2,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
            head_bytes: ferrotensor_trainer::default_head_memory_limit(shape.vocab),
        };
        let cal = mock_calibration();
        let env_override = |name: &str| match name {
            FUSE_QKV_ENV => Some("off".to_owned()),
            FUSE_GATEUP_ENV => Some("on".to_owned()),
            FLASH_ROWS_ENV => Some("64".to_owned()),
            _ => None,
        };
        let pins = Pinned {
            grad_accum: NonZeroUsize::new(2),
            ..Pinned::default()
        };
        let cands = build_plan_candidates_for_engine(
            &shape,
            &default_cfg,
            16_000,
            pins,
            None,
            Some(&cal),
            8,
            true,
            false,
            &env_override,
        );
        assert!(!cands.is_empty());
        for c in &cands {
            assert_eq!(c.grad_accum, 2);
            assert_eq!(c.batch_size, 4);
            assert!(!c.fuse_qkv);
            assert!(c.fuse_gate_up);
            assert_eq!(c.flash_rows, 64);
            assert_eq!(c.flash_choice().rows, 64);
        }

        // Non-dividing pin and overflowing ffn return empty.
        assert!(build_plan_candidates_for_engine(
            &shape,
            &default_cfg,
            16_000,
            Pinned {
                batch_size: NonZeroUsize::new(4),
                ..Pinned::default()
            },
            None,
            Some(&cal),
            10,
            true,
            false,
            &|_| None,
        )
        .is_empty());
        let mut bad_shape = shape;
        bad_shape.ffn = 1usize << 31;
        assert!(build_plan_candidates_for_engine(
            &bad_shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            Some(&cal),
            8,
            true,
            false,
            &|_| None,
        )
        .is_empty());
    }

    #[test]
    fn trial_sequences_match_across_batch_sizes_with_length_buckets() {
        let seqs_in: Vec<Vec<u32>> = (0..32usize)
            .map(|i| {
                let len = 8 + (i * 19 % 193);
                (0..len).map(|t| ((i * 257 + t) as u32) + 1).collect()
            })
            .collect();
        let ds = TextDataset::from_sequences(seqs_in);
        let indices = trial_sequence_indices(&ds, 8, 1 + TRIAL_TIMED_STEPS, 7, true);
        assert_eq!(indices.len(), 24);

        let draw = |batch_size: usize| -> Vec<Vec<u32>> {
            DataLoader::new_with_indices(ds.clone(), batch_size, false, 0, indices.clone())
                .flat_map(|b| b.input_ids)
                .collect()
        };
        assert_eq!(
            draw(8),
            draw(2),
            "different candidate batch sizes must process the exact same texts"
        );
        assert_eq!(draw(8), draw(4));
        assert_eq!(draw(8), draw(1));
    }

    #[test]
    fn plan_candidates_enforce_coop_refusal_and_shape_scoped_flash_rows() {
        let shape = ModelShape::documented()[0].clone();
        assert_eq!(shape.n_heads, 9);
        let default_cfg = TrainConfig {
            batch_size: 4,
            grad_accum: 1,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
            head_bytes: ferrotensor_trainer::default_head_memory_limit(shape.vocab),
        };
        let mut cal = mock_calibration();
        cal.attention_fusion.flash_rows = 64;
        cal.attention_fusion.flash_coop_preferred = Some(true);
        cal.attention_fusion.buckets =
            vec![ferrotensor_backend::calibrate::AttentionFusionBucket {
                rows: 256,
                attn_heads: 32,
                flash_standard_us: 100.0,
                flash_coop_32_us: Some(50.0),
                flash_coop_64_us: Some(40.0),
                winning_flash_rows: 64,
                qkv_fused_us: 40.0,
                qkv_separate_us: 60.0,
                qkv_fused_wins: true,
                gate_up_narrow: (3072, 40.0, 60.0),
                gate_up_wide: (8192, 80.0, 100.0),
                gate_up_xwide: None,
                gate_up_max_fuse_width: 8192,
                flash_spoilt: false,
                qkv_spoilt: false,
                gate_up_spoilt_widths: Vec::new(),
            }];

        let cands = build_plan_candidates_for_engine(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            Some(&cal),
            4,
            true,
            false,
            &|_| None,
        );
        let b4 = cands
            .iter()
            .find(|c| c.batch_size == 4 && !c.checkpoint_blocks)
            .expect("batch 4 candidate");
        let b1 = cands
            .iter()
            .find(|c| c.batch_size == 1 && !c.checkpoint_blocks)
            .expect("batch 1 candidate");
        assert!(b4.flash_coop);
        assert_eq!(b4.flash_rows, 64);
        assert_eq!(b4.flash_choice().rows, 0);
        assert!(b4.flash_choice().calibrated.is_some());
        assert!(b1.flash_coop);
        assert_eq!(b1.flash_rows, 0);
        assert_eq!(b1.flash_choice().rows, 0);
        assert!(b1.flash_choice().calibrated.is_some());

        // Probe 4 ran heads of 64: what it found does not bind a model with others.
        let mut slow = cal.clone();
        slow.attention_fusion.flash_coop_preferred = Some(false);
        slow.attention_fusion.flash_coop_wrong_rows = vec![32, 64];
        for (head_dim, on) in [(64, false), (128, true)] {
            let shape = ModelShape {
                head_dim,
                ..shape.clone()
            };
            let cands = build_plan_candidates_for_engine(
                &shape,
                &default_cfg,
                16_000,
                Pinned::default(),
                None,
                Some(&slow),
                4,
                true,
                false,
                &|_| None,
            );
            assert!(!cands.is_empty());
            for c in &cands {
                assert_eq!(c.flash_coop, on, "heads of {head_dim}");
                assert!(c.flash_choice().calibrated.is_none());
            }
        }

        let env_force = |name: &str| match name {
            FLASH_COOP_ENV => Some("1".to_owned()),
            FLASH_ROWS_ENV => Some("64".to_owned()),
            _ => None,
        };
        let refused = build_plan_candidates_for_engine(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            Some(&cal),
            4,
            true,
            true,
            &env_force,
        );
        assert!(!refused.is_empty());
        for c in &refused {
            assert!(!c.flash_coop);
            assert_eq!(c.flash_rows, 0);
            assert_eq!(c.flash_choice().rows, 0);
            assert!(c.flash_choice().calibrated.is_none());
        }

        let mut na_cal = cal;
        na_cal.attention_fusion.flash_coop_preferred = None;
        na_cal.attention_fusion.flash_rows = 0;
        let na_on = build_plan_candidates_for_engine(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            Some(&na_cal),
            4,
            true,
            false,
            &|_| None,
        );
        assert!(na_on.iter().all(|c| c.flash_coop));
        let na_off = build_plan_candidates_for_engine(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            Some(&na_cal),
            4,
            false,
            false,
            &|_| None,
        );
        assert!(na_off.iter().all(|c| !c.flash_coop));
    }

    fn write_tiny_llama_fixture(dir: &std::path::Path, norm: f32) {
        const VOCAB: usize = 64;
        const HIDDEN: usize = 32;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const LAYERS: usize = 2;
        const FFN: usize = 64;

        let config = serde_json::json!({
            "model_type": "llama",
            "hidden_size": HIDDEN,
            "intermediate_size": FFN,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "num_hidden_layers": LAYERS,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
        });
        std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");

        let pseudo_random = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            (0..n)
                .map(|_| {
                    s ^= s >> 12;
                    s ^= s << 25;
                    s ^= s >> 27;
                    let u =
                        (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        let kv = HIDDEN / HEADS * KV_HEADS;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut seed = 1u64;
        let mut add = |name: &str, shape: Vec<usize>, scale: f32| {
            let n = shape.iter().product();
            seed += 1;
            let values = if scale == 0.0 {
                vec![norm; n]
            } else {
                pseudo_random(n, seed, scale)
            };
            tensors.push((name.to_string(), shape, values));
        };
        add("model.embed_tokens.weight", vec![VOCAB, HIDDEN], 0.5);
        for l in 0..LAYERS {
            let p = format!("model.layers.{l}");
            add(
                &format!("{p}.self_attn.q_proj.weight"),
                vec![HIDDEN, HIDDEN],
                0.2,
            );
            add(
                &format!("{p}.self_attn.k_proj.weight"),
                vec![kv, HIDDEN],
                0.2,
            );
            add(
                &format!("{p}.self_attn.v_proj.weight"),
                vec![kv, HIDDEN],
                0.2,
            );
            add(
                &format!("{p}.self_attn.o_proj.weight"),
                vec![HIDDEN, HIDDEN],
                0.2,
            );
            add(&format!("{p}.mlp.gate_proj.weight"), vec![FFN, HIDDEN], 0.2);
            add(&format!("{p}.mlp.up_proj.weight"), vec![FFN, HIDDEN], 0.2);
            add(&format!("{p}.mlp.down_proj.weight"), vec![HIDDEN, FFN], 0.2);
            add(&format!("{p}.input_layernorm.weight"), vec![HIDDEN], 0.0);
            add(
                &format!("{p}.post_attention_layernorm.weight"),
                vec![HIDDEN],
                0.0,
            );
        }
        add("model.norm.weight", vec![HIDDEN], 0.0);

        let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .into_iter()
            .map(|(n, s, v)| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
            .collect();
        let views: std::collections::HashMap<String, safetensors::tensor::TensorView<'_>> = bytes
            .iter()
            .map(|(n, s, b)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                        .expect("tensor view"),
                )
            })
            .collect();
        let data = safetensors::tensor::serialize(views, &None).expect("serialize");
        std::fs::write(dir.join("model.safetensors"), data).expect("write weights");

        let mut vocab = serde_json::Map::new();
        for (id, tok) in ["<pad>", "<s>", "</s>", "<unk>"].iter().enumerate() {
            vocab.insert((*tok).to_string(), serde_json::json!(id));
        }
        for id in 4..62 {
            vocab.insert(format!("w{id}"), serde_json::json!(id));
        }
        let mut added = Vec::new();
        for (id, tok) in [(62, "<|im_start|>"), (63, "<|im_end|>")] {
            vocab.insert(tok.to_string(), serde_json::json!(id));
            added.push(serde_json::json!({
                "id": id, "content": tok, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        }
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
        });
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).expect("write tokenizer");
    }

    fn write_unequal_sft_jsonl(path: &std::path::Path, count: usize) {
        let mut lines = String::new();
        for i in 0..count {
            let prompt_words: Vec<String> = (0..(1 + (i * 3) % 9))
                .map(|j| format!("w{}", 4 + ((i + j) % 20)))
                .collect();
            let resp_words: Vec<String> = (0..(1 + (i * 5) % 7))
                .map(|j| format!("w{}", 25 + ((i + j) % 20)))
                .collect();
            let row = serde_json::json!({
                "prompt": prompt_words.join(" "),
                "response": resp_words.join(" "),
            });
            lines.push_str(&row.to_string());
            lines.push('\n');
        }
        std::fs::write(path, lines).expect("write sft jsonl");
    }

    #[test]
    #[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
    fn run_candidate_trial_matches_across_batch_sizes_and_handles_skipped_steps() {
        use clap::Parser;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp = std::env::temp_dir().join(format!(
            "ferrotensor-autotune-trial-{}-{nanos}",
            std::process::id()
        ));
        let model_ok = tmp.join("model-ok");
        let model_ovf = tmp.join("model-ovf");
        std::fs::create_dir_all(&model_ok).expect("mkdir ok");
        std::fs::create_dir_all(&model_ovf).expect("mkdir ovf");
        write_tiny_llama_fixture(&model_ok, 1.0);
        write_tiny_llama_fixture(&model_ovf, 1.0e20);

        let data_path = tmp.join("train.jsonl");
        write_unequal_sft_jsonl(&data_path, 16);

        let parse_train = |model_dir: &std::path::Path| -> TrainArgs {
            let cli = crate::Cli::try_parse_from([
                "ferrotensor",
                "train",
                "--model",
                model_dir.to_str().expect("utf8"),
                "--data",
                data_path.to_str().expect("utf8"),
                "--out",
                tmp.join("out").to_str().expect("utf8"),
                "--seq-len",
                "64",
                "--lora-rank",
                "4",
                "--batch-size",
                "2",
                "--grad-accum",
                "2",
                "--max-steps",
                "10",
                "--seed",
                "7",
            ])
            .expect("parse train args");
            match cli.command {
                crate::Command::Train(t) => *t,
                _ => panic!("expected train command"),
            }
        };

        let train_args = parse_train(&model_ok);
        let base = pollster::block_on(crate::load_base(&train_args.model, KernelTiming::Off))
            .expect("load base");
        let dataset = crate::load_dataset(&train_args.data, &base.tokenizer, &base.config)
            .expect("load dataset");
        let weights = base.weights.take().expect("weights");
        let trial_indices =
            trial_sequence_indices(&dataset, 4, 1 + TRIAL_TIMED_STEPS, train_args.seed, true);

        let mut cand_b1 = candidate(1, 4, false);
        cand_b1.flash_coop = false;
        cand_b1.flash_rows = 0;
        let mut cand_b2 = candidate(2, 2, false);
        cand_b2.flash_coop = false;
        cand_b2.flash_rows = 0;

        let TrialRunOutcome::Measured(res1) = run_candidate_trial(
            &base,
            &weights,
            &dataset,
            &trial_indices,
            &train_args,
            &cand_b1,
            8192,
        )
        .expect("trial batch 1") else {
            panic!("expected measured result for batch 1");
        };
        let TrialRunOutcome::Measured(res2) = run_candidate_trial(
            &base,
            &weights,
            &dataset,
            &trial_indices,
            &train_args,
            &cand_b2,
            8192,
        )
        .expect("trial batch 2") else {
            panic!("expected measured result for batch 2");
        };
        assert!(res1.step_seconds > 0.0 && res2.step_seconds > 0.0);
        assert!(res1.timed_tokens > 0);
        assert_eq!(res1.timed_tokens, res2.timed_tokens);
        assert!(
            (res1.last_step_loss - res2.last_step_loss).abs() <= 1e-4,
            "batch 1 loss {} vs batch 2 loss {} must match on identical sequences",
            res1.last_step_loss,
            res2.last_step_loss
        );

        let ovf_args = parse_train(&model_ovf);
        let ovf_base = pollster::block_on(crate::load_base(&ovf_args.model, KernelTiming::Off))
            .expect("load ovf base");
        let ovf_weights = ovf_base.weights.take().expect("ovf weights");
        let ovf_outcome = run_candidate_trial(
            &ovf_base,
            &ovf_weights,
            &dataset,
            &trial_indices,
            &ovf_args,
            &cand_b2,
            8192,
        )
        .expect("skipped steps must not error blaming the dataset");
        assert_eq!(
            ovf_outcome,
            TrialRunOutcome::SkippedByScaler {
                steps_done: 0,
                steps_skipped: TRIAL_TIMED_STEPS
            }
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
