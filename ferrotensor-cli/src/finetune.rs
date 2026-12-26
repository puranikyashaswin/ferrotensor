//! `ferrotensor finetune`: `train` with the memory settings `plan` picks for
//! this machine, for each setting not given on the command line.

use crate::autotune::{
    search_finetune_plan, CalibrationJson, PlanSearchReport, MAX_PLAN_SEARCH_BUDGET_SECS,
};
use crate::plan::{
    self, BudgetArgs, Checkpointing, LengthProfile, ModelShape, Pinned, Precision, TrainConfig,
};
use crate::{unmet, Result, TrainArgs, TrainSummary};
use clap::parser::ValueSource;
use clap::{ArgMatches, Args};
use serde::Serialize;
use serde_json::Value;
use std::num::NonZeroUsize;

/// Options for `ferrotensor finetune`: those of `train` plus the budget.
#[derive(Args, Debug)]
pub struct FinetuneArgs {
    #[command(flatten)]
    pub(crate) train: TrainArgs,
    #[command(flatten)]
    budget: BudgetArgs,
    /// Train even when no configuration is expected to fit, with the
    /// smallest one.
    #[arg(long)]
    force: bool,
    /// Search candidate batch size, gradient accumulation, block checkpointing,
    /// and calibrated fusion/tile overrides with short GPU trial steps before
    /// training, replacing the default plan only when a candidate is > 3% faster
    /// within the memory budget.
    #[arg(long)]
    autotune_plan: bool,
    /// Maximum wall-clock seconds allowed for `--autotune-plan` search (at most 300 s).
    #[arg(long, value_name = "SECONDS", default_value_t = MAX_PLAN_SEARCH_BUDGET_SECS)]
    autotune_budget_secs: f64,
}

/// Which planner-owned `train` flags were given on the command line.
/// `--checkpoint-blocks` is not listed: it is set exactly when given.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct UserSet {
    batch_size: bool,
    grad_accum: bool,
    seq_len: bool,
}

impl UserSet {
    /// Reads the flags from the matches of the `finetune` subcommand.
    pub fn from_matches(matches: &ArgMatches) -> Self {
        let given = |id: &str| matches.value_source(id) == Some(ValueSource::CommandLine);
        Self {
            batch_size: given("batch_size"),
            grad_accum: given("grad_accum"),
            seq_len: given("seq_len"),
        }
    }
}

/// The values the chooser must keep: the planner-owned flags the user set.
fn pinned(args: &TrainArgs, user_set: UserSet) -> Result<Pinned> {
    let positive = |value: usize, flag: &str| {
        NonZeroUsize::new(value).ok_or_else(|| unmet(format!("{flag} must be positive")))
    };
    Ok(Pinned {
        seq_len: user_set
            .seq_len
            .then(|| positive(args.data.seq_len, "--seq-len"))
            .transpose()?,
        batch_size: user_set
            .batch_size
            .then(|| positive(args.batch_size, "--batch-size"))
            .transpose()?,
        grad_accum: user_set
            .grad_accum
            .then(|| positive(args.grad_accum, "--grad-accum"))
            .transpose()?,
        checkpointing: args.checkpoint_blocks.then_some(Checkpointing::Blocks),
    })
}

/// Sets each planner-owned flag the user did not set to `config`'s value,
/// and returns each flag with its value and where it came from.
fn apply_plan(args: &mut TrainArgs, user_set: UserSet, config: &TrainConfig) -> Vec<String> {
    let source = |given: bool| if given { "user" } else { "plan" };
    let checkpoint_given = args.checkpoint_blocks;
    if !user_set.batch_size {
        args.batch_size = config.batch_size;
    }
    if !user_set.grad_accum {
        args.grad_accum = plan::grad_accum_for(args.batch_size);
    }
    if !user_set.seq_len {
        args.data.seq_len = config.seq_len;
    }
    if !checkpoint_given {
        args.checkpoint_blocks = config.checkpointing == Checkpointing::Blocks;
    }
    vec![
        format!(
            "--batch-size {} ({})",
            args.batch_size,
            source(user_set.batch_size)
        ),
        format!(
            "--grad-accum {} ({})",
            args.grad_accum,
            source(user_set.grad_accum)
        ),
        format!(
            "--seq-len {} ({})",
            args.data.seq_len,
            source(user_set.seq_len)
        ),
        format!(
            "--checkpoint-blocks {} ({})",
            if args.checkpoint_blocks { "on" } else { "off" },
            source(checkpoint_given)
        ),
    ]
}

/// Token counts of the examples `train` will load, for the memory estimate;
/// `None` when the data is empty.
///
/// # Errors
///
/// When the model has no readable tokenizer or the dataset does not load.
fn measure_lengths(args: &TrainArgs) -> Result<Option<LengthProfile>> {
    let source = crate::model_id::open_model(&args.model.model)?;
    let tokenizer = source.tokenizer()?;
    let config = source.config()?;
    let dataset = crate::load_dataset(&args.data, &tokenizer, &config)?;
    Ok(LengthProfile::new(dataset.input_lengths()))
}

/// What `finetune --json` prints: the plan, then the `train` summary.
#[derive(Serialize, Debug)]
struct FinetuneSummary {
    chosen: Value,
    grad_accum: usize,
    budget_mib: u64,
    estimated_peak_mib: u64,
    /// False only when `--force` trained a configuration that does not fit.
    fits: bool,
    /// Trial-step whole-plan search result; present only with `--autotune-plan`.
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_plan: Option<PlanSearchReport>,
    /// Hardware calibration used by `--autotune-plan`; present only with `--autotune-plan`.
    #[serde(skip_serializing_if = "Option::is_none")]
    calibration: Option<CalibrationJson>,
    #[serde(flatten)]
    train: TrainSummary,
}

/// Runs `ferrotensor finetune`: prints the plan to stderr, then trains.
///
/// # Errors
///
/// When `--lite` is given, a pinned value is zero, planning fails, nothing
/// fits and `--force` was not given, or training fails.
pub fn run(args: FinetuneArgs, user_set: UserSet) -> Result<()> {
    let FinetuneArgs {
        train: mut train_args,
        budget,
        force,
        autotune_plan,
        autotune_budget_secs,
    } = args;
    if autotune_plan
        && (!autotune_budget_secs.is_finite()
            || autotune_budget_secs <= 0.0
            || autotune_budget_secs > MAX_PLAN_SEARCH_BUDGET_SECS)
    {
        return Err(unmet(format!(
            "--autotune-budget-secs must be greater than 0 and at most {MAX_PLAN_SEARCH_BUDGET_SECS}"
        )));
    }
    crate::keep_best::validate(
        train_args.keep_best,
        train_args.patience,
        train_args.eval_data.is_some(),
        train_args.eval_every,
        train_args.world_size,
    )?;
    if train_args.data.task == crate::Task::Dpo {
        return Err(unmet(
            "finetune does not plan --task dpo yet: its memory estimate is fitted to SFT \
             and does not count two sequences per pair or the reference pass; \
             use train --task dpo with --batch-size, --grad-accum and --seq-len set",
        ));
    }
    if train_args.lite {
        return Err(unmet(
            "finetune picks the memory settings itself; drop --lite or use train --lite",
        ));
    }
    crate::pretrain::check_adam_beta2(train_args.adam_beta2)?;
    crate::lora_variants::validate(
        train_args.rslora,
        train_args.lora_plus_ratio,
        train_args.train_modules.eq_ignore_ascii_case("lora"),
    )?;
    crate::lora_variants::validate_init(
        train_args.lora_init,
        train_args.train_modules.eq_ignore_ascii_case("lora"),
        train_args.model.q4_weights,
        train_args.model.q8_weights,
        train_args.data.task == crate::Task::Dpo,
        train_args.world_size,
    )?;
    let (precision, precision_source) = match (
        train_args.model.q4_weights,
        train_args.model.q8_weights,
        train_args.model.f32_weights,
    ) {
        (true, _, _) => (Precision::Q4, "user"),
        (_, true, _) => (Precision::Q8, "user"),
        (_, _, true) => (Precision::F32, "user"),
        _ => (Precision::F16, "default"),
    };
    // Training pads each micro-batch to its longest sequence, so the memory
    // follows the data, not --seq-len. A dataset that cannot be read here is
    // reported by `train` below; the plan then assumes full-length rows.
    let lengths = match measure_lengths(&train_args) {
        Ok(profile) => profile,
        Err(e) => {
            eprintln!(
                "finetune: cannot measure the dataset lengths ({e}); planning for --seq-len rows"
            );
            None
        }
    };
    let pins = pinned(&train_args, user_set)?;
    let planned = plan::plan_training(
        &budget,
        &train_args.model.model,
        precision,
        train_args.lora_rank,
        pins,
        lengths.as_ref(),
    )?;
    for line in &planned.lines {
        eprintln!("{line}");
    }
    let mut settings = apply_plan(&mut train_args, user_set, &planned.plan.config);
    settings.push(format!(
        "{} weights ({precision_source})",
        precision.as_str()
    ));
    eprintln!("finetune: {}", settings.join(", "));

    let mut chosen_config = planned.plan.config;
    chosen_config.batch_size = train_args.batch_size;
    chosen_config.grad_accum = train_args.grad_accum;
    chosen_config.seq_len = train_args.data.seq_len;
    chosen_config.checkpointing = if train_args.checkpoint_blocks {
        Checkpointing::Blocks
    } else {
        Checkpointing::Off
    };
    let mut estimated_mib = planned.plan.estimate.peak_mib;
    if !planned.plan.fits {
        let shortfall = format!(
            "no configuration fits the {} MiB budget; the smallest needs {estimated_mib} MiB, \
             which fits a budget of {} MiB or more",
            planned.budget_mib, planned.needed_budget_mib
        );
        if !force {
            return Err(unmet(format!("{shortfall}; pass --force to train anyway")));
        }
        eprintln!("finetune: {shortfall}; training anyway (--force)");
    }

    let (selected_plan, calibration) = if autotune_plan {
        let source = crate::model_id::open_model(&train_args.model.model)?;
        let cfg = source.config()?;
        let model_name = train_args.model.model.file_name().map_or_else(
            || train_args.model.model.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        let shape = ModelShape::from_config(model_name, &cfg);
        let (report, cal) = search_finetune_plan(
            &train_args,
            &shape,
            &chosen_config,
            planned.budget_mib,
            pins,
            lengths.as_ref(),
            autotune_budget_secs,
        )?;
        // Only apply overrides when a non-default plan actually beat the baseline,
        // and never clobber explicit `FERROTENSOR_FUSE_*` / `FERROTENSOR_FLASH_ROWS`
        // environment settings.
        if !report
            .selected_plan
            .same_execution_config(&report.default_plan)
        {
            let winner = &report.selected_plan;
            train_args.batch_size = winner.batch_size;
            train_args.grad_accum = winner.grad_accum;
            train_args.checkpoint_blocks = winner.checkpoint_blocks;
            let qkv_env_set = std::env::var_os(ferrotensor_graph::FUSE_QKV_ENV)
                .is_some_and(|v| !v.to_string_lossy().trim().is_empty());
            let gu_env_set = std::env::var_os(ferrotensor_graph::FUSE_GATEUP_ENV)
                .is_some_and(|v| !v.to_string_lossy().trim().is_empty());
            let flash_env_set = std::env::var_os(ferrotensor_backend::FLASH_ROWS_ENV)
                .is_some_and(|v| !v.to_string_lossy().trim().is_empty());
            if !qkv_env_set || !gu_env_set {
                let mut choice = winner.fuse_choice();
                let env_choice = ferrotensor_graph::FuseChoice::from_vars(&|name| {
                    std::env::var_os(name).and_then(|v| v.into_string().ok())
                });
                if qkv_env_set {
                    choice.qkv = env_choice.qkv;
                }
                if gu_env_set {
                    choice.gate_up = env_choice.gate_up;
                }
                train_args.fuse_override = Some(choice);
            }
            if !flash_env_set {
                train_args.flash_rows_override = Some(winner.flash_rows);
            }
            chosen_config.batch_size = winner.batch_size;
            chosen_config.grad_accum = winner.grad_accum;
            chosen_config.checkpointing = if winner.checkpoint_blocks {
                Checkpointing::Blocks
            } else {
                Checkpointing::Off
            };
            estimated_mib = winner.estimated_peak_mib;
        }
        (
            Some(report),
            cal.as_ref().map(CalibrationJson::from_calibration),
        )
    } else {
        (None, None)
    };

    let json = train_args.json;
    let grad_accum = train_args.grad_accum;
    let train = pollster::block_on(crate::train(train_args))?;
    let measured_mib = train.measured_peak_mib;
    eprintln!(
        "memory: estimated peak {estimated_mib} MiB, measured {measured_mib} MiB ({:+.1}%); \
         measured counts the GPU buffers Ferrotensor tracks, not the driver context",
        (measured_mib as f64 - estimated_mib as f64) / estimated_mib as f64 * 100.0
    );
    if json {
        crate::print_json(&FinetuneSummary {
            chosen: plan::chosen_json(&chosen_config),
            grad_accum,
            budget_mib: planned.budget_mib,
            estimated_peak_mib: estimated_mib,
            fits: planned.plan.fits,
            selected_plan,
            calibration,
            train,
        })?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::{CommandFactory, FromArgMatches};

    /// `finetune --model m --data d.jsonl` plus `extra`, parsed as main does.
    fn parse(extra: &[&str]) -> (TrainArgs, UserSet) {
        let mut argv = vec![
            "ferrotensor",
            "finetune",
            "--model",
            "m",
            "--data",
            "d.jsonl",
        ];
        argv.extend_from_slice(extra);
        let matches = Cli::command()
            .try_get_matches_from(argv)
            .expect("parse finetune");
        let user_set = UserSet::from_matches(
            matches
                .subcommand_matches("finetune")
                .expect("finetune matches"),
        );
        match Cli::from_arg_matches(&matches).expect("cli").command {
            Command::Finetune(args) => (args.train, user_set),
            _ => panic!("expected finetune"),
        }
    }

    fn config(batch_size: usize, seq_len: usize, checkpointing: Checkpointing) -> TrainConfig {
        TrainConfig {
            batch_size,
            grad_accum: plan::grad_accum_for(batch_size),
            seq_len,
            padded_len: seq_len,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing,
        }
    }

    #[test]
    fn adam_beta2_defaults_to_0_999_and_takes_a_value() {
        let (args, _) = parse(&[]);
        assert_eq!(args.adam_beta2, 0.999);
        let (args, _) = parse(&["--adam-beta2", "0.95"]);
        assert_eq!(args.adam_beta2, 0.95);
    }

    #[test]
    fn length_buckets_are_on_for_sft_and_off_by_flag_task_or_processes() {
        let (args, _) = parse(&[]);
        assert!(crate::length_buckets_on(&args, false));
        assert!(!crate::length_buckets_on(&args, true));
        let (args, _) = parse(&["--no-length-buckets"]);
        assert!(!crate::length_buckets_on(&args, false));
        let (args, _) = parse(&["--task", "pretrain"]);
        assert!(!crate::length_buckets_on(&args, false));
        let (args, _) = parse(&["--task", "dpo"]);
        assert!(!crate::length_buckets_on(&args, false));
    }

    #[test]
    fn flags_left_at_their_defaults_are_not_user_set() {
        let (_, user_set) = parse(&[]);
        assert_eq!(user_set, UserSet::default());
        // Given at the default value still counts as set.
        let (_, user_set) = parse(&["--batch-size", "1", "--seq-len", "256"]);
        assert_eq!(
            user_set,
            UserSet {
                batch_size: true,
                grad_accum: false,
                seq_len: true,
            }
        );
    }

    #[test]
    fn unset_fields_take_the_plan_values() {
        let (mut args, user_set) = parse(&[]);
        let settings = apply_plan(&mut args, user_set, &config(2, 128, Checkpointing::Blocks));
        assert_eq!(
            (
                args.batch_size,
                args.grad_accum,
                args.data.seq_len,
                args.checkpoint_blocks
            ),
            (2, 4, 128, true)
        );
        assert_eq!(
            settings,
            [
                "--batch-size 2 (plan)",
                "--grad-accum 4 (plan)",
                "--seq-len 128 (plan)",
                "--checkpoint-blocks on (plan)",
            ]
        );
    }

    #[test]
    fn user_set_fields_survive_the_plan() {
        let (mut args, user_set) = parse(&[
            "--batch-size",
            "3",
            "--grad-accum",
            "5",
            "--checkpoint-blocks",
        ]);
        let settings = apply_plan(&mut args, user_set, &config(8, 256, Checkpointing::Off));
        assert_eq!(
            (
                args.batch_size,
                args.grad_accum,
                args.data.seq_len,
                args.checkpoint_blocks
            ),
            (3, 5, 256, true)
        );
        assert_eq!(
            settings,
            [
                "--batch-size 3 (user)",
                "--grad-accum 5 (user)",
                "--seq-len 256 (plan)",
                "--checkpoint-blocks on (user)",
            ]
        );
        // A user batch size without --grad-accum keeps 8 sequences per step.
        let (mut args, user_set) = parse(&["--batch-size", "2"]);
        apply_plan(&mut args, user_set, &config(2, 256, Checkpointing::Off));
        assert_eq!((args.batch_size, args.grad_accum), (2, 4));
    }

    #[test]
    fn user_set_values_are_pinned_for_the_chooser() {
        let (args, user_set) = parse(&["--seq-len", "128", "--batch-size", "2"]);
        let pins = pinned(&args, user_set).expect("pinned");
        assert_eq!(
            pins,
            Pinned {
                seq_len: NonZeroUsize::new(128),
                batch_size: NonZeroUsize::new(2),
                grad_accum: None,
                checkpointing: None,
            }
        );
        let (args_ga, user_set_ga) = parse(&["--grad-accum", "2"]);
        let pins_ga = pinned(&args_ga, user_set_ga).expect("pinned grad_accum");
        assert_eq!(
            pins_ga,
            Pinned {
                grad_accum: NonZeroUsize::new(2),
                ..Pinned::default()
            }
        );
        // SmolLM2-135M on 100,000 MiB would get seq 256 and batch 8 unpinned.
        let shape = plan::ModelShape::documented()[0].clone();
        let chosen = plan::choose(&shape, 100_000, Precision::F16, 8, pins).config;
        assert_eq!(
            (chosen.seq_len, chosen.batch_size, chosen.checkpointing),
            (128, 2, Checkpointing::Off)
        );
        let (args, _) = parse(&["--checkpoint-blocks"]);
        assert_eq!(
            pinned(&args, UserSet::default()).expect("pinned"),
            Pinned {
                checkpointing: Some(Checkpointing::Blocks),
                ..Pinned::default()
            }
        );
        let (args, user_set) = parse(&["--seq-len", "0"]);
        assert_eq!(
            pinned(&args, user_set).map_err(|e| e.to_string()),
            Err("--seq-len must be positive".to_string())
        );
    }

    #[test]
    fn finetune_summary_puts_the_plan_next_to_the_train_fields() {
        let summary = FinetuneSummary {
            chosen: plan::chosen_json(&config(2, 128, Checkpointing::Blocks)),
            grad_accum: 4,
            budget_mib: 4096,
            estimated_peak_mib: 3000,
            fits: true,
            selected_plan: None,
            calibration: None,
            train: TrainSummary {
                steps: 2,
                first_loss: Some(4.5),
                final_loss: 4.25,
                eval_loss_before: None,
                eval_loss_after: None,
                measured_peak_mib: 2900,
                seconds: 1.5,
                out_dir: "runs/a".into(),
                adapter: Some("runs/a/lora_adapters.safetensors".into()),
                q4_weights: None,
                q8_weights: None,
                f16_tensors: None,
                loss_scaler: None,
                autotune: None,
                dpo: None,
                keep_best: None,
            },
        };
        assert_eq!(
            serde_json::to_value(&summary).expect("serialize"),
            serde_json::json!({
                "chosen": {
                    "batch_size": 2,
                    "seq_len": 128,
                    "rank": 8,
                    "precision": "f16",
                    "checkpoint_blocks": true,
                },
                "grad_accum": 4,
                "budget_mib": 4096,
                "estimated_peak_mib": 3000,
                "fits": true,
                "steps": 2,
                "first_loss": 4.5,
                "final_loss": 4.25,
                "eval_loss_before": null,
                "eval_loss_after": null,
                "measured_peak_mib": 2900,
                "seconds": 1.5,
                "out_dir": "runs/a",
                "adapter": "runs/a/lora_adapters.safetensors",
            })
        );
    }
}
