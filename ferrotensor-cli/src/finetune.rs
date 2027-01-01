//! `ferrotensor finetune`: from a model id and a data file to a merged model.
//! It downloads the model when the cache does not have it, checks model and
//! data, trains with the memory settings `plan` picks for this machine (for
//! each setting not given on the command line), merges the adapter and writes
//! the model card.

use crate::autotune::{
    apply_winner_overrides, search_finetune_plan, PlanSearchReport, MAX_PLAN_SEARCH_BUDGET_SECS,
};
use crate::disk_room::{self, Need};
use crate::hub_download::{self, HubModel};
use crate::model_card::{self, BaseModel, Card, DataFile, LoggedLosses};
use crate::model_id::ModelSource;
use crate::plan::{
    self, BudgetArgs, Checkpointing, LengthProfile, ModelShape, Pinned, Precision, TrainConfig,
    TrainingPlan,
};
use crate::tune::calibration_json;
use crate::{unmet, DataArgs, ModelArgs, Result, TrainArgs, TrainSummary};
use clap::parser::ValueSource;
use clap::{ArgMatches, Args};
use ferrotensor_loader::Lfm2Config;
use ferrotensor_trainer::Dataset;
use serde::Serialize;
use serde_json::Value;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

/// What `--model` takes here, where it is more than in the other commands.
pub(crate) const MODEL_HELP: &str = "Hugging Face model id (org/name), downloaded when the local cache \
     does not have it; or a model directory (config.json, tokenizer.json, *.safetensors), or a file \
     written by `pack`";

/// Options for `ferrotensor finetune`: those of `train` plus the revision of
/// the model, the merge and the budget.
#[derive(Args, Debug)]
pub struct FinetuneArgs {
    #[command(flatten)]
    pub(crate) train: TrainArgs,
    /// Branch, tag or commit of the hub model that --model names [default:
    /// the cached one, else main].
    #[arg(long, value_name = "REVISION")]
    revision: Option<String>,
    /// Stop after training: write the adapter only, no merged model in
    /// OUT/merged and no model card.
    #[arg(long)]
    no_merge: bool,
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
        head_bytes: args.head_memory_mib.map(crate::head_memory_bytes),
        q4_head: q4_head(&args.model),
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

/// Summary of the rows loaded from `--data` at a given sequence length.
struct DataSummary {
    rows: usize,
    lengths: Option<LengthProfile>,
    dropped_long: usize,
    dropped_empty: usize,
    truncated: bool,
}

/// Token counts and skip counts of the examples `train` will load at
/// `data.seq_len`, for the memory estimate (`lengths` is `None` when empty).
///
/// # Errors
///
/// When the checkpoint has no readable tokenizer or the dataset does not load.
fn measure_lengths(data: &DataArgs, ckpt: &plan::ValidatedCheckpoint) -> Result<DataSummary> {
    let tokenizer = ckpt.source.tokenizer()?;
    let dataset = crate::load_dataset_with_family(data, &tokenizer, &ckpt.config, &ckpt.family)?;
    Ok(DataSummary {
        rows: dataset.len(),
        lengths: LengthProfile::new(dataset.input_lengths()),
        dropped_long: dataset.dropped_long(),
        dropped_empty: dataset.dropped_empty(),
        truncated: dataset.truncated_rows() > 0,
    })
}

/// The steps of the command, each announced by one line on stderr.
struct Stages {
    names: &'static [&'static str],
    begun: usize,
}

impl Stages {
    fn new(merges: bool) -> Self {
        let names: &[&str] = &["download", "check", "plan", "train", "merge", "card"];
        Self {
            names: if merges { names } else { &names[..4] },
            begun: 0,
        }
    }

    /// Announces the next stage, with what it is about to do.
    fn begin(&mut self, what: &str) {
        let name = self.names.get(self.begun).copied().unwrap_or_default();
        self.begun += 1;
        eprintln!("[{}/{}] {name}: {what}", self.begun, self.names.len());
    }
}

/// Why this run ends without a merged model, or `None` when it merges.
fn why_not_merged(
    args: &TrainArgs,
    no_merge: bool,
    model: &plan::ValidatedCheckpoint,
) -> Option<String> {
    if no_merge {
        Some("--no-merge was given".to_string())
    } else if matches!(model.source, ModelSource::Pack(_)) {
        Some(format!(
            "{} is a pack file, and a merge needs a model directory",
            model.model_arg
        ))
    } else if !args.train_modules.eq_ignore_ascii_case("lora") {
        Some(format!(
            "--train-modules {} trains the base weights themselves, so there is no adapter to merge",
            args.train_modules
        ))
    } else if model.config.model_type.as_deref() == Some("gpt2") {
        Some("an adapter of a GPT-2 model cannot be merged".to_string())
    } else if model.config.model_type.as_deref() == Some("phi3") {
        Some("an adapter of a Phi-3 model cannot be merged".to_string())
    } else if args.rank != 0 {
        Some(format!("rank {} saves nothing; rank 0 merges", args.rank))
    } else {
        None
    }
}

/// What the end of the run adds to the summary of `--json`.
#[derive(Serialize, Debug)]
struct Outputs {
    /// Hub id of the base model, or the name of its directory.
    base_model: String,
    /// The commit of the base model; null when it did not come from the hub.
    revision: Option<String>,
    data_sha256: String,
    /// The merged model directory; null when there is none.
    merged: Option<PathBuf>,
    /// Why `merged` is null.
    #[serde(skip_serializing_if = "Option::is_none")]
    not_merged: Option<String>,
    model_card: Option<PathBuf>,
}

/// The merged model below `--out`.
const MERGED_DIR: &str = "merged";

/// Folds `adapter` into the model in `model_dir` and writes the result with
/// `card` as its `README.md` to `OUT/merged`. The directory is made whole under
/// `OUT/merged.partial` first; an earlier `OUT/merged` is removed only right
/// before the rename, so a failed or killed merge leaves it intact, and once
/// `OUT/merged.partial` is whole it is kept if replacing `OUT/merged` fails.
///
/// # Errors
///
/// When the adapter does not load or match, or a file cannot be written.
fn write_merged(
    stages: &mut Stages,
    model_dir: &Path,
    adapter: &Path,
    out: &Path,
    card: &Card<'_>,
) -> Result<PathBuf> {
    let target = out.join(MERGED_DIR);
    let partial = out.join(format!("{MERGED_DIR}.partial"));
    stages.begin(&format!("{} into {}", adapter.display(), target.display()));
    model_card::check_replaceable(&target)?;
    let lora = crate::read_adapter(adapter)?;
    if partial.exists() {
        std::fs::remove_dir_all(&partial)
            .map_err(|e| format!("cannot remove {}: {e}", partial.display()))?;
    }
    let mut build_partial = || -> Result<()> {
        ferrotensor_trainer::merge::merge_adapter(model_dir, &lora, &partial)?;
        for name in hub_download::LICENCE_FILES {
            let from = model_dir.join(name);
            if from.is_file() {
                std::fs::copy(&from, partial.join(name))
                    .map_err(|e| format!("cannot copy {}: {e}", from.display()))?;
            }
        }
        let readme = target.join("README.md");
        stages.begin(&format!("{}", readme.display()));
        std::fs::write(partial.join("README.md"), card.render())
            .map_err(|e| format!("cannot write {}: {e}", readme.display()))?;
        Ok(())
    };
    if let Err(err) = build_partial() {
        if partial.exists() {
            if let Err(e) = std::fs::remove_dir_all(&partial) {
                log::warn!("cannot remove {}: {e}", partial.display());
            }
        }
        return Err(err);
    }
    // `partial` now holds the finished merged model; keep it if replacing
    // `target` fails.
    model_card::check_replaceable(&target).map_err(|e| {
        unmet(format!(
            "{e}; the new merged model remains in {}",
            partial.display()
        ))
    })?;
    if target.exists() {
        std::fs::remove_dir_all(&target).map_err(|e| {
            format!(
                "cannot remove {}: {e}; the new merged model remains in {}",
                target.display(),
                partial.display()
            )
        })?;
    }
    std::fs::rename(&partial, &target).map_err(|e| {
        format!(
            "cannot rename {} to {}: {e}; the new merged model remains in {}",
            partial.display(),
            target.display(),
            partial.display()
        )
    })?;
    Ok(target)
}

/// Finds the model of a hub id in the cache or downloads it, and makes the id
/// mean that snapshot for the rest of the run. Before the weights are fetched
/// `prepare` checks and plans what needs only the small files; its result is
/// returned, and is `None` when nothing was downloaded.
///
/// # Errors
///
/// As `prepare`, and when the model cannot be fetched.
fn fetch_model<T>(
    stages: &mut Stages,
    model: Option<&HubModel>,
    args: &TrainArgs,
    prepare: impl FnOnce(&Path) -> Result<(T, Option<u64>)>,
) -> Result<Option<T>> {
    let Some(model) = model else {
        stages.begin(&format!("nothing to do for {}", args.model.model.display()));
        return Ok(None);
    };
    let has_small_files = |dir: &PathBuf| {
        ["config.json", "tokenizer.json"]
            .iter()
            .all(|name| dir.join(name).is_file())
    };
    let commit = |dir: &Path| {
        hub_download::commit_of(dir)
            .unwrap_or("unknown")
            .to_string()
    };
    let cached = model.snapshot()?.filter(has_small_files);
    if let Some(dir) = &cached {
        if hub_download::missing_weights(dir)?.is_empty() {
            stages.begin(&format!(
                "nothing to do, {} is in the cache (commit {})",
                model.id(),
                commit(dir)
            ));
            crate::model_id::pin(model.id(), dir, model.has_revision());
            return Ok(None);
        }
    }
    for file in std::iter::once(&args.data.data).chain(&args.eval_data) {
        if !file.is_file() {
            return Err(unmet(format!(
                "dataset file {} does not exist",
                file.display()
            )));
        }
    }
    stages.begin(&format!(
        "{} into {}",
        model.id(),
        model.cache_dir().display()
    ));
    // A cached snapshot whose weights are missing may come from an interrupted
    // download, so its small files may be incomplete too.
    let dir = model.fetch_small_files()?;
    crate::model_id::pin(model.id(), &dir, model.has_revision());
    let (prepared, expected) = prepare(&dir)?;
    model.fetch_weights(&dir, expected)?;
    eprintln!("  commit {}", commit(&dir));
    Ok(Some(prepared))
}

/// What is known of the run once model and data are checked and nothing has
/// opened the GPU for training.
struct Checked {
    model: plan::ValidatedCheckpoint,
    data: DataSummary,
    not_merged: Option<String>,
}

/// Checks the model and the data as far as config and tokenizer allow.
///
/// # Errors
///
/// Exit code 2 when the model type is not supported or the GPU cannot bind its
/// largest weight, the data does not load or has no usable example, or
/// `OUT/merged` holds something else.
fn check(args: &TrainArgs, no_merge: bool) -> Result<Checked> {
    let model = plan::load_validated_checkpoint(&args.model.model)?;
    crate::note_assumed_model_type(&model.family, false);
    // The GPU that is picked by default; with `--device cpu` the same check in
    // `train`, on the opened device, decides.
    if args.model.device != crate::Device::Cpu {
        if let Some(limit) = plan::binding_limit() {
            check_binding(args, &model.config, limit)?;
        }
    }
    let not_merged = why_not_merged(args, no_merge, &model);
    if not_merged.is_none() {
        let merged = args.out.join(MERGED_DIR);
        let partial = args.out.join(format!("{MERGED_DIR}.partial"));
        for path in [model.source.path(), args.data.data.as_path()]
            .into_iter()
            .chain(args.eval_data.iter().map(PathBuf::as_path))
            .chain(args.resume.iter().map(PathBuf::as_path))
            .chain(args.save_lora.iter().map(PathBuf::as_path))
        {
            check_not_inside_merged(path, &merged)?;
            check_not_inside_merged(path, &partial)?;
        }
        model_card::check_replaceable(&merged)?;
    }
    // Training pads each micro-batch to its longest sequence, so the memory
    // follows the data, not --seq-len.
    let data = measure_lengths(&args.data, &model)?;
    if let Some(path) = &args.eval_data {
        let mut held_out = args.data.clone();
        held_out.data = path.clone();
        held_out.max_samples = Some(args.eval_samples);
        measure_lengths(&held_out, &model)?;
    }
    Ok(Checked {
        model,
        data,
        not_merged,
    })
}

/// Re-measures row counts when the planner picked a different `seq_len` than
/// `args.data.seq_len`, and validates `--hold-out` against the rows that
/// actually remain usable at `seq_len`.
fn recheck_for_seq_len(args: &TrainArgs, checked: &mut Checked, seq_len: usize) -> Result<()> {
    if seq_len != args.data.seq_len {
        let mut planned_data = args.data.clone();
        planned_data.seq_len = seq_len;
        checked.data = measure_lengths(&planned_data, &checked.model)?;
        if let Some(path) = &args.eval_data {
            let mut held_out = planned_data;
            held_out.data = path.clone();
            held_out.max_samples = Some(args.eval_samples);
            measure_lengths(&held_out, &checked.model)?;
        }
    }
    if let (Some(rows), Some(lengths)) = (args.hold_out, &checked.data.lengths) {
        crate::hold_out::check_enough(lengths.examples(), rows)?;
    }
    Ok(())
}

/// Refuses an input or output path inside `merged` (or `merged.partial`),
/// because [`write_merged`] removes `merged.partial` before merging and
/// replaces `merged` when the merge finishes.
///
/// # Errors
///
/// Exit code 2 when the normalized path of `path` starts with the normalized
/// path of `merged`.
fn check_not_inside_merged(path: &Path, merged: &Path) -> Result<()> {
    let path = crate::normalize_path(path);
    let merged = crate::normalize_path(merged);
    if !path.starts_with(&merged) {
        return Ok(());
    }
    Err(unmet(format!(
        "{} is in {}, which finetune replaces; choose another --out or pass --no-merge",
        path.display(),
        merged.display()
    )))
}

/// Plans the training of `checked`, and refuses what this machine cannot do.
///
/// # Errors
///
/// Exit code 2 when nothing fits the memory budget and `force` is not set.
fn plan_run(
    args: &TrainArgs,
    budget: &BudgetArgs,
    checked: &Checked,
    pins: Pinned,
    force: bool,
) -> Result<TrainingPlan> {
    let planned = plan::plan_training_validated(
        budget,
        &checked.model,
        weights_precision(&args.model).0,
        args.lora_rank,
        pins,
        checked.data.lengths.as_ref(),
    )?;
    if !planned.plan.fits && !force {
        for line in &planned.lines {
            eprintln!("{line}");
        }
        return Err(unmet(format!(
            "{}; pass --force to train anyway",
            shortfall(&planned)
        )));
    }
    Ok(planned)
}

/// The sentence for a plan that does not fit.
fn shortfall(planned: &TrainingPlan) -> String {
    format!(
        "no configuration fits the {} MiB budget; the smallest needs {} MiB, which fits a budget \
         of {} MiB or more",
        planned.budget_mib, planned.plan.estimate.peak_mib, planned.needed_budget_mib
    )
}

/// Checks that the GPU can bind the largest weight of the training run, `limit`
/// being the most bytes of one buffer that its shaders read.
///
/// # Errors
///
/// Exit code 2 when it cannot; wgpu would panic at the first step.
pub(crate) fn check_binding(args: &TrainArgs, config: &Lfm2Config, limit: u64) -> Result<()> {
    if args.train_modules.eq_ignore_ascii_case("lora") {
        return check_frozen_binding(&args.model, config, limit);
    }
    // A run that trains base weights holds all of them in f32.
    let to_f16 = "train an adapter (--train-modules lora)";
    refuse_too_large(&args.model, config, Precision::F32, None, limit, to_f16)
}

/// [`check_binding`] for a model whose weights stay as `model` stores them, as
/// in decoding.
pub(crate) fn check_frozen_binding(
    model: &ModelArgs,
    config: &Lfm2Config,
    limit: u64,
) -> Result<()> {
    let precision = weights_precision(model).0;
    refuse_too_large(
        model,
        config,
        precision,
        q4_head(model),
        limit,
        "leave out --f32-weights",
    )
}

fn refuse_too_large(
    model: &ModelArgs,
    config: &Lfm2Config,
    precision: Precision,
    q4_head: Option<ferrotensor_backend::q4::Q4Group>,
    limit: u64,
    to_f16: &str,
) -> Result<()> {
    let shape = ModelShape::from_config(model.model.display().to_string(), config);
    match plan::too_large_to_bind(&shape, precision, q4_head, limit, to_f16) {
        Some(why) => Err(unmet(why)),
        None => Ok(()),
    }
}

/// The group size when `--q4-weights` with its selection stores `lm_head` at
/// 4 bits.
fn q4_head(model: &ModelArgs) -> Option<ferrotensor_backend::q4::Q4Group> {
    model
        .q4_selection()
        .filter(|selection| selection.selects("lm_head.weight"))
        .map(|selection| selection.group)
}

/// The precision of the frozen weights, and whether the user chose it.
fn weights_precision(model: &ModelArgs) -> (Precision, &'static str) {
    match (model.q4_weights, model.q8_weights, model.f32_weights) {
        (true, _, _) => (Precision::Q4, "user"),
        (_, true, _) => (Precision::Q8, "user"),
        (_, _, true) => (Precision::F32, "user"),
        _ => (Precision::F16, "default"),
    }
}

/// Total bytes of every regular file in `dir` (recursively), or 0 when `dir`
/// does not exist.
fn dir_bytes(dir: &Path) -> Result<u64> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(format!("cannot read {}: {e}", dir.display()).into()),
    };
    let mut total = 0u64;
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
        let path = entry.path();
        let meta = std::fs::symlink_metadata(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            total = total.saturating_add(dir_bytes(&path)?);
        }
    }
    Ok(total)
}

/// Checks that the disks hold what the run writes: the weights still to
/// `download` into the given cache, the adapter with its state, and the merged
/// model, which is about as large as the base.
///
/// # Errors
///
/// Exit code 2 when a disk is too full.
fn check_room(
    args: &TrainArgs,
    checked: &Checked,
    planned: &TrainingPlan,
    model_dir: &Path,
    download: Option<(&Path, u64)>,
) -> Result<()> {
    let present = hub_download::bytes_of_weights(model_dir)?;
    let to_come = download.map_or(0, |(_, bytes)| bytes);
    // In both cases the weights that train, their gradients and two moments.
    let trained = if args.train_modules.eq_ignore_ascii_case("lora") {
        planned.plan.estimate.adapters_mib * crate::MIB
    } else if ["all", "full"].contains(&args.train_modules.to_ascii_lowercase().as_str()) {
        16 * ModelShape::from_config(String::new(), &checked.model.config).parameters()
    } else {
        // A share of the base weights that only the loaded model tells.
        0
    };
    let mut needs = vec![Need {
        what: "the trained weights and their state",
        dir: args.out.clone(),
        bytes: trained,
    }];
    let existing_merged = checked
        .not_merged
        .is_none()
        .then(|| args.out.join(MERGED_DIR))
        .filter(|path| path.exists());
    if checked.not_merged.is_none() {
        // `write_merged` writes the new model whole into `OUT/merged.partial`
        // before removing an earlier `OUT/merged`, so only a leftover
        // `OUT/merged.partial` is freed before the write.
        let replaced = dir_bytes(&args.out.join(format!("{MERGED_DIR}.partial")))?;
        needs.push(Need {
            what: "the merged model",
            dir: args.out.clone(),
            bytes: (present + to_come).saturating_sub(replaced),
        });
    }
    if let Some((cache, bytes)) = download {
        needs.push(Need {
            what: "the download",
            dir: cache.to_path_buf(),
            bytes,
        });
    }
    disk_room::check(&needs, existing_merged.as_deref())
}

/// What `finetune --json` prints: the plan, then the `train` summary, then
/// what came after it.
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
    calibration: Option<serde_json::Value>,
    #[serde(flatten)]
    train: TrainSummary,
    #[serde(flatten)]
    outputs: Outputs,
}

/// Runs `ferrotensor finetune`: downloads, checks, plans, trains, merges and
/// writes the card, with the plan and the stages on stderr.
///
/// # Errors
///
/// When `--lite` is given, a pinned value is zero, the model cannot be
/// fetched, a check or planning fails, nothing fits and `--force` was not
/// given, or training or the merge fails.
pub fn run(args: FinetuneArgs, user_set: UserSet) -> Result<()> {
    let FinetuneArgs {
        train: mut train_args,
        revision,
        no_merge,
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
        train_args.eval_data.is_some() || train_args.hold_out.is_some(),
        train_args.eval_every,
        train_args.world_size,
    )?;
    if train_args.data.task == crate::Task::Choices {
        return Err(unmet(crate::CHOICES_IS_EVAL_ONLY));
    }
    if train_args.data.task == crate::Task::Generate {
        return Err(unmet(crate::GENERATE_IS_EVAL_ONLY));
    }
    crate::hold_out::validate(train_args.hold_out, train_args.data.task)?;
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
    crate::pretrain::check_muon(train_args.optimizer, &train_args.muon, train_args.lr)?;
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
    let (precision, precision_source) = weights_precision(&train_args.model);
    let pins = pinned(&train_args, user_set)?;
    let hub_model = HubModel::from_args(&train_args.model.model, revision.as_deref())?;
    let mut stages = Stages::new(!no_merge);
    let ready = fetch_model(&mut stages, hub_model.as_ref(), &train_args, |dir| {
        let mut checked = check(&train_args, no_merge)?;
        let planned = plan_run(&train_args, &budget, &checked, pins, force)?;
        recheck_for_seq_len(&train_args, &mut checked, planned.plan.config.seq_len)?;
        let shape = ModelShape::from_config(String::new(), &checked.model.config);
        let bytes = hub_download::bytes_to_fetch(dir, shape.parameters())?;
        let cache = hub_model.as_ref().map(HubModel::cache_dir);
        check_room(&train_args, &checked, &planned, dir, cache.zip(bytes))?;
        Ok(((checked, planned), bytes))
    })?;
    stages.begin(&format!(
        "model, data ({}) and output directory",
        train_args.data.data.display()
    ));
    let (mut checked, planned) = match ready {
        Some((checked, planned)) => (checked, Some(planned)),
        None => (check(&train_args, no_merge)?, None),
    };
    let model_dir = checked.model.source.path().to_path_buf();
    let base_model = match &checked.model.source {
        ModelSource::Dir(dir) => {
            hub_download::check_weights_whole(dir)?;
            BaseModel::of_dir(dir)?
        }
        ModelSource::Pack(pack) => BaseModel::of_pack(pack.path()),
    };
    // Taken before training, so that they are of the rows that are trained on.
    let data_file = DataFile::read(&train_args.data.data)?;
    let held_out_file = train_args
        .eval_data
        .as_deref()
        .map(DataFile::read)
        .transpose()?;
    if let Some(why) = &checked.not_merged {
        eprintln!("  no merged model will be written: {why}");
    }
    // It belongs to another adapter than the one this run saves. It is not
    // deleted for a run that writes no other: it may be all that is left of the
    // earlier one.
    let old_merged = train_args.out.join(MERGED_DIR);
    let old_merged = old_merged.join("README.md").is_file().then_some(old_merged);
    let whose = |old: &Path| {
        format!(
            "{} is the model of an earlier run and does not hold the adapter of this one",
            old.display()
        )
    };
    if let Some(old) = &old_merged {
        let then = if checked.not_merged.is_none() {
            "; it is replaced when this one merges"
        } else {
            ""
        };
        eprintln!("  {}{then}", whose(old));
    }
    stages.begin("memory settings for this machine");
    let planned = match planned {
        Some(planned) => planned,
        None => {
            let planned = plan_run(&train_args, &budget, &checked, pins, force)?;
            recheck_for_seq_len(&train_args, &mut checked, planned.plan.config.seq_len)?;
            planned
        }
    };
    for line in &planned.lines {
        eprintln!("{line}");
    }
    check_room(&train_args, &checked, &planned, &model_dir, None)?;
    let Checked {
        data: data_summary,
        not_merged,
        ..
    } = checked;
    let mut settings = apply_plan(&mut train_args, user_set, &planned.plan.config);
    settings.push(format!(
        "{} weights ({precision_source})",
        precision.as_str()
    ));
    eprintln!("finetune: {}", settings.join(", "));
    let supervised = train_args.data.task == crate::Task::Sft;
    report_data_summary(
        &data_summary,
        train_args.data.seq_len,
        supervised,
        train_args.eval_data.is_some() || train_args.hold_out.is_some(),
        reaches_every_row(&train_args, data_summary.rows),
    );
    let lengths = data_summary.lengths;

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
        eprintln!(
            "finetune: {}; training anyway (--force)",
            shortfall(&planned)
        );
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
            force,
        )?;
        if !report
            .selected_plan
            .same_execution_config(&report.default_plan)
        {
            let winner = &report.selected_plan;
            apply_winner_overrides(&mut train_args, winner);
            chosen_config.batch_size = winner.batch_size;
            chosen_config.grad_accum = winner.grad_accum;
            chosen_config.checkpointing = if winner.checkpoint_blocks {
                Checkpointing::Blocks
            } else {
                Checkpointing::Off
            };
            estimated_mib = winner.estimated_peak_mib;
        }
        (Some(report), cal.as_ref().map(calibration_json))
    } else {
        (None, None)
    };

    let json = train_args.json;
    let grad_accum = train_args.grad_accum;
    let hint_model = crate::model_id::hint_model(&train_args.model.model).to_path_buf();
    stages.begin(&format!("into {}", train_args.out.display()));
    let train = pollster::block_on(crate::train_without_family_note(train_args))?;
    let measured_mib = train.measured_peak_mib;
    eprintln!(
        "memory: estimated peak {estimated_mib} MiB, measured {measured_mib} MiB ({:+.1}%); \
         measured counts the GPU buffers Ferrotensor tracks, not the driver context",
        (measured_mib as f64 - estimated_mib as f64) / estimated_mib as f64 * 100.0
    );
    let merged = match (&not_merged, &train.adapter) {
        (None, Some(adapter)) => {
            let kept = train
                .keep_best
                .as_ref()
                .and_then(|kept| kept.best_step.zip(kept.best_eval_loss));
            let write = |stages: &mut Stages| {
                let card = Card {
                    base: &base_model,
                    data: &data_file,
                    held_out_data: held_out_file.as_ref(),
                    used: &train.used,
                    losses: LoggedLosses::read(&train.out_dir)?,
                    held_out_after: kept.map(|(_, loss)| loss).or(train.eval_loss_after),
                    kept_step: kept.map(|(step, _)| step),
                };
                write_merged(stages, &model_dir, adapter, &train.out_dir, &card)
            };
            let merged =
                write(&mut stages).map_err(|e| merge_failure_message(adapter, &hint_model, &e))?;
            if !json {
                eprintln!("next:");
                let merged = merged.display();
                if train.used.chat {
                    eprintln!("  ferrotensor chat --model {merged}");
                    eprintln!("  ferrotensor serve --model {merged}");
                } else {
                    eprintln!("  ferrotensor generate --model {merged} --raw --prompt \"Hello\"");
                }
            }
            Some(merged)
        }
        _ => {
            crate::print_next(&train.used.next);
            if let Some(old) = &old_merged {
                eprintln!("note: {}", whose(old));
            }
            None
        }
    };
    if train.used.held_out_examples.is_none() && supervised && train.used.examples > 1 {
        // A tenth of the rows, and no more than give a steady mean.
        let rows = (train.used.examples / 10).clamp(1, 200);
        eprintln!(
            "note: how well the model does on rows it has not seen was not measured; with \
             --hold-out {rows} the same command keeps {rows} rows out of the training and measures \
             the loss on them before and after"
        );
    }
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
            outputs: Outputs {
                base_model: base_model.name,
                revision: base_model.commit,
                data_sha256: data_file.sha256,
                model_card: merged.as_ref().map(|dir| dir.join("README.md")),
                merged,
                not_merged,
            },
        })?;
    }
    Ok(())
}

/// Whether the run gets to each of `rows`: one of whole epochs does, and
/// `--max-steps` can end a run within its first epoch.
fn reaches_every_row(args: &TrainArgs, rows: usize) -> bool {
    args.max_steps.is_none_or(|steps| {
        [args.batch_size, args.grad_accum, args.world_size]
            .into_iter()
            .fold(steps.max(1), usize::saturating_mul)
            >= rows
    })
}

/// Prints skipped-row counts and any held-out evaluation note using the final
/// planned `seq_len`.
fn report_data_summary(
    summary: &DataSummary,
    seq_len: usize,
    supervised: bool,
    has_eval: bool,
    every_row: bool,
) {
    let mut skips = Vec::new();
    if summary.dropped_long > 0 {
        let noun = if summary.dropped_long == 1 {
            "row"
        } else {
            "rows"
        };
        skips.push(format!(
            "{} {noun} skipped (prompt did not fit --seq-len {seq_len})",
            summary.dropped_long
        ));
    }
    if summary.dropped_empty > 0 {
        let noun = if summary.dropped_empty == 1 {
            "row"
        } else {
            "rows"
        };
        skips.push(format!(
            "{} {noun} skipped (empty, or only one token)",
            summary.dropped_empty
        ));
    }
    if !has_eval {
        let eval_hint = if supervised {
            "--hold-out ROWS or --eval-data FILE does that"
        } else {
            "--eval-data FILE does that"
        };
        if supervised && skips.is_empty() && !summary.truncated && every_row {
            eprintln!("  every row is trained on and no held-out loss is measured; {eval_hint}");
        } else if !skips.is_empty() {
            eprintln!(
                "  {}; no held-out loss is measured; {eval_hint}",
                skips.join("; ")
            );
        } else {
            eprintln!("  no held-out loss is measured; {eval_hint}");
        }
    } else if !skips.is_empty() {
        eprintln!("  {}", skips.join("; "));
    }
}

/// Error message when `write_merged` fails after the adapter is already saved.
fn merge_failure_message(adapter: &Path, hint_model: &Path, err: &dyn std::fmt::Display) -> String {
    format!(
        "the adapter {} is saved, but the merged model was not written: {err}; \
         `ferrotensor merge --model {} --lora {} --out DIR` merges it without \
         training again",
        adapter.display(),
        hint_model.display(),
        adapter.display()
    )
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
            head_bytes: ferrotensor_trainer::HEAD_CHUNK_MIN_BYTES,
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
                head_bytes: None,
                q4_head: None,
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
        // A head bound of the user's own reaches the estimate.
        let (args, user_set) = parse(&["--head-memory-mib", "64"]);
        let bound = pinned(&args, user_set).expect("pinned").head_bytes;
        assert_eq!(bound, Some(64 << 20));
        // 128 typed out is the user's bound too: without the flag a head of a
        // large vocabulary gets more.
        let (args, user_set) = parse(&["--head-memory-mib", "128"]);
        let bound = pinned(&args, user_set).expect("pinned").head_bytes;
        assert_eq!(bound, Some(128 << 20));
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
                used: model_card::RunUsed::default(),
            },
            outputs: Outputs {
                base_model: "org/name".to_string(),
                revision: Some("0123abcd".to_string()),
                data_sha256: "ab".to_string(),
                merged: Some("runs/a/merged".into()),
                not_merged: None,
                model_card: Some("runs/a/merged/README.md".into()),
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
                "base_model": "org/name",
                "revision": "0123abcd",
                "data_sha256": "ab",
                "merged": "runs/a/merged",
                "model_card": "runs/a/merged/README.md",
            })
        );
    }

    #[test]
    fn write_merged_refuses_foreign_file_added_during_training() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-write-merged-guard-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let merged = dir.join(MERGED_DIR);
        std::fs::create_dir_all(&merged).expect("create merged");
        std::fs::write(
            merged.join("README.md"),
            "---\ntags:\n- ferrotensor\n---\n# Old\n",
        )
        .expect("write card");
        let foreign = merged.join("added_during_training.txt");
        std::fs::write(&foreign, "keep me").expect("write foreign file");
        let adapter = dir.join("missing.safetensors");
        let data_path = dir.join("d.jsonl");
        std::fs::write(&data_path, "{}\n").expect("write data");
        let base = BaseModel::of_pack(&dir.join("m.pack"));
        let data = DataFile::read(&data_path).expect("read data");
        let used = model_card::RunUsed::default();
        let card = Card {
            base: &base,
            data: &data,
            held_out_data: None,
            used: &used,
            losses: LoggedLosses::default(),
            held_out_after: None,
            kept_step: None,
        };
        let mut stages = Stages::new(true);
        let err = write_merged(&mut stages, &dir, &adapter, &dir, &card)
            .expect_err("foreign file must stop write_merged before removal")
            .to_string();
        assert!(err.contains("added_during_training.txt"), "{err}");
        assert!(foreign.is_file(), "foreign file was deleted");
        assert!(merged.join("README.md").is_file(), "old merged was deleted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_merged_preserves_old_merged_when_merge_adapter_fails() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-write-merged-preserve-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let merged = dir.join(MERGED_DIR);
        std::fs::create_dir_all(&merged).expect("create merged");
        std::fs::write(
            merged.join("README.md"),
            "---\ntags:\n- ferrotensor\n---\n# Old\n",
        )
        .expect("write card");
        std::fs::write(merged.join("model.safetensors"), b"old-weights")
            .expect("write old weights");

        // A valid adapter file paired with a pre-quantized base dir so
        // `read_adapter` succeeds and `merge_adapter` fails.
        let base_dir = dir.join("base");
        std::fs::create_dir_all(&base_dir).expect("create base");
        std::fs::write(
            base_dir.join("config.json"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"gptq"}}"#,
        )
        .expect("write quantized config");

        let adapter = dir.join("lora_adapters.safetensors");
        let vals = [1.0f32, 2.0];
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 1], &bytes)
                .expect("view");
        let meta = std::collections::HashMap::from([
            ("format".to_string(), "ferrotensor-lora".to_string()),
            ("rank".to_string(), "1".to_string()),
            ("alpha".to_string(), "1".to_string()),
            ("target_modules".to_string(), "q_proj".to_string()),
        ]);
        let st = safetensors::tensor::serialize(
            std::collections::HashMap::from([(
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                view,
            )]),
            &Some(meta),
        )
        .expect("serialize adapter");
        std::fs::write(&adapter, st).expect("write adapter");

        let data_path = dir.join("d.jsonl");
        std::fs::write(&data_path, "{}\n").expect("write data");
        let base = BaseModel::of_pack(&dir.join("m.pack"));
        let data = DataFile::read(&data_path).expect("read data");
        let used = model_card::RunUsed::default();
        let card = Card {
            base: &base,
            data: &data,
            held_out_data: None,
            used: &used,
            losses: LoggedLosses::default(),
            held_out_after: None,
            kept_step: None,
        };
        let mut stages = Stages::new(true);
        let err = write_merged(&mut stages, &base_dir, &adapter, &dir, &card)
            .expect_err("quantized base must fail merge_adapter")
            .to_string();
        assert!(err.contains("quantization_config"), "{err}");
        assert_eq!(
            std::fs::read(merged.join("model.safetensors")).expect("old merged survived"),
            b"old-weights"
        );
        assert!(
            !dir.join(format!("{MERGED_DIR}.partial")).exists(),
            "partial folder must be cleaned up on failure"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn write_merged_keeps_whole_partial_when_replacing_old_merged_fails() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-write-merged-keep-partial-{}",
            std::process::id()
        ));
        let merged = dir.join(MERGED_DIR);
        if merged.exists() {
            let _ = std::fs::set_permissions(&merged, std::fs::Permissions::from_mode(0o755));
        }
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&merged).expect("create merged");
        std::fs::write(
            merged.join("README.md"),
            "---\ntags:\n- ferrotensor\n---\n# Old\n",
        )
        .expect("write card");
        std::fs::write(merged.join("model.safetensors"), b"old-weights")
            .expect("write old weights");

        let base_dir = dir.join("base");
        std::fs::create_dir_all(&base_dir).expect("create base");
        std::fs::write(base_dir.join("config.json"), r#"{"model_type":"llama"}"#)
            .expect("write config");
        let w_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 1.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let w_view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], &w_bytes)
                .expect("w view");
        let base_st = safetensors::tensor::serialize(
            std::collections::HashMap::from([("model.layers.0.self_attn.q_proj.weight", w_view)]),
            &None,
        )
        .expect("serialize base");
        std::fs::write(base_dir.join("model.safetensors"), base_st).expect("write base weights");

        let adapter = dir.join("lora_adapters.safetensors");
        let a_bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = [0.5f32, -0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let a_view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 1], &a_bytes)
                .expect("a view");
        let b_view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1, 2], &b_bytes)
                .expect("b view");
        let meta = std::collections::HashMap::from([
            ("format".to_string(), "ferrotensor-lora".to_string()),
            ("rank".to_string(), "1".to_string()),
            ("alpha".to_string(), "1".to_string()),
            ("target_modules".to_string(), "q_proj".to_string()),
        ]);
        let st = safetensors::tensor::serialize(
            std::collections::HashMap::from([
                ("model.layers.0.self_attn.q_proj.lora_A.weight", a_view),
                ("model.layers.0.self_attn.q_proj.lora_B.weight", b_view),
            ]),
            &Some(meta),
        )
        .expect("serialize adapter");
        std::fs::write(&adapter, st).expect("write adapter");

        let data_path = dir.join("d.jsonl");
        std::fs::write(&data_path, "{}\n").expect("write data");
        let base = BaseModel::of_dir(&base_dir).expect("base model");
        let data = DataFile::read(&data_path).expect("read data");
        let used = model_card::RunUsed::default();
        let card = Card {
            base: &base,
            data: &data,
            held_out_data: None,
            used: &used,
            losses: LoggedLosses::default(),
            held_out_after: None,
            kept_step: None,
        };

        // Read-only old `merged` lets `check_replaceable` and `merge_adapter`
        // finish `merged.partial`, then fails `remove_dir_all(&target)`.
        std::fs::set_permissions(&merged, std::fs::Permissions::from_mode(0o555))
            .expect("make merged read-only");
        let mut stages = Stages::new(true);
        let res = write_merged(&mut stages, &base_dir, &adapter, &dir, &card);
        std::fs::set_permissions(&merged, std::fs::Permissions::from_mode(0o755))
            .expect("restore merged permissions");

        let partial = dir.join(format!("{MERGED_DIR}.partial"));
        let err = res
            .expect_err("read-only old merged must fail replacement")
            .to_string();
        assert!(
            err.contains(&merged.display().to_string()),
            "error must name old merged folder: {err}"
        );
        assert!(
            err.contains(&partial.display().to_string()),
            "error must name kept partial folder: {err}"
        );
        assert!(
            partial.join("model.safetensors").is_file(),
            "whole merged.partial weights must be kept"
        );
        assert!(
            partial.join("README.md").is_file(),
            "whole merged.partial card must be kept"
        );
        assert_eq!(
            std::fs::read(merged.join("model.safetensors")).expect("old merged survived"),
            b"old-weights"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
