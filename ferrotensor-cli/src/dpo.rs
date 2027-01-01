//! `--task dpo` for `train`, `finetune` and `eval`: reading a preference
//! file, the pairs of one epoch, and the reward means that are logged.

use crate::{
    adapter_metadata, build_model, loaded_line, restore_adapter, unmet, DataArgs, EvalArgs,
    EvalSummary, Loaded, Result,
};
use ferrotensor_graph::family::FamilySpec;
use ferrotensor_loader::{Lfm2Config, Tokenizer};
use ferrotensor_trainer::data::{
    build_preference_pairs_sets, read_preference_records, shuffled_indices, PreferenceRecord,
    TemplatePolicy,
};
use ferrotensor_trainer::default_head_memory_limit;
use ferrotensor_trainer::dpo::{eval_dpo_within, MAX_PAIRS_PER_PASS};
use ferrotensor_trainer::{Batch, DpoMeans, DpoStats, PreferencePair, StepStats};
use std::time::Instant;

/// One micro-batch of a training epoch: text examples for SFT and
/// pretraining, preference pairs for DPO.
pub enum Micro {
    /// A batch of padded text examples.
    Text(Box<Batch>),
    /// Preference pairs, as many as `--batch-size`.
    Pairs(Vec<PreferencePair>),
}

/// The DPO keys of a JSON summary: the means over the last logged window
/// of a run, or over the whole file for `eval`.
#[derive(serde::Serialize, Debug, Clone, Copy, PartialEq)]
pub struct DpoRecord {
    /// Mean `beta * log-ratio` of the chosen responses.
    pub rewards_chosen: f64,
    /// Mean `beta * log-ratio` of the rejected responses.
    pub rewards_rejected: f64,
    /// Fraction of pairs whose chosen reward is above the rejected reward.
    pub reward_accuracy: f64,
    /// The `--dpo-beta` of the run.
    pub dpo_beta: f32,
}

impl DpoRecord {
    /// The record of `means` for a run at temperature `beta`.
    pub fn new(means: &DpoMeans, beta: f32) -> Self {
        Self {
            rewards_chosen: means.rewards_chosen,
            rewards_rejected: means.rewards_rejected,
            reward_accuracy: means.reward_accuracy,
            dpo_beta: beta,
        }
    }
}

/// The means of the pairs seen since they were last taken.
#[derive(Default)]
pub struct Window(Vec<DpoStats>);

impl Window {
    /// Adds one pair.
    pub fn push(&mut self, stats: DpoStats) {
        self.0.push(stats);
    }

    /// The pairs pushed since the last [`take`](Self::take).
    pub fn pairs(&self) -> &[DpoStats] {
        &self.0
    }

    /// The means over the pairs pushed since the last call, or `None` when
    /// there are none. Empties the window.
    pub fn take(&mut self) -> Option<DpoMeans> {
        let means = DpoMeans::of(&self.0);
        self.0.clear();
        means
    }
}

/// Adds the reward means to a `metrics.jsonl` row.
pub fn add_metrics(row: &mut serde_json::Value, means: &DpoMeans, beta: f32) {
    row["rewards_chosen"] = serde_json::json!(means.rewards_chosen);
    row["rewards_rejected"] = serde_json::json!(means.rewards_rejected);
    row["reward_accuracy"] = serde_json::json!(means.reward_accuracy);
    row["dpo_beta"] = serde_json::json!(beta);
}

/// A pair's stats in the shape the training loop logs: the loss of the
/// pair, and the tokens of both responses.
pub fn step_stats(stats: &DpoStats) -> StepStats {
    StepStats {
        loss: stats.loss,
        tokens: stats.tokens,
        optimizer_step: stats.optimizer_step,
        grad_norm: stats.grad_norm,
        lr: stats.lr,
    }
}

/// Refuses what `--task dpo` does not support yet.
///
/// # Errors
///
/// When the weights do not train as LoRA, or `--world-size` is above 1.
pub fn check_train(lora_on: bool, world_size: usize) -> Result<()> {
    if !lora_on {
        return Err(unmet(
            "--task dpo trains LoRA adapters: use --train-modules lora \
             (DPO of full weights is not supported yet)",
        ));
    }
    if world_size > 1 {
        return Err(unmet("--task dpo does not support --world-size > 1 yet"));
    }
    Ok(())
}

/// The records of the preference file named by `args`, before any model
/// loads, so a bad file fails without a GPU.
///
/// # Errors
///
/// When `--dpo-beta` is not a positive number, the file is missing, is not
/// `.json` or `.jsonl`, has a line without `prompt`, `chosen` or `rejected`,
/// or holds no record.
pub fn read_records(args: &DataArgs) -> Result<Vec<PreferenceRecord>> {
    if !(args.dpo_beta.is_finite() && args.dpo_beta > 0.0) {
        return Err(unmet("--dpo-beta must be a positive number"));
    }
    let path = &args.data;
    if !path.is_file() {
        return Err(unmet(format!(
            "dataset file {} does not exist",
            path.display()
        )));
    }
    if args.seq_len < 2 {
        return Err(unmet("--seq-len must be at least 2"));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if matches!(ext.as_str(), "txt" | "bin") {
        return Err(unmet(
            "DPO expects .json/.jsonl with {\"prompt\", \"chosen\", \"rejected\"}",
        ));
    }
    let mut records = read_preference_records(path).map_err(unmet)?;
    if let Some(n) = args.max_samples {
        records.truncate(n);
    }
    if records.is_empty() {
        return Err(unmet(format!(
            "{} holds no preference pairs",
            path.display()
        )));
    }
    Ok(records)
}

pub type PreferencePairRun = (
    Vec<PreferencePair>,
    Option<Vec<PreferencePair>>,
    bool,
    Option<String>,
);

/// Tokenizes train (and optional eval) preference `records` with one shared run-wide
/// chat template decision, returning `(train_pairs, eval_pairs, used_shipped, warning)`.
///
/// # Errors
/// When `--seq-len` is past the model's positions, a record fails, or either set keeps no pairs.
pub fn build_pairs(
    train: (&[PreferenceRecord], &DataArgs),
    eval: Option<(&[PreferenceRecord], &DataArgs)>,
    tokenizer: &Tokenizer,
    config: &Lfm2Config,
    family: &FamilySpec,
    policy: TemplatePolicy,
) -> Result<PreferencePairRun> {
    let (records, args) = train;
    family
        .check_positions(config, args.seq_len, "--seq-len")
        .map_err(|e| unmet(e.to_string()))?;
    let train_lbl = format!("{}: record", args.data.display());
    let eval_lbl = eval.map(|(_, ea)| format!("{}: record", ea.data.display()));
    let mut sets: Vec<(&str, &[PreferenceRecord])> = vec![(&train_lbl, records)];
    if let (Some((er, _)), Some(el)) = (eval, eval_lbl.as_deref()) {
        sets.push((el, er));
    }
    let (mut built, shipped, warning) = build_preference_pairs_sets(
        &sets,
        tokenizer,
        !args.no_chat_template,
        policy,
        args.seq_len,
    )
    .map_err(unmet)?;
    let check = |pairs: Vec<PreferencePair>, a: &DataArgs| -> Result<Vec<PreferencePair>> {
        if pairs.is_empty() {
            return Err(unmet(format!(
                "{} produced no usable pairs (every response is cut off by --seq-len {})",
                a.data.display(),
                a.seq_len
            )));
        }
        Ok(pairs)
    };
    let pairs = check(built.remove(0), args)?;
    let eval_pairs = eval.map(|(_, ea)| check(built.remove(0), ea)).transpose()?;
    Ok((pairs, eval_pairs, shipped, warning))
}

/// The pairs of one epoch in shuffled order, `batch_size` at a time.
pub fn epoch_batches(
    pairs: &[PreferencePair],
    batch_size: usize,
    seed: u64,
    epoch: u64,
) -> impl Iterator<Item = Vec<PreferencePair>> + '_ {
    let order = shuffled_indices(pairs.len(), seed, epoch);
    let batch_size = batch_size.max(1);
    (0..order.len().div_ceil(batch_size)).map(move |b| {
        let end = ((b + 1) * batch_size).min(order.len());
        order[b * batch_size..end]
            .iter()
            .map(|&i| pairs[i].clone())
            .collect()
    })
}

/// The DPO means of (at most `limit` of) held-out `pairs` under `model`.
///
/// # Errors
///
/// When a pair has no response token to score or a readback fails.
pub fn eval_means(
    base: &Loaded,
    model: &ferrotensor_graph::lfm::Lfm2Model,
    pairs: &[PreferencePair],
    beta: f32,
    limit: usize,
) -> Result<(DpoMeans, usize)> {
    let pairs = &pairs[..limit.min(pairs.len())];
    let stats = eval_dpo_within(
        model,
        &base.engine,
        pairs,
        beta,
        0,
        MAX_PAIRS_PER_PASS,
        base.head_memory
            .unwrap_or_else(|| default_head_memory_limit(model.lm_head.out_features())),
    )?;
    let tokens = stats.iter().map(|s| s.tokens).sum();
    let means = DpoMeans::of(&stats).ok_or_else(|| unmet("no preference pairs to evaluate"))?;
    Ok((means, tokens))
}

/// `ferrotensor eval --task dpo`: the DPO loss, rewards and reward accuracy
/// of a held-out file under the model with `--lora`, against the base model.
///
/// # Errors
///
/// When the pairs or the adapter do not load, or a readback fails.
pub fn eval(args: &EvalArgs, base: &Loaded, records: &[PreferenceRecord]) -> Result<()> {
    let beta = args.data.dpo_beta;
    let (pairs, _, _, warning) = build_pairs(
        (records, &args.data),
        None,
        &base.tokenizer,
        &base.config,
        &base.family,
        TemplatePolicy::Auto,
    )?;
    if let Some(w) = warning {
        eprintln!("{w}");
    }
    let meta = args.lora.as_deref().map(adapter_metadata).transpose()?;
    let model = build_model(base, meta.as_ref(), false)?;
    if let Some(path) = &args.lora {
        let n = restore_adapter(base, &model, path)?;
        eprintln!("{}", loaded_line(path, n, meta.as_ref()));
    }
    let t = Instant::now();
    let (means, tokens) = eval_means(base, &model, &pairs, beta, usize::MAX)?;
    let summary = EvalSummary {
        examples: pairs.len(),
        tokens,
        loss: means.loss as f32,
        perplexity: None,
        seconds: t.elapsed().as_secs_f32(),
        f16_overflows: None,
        dpo: Some(DpoRecord::new(&means, beta)),
    };
    if args.json {
        return crate::print_json(&summary);
    }
    println!(
        "eval: {} pairs, {tokens} tokens, dpo loss {:.4}, rewards chosen {:+.4} rejected {:+.4}, \
         reward accuracy {:.3} ({:.1}s)",
        summary.examples,
        means.loss,
        means.rewards_chosen,
        means.rewards_rejected,
        means.reward_accuracy,
        summary.seconds
    );
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::Task;
    use std::path::PathBuf;

    fn stats(loss: f32, chosen: f32, rejected: f32) -> DpoStats {
        DpoStats {
            loss,
            chosen_reward: chosen,
            rejected_reward: rejected,
            margin: chosen - rejected,
            tokens: 4,
            optimizer_step: false,
            grad_norm: None,
            lr: None,
        }
    }

    fn pair(token: u32) -> PreferencePair {
        PreferencePair::from_tokens(&[1, 2], &[token, 3], &[token + 1, 4], 16).expect("a pair")
    }

    fn data_args(path: &str, beta: f32) -> DataArgs {
        DataArgs {
            data: PathBuf::from(path),
            task: Task::Dpo,
            seq_len: 64,
            max_samples: None,
            no_chat_template: false,
            loss_mask: None,
            dpo_beta: beta,
        }
    }

    #[test]
    fn window_means_cover_the_pairs_since_the_last_take() {
        let mut window = Window::default();
        assert!(window.take().is_none());
        window.push(stats(0.5, 1.0, 0.0));
        window.push(stats(1.0, -1.0, 0.5));
        let means = window.take().expect("two pairs");
        assert_eq!(means.pairs, 2);
        assert!((means.loss - 0.75).abs() < 1e-12);
        assert!((means.rewards_chosen - 0.0).abs() < 1e-12);
        assert!((means.rewards_rejected - 0.25).abs() < 1e-12);
        assert!((means.reward_accuracy - 0.5).abs() < 1e-12);
        assert!(window.take().is_none());
    }

    #[test]
    fn the_record_and_the_metrics_row_carry_the_four_keys() {
        let mut window = Window::default();
        window.push(stats(0.5, 1.0, 0.0));
        let means = window.take().expect("one pair");
        let record = serde_json::to_value(DpoRecord::new(&means, 0.5)).expect("serialize");
        assert_eq!(
            record,
            serde_json::json!({
                "rewards_chosen": 1.0, "rewards_rejected": 0.0,
                "reward_accuracy": 1.0, "dpo_beta": 0.5,
            })
        );
        let mut row = serde_json::json!({"step": 3});
        add_metrics(&mut row, &means, 0.5);
        assert_eq!(row["step"], 3);
        assert_eq!(row["rewards_chosen"], 1.0);
        assert_eq!(row["reward_accuracy"], 1.0);
        assert_eq!(row["dpo_beta"], 0.5);
    }

    #[test]
    fn an_epoch_holds_every_pair_once_in_batches() {
        let pairs: Vec<PreferencePair> = (10..17).map(pair).collect();
        let batches: Vec<Vec<PreferencePair>> = epoch_batches(&pairs, 3, 7, 0).collect();
        assert_eq!(
            batches.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![3, 3, 1]
        );
        let mut seen: Vec<u32> = batches
            .iter()
            .flatten()
            .map(|p| p.chosen.input_ids[2])
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (10..17).collect::<Vec<u32>>());
        let again: Vec<u32> = epoch_batches(&pairs, 3, 7, 0)
            .flatten()
            .map(|p| p.chosen.input_ids[2])
            .collect();
        let first: Vec<u32> = batches
            .iter()
            .flatten()
            .map(|p| p.chosen.input_ids[2])
            .collect();
        assert_eq!(again, first, "the same seed and epoch give the same order");
    }

    #[test]
    fn step_stats_keep_the_loss_and_the_optimizer_fields() {
        let mut s = stats(0.7, 0.1, 0.2);
        s.optimizer_step = true;
        s.grad_norm = Some(2.0);
        s.lr = Some(1e-4);
        let step = step_stats(&s);
        assert_eq!(
            (step.loss, step.tokens, step.optimizer_step),
            (0.7, 4, true)
        );
        assert_eq!((step.grad_norm, step.lr), (Some(2.0), Some(1e-4)));
    }

    #[test]
    fn dpo_needs_lora_and_one_process() {
        assert!(check_train(true, 1).is_ok());
        let full = check_train(false, 1).expect_err("full weights");
        assert!(full.to_string().contains("--train-modules lora"), "{full}");
        let many = check_train(true, 2).expect_err("two ranks");
        assert!(many.to_string().contains("--world-size"), "{many}");
    }

    #[test]
    fn a_bad_beta_or_a_missing_file_is_refused() {
        for beta in [0.0, -0.1, f32::NAN, f32::INFINITY] {
            let e = read_records(&data_args("missing.jsonl", beta)).expect_err("beta");
            assert!(e.to_string().contains("--dpo-beta"), "{e}");
        }
        let e = read_records(&data_args("missing.jsonl", 0.1)).expect_err("file");
        assert!(e.to_string().contains("does not exist"), "{e}");
    }
}
