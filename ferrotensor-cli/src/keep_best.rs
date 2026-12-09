//! `--keep-best` and `--patience` of `train` and `finetune`: keep the adapter
//! of the step with the lowest held-out loss, and stop when that loss has not
//! improved for a number of evaluations.
//!
//! A small data set reaches its lowest held-out loss early and gets worse
//! with more steps, so the adapter of the last step is often not the best one.
//! The training loop in `main.rs` calls [`Tracker::observe`] after each
//! evaluation and saves a checkpoint when it returns true.

use crate::{unmet, Result};
use std::path::{Path, PathBuf};

/// Follows the held-out losses of one run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Tracker {
    patience: Option<usize>,
    best: Option<(usize, f32)>,
    since_best: usize,
}

impl Tracker {
    /// A tracker that stops after `patience` evaluations in a row without a
    /// new best, or never when `patience` is `None`.
    pub(crate) fn new(patience: Option<usize>) -> Self {
        Self {
            patience,
            best: None,
            since_best: 0,
        }
    }

    /// Records the held-out `loss` measured after `step` and returns whether
    /// it is a new best: strictly lower than every earlier one. A loss that
    /// is not finite is never the best.
    pub(crate) fn observe(&mut self, step: usize, loss: f32) -> bool {
        let improved = loss.is_finite() && self.best.is_none_or(|(_, best)| loss < best);
        if improved {
            self.best = Some((step, loss));
            self.since_best = 0;
        } else {
            self.since_best += 1;
        }
        improved
    }

    /// Whether `--patience` evaluations in a row did not improve on the best.
    pub(crate) fn should_stop(&self) -> bool {
        self.patience.is_some_and(|k| self.since_best >= k)
    }

    /// The step and the loss of the best evaluation so far.
    pub(crate) fn best(&self) -> Option<(usize, f32)> {
        self.best
    }

    /// The summary keys of a run that ended with `stopped_early`.
    pub(crate) fn record(&self, stopped_early: bool) -> Record {
        Record {
            best_step: self.best.map(|(step, _)| step),
            best_eval_loss: self.best.map(|(_, loss)| loss),
            stopped_early,
        }
    }
}

/// The keys `train --json` and `finetune --json` add with `--keep-best`.
#[derive(serde::Serialize, Debug, Clone, PartialEq)]
pub(crate) struct Record {
    /// The step whose adapter is the output; null when no evaluation gave a
    /// finite loss, in which case the adapter of the last step is saved.
    pub(crate) best_step: Option<usize>,
    /// The held-out loss of that step.
    pub(crate) best_eval_loss: Option<f32>,
    /// True when `--patience` ended the run before the last step.
    pub(crate) stopped_early: bool,
}

/// Checks `--keep-best` and `--patience` against the rest of the run.
///
/// # Errors
/// An unmet request (exit code 2) when `--patience` comes without
/// `--keep-best` or is zero, or `--keep-best` comes without `--eval-data`,
/// without `--eval-every` above zero, or with more than one rank.
pub(crate) fn validate(
    keep_best: bool,
    patience: Option<usize>,
    has_eval_data: bool,
    eval_every: usize,
    world_size: usize,
) -> Result<()> {
    if patience.is_some() && !keep_best {
        return Err(unmet(
            "--patience works only with --keep-best: add --keep-best, or drop --patience",
        ));
    }
    if patience == Some(0) {
        return Err(unmet(
            "--patience must be at least 1: it counts the evaluations in a row without a new best",
        ));
    }
    if !keep_best {
        return Ok(());
    }
    if !has_eval_data {
        return Err(unmet(
            "--keep-best needs --eval-data: it keeps the adapter of the step with the lowest held-out loss",
        ));
    }
    if eval_every == 0 {
        return Err(unmet(
            "--keep-best needs --eval-every N with N above 0: without it the held-out loss is measured only before the first step and after the last",
        ));
    }
    if world_size > 1 {
        return Err(unmet(
            "--keep-best does not support --world-size above 1 yet: every rank would have to stop on the same step",
        ));
    }
    Ok(())
}

/// The second checkpoint of a `--keep-best` run, for `--save-every` and
/// Ctrl-C: `lora_adapters.safetensors` becomes `lora_adapters.last.safetensors`.
/// The adapter path itself always holds the best step.
pub(crate) fn last_path_for(adapter: &Path) -> PathBuf {
    let stem = adapter
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or("lora_adapters");
    let name = match adapter.extension().and_then(|e| e.to_str()) {
        Some(ext) => format!("{stem}.last.{ext}"),
        None => format!("{stem}.last"),
    };
    adapter.with_file_name(name)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::Exit;

    #[test]
    fn the_best_is_the_lowest_loss_and_a_tie_does_not_replace_it() {
        let mut t = Tracker::new(None);
        let seen = [
            (5, 3.0),
            (10, 2.5),
            (15, 2.6),
            (20, 2.4),
            (25, 2.4),
            (30, 2.7),
        ];
        let improved: Vec<bool> = seen.iter().map(|&(s, l)| t.observe(s, l)).collect();
        assert_eq!(improved, [true, true, false, true, false, false]);
        assert_eq!(t.best(), Some((20, 2.4)));
        assert!(!t.should_stop(), "no patience, never stops");
    }

    #[test]
    fn patience_counts_evaluations_in_a_row_and_a_new_best_resets_it() {
        let mut t = Tracker::new(Some(2));
        assert!(t.observe(5, 3.0));
        assert!(t.observe(10, 2.5));
        assert!(!t.observe(15, 2.6));
        assert!(!t.should_stop(), "one evaluation without a best");
        assert!(t.observe(20, 2.4));
        assert!(!t.observe(25, 2.5));
        assert!(!t.should_stop());
        assert!(!t.observe(30, 2.7));
        assert!(t.should_stop(), "two in a row since step 20");
        assert_eq!(t.record(true).best_step, Some(20));
    }

    #[test]
    fn a_loss_that_is_not_finite_is_never_the_best() {
        let mut t = Tracker::new(Some(1));
        assert!(!t.observe(5, f32::NAN));
        assert_eq!(t.best(), None);
        assert!(t.should_stop());
        assert!(t.observe(10, 3.0));
        assert!(!t.observe(15, f32::INFINITY));
        assert_eq!(t.best(), Some((10, 3.0)));
        assert_eq!(
            serde_json::to_value(Tracker::new(None).record(false)).unwrap(),
            serde_json::json!({
                "best_step": null, "best_eval_loss": null, "stopped_early": false
            })
        );
    }

    #[test]
    fn the_record_has_the_three_keys() {
        let mut t = Tracker::new(Some(4));
        t.observe(40, 2.25);
        assert_eq!(
            serde_json::to_value(t.record(true)).unwrap(),
            serde_json::json!({
                "best_step": 40, "best_eval_loss": 2.25, "stopped_early": true
            })
        );
    }

    #[test]
    fn flag_errors_are_unmet_requests_that_name_the_missing_flag() {
        let cases = [
            (
                validate(false, Some(3), true, 5, 1),
                "--patience works only with --keep-best",
            ),
            (
                validate(true, Some(0), true, 5, 1),
                "--patience must be at least 1",
            ),
            (
                validate(true, None, false, 5, 1),
                "--keep-best needs --eval-data",
            ),
            (
                validate(true, None, true, 0, 1),
                "--keep-best needs --eval-every N",
            ),
            (validate(true, None, true, 5, 2), "--world-size above 1"),
        ];
        for (result, expected) in cases {
            let error = result.unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
            assert_eq!(Exit::for_error(error.as_ref()), Exit::Unmet, "{error}");
        }
        assert!(validate(false, None, false, 0, 1).is_ok());
        assert!(validate(true, None, true, 5, 1).is_ok());
        assert!(validate(true, Some(4), true, 5, 1).is_ok());
    }

    #[test]
    fn the_last_checkpoint_sits_next_to_the_adapter() {
        assert_eq!(
            last_path_for(Path::new("out/run/lora_adapters.safetensors")),
            Path::new("out/run/lora_adapters.last.safetensors")
        );
        assert_eq!(last_path_for(Path::new("mine")), Path::new("mine.last"));
    }
}
