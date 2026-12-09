//! `--keep-best` and `--patience` of `train` and `finetune`: keep the adapter
//! of the step with the lowest held-out loss, and stop when that loss has not
//! improved for a number of evaluations.
//!
//! A small data set reaches its lowest held-out loss early and gets worse
//! with more steps, so the adapter of the last step is often not the best one.
//! The training loop in `main.rs` calls [`Tracker::observe`] after each
//! evaluation and saves a checkpoint when it returns true.

use crate::{unmet, Result};
use ferrotensor_trainer::checkpoint::KeepBestState;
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

    /// A tracker that goes on from the record a checkpoint holds: the best
    /// step and loss of the run so far and the evaluations since then.
    pub(crate) fn restore(patience: Option<usize>, saved: &KeepBestState) -> Self {
        let best = saved
            .best_step
            .zip(saved.best_eval_loss)
            .filter(|(_, loss)| loss.is_finite());
        Self {
            patience,
            best,
            since_best: saved.evals_since_best,
        }
    }

    /// The record a checkpoint written now holds.
    pub(crate) fn state(&self) -> KeepBestState {
        KeepBestState {
            best_step: self.best.map(|(step, _)| step),
            best_eval_loss: self.best.map(|(_, loss)| loss),
            evals_since_best: self.since_best,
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

/// The tracker for a run that resumes from the checkpoint whose state file is
/// `resume_state`, and the one stderr line that says what it starts from.
///
/// `saved` is the record in that state file. The best loss is trusted only
/// when the file at the adapter path, whose state file text is
/// `adapter_state_text`, holds the adapter of that best step: a run that
/// resumes into another folder has no adapter of the best step to keep.
pub(crate) fn tracker_after_resume(
    patience: Option<usize>,
    resume_state: &Path,
    saved: Option<&KeepBestState>,
    adapter_state: &Path,
    adapter_state_text: Option<&str>,
) -> (Tracker, String) {
    let Some(saved) = saved else {
        return (
            Tracker::new(patience),
            format!(
                "note: {} has no --keep-best record (an older build wrote it, or the run had no --keep-best), so the best loss starts empty and the first evaluation of this run counts as the best",
                resume_state.display()
            ),
        );
    };
    let Some(best_step) = saved.best_step else {
        return (
            Tracker::restore(patience, saved),
            format!(
                "resume: {} has no best step yet, so the first evaluation of this run counts as the best",
                resume_state.display()
            ),
        );
    };
    let in_place = resume_state == adapter_state;
    let holds = in_place || adapter_state_text.is_some_and(|text| adapter_holds(text, best_step));
    if !holds {
        return (
            Tracker::new(patience),
            format!(
                "note: {} does not hold the adapter of step {best_step}, the best step in {}, so the best loss starts empty and the first evaluation of this run counts as the best",
                adapter_state.display(),
                resume_state.display()
            ),
        );
    }
    let tracker = Tracker::restore(patience, saved);
    let loss = saved.best_eval_loss.unwrap_or(f32::NAN);
    (
        tracker,
        format!(
            "resume: best so far: step {best_step}, eval loss {loss:.4} (from {})",
            resume_state.display()
        ),
    )
}

/// Whether the state file text `text` of the adapter path says that the
/// adapter is the one of `best_step`: it was saved at that step as a new best.
fn adapter_holds(text: &str, best_step: usize) -> bool {
    let Ok(state) = serde_json::from_str::<serde_json::Value>(text) else {
        return false;
    };
    let step = serde_json::json!(best_step);
    state["keep_best"]["best_step"] == step && state["training_state"]["step"] == step
}

/// The text of the state file at `path`, or `None` when there is none.
///
/// # Errors
/// Any read error other than a missing file.
pub(crate) fn read_state_text(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("cannot read {}: {e}", path.display()).into()),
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

    fn record(step: usize, loss: f32, since: usize) -> KeepBestState {
        KeepBestState {
            best_step: Some(step),
            best_eval_loss: Some(loss),
            evals_since_best: since,
        }
    }

    /// The audit's example: the best is step 20 with loss 2.0, the run is
    /// stopped at step 40 after two evaluations without a gain, and step 50
    /// scores 2.5 after the resume.
    #[test]
    fn after_a_resume_a_worse_step_does_not_replace_the_best_of_the_run() {
        let saved = record(20, 2.0, 2);
        // The record goes through the state file as JSON.
        let saved: KeepBestState =
            serde_json::from_str(&serde_json::to_string(&saved).unwrap()).unwrap();
        let mut t = Tracker::restore(Some(3), &saved);
        assert_eq!(t.best(), Some((20, 2.0)));
        assert!(!t.observe(50, 2.5), "2.5 is worse than 2.0 of step 20");
        assert_eq!(t.best(), Some((20, 2.0)));
        assert_eq!(t.record(false).best_step, Some(20));
        assert_eq!(t.record(false).best_eval_loss, Some(2.0));
        assert!(
            t.should_stop(),
            "the two evaluations before count: 2 + 1 = 3"
        );
        // A step that beats the stored best still replaces it.
        let mut t = Tracker::restore(None, &saved);
        assert!(t.observe(50, 1.9));
        assert_eq!(t.best(), Some((50, 1.9)));
        assert_eq!(t.state(), record(50, 1.9, 0));
    }

    #[test]
    fn the_state_of_a_tracker_restores_the_same_tracker() {
        let mut t = Tracker::new(Some(4));
        t.observe(5, 3.0);
        t.observe(10, 2.5);
        t.observe(15, 2.6);
        assert_eq!(t.state(), record(10, 2.5, 1));
        assert_eq!(Tracker::restore(Some(4), &t.state()), t);
        let empty = Tracker::new(None).state();
        assert_eq!(empty.best_step, None);
        assert_eq!(Tracker::restore(None, &empty), Tracker::new(None));
    }

    #[test]
    fn a_resume_trusts_the_record_only_when_the_adapter_path_holds_the_best_step() {
        let last = Path::new("out/lora_adapters.last.safetensors.state.json");
        let adapter = Path::new("out/lora_adapters.safetensors.state.json");
        let saved = record(20, 2.0, 2);
        let holds = r#"{"training_state": {"step": 20}, "keep_best": {"best_step": 20, "best_eval_loss": 2.0, "evals_since_best": 0}}"#;

        let (t, line) = tracker_after_resume(Some(3), last, Some(&saved), adapter, Some(holds));
        assert_eq!(t.best(), Some((20, 2.0)));
        assert_eq!(t.state().evals_since_best, 2);
        assert!(
            line.contains("best so far: step 20, eval loss 2.0000"),
            "{line}"
        );

        // Resuming from the adapter file itself needs no second look.
        let (t, _) = tracker_after_resume(None, adapter, Some(&saved), adapter, None);
        assert_eq!(t.best(), Some((20, 2.0)));

        // No record in the state file: empty, and the line says so.
        let (t, line) = tracker_after_resume(None, last, None, adapter, Some(holds));
        assert_eq!(t.best(), None);
        assert!(line.contains("has no --keep-best record"), "{line}");

        // Another folder: no adapter file, or the adapter of another step.
        let other = r#"{"training_state": {"step": 32}, "keep_best": {"best_step": 32, "best_eval_loss": 1.9, "evals_since_best": 0}}"#;
        for text in [None, Some(other), Some("not json"), Some("{}")] {
            let (t, line) = tracker_after_resume(None, last, Some(&saved), adapter, text);
            assert_eq!(t.best(), None, "{text:?}");
            assert!(
                line.contains("does not hold the adapter of step 20"),
                "{line}"
            );
        }

        // A record with no best yet is restored as it is.
        let none = KeepBestState {
            best_step: None,
            best_eval_loss: None,
            evals_since_best: 1,
        };
        let (t, line) = tracker_after_resume(Some(2), last, Some(&none), adapter, None);
        assert_eq!(t.best(), None);
        assert_eq!(t.state().evals_since_best, 1);
        assert!(line.contains("has no best step yet"), "{line}");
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
