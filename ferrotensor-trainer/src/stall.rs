//! Detects a run that can no longer train: every optimizer step is skipped,
//! or the loss is never finite.

use crate::TrainError;

/// Consecutive skipped optimizer steps, or consecutive steps with a
/// non-finite loss, after which training stops.
///
/// A dynamic loss scale starts at 2^16, can grow to 2^24 and is clamped at 1,
/// so it needs at most 24 halvings to reach 1. A healthy run of several
/// processes skips a few steps in a row before the halved scale fits; one
/// process runs such a step again instead.
/// 32 is above the 24 halvings, so the scale has tried every value before the
/// stop, and no healthy run reaches it.
pub const DEFAULT_STALL_LIMIT: u32 = 32;

/// What a [`StallGuard`] has counted, as a checkpoint keeps it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StallCounts {
    /// Optimizer steps skipped in a row.
    pub skipped_in_a_row: u32,
    /// Optimizer steps with a non-finite loss in a row.
    pub bad_loss_in_a_row: u32,
    /// Optimizer steps skipped.
    pub skipped: u64,
    /// Optimizer steps taken and skipped.
    pub windows: u64,
}

/// Counts skipped optimizer steps and non-finite losses.
#[derive(Clone, Debug)]
pub struct StallGuard {
    limit: u32,
    skipped_in_a_row: u32,
    bad_loss_in_a_row: u32,
    skipped: u64,
    windows: u64,
}

impl Default for StallGuard {
    fn default() -> Self {
        Self::new(DEFAULT_STALL_LIMIT)
    }
}

impl StallGuard {
    /// A guard that stops after `limit` in a row; 0 turns the stop off.
    pub fn new(limit: u32) -> Self {
        Self {
            limit,
            skipped_in_a_row: 0,
            bad_loss_in_a_row: 0,
            skipped: 0,
            windows: 0,
        }
    }

    /// Records one accumulation window: whether its optimizer step was
    /// skipped and whether its loss was non-finite. Returns the error that
    /// stops the run when either streak reaches the limit.
    ///
    /// # Errors
    /// A [`TrainError`] that names the cause and what to change.
    pub fn record(&mut self, skipped: bool, loss_not_finite: bool) -> Result<(), TrainError> {
        self.windows += 1;
        self.skipped += u64::from(skipped);
        self.skipped_in_a_row = if skipped {
            self.skipped_in_a_row + 1
        } else {
            0
        };
        self.bad_loss_in_a_row = if loss_not_finite {
            self.bad_loss_in_a_row + 1
        } else {
            0
        };
        if self.limit == 0 {
            return Ok(());
        }
        let advice =
            "Lower the learning rate, clip the gradient norm, or check the data for huge values.";
        if self.bad_loss_in_a_row >= self.limit {
            return Err(TrainError(format!(
                "training stopped: the loss was not finite (NaN or infinity) in {} optimizer steps in a row, \
                 so the model has not learned. {advice}",
                self.bad_loss_in_a_row
            )));
        }
        if self.skipped_in_a_row >= self.limit {
            return Err(TrainError(format!(
                "training stopped: {} optimizer steps in a row were skipped because the gradients were not \
                 finite, so no weight changed. {advice}",
                self.skipped_in_a_row
            )));
        }
        Ok(())
    }

    pub(crate) fn counts(&self) -> StallCounts {
        StallCounts {
            skipped_in_a_row: self.skipped_in_a_row,
            bad_loss_in_a_row: self.bad_loss_in_a_row,
            skipped: self.skipped,
            windows: self.windows,
        }
    }

    /// Continues the counts of a resumed run; the limit stays this guard's.
    pub(crate) fn restore(&mut self, counts: StallCounts) {
        self.skipped_in_a_row = counts.skipped_in_a_row;
        self.bad_loss_in_a_row = counts.bad_loss_in_a_row;
        self.skipped = counts.skipped;
        self.windows = counts.windows;
    }

    /// Windows whose optimizer step was skipped.
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Windows recorded: the optimizer steps taken and skipped.
    pub fn windows(&self) -> u64 {
        self.windows
    }

    /// The warning for a run that finished with more than half of its
    /// optimizer steps skipped, if this was one.
    pub fn warning(&self) -> Option<String> {
        (self.skipped * 2 > self.windows).then(|| {
            format!(
                "warning: {} of {} optimizer steps were skipped because the gradients were not finite; \
                 the adapter has learned less than the step count suggests",
                self.skipped, self.windows
            )
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_streak_of_skips_stops_the_run_at_the_limit() {
        let mut guard = StallGuard::new(3);
        assert!(guard.record(true, false).is_ok());
        assert!(guard.record(true, false).is_ok());
        let error = guard.record(true, false).unwrap_err().0;
        assert!(
            error.contains("3 optimizer steps in a row were skipped"),
            "{error}"
        );
        assert!(error.contains("Lower the learning rate"), "{error}");
    }

    #[test]
    fn a_step_that_runs_resets_the_skip_streak() {
        let mut guard = StallGuard::new(3);
        for _ in 0..10 {
            assert!(guard.record(true, false).is_ok());
            assert!(guard.record(true, false).is_ok());
            assert!(guard.record(false, false).is_ok());
        }
        assert_eq!((guard.skipped(), guard.windows()), (20, 30));
    }

    #[test]
    fn a_streak_of_non_finite_losses_stops_the_run_even_when_steps_run() {
        let mut guard = StallGuard::new(2);
        assert!(guard.record(false, true).is_ok());
        let error = guard.record(false, true).unwrap_err().0;
        assert!(error.contains("loss was not finite"), "{error}");
        assert!(error.contains("2 optimizer steps in a row"), "{error}");
    }

    #[test]
    fn a_finite_loss_resets_the_loss_streak() {
        let mut guard = StallGuard::new(2);
        for _ in 0..5 {
            assert!(guard.record(false, true).is_ok());
            assert!(guard.record(false, false).is_ok());
        }
    }

    #[test]
    fn the_loss_message_comes_first_when_both_streaks_reach_the_limit() {
        let mut guard = StallGuard::new(1);
        let error = guard.record(true, true).unwrap_err().0;
        assert!(error.contains("loss was not finite"), "{error}");
    }

    #[test]
    fn a_limit_of_zero_never_stops() {
        let mut guard = StallGuard::new(0);
        for _ in 0..1000 {
            assert!(guard.record(true, true).is_ok());
        }
    }

    #[test]
    fn the_default_limit_is_above_the_halvings_from_the_largest_loss_scale() {
        // The scaler clamps its scale between 1 and 2^24 (see `scaler.rs`).
        let halvings_to_one = 24;
        assert!(DEFAULT_STALL_LIMIT > halvings_to_one);
    }

    #[test]
    fn the_warning_needs_more_than_half_of_the_steps_skipped() {
        let mut guard = StallGuard::new(100);
        for skipped in [true, false] {
            guard.record(skipped, false).unwrap();
        }
        assert_eq!(guard.warning(), None);
        guard.record(true, false).unwrap();
        let warning = guard.warning().unwrap();
        assert!(
            warning.contains("2 of 3 optimizer steps were skipped"),
            "{warning}"
        );
    }
}
