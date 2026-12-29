//! `--hold-out ROWS`: rows of the training file that are measured and not
//! trained on.
//!
//! It is a flag and not a default because `--data` means every row of the file:
//! a run without it trains on what it always did, and a small file loses no row
//! in silence.

use crate::{unmet, Result, Task};
use ferrotensor_trainer::{Dataset as _, TextDataset};
use std::num::NonZeroUsize;

/// Checks that the task has rows to hold out.
///
/// # Errors
///
/// Exit code 2 for a task other than supervised fine-tuning: the pieces of a
/// text are cut out of one stream, and preference pairs are read elsewhere.
pub(crate) fn validate(rows: Option<NonZeroUsize>, task: Task) -> Result<()> {
    if rows.is_some() && task != Task::Sft {
        return Err(unmet(format!(
            "--hold-out takes rows of prompt and response; with --task {} give a file with \
             --eval-data",
            task.as_str()
        )));
    }
    Ok(())
}

/// Checks that `rows` can be held out of `examples` and some are left to train.
///
/// # Errors
///
/// Exit code 2 when none would be left.
pub(crate) fn check_enough(examples: usize, rows: NonZeroUsize) -> Result<()> {
    if rows.get() < examples {
        return Ok(());
    }
    Err(unmet(format!(
        "--hold-out {rows} leaves nothing to train on: --data has {examples} usable rows"
    )))
}

/// Splits `data` into the rows to train on and the `rows` to measure, each in
/// the order of the file. The held-out rows lie evenly over the file, so a file
/// sorted by topic gives some of every topic, and they do not depend on the
/// seed, so runs with different seeds are measured on the same rows.
///
/// # Errors
///
/// As [`check_enough`].
pub(crate) fn split(data: &TextDataset, rows: NonZeroUsize) -> Result<(TextDataset, TextDataset)> {
    check_enough(data.len(), rows)?;
    let (rest, held_out) = indices(data.len(), rows.get());
    Ok((data.select(&rest), data.select(&held_out)))
}

/// The indices below `examples` that are not held out, and those that are: the
/// middle of each of `rows` equal stretches.
fn indices(examples: usize, rows: usize) -> (Vec<usize>, Vec<usize>) {
    let held_out: Vec<usize> = (0..rows)
        .map(|i| (2 * i + 1) * examples / (2 * rows))
        .collect();
    let rest = (0..examples)
        .filter(|i| held_out.binary_search(i).is_err())
        .collect();
    (rest, held_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_out_rows_are_spread_over_the_file_and_trained_on_never() {
        assert_eq!(indices(10, 2), (vec![0, 1, 3, 4, 5, 6, 8, 9], vec![2, 7]));
        assert_eq!(indices(3, 1), (vec![0, 2], vec![1]));
        assert_eq!(indices(4, 3), (vec![1], vec![0, 2, 3]));
        for examples in 2..60 {
            for rows in 1..examples {
                let (rest, held_out) = indices(examples, rows);
                assert_eq!(held_out.len(), rows, "{rows} of {examples}");
                let mut all = [rest, held_out].concat();
                all.sort_unstable();
                assert_eq!(all, (0..examples).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn a_split_that_leaves_nothing_to_train_is_refused() {
        let two = NonZeroUsize::MIN.saturating_add(1);
        assert!(check_enough(3, two).is_ok());
        assert_eq!(
            check_enough(2, two).err().map(|e| e.to_string()).as_deref(),
            Some("--hold-out 2 leaves nothing to train on: --data has 2 usable rows")
        );
        assert!(validate(Some(two), Task::Pretrain).is_err());
        assert!(validate(None, Task::Pretrain).is_ok());
    }
}
