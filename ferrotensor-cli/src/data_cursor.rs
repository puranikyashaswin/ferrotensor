//! Where a resumed run goes on in its data.
//!
//! The data is read in accumulation windows and each window ends in one
//! optimizer step. A step whose gradient is not finite is skipped, and its
//! window is read all the same, so the step counter does not say how far a run
//! has read. The state file of a checkpoint therefore also counts the windows
//! read.

use std::path::Path;

use ferrotensor_trainer::data::Batch;

use crate::dpo::Micro;

/// The key of the state file that holds the windows read.
const KEY: &str = "data_windows";

/// Add `windows`, the windows the run has read, to the state file at `path`.
/// The rest of the file stays as it was written.
pub(crate) fn save(path: &Path, windows: u64) -> Result<(), Box<dyn std::error::Error>> {
    let json = std::fs::read_to_string(path)?;
    let body = json
        .trim_end()
        .strip_suffix('}')
        .ok_or_else(|| format!("{} is not a JSON object", path.display()))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(
        &tmp,
        format!("{},\n  \"{KEY}\": {windows}\n}}", body.trim_end()),
    )?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// The windows that the run which wrote the state file at `path` had read, or
/// `None` for a file that does not say.
pub(crate) fn load(path: &Path) -> Result<Option<u64>, Box<dyn std::error::Error>> {
    let state: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(state[KEY].as_u64())
}

/// Pass over the first `*left` rows of `micro` that the trainer would train,
/// counting them off `left`. Returns the micro batch of the rows after them,
/// or `None` when there is none.
pub(crate) fn pass(micro: Micro, left: &mut usize) -> Option<Micro> {
    if *left == 0 {
        return Some(micro);
    }
    match micro {
        Micro::Pairs(mut pairs) => {
            let passed = pairs.len().min(*left);
            *left -= passed;
            pairs.drain(..passed);
            (!pairs.is_empty()).then_some(Micro::Pairs(pairs))
        }
        Micro::Text(batch) => {
            let rows = trained_rows(&batch);
            let Some(&from) = rows.get(*left) else {
                *left -= rows.len();
                return None;
            };
            *left = 0;
            Some(Micro::Text(Box::new(rows_from(*batch, from))))
        }
    }
}

/// The rows of `batch` that `Trainer::train_batch` counts toward a window:
/// those with two real tokens or more, one of them supervised.
fn trained_rows(batch: &Batch) -> Vec<usize> {
    batch
        .attention_mask
        .iter()
        .zip(&batch.loss_masks)
        .enumerate()
        .filter(|(_, (attention, loss))| {
            let len = attention.iter().take_while(|&&flag| flag == 1).count();
            len >= 2 && loss.iter().take(len).any(|&m| m != 0)
        })
        .map(|(row, _)| row)
        .collect()
}

/// `batch` without the rows before row `from`.
fn rows_from(mut batch: Batch, from: usize) -> Batch {
    batch.input_ids.drain(..from);
    batch.target_ids.drain(..from);
    batch.padded_input_ids.drain(..from);
    batch.padded_target_ids.drain(..from);
    batch.attention_mask.drain(..from);
    batch.loss_masks.drain(..from);
    batch.batch_size -= from;
    batch
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::panic)]

    use super::*;

    /// A batch of rows of these lengths, padded to the longest; a row in
    /// `unsupervised` has no supervised token.
    fn batch(lengths: &[usize], unsupervised: &[usize]) -> Micro {
        let longest = lengths.iter().copied().max().unwrap_or(0);
        let row = |i: usize| vec![i as u32 + 10; lengths[i]];
        let padded = |i: usize| {
            let mut ids = row(i);
            ids.resize(longest, 0);
            ids
        };
        let rows = 0..lengths.len();
        Micro::Text(Box::new(Batch {
            input_ids: rows.clone().map(row).collect(),
            target_ids: rows.clone().map(row).collect(),
            padded_input_ids: rows.clone().map(padded).collect(),
            padded_target_ids: rows.clone().map(padded).collect(),
            attention_mask: rows
                .clone()
                .map(|i| (0..longest).map(|p| u8::from(p < lengths[i])).collect())
                .collect(),
            loss_masks: rows
                .map(|i| vec![u8::from(!unsupervised.contains(&i)); longest])
                .collect(),
            batch_size: lengths.len(),
            max_seq_len: longest,
        }))
    }

    /// The first token of every row left.
    fn heads(micro: Option<Micro>) -> Vec<u32> {
        match micro {
            Some(Micro::Text(batch)) => {
                assert_eq!(batch.batch_size, batch.padded_input_ids.len());
                assert_eq!(batch.batch_size, batch.attention_mask.len());
                batch.padded_input_ids.iter().map(|r| r[0]).collect()
            }
            Some(Micro::Pairs(_)) => panic!("a text batch gave pairs"),
            None => Vec::new(),
        }
    }

    #[test]
    fn passing_splits_a_batch_after_the_rows_the_trainer_trained() {
        // Rows 1 and 3 are not trained: one token, and no supervised token.
        let mut left = 0;
        let all = batch(&[3, 1, 3, 3, 3], &[3]);
        assert_eq!(heads(pass(all, &mut left)), [10, 11, 12, 13, 14]);

        let mut left = 2;
        let split = batch(&[3, 1, 3, 3, 3], &[3]);
        assert_eq!(heads(pass(split, &mut left)), [14]);
        assert_eq!(left, 0);

        let mut left = 3;
        let whole = batch(&[3, 1, 3, 3, 3], &[3]);
        assert!(pass(whole, &mut left).is_none());
        assert_eq!(left, 0);

        let mut left = 5;
        let short = batch(&[3, 3], &[]);
        assert!(pass(short, &mut left).is_none());
        assert_eq!(left, 3);
    }

    #[test]
    fn the_cursor_goes_into_the_state_file_and_back() {
        let dir = std::env::temp_dir().join(format!("ft-cursor-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create dir");
        let path = dir.join("adapter.safetensors.state.json");
        std::fs::write(&path, "{\n  \"step\": 3,\n  \"lr\": 0.001\n}").expect("write");
        assert_eq!(load(&path).expect("load"), None);
        save(&path, 7).expect("save");
        assert_eq!(load(&path).expect("load"), Some(7));
        let text = std::fs::read_to_string(&path).expect("read");
        assert_eq!(
            text,
            "{\n  \"step\": 3,\n  \"lr\": 0.001,\n  \"data_windows\": 7\n}"
        );
        std::fs::remove_dir_all(&dir).expect("remove dir");
    }
}
