//! The rows of the embedding table, read from the disk one token at a time.
//!
//! The table stays on the disk: a token needs one row of it. A row is a few
//! KB, but a read of it waits behind the experts that the SSD is reading, so
//! the rows of the last tokens stay in memory.

use super::{Qwen4Error, Qwen4Source};
use std::collections::HashMap;

/// Memory for the rows kept, in bytes. A row of 2048 values takes 8 KB, so it
/// holds 2048 of them: more than the different tokens of a long reply.
const KEPT_BYTES: usize = 16 << 20;

/// The rows of the last tokens.
pub(crate) struct EmbeddingRows {
    /// By token: the row, and the number of its last use.
    rows: HashMap<u32, (Vec<f32>, u64)>,
    uses: u64,
    /// Most bytes of rows; one row is kept whatever it takes.
    kept_bytes: usize,
}

impl Default for EmbeddingRows {
    fn default() -> Self {
        Self::new(KEPT_BYTES)
    }
}

impl EmbeddingRows {
    fn new(kept_bytes: usize) -> Self {
        Self {
            rows: HashMap::new(),
            uses: 0,
            kept_bytes,
        }
    }

    /// The row of `token`, from memory or from `source`.
    ///
    /// # Errors
    /// A [`Qwen4Error`] when `source` cannot read it.
    pub(crate) fn row(
        &mut self,
        source: &dyn Qwen4Source,
        token: u32,
    ) -> Result<&[f32], Qwen4Error> {
        self.uses += 1;
        if !self.rows.contains_key(&token) {
            let row = source.rows("model.embed_tokens.weight", token as usize, 1)?;
            let most = self.kept_bytes / (row.len() * size_of::<f32>()).max(1);
            if self.rows.len() >= most.max(1) {
                let oldest = self.rows.iter().min_by_key(|(_, (_, used))| *used);
                if let Some(oldest) = oldest.map(|(&token, _)| token) {
                    self.rows.remove(&oldest);
                }
            }
            self.rows.insert(token, (row, 0));
        }
        let (row, used) = self
            .rows
            .get_mut(&token)
            .ok_or_else(|| Qwen4Error(format!("the embedding row of token {token} is gone")))?;
        *used = self.uses;
        Ok(row)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A table whose row `t` is `[t, t + 1]`, with a list of the rows read.
    struct Table(Mutex<Vec<usize>>);

    impl Qwen4Source for Table {
        fn shape(&self, _: &str) -> Option<Vec<usize>> {
            None
        }
        fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
            Err(Qwen4Error(name.to_string()))
        }
        fn rows(&self, name: &str, first: usize, _: usize) -> Result<Vec<f32>, Qwen4Error> {
            if first == 99 {
                return Err(Qwen4Error(name.to_string()));
            }
            self.0.lock().unwrap().push(first);
            Ok(vec![first as f32, first as f32 + 1.0])
        }
        fn expert(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
            Err(Qwen4Error(format!("{l} {e}")))
        }
    }

    #[test]
    fn a_row_is_read_once_until_two_others_were_used_after_it() {
        let table = Table(Mutex::new(Vec::new()));
        let mut rows = EmbeddingRows::new(16);
        for token in [5, 6, 5, 7, 5, 6] {
            let want = [token as f32, token as f32 + 1.0];
            assert_eq!(rows.row(&table, token).unwrap(), want);
        }
        // 7 takes the place of 6, which was used before 5, and 6 that of 7.
        assert_eq!(*table.0.lock().unwrap(), vec![5, 6, 7, 6]);
        assert!(rows.row(&table, 99).is_err());
        assert_eq!(rows.row(&table, 5).unwrap(), [5.0, 6.0]);
        assert_eq!(table.0.lock().unwrap().len(), 4);
    }
}
