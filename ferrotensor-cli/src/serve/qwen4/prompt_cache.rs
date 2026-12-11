//! Model states saved on disk after the system message of a request, so that
//! a client's fixed prefix (its system prompt and tool list) is run once and
//! loaded in every later session.
//!
//! A file is named after a hash of the setup and the token ids it covers. It
//! holds a header with the setup and the whole id list, which a load compares
//! in full (a hash clash is a miss, not a wrong state), then the state that
//! [`Qwen4Model::save_state`] writes.

use crate::{unmet, Result};
use ferrotensor_backend::WgpuContext;
use ferrotensor_graph::qwen4::{fnv1a, Qwen4Model, FNV_OFFSET};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

const MAGIC: &[u8; 8] = b"FQ4PCACH";
const EXTENSION: &str = "state";
const TEMP_EXTENSION: &str = "tmp";
const MIB: f64 = 1_048_576.0;

/// The folder of saved states and how much of it may stay.
pub(super) struct PromptCache {
    dir: PathBuf,
    /// What the files belong to: the pack and the flags that change the logits.
    tag: String,
    max_files: usize,
    max_bytes: u64,
}

/// What a save did, for the log line.
pub(super) struct Saved {
    pub(super) bytes: u64,
    pub(super) seconds: f32,
    pub(super) files: usize,
    pub(super) total_bytes: u64,
    pub(super) removed: usize,
}

/// What a load did, for the log line.
pub(super) struct Loaded {
    pub(super) bytes: u64,
    pub(super) seconds: f32,
}

/// The size of a number of bytes in MiB, for the log lines.
pub(super) fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB
}

impl PromptCache {
    pub(super) fn new(dir: PathBuf, tag: String, max_files: usize, max_gb: f64) -> Self {
        Self {
            dir,
            tag,
            max_files,
            max_bytes: (max_gb.max(0.0) * 1024.0 * MIB) as u64,
        }
    }

    pub(super) fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, ids: &[u32]) -> PathBuf {
        let mut hash = fnv1a(FNV_OFFSET, self.tag.as_bytes());
        for id in ids {
            hash = fnv1a(hash, &id.to_le_bytes());
        }
        self.dir.join(format!("{hash:016x}.{EXTENSION}"))
    }

    /// The header of the file for `ids`: the magic, the setup and the ids.
    fn header(&self, ids: &[u32]) -> Vec<u8> {
        let mut head = Vec::with_capacity(MAGIC.len() + self.tag.len() + 4 * ids.len() + 12);
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&(self.tag.len() as u32).to_le_bytes());
        head.extend_from_slice(self.tag.as_bytes());
        head.extend_from_slice(&(ids.len() as u64).to_le_bytes());
        for id in ids {
            head.extend_from_slice(&id.to_le_bytes());
        }
        head
    }

    /// Whether a state for `ids` is saved (by name; a load checks the rest).
    pub(super) fn has(&self, ids: &[u32]) -> bool {
        self.path(ids).is_file()
    }

    /// Loads the state saved for exactly `ids` into `model`; `None` when no
    /// file has this setup and these ids.
    ///
    /// # Errors
    /// A file that cannot be read or that holds another shape. The state of
    /// `model` is then partly replaced: reset it.
    pub(super) fn load(
        &self,
        ctx: &WgpuContext,
        model: &mut Qwen4Model,
        ids: &[u32],
    ) -> Result<Option<Loaded>> {
        let start = Instant::now();
        let path = self.path(ids);
        let file = match File::options().read(true).write(true).open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        let bytes = file.metadata()?.len();
        let mut input = BufReader::with_capacity(1 << 20, &file);
        let want = self.header(ids);
        let mut got = vec![0u8; want.len()];
        match input.read_exact(&mut got) {
            Ok(()) if got == want => {}
            Ok(()) => return Ok(None),
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e.into()),
        }
        let pos = model.load_state(ctx, &mut input)?;
        if pos != ids.len() {
            return Err(unmet(format!(
                "the saved state holds {pos} tokens, the file name says {}",
                ids.len()
            )));
        }
        // The newest use is the last to go when the folder is trimmed.
        file.set_modified(SystemTime::now())?;
        Ok(Some(Loaded {
            bytes,
            seconds: start.elapsed().as_secs_f32(),
        }))
    }

    /// Removes the file for `ids`, after a load that failed.
    pub(super) fn discard(&self, ids: &[u32]) -> Result<()> {
        match fs::remove_file(self.path(ids)) {
            Err(e) if e.kind() != ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    /// Saves the state of `model`, which has just run exactly `ids`, then
    /// trims the folder.
    ///
    /// # Errors
    /// A folder or file that cannot be written, or a tensor that cannot be
    /// read back.
    pub(super) fn save(&self, ctx: &WgpuContext, model: &Qwen4Model, ids: &[u32]) -> Result<Saved> {
        let start = Instant::now();
        fs::create_dir_all(&self.dir)?;
        let path = self.path(ids);
        let temp = path.with_extension(TEMP_EXTENSION);
        let written = self.write(ctx, model, ids, &temp);
        if let Err(e) = written {
            if let Err(remove) = fs::remove_file(&temp) {
                log::debug!("cannot remove {}: {remove}", temp.display());
            }
            return Err(e);
        }
        // A rename keeps a reader from ever seeing half a file.
        fs::rename(&temp, &path)?;
        let bytes = fs::metadata(&path)?.len();
        let seconds = start.elapsed().as_secs_f32();
        let (files, total_bytes, removed) = self.trim(&path)?;
        Ok(Saved {
            bytes,
            seconds,
            files,
            total_bytes,
            removed,
        })
    }

    fn write(&self, ctx: &WgpuContext, model: &Qwen4Model, ids: &[u32], to: &Path) -> Result<()> {
        let mut out = BufWriter::with_capacity(1 << 20, File::create(to)?);
        out.write_all(&self.header(ids))?;
        model.save_state(ctx, &mut out)?;
        out.flush()?;
        Ok(())
    }

    /// Deletes the least recently used files until at most `max_files` files
    /// and `max_bytes` bytes remain; `keep` always stays. Returns the files
    /// left, their bytes and how many were deleted.
    fn trim(&self, keep: &Path) -> Result<(usize, u64, usize)> {
        let mut found: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == EXTENSION) {
                let meta = fs::metadata(&path)?;
                found.push((meta.modified()?, meta.len(), path));
            }
        }
        found.sort();
        let mut files = found.len();
        let mut total: u64 = found.iter().map(|f| f.1).sum();
        let mut removed = 0;
        for (_, bytes, path) in &found {
            if (files <= self.max_files && total <= self.max_bytes) || path == keep {
                continue;
            }
            fs::remove_file(path)?;
            files -= 1;
            total -= bytes;
            removed += 1;
        }
        Ok((files, total, removed))
    }
}

/// The end of the system message of a prompt in `ids`: after its `<|im_end|>`
/// and the newline that follows. `None` when the prompt does not open with a
/// system message, or the message is the whole prompt.
pub(super) fn system_block_end(
    prompt: &str,
    ids: &[u32],
    im_end: u32,
    newline: u32,
) -> Option<usize> {
    if !prompt.starts_with("<|im_start|>system\n") {
        return None;
    }
    let end = ids.iter().position(|&id| id == im_end)? + 1;
    let end = if ids.get(end) == Some(&newline) {
        end + 1
    } else {
        end
    };
    (end < ids.len()).then_some(end)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-prompt-cache-{}-{name}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cache(dir: &Path, files: usize, gb: f64) -> PromptCache {
        PromptCache::new(dir.to_path_buf(), "setup".to_owned(), files, gb)
    }

    #[test]
    fn the_name_depends_on_the_setup_and_every_id() {
        let dir = Path::new("/x");
        let a = cache(dir, 1, 1.0);
        let b = PromptCache::new(dir.to_path_buf(), "other".to_owned(), 1, 1.0);
        assert_eq!(a.path(&[1, 2, 3]), a.path(&[1, 2, 3]));
        assert_ne!(a.path(&[1, 2, 3]), a.path(&[1, 2, 4]));
        assert_ne!(a.path(&[1, 2, 3]), a.path(&[1, 2]));
        assert_ne!(a.path(&[1, 2, 3]), b.path(&[1, 2, 3]));
        assert_eq!(a.path(&[7]).extension().unwrap(), EXTENSION);
    }

    #[test]
    fn the_header_holds_the_setup_and_the_ids_in_full() {
        let head = cache(Path::new("/x"), 1, 1.0).header(&[5, 6]);
        assert_eq!(&head[..8], MAGIC);
        assert_eq!(head[8..12], 5u32.to_le_bytes());
        assert_eq!(&head[12..17], b"setup");
        assert_eq!(head[17..25], 2u64.to_le_bytes());
        assert_eq!(head[25..29], 5u32.to_le_bytes());
        assert_eq!(head.len(), 33);
    }

    #[test]
    fn a_trim_removes_the_oldest_files_first_and_keeps_the_new_one() {
        let dir = folder("trim");
        let now = SystemTime::now();
        // Four files of 10 bytes, a.state the oldest.
        for (i, name) in ["a", "b", "c", "d"].into_iter().enumerate() {
            let file = File::create(dir.join(format!("{name}.{EXTENSION}"))).unwrap();
            file.set_len(10).unwrap();
            file.set_modified(now - Duration::from_secs(100 - i as u64))
                .unwrap();
        }
        fs::write(dir.join("note.txt"), b"not a state").unwrap();
        // At most 2 files: a and b go.
        let (files, bytes, removed) = cache(&dir, 2, 1.0)
            .trim(&dir.join(format!("d.{EXTENSION}")))
            .unwrap();
        assert_eq!((files, bytes, removed), (2, 20, 2));
        assert!(!dir.join(format!("a.{EXTENSION}")).exists());
        assert!(!dir.join(format!("b.{EXTENSION}")).exists());
        assert!(dir.join(format!("c.{EXTENSION}")).exists());
        assert!(dir.join("note.txt").exists());
        // A byte limit below one file keeps only the file to keep.
        let tiny = PromptCache {
            max_bytes: 5,
            ..cache(&dir, 8, 1.0)
        };
        let (files, bytes, removed) = tiny.trim(&dir.join(format!("c.{EXTENSION}"))).unwrap();
        assert_eq!((files, bytes, removed), (1, 10, 1));
        assert!(dir.join(format!("c.{EXTENSION}")).exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_file_is_a_miss_and_discarding_it_is_fine() {
        let dir = folder("miss");
        let c = cache(&dir, 2, 1.0);
        assert!(!c.has(&[1, 2]));
        c.discard(&[1, 2]).unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_system_block_ends_after_its_im_end_and_newline() {
        let prompt = "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi";
        // Ids: im_start system nl text.. im_end nl im_start user nl hi
        let ids = [10, 11, 12, 20, 21, 99, 12, 10, 13, 12, 30];
        assert_eq!(system_block_end(prompt, &ids, 99, 12), Some(7));
        // No newline after the end token: the block ends at the token.
        let ids = [10, 11, 12, 20, 99, 10, 13, 12, 30];
        assert_eq!(system_block_end(prompt, &ids, 99, 12), Some(5));
        // A prompt without a system message, or only the system message.
        assert_eq!(system_block_end("<|im_start|>user\nhi", &ids, 99, 12), None);
        assert_eq!(system_block_end(prompt, &[10, 11, 99, 12], 99, 12), None);
        assert_eq!(system_block_end(prompt, &[10, 11, 12], 99, 12), None);
    }
}
