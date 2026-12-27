//! An opt-in log of the buffers a context counts and makes, and of what its
//! arena and trainer do, for tables of where the memory and the time of a step
//! go. [`MEMORY_LOG_ENV`] turns it on. Off, which is the default, an event
//! costs one load.
//!
//! One event per line, fields separated by tabs, the first naming the event.
//! A site is `file:line:column` of the code that asked, and `live`, `idle` and
//! `awaiting` are the bytes counted live, idle in the pool and awaiting the
//! GPU after the event.
//!
//! - `alloc id bytes category dtype raw site live idle awaiting`: a counted
//!   buffer; `raw` is 1 for a readback copy or a slab, made at that site.
//! - `drop id bytes awaits serial live idle awaiting`: it was released.
//! - `retag id category`: it was moved to another category.
//! - `dispatch bytes site serial live idle awaiting`: a buffer made for one
//!   dispatch and dropped with it.
//! - `done serial live idle awaiting`: the GPU finished up to submission
//!   `serial`.
//! - `reset`: the peaks start again from here.
//! - `buffer bytes category kind site`: a GPU buffer made to hold a tensor.
//! - `untracked bytes what`: a GPU buffer the counts leave out. The 4-byte
//!   stubs and the flash attention's RoPE table are not logged.
//!
//! The arena adds `outside site rank bytes retraced` for a temporary of a
//! planned step that lives outside the slabs, `misfit site rank bytes why`,
//! `moved capacity copied kind` for a range given a buffer of its own,
//! `retrace held`, and, for a new layout, `install slabs made made_bytes kept
//! dropped dropped_bytes stand_ins waited_us`. The step planner adds `pass`,
//! `plan` and `release`, and the trainer `step` with the GPU work counters
//! since the context was made.

use std::fs::{File, OpenOptions};
use std::io::{LineWriter, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The environment variable that names the file of the memory log. Every
/// context of the process appends to it.
pub const MEMORY_LOG_ENV: &str = "FERROTENSOR_MEMORY_LOG";

pub(crate) struct MemoryLog {
    file: Mutex<LineWriter<File>>,
    /// The last number given to a counted buffer.
    last_id: AtomicU64,
    opened: Instant,
    /// Set after a write failed, so that it is reported once.
    failed: AtomicBool,
}

impl MemoryLog {
    pub(crate) fn append(path: &Path) -> std::io::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self {
            file: Mutex::new(LineWriter::new(file)),
            last_id: AtomicU64::new(0),
            opened: Instant::now(),
            failed: AtomicBool::new(false),
        })
    }

    /// A number for the next counted buffer, from 1 on.
    pub(crate) fn next_id(&self) -> u64 {
        self.last_id.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Time since the log was opened.
    pub(crate) fn elapsed(&self) -> Duration {
        self.opened.elapsed()
    }

    pub(crate) fn line(&self, line: std::fmt::Arguments<'_>) {
        let written = self.file.lock().map(|mut file| writeln!(file, "{line}"));
        if !matches!(written, Ok(Ok(()))) && !self.failed.swap(true, Ordering::Relaxed) {
            log::warn!("the memory log could not be written and is incomplete");
        }
    }
}
