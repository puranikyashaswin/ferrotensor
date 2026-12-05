//! A pool of reader threads that read the experts a layer is about to need
//! from a 4-bit pack into staging buffers while the step goes on.
//!
//! A read is queued with [`ReadAhead::issue`], runs on one of the threads
//! (`pread` into a page-aligned buffer, around the page cache where the
//! system allows it), and is taken with [`ReadAhead::wait_any`] when the
//! step needs the bytes. An expert that nobody takes is dropped with
//! [`ReadAhead::discard_layer`]. Nothing here decides which experts the
//! model runs: a read only moves bytes early.

use super::{Qwen4Error, Qwen4Source};
use ferrotensor_loader::nocache::StagingBuf;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Instant;

/// Which expert: (layer, expert index).
pub(crate) type Key = (usize, u32);

/// Where a read is.
enum Slot {
    /// In the queue, no thread has it.
    Queued,
    /// A thread is reading it.
    Reading,
    /// Read, waiting to be taken: the buffer and the time of the read.
    Ready(StagingBuf, u64),
    /// The read failed.
    Failed(String, u64),
}

struct State {
    queue: VecDeque<Key>,
    entries: HashMap<Key, Slot>,
    /// Buffers nobody holds, to read into again without allocating.
    free: Vec<StagingBuf>,
    closed: bool,
}

struct Shared {
    state: Mutex<State>,
    /// Signalled when the queue has work or the pool closes.
    work: Condvar,
    /// Signalled when a read finishes.
    done: Condvar,
}

fn lock(shared: &Shared) -> MutexGuard<'_, State> {
    shared.state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a finished read gives.
pub(crate) struct Landed {
    /// The key of the expert that landed.
    pub key: Key,
    /// The entry, or why the read failed.
    pub result: Result<StagingBuf, String>,
    /// Time the read took on its thread, in nanoseconds.
    pub read_ns: u64,
}

/// The reader threads.
pub(crate) struct ReadAhead {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl ReadAhead {
    /// Starts `threads` readers over `source`, for entries of `entry_bytes`.
    ///
    /// # Errors
    /// A [`Qwen4Error`] when a thread cannot start, or `threads` is 0.
    pub(crate) fn start(
        source: Arc<dyn Qwen4Source>,
        entry_bytes: usize,
        threads: usize,
    ) -> Result<Self, Qwen4Error> {
        if threads == 0 {
            return Err(Qwen4Error("read-ahead needs at least 1 thread".to_string()));
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                entries: HashMap::new(),
                free: Vec::new(),
                closed: false,
            }),
            work: Condvar::new(),
            done: Condvar::new(),
        });
        let mut pool = Self {
            shared: shared.clone(),
            threads: Vec::new(),
        };
        for n in 0..threads {
            let (shared, source) = (shared.clone(), source.clone());
            let handle = std::thread::Builder::new()
                .name(format!("expert-reader-{n}"))
                .spawn(move || reader(&shared, source.as_ref(), entry_bytes))
                .map_err(|e| Qwen4Error(format!("cannot start a reader thread: {e}")))?;
            pool.threads.push(handle);
        }
        Ok(pool)
    }

    /// Queues the read of expert `key` unless it is queued, running or read
    /// already. Returns whether it queued one.
    pub(crate) fn issue(&self, key: Key) -> bool {
        let mut state = lock(&self.shared);
        if state.entries.contains_key(&key) {
            return false;
        }
        state.entries.insert(key, Slot::Queued);
        state.queue.push_back(key);
        drop(state);
        self.shared.work.notify_one();
        true
    }

    /// Blocks until one of `keys` has landed (or failed) and takes it. `keys`
    /// must all have been issued and not taken.
    ///
    /// # Errors
    /// A [`Qwen4Error`] when none of `keys` is known to the pool: a read that
    /// was discarded cannot be waited for.
    pub(crate) fn wait_any(&self, keys: &[Key]) -> Result<Landed, Qwen4Error> {
        let mut state = lock(&self.shared);
        loop {
            let mut known = false;
            for &key in keys {
                match state.entries.get(&key) {
                    None => {}
                    Some(Slot::Queued | Slot::Reading) => known = true,
                    Some(Slot::Ready(..) | Slot::Failed(..)) => {
                        let landed = match state.entries.remove(&key) {
                            Some(Slot::Ready(buf, read_ns)) => Landed {
                                key,
                                result: Ok(buf),
                                read_ns,
                            },
                            Some(Slot::Failed(message, read_ns)) => Landed {
                                key,
                                result: Err(message),
                                read_ns,
                            },
                            _ => continue,
                        };
                        return Ok(landed);
                    }
                }
            }
            if !known {
                return Err(Qwen4Error(
                    "waited for expert reads that the pool does not hold".to_string(),
                ));
            }
            state = self
                .shared
                .done
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Hands a buffer back after its bytes were used.
    pub(crate) fn recycle(&self, buf: StagingBuf) {
        lock(&self.shared).free.push(buf);
    }

    /// Drops every read of `layer` that nobody took: the ones still queued
    /// are cancelled, a running one is let go when it ends. Returns how many
    /// there were.
    pub(crate) fn discard_layer(&self, layer: usize) -> usize {
        let mut state = lock(&self.shared);
        let keys: Vec<Key> = state
            .entries
            .keys()
            .copied()
            .filter(|k| k.0 == layer)
            .collect();
        for key in &keys {
            if let Some(Slot::Ready(buf, _)) = state.entries.remove(key) {
                state.free.push(buf);
            }
        }
        keys.len()
    }

    /// Reads that are queued or running, for tests.
    #[cfg(test)]
    pub(crate) fn pending(&self) -> usize {
        lock(&self.shared)
            .entries
            .values()
            .filter(|s| matches!(s, Slot::Queued | Slot::Reading))
            .count()
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        lock(&self.shared).closed = true;
        self.shared.work.notify_all();
        for handle in self.threads.drain(..) {
            // A reader that panicked has nothing left to report.
            if handle.join().is_err() {
                break;
            }
        }
    }
}

fn reader(shared: &Shared, source: &dyn Qwen4Source, entry_bytes: usize) {
    loop {
        let (key, mut buf) = {
            let mut state = lock(shared);
            let key = loop {
                if state.closed {
                    return;
                }
                match state.queue.pop_front() {
                    // A cancelled read has no entry any more.
                    Some(key) if matches!(state.entries.get(&key), Some(Slot::Queued)) => {
                        break key
                    }
                    Some(_) => {}
                    None => {
                        state = shared
                            .work
                            .wait(state)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                }
            };
            state.entries.insert(key, Slot::Reading);
            (key, state.free.pop())
        };
        let buf_ref = buf.get_or_insert_with(|| StagingBuf::new(entry_bytes));
        let started = Instant::now();
        let result = source.expert_raw_staged(key.0, key.1 as usize, buf_ref);
        let read_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let mut state = lock(shared);
        let waiting = matches!(state.entries.get(&key), Some(Slot::Reading));
        match (waiting, result, buf) {
            (true, Ok(()), Some(buf)) => {
                state.entries.insert(key, Slot::Ready(buf, read_ns));
            }
            (true, Err(e), buf) => {
                state.entries.insert(key, Slot::Failed(e.0, read_ns));
                state.free.extend(buf);
            }
            // Discarded while it ran: keep the buffer.
            (_, _, buf) => state.free.extend(buf),
        }
        drop(state);
        shared.done.notify_all();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::qwen4::source::RawExperts;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A source whose expert `e` of layer `l` is `entry` bytes of `l * 31 + e`.
    struct Fake {
        entry: usize,
        /// Readers inside a read now, and the most there ever were.
        inside: AtomicUsize,
        most: AtomicUsize,
        /// A read waits until this many are inside at once (0: no wait).
        rendezvous: usize,
        fail: Option<(usize, usize)>,
    }

    impl Fake {
        fn new(rendezvous: usize) -> Self {
            Self {
                entry: 4608,
                inside: AtomicUsize::new(0),
                most: AtomicUsize::new(0),
                rendezvous,
                fail: None,
            }
        }
    }

    impl Qwen4Source for Fake {
        fn shape(&self, _: &str) -> Option<Vec<usize>> {
            None
        }
        fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
            Err(Qwen4Error(name.to_string()))
        }
        fn rows(&self, name: &str, _: usize, _: usize) -> Result<Vec<f32>, Qwen4Error> {
            Err(Qwen4Error(name.to_string()))
        }
        fn expert(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
            Err(Qwen4Error(format!("{l} {e}")))
        }
        fn raw_experts(&self) -> Option<RawExperts> {
            Some(RawExperts {
                group: 64,
                entry_bytes: self.entry,
            })
        }
        fn expert_raw(&self, l: usize, e: usize, buf: &mut [u8]) -> Result<(), Qwen4Error> {
            let now = self.inside.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            let started = Instant::now();
            while self.rendezvous > 0
                && self.inside.load(Ordering::SeqCst) < self.rendezvous
                && started.elapsed().as_secs() < 10
            {
                std::thread::yield_now();
            }
            self.inside.fetch_sub(1, Ordering::SeqCst);
            if self.fail == Some((l, e)) {
                return Err(Qwen4Error("disk gone".to_string()));
            }
            buf.fill((l * 31 + e) as u8);
            Ok(())
        }
    }

    fn take_all(pool: &ReadAhead, mut keys: Vec<Key>) -> Vec<(Key, Result<Vec<u8>, String>)> {
        let mut out = Vec::new();
        while !keys.is_empty() {
            let landed = pool.wait_any(&keys).unwrap();
            keys.retain(|k| *k != landed.key);
            out.push((landed.key, landed.result.map(|b| b.entry().to_vec())));
        }
        out
    }

    #[test]
    fn every_issued_read_lands_with_its_own_bytes() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 4).unwrap();
        let keys: Vec<Key> = (0..3).flat_map(|l| (0..5).map(move |e| (l, e))).collect();
        for &k in &keys {
            assert!(pool.issue(k));
        }
        // The same key again is not queued twice.
        assert!(!pool.issue(keys[0]));
        for (key, bytes) in take_all(&pool, keys) {
            let bytes = bytes.unwrap();
            assert_eq!(bytes.len(), 4608);
            assert!(bytes
                .iter()
                .all(|&b| b == (key.0 * 31 + key.1 as usize) as u8));
        }
        assert_eq!(pool.pending(), 0);
    }

    #[test]
    fn four_readers_read_at_the_same_time() {
        // Each read waits for 4 to be inside at once, so this finishes only
        // if the pool runs 4 reads in parallel.
        let source = Arc::new(Fake::new(4));
        let pool = ReadAhead::start(source.clone(), 4608, 4).unwrap();
        let keys: Vec<Key> = (0..4).map(|e| (0, e)).collect();
        for &k in &keys {
            pool.issue(k);
        }
        assert_eq!(take_all(&pool, keys).len(), 4);
        assert_eq!(source.most.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn a_discarded_read_is_dropped_and_can_be_issued_again() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 1).unwrap();
        pool.issue((2, 7));
        pool.issue((2, 8));
        pool.issue((3, 1));
        assert_eq!(pool.discard_layer(2), 2);
        // Layer 3 is untouched; layer 2 can be asked for again and lands.
        assert!(pool.issue((2, 7)));
        let got = take_all(&pool, vec![(2, 7), (3, 1)]);
        assert_eq!(got.len(), 2);
        assert!(got
            .iter()
            .all(|(k, b)| b.as_ref().unwrap()[0] == (k.0 * 31 + k.1 as usize) as u8));
        // Waiting for a read that was discarded is an error, not a hang.
        pool.issue((4, 4));
        pool.discard_layer(4);
        assert!(pool.wait_any(&[(4, 4)]).is_err());
    }

    #[test]
    fn a_failed_read_comes_back_as_an_error() {
        let mut fake = Fake::new(0);
        fake.fail = Some((1, 2));
        let pool = ReadAhead::start(Arc::new(fake), 4608, 2).unwrap();
        pool.issue((1, 2));
        pool.issue((1, 3));
        let got = take_all(&pool, vec![(1, 2), (1, 3)]);
        let err = got.iter().find(|(k, _)| *k == (1, 2)).unwrap();
        assert_eq!(err.1.as_ref().unwrap_err(), "disk gone");
        assert!(got.iter().find(|(k, _)| *k == (1, 3)).unwrap().1.is_ok());
    }

    #[test]
    fn buffers_are_reused() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 1).unwrap();
        for round in 0..5u32 {
            pool.issue((0, round));
            let landed = pool.wait_any(&[(0, round)]).unwrap();
            pool.recycle(landed.result.unwrap());
        }
        // One thread and one buffer in flight at a time: one buffer made.
        assert_eq!(lock(&pool.shared).free.len(), 1);
    }
}
