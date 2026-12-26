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
use ferrotensor_backend::SlotMemory;
use ferrotensor_loader::nocache::StagingBuf;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Which expert: (layer, expert index).
pub(crate) type Key = (usize, u32);

/// Memory that a read fills in place of a buffer of the pool, such as the slot
/// of the expert. Nothing else may read or write it until the read is taken or
/// cancelled.
pub(crate) trait Target: Send {
    /// The memory, as long as an entry. Aligned to a page and with a length
    /// that is a multiple of one, a read of it goes around the page cache.
    fn bytes(&mut self) -> &mut [u8];
}

impl Target for SlotMemory {
    fn bytes(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

/// The buffer of a read that was given no [`Target`].
pub(crate) fn buffer(result: Result<Option<StagingBuf>, String>) -> Result<StagingBuf, Qwen4Error> {
    let buffer = result.map_err(Qwen4Error)?;
    buffer.ok_or_else(|| Qwen4Error("a read into a slot was taken as a buffer".to_string()))
}

/// Where a read is.
enum Slot {
    /// In the queue, no thread has it. With where it goes, when that is not a
    /// buffer of the pool.
    Queued(Option<Box<dyn Target>>),
    /// A thread is reading it, into a [`Target`] or not, as the read of this
    /// number (see [`State::begun`]).
    Reading { in_place: bool, number: u64 },
    /// Read, waiting to be taken: the buffer, or `None` when the bytes are in
    /// the target of the read, and the time of the read.
    Ready(Option<StagingBuf>, u64),
    /// The read failed.
    Failed(String, u64),
}

struct State {
    queue: VecDeque<Key>,
    entries: HashMap<Key, Slot>,
    /// Buffers nobody holds, to read into again without allocating.
    free: Vec<StagingBuf>,
    /// How many reads have begun: the number of the last one.
    begun: u64,
    /// The threads that may take work now: the first this-many.
    readers: usize,
    /// How many [`Hold`]s live: while there is one, no thread takes a read.
    holds: usize,
    closed: bool,
    /// Reads that run now, since when that many do, and the time so far with
    /// at least one and with at least two.
    running: usize,
    since: Instant,
    busy: [Duration; 2],
}

impl State {
    /// Notes that `running` reads run from now on.
    fn note_running(&mut self, running: usize) {
        let now = Instant::now();
        for (n, busy) in self.busy.iter_mut().enumerate() {
            if self.running > n {
                *busy += now.duration_since(self.since);
            }
        }
        (self.running, self.since) = (running, now);
    }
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

/// Takes the read of `key` out of the pool when it has landed or failed.
fn take_landed(state: &mut State, key: Key) -> Option<Landed> {
    let (result, read_ns) = match state.entries.remove(&key)? {
        Slot::Ready(buf, read_ns) => (Ok(buf), read_ns),
        Slot::Failed(message, read_ns) => (Err(message), read_ns),
        open @ (Slot::Queued(_) | Slot::Reading { .. }) => {
            state.entries.insert(key, open);
            return None;
        }
    };
    Some(Landed {
        key,
        result,
        read_ns,
    })
}

/// What a finished read gives.
pub(crate) struct Landed {
    /// The key of the expert that landed.
    pub key: Key,
    /// The entry, `None` when it went to the [`Target`] of the read, or why
    /// the read failed. A failed read leaves a target with any bytes.
    pub result: Result<Option<StagingBuf>, String>,
    /// Time the read took on its thread, in nanoseconds.
    pub read_ns: u64,
}

/// The reader threads.
pub(crate) struct ReadAhead {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    entry_bytes: usize,
    /// The threads that read outside a [`burst`](Self::burst).
    steady: usize,
}

impl ReadAhead {
    /// Starts `threads` readers over `source`, for entries of `entry_bytes`,
    /// and as many more that only read in a [`burst`](Self::burst) as make
    /// `burst` together.
    ///
    /// # Errors
    /// A [`Qwen4Error`] when a thread cannot start, or `threads` is 0.
    pub(crate) fn start(
        source: Arc<dyn Qwen4Source>,
        entry_bytes: usize,
        threads: usize,
        burst: usize,
    ) -> Result<Self, Qwen4Error> {
        if threads == 0 {
            return Err(Qwen4Error("read-ahead needs at least 1 thread".to_string()));
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                entries: HashMap::new(),
                free: Vec::new(),
                begun: 0,
                readers: threads,
                holds: 0,
                closed: false,
                running: 0,
                since: Instant::now(),
                busy: [Duration::ZERO; 2],
            }),
            work: Condvar::new(),
            done: Condvar::new(),
        });
        let mut pool = Self {
            shared: shared.clone(),
            threads: Vec::new(),
            entry_bytes,
            steady: threads,
        };
        for n in 0..threads.max(burst) {
            let (shared, source) = (shared.clone(), source.clone());
            let handle = std::thread::Builder::new()
                .name(format!("expert-reader-{n}"))
                .spawn(move || reader(&shared, source.as_ref(), entry_bytes, n))
                .map_err(|e| Qwen4Error(format!("cannot start a reader thread: {e}")))?;
            pool.threads.push(handle);
        }
        Ok(pool)
    }

    /// Lets every thread read (`on`), or the steady ones only. A thread that
    /// has a read ends it.
    pub(crate) fn burst(&self, on: bool) {
        lock(&self.shared).readers = if on { self.threads.len() } else { self.steady };
        if on {
            self.shared.work.notify_all();
        }
    }

    /// Keeps the threads from taking another read while the result lives, so
    /// that small reads the step waits for do not queue on the SSD behind
    /// whole experts. A read that runs goes on. Do not wait for a queued read
    /// meanwhile: none starts.
    pub(crate) fn hold(&self) -> Hold<'_> {
        lock(&self.shared).holds += 1;
        Hold(&self.shared)
    }

    /// Tells the threads of one more read. A thread that may not read now
    /// would swallow a wake-up meant for one.
    fn wake(&self) {
        if self.threads.len() > self.steady {
            self.shared.work.notify_all();
        } else {
            self.shared.work.notify_one();
        }
    }

    /// Queues the read of expert `key` unless it is queued, running or read
    /// already. Returns whether it queued one.
    pub(crate) fn issue(&self, key: Key) -> bool {
        let mut state = lock(&self.shared);
        if state.entries.contains_key(&key) {
            return false;
        }
        state.entries.insert(key, Slot::Queued(None));
        state.queue.push_back(key);
        drop(state);
        self.wake();
        true
    }

    /// Queues the reads of `experts` into their targets, in this order, ahead
    /// of the queue but behind the reads of `behind` in it. The caller has made
    /// sure that the pool does not hold any of `experts`.
    pub(crate) fn issue_into(&self, experts: Vec<(Key, Box<dyn Target>)>, behind: &[Key]) {
        let mut state = lock(&self.shared);
        let last = state.queue.iter().rposition(|key| behind.contains(key));
        let at = last.map_or(0, |i| i + 1);
        for (i, (key, target)) in experts.into_iter().enumerate() {
            state.entries.insert(key, Slot::Queued(Some(target)));
            state.queue.insert(at + i, key);
        }
        drop(state);
        self.shared.work.notify_all();
    }

    /// Blocks until one of `keys` has landed (or failed) and takes it. `keys`
    /// must all have been issued and not taken.
    ///
    /// # Errors
    /// A [`Qwen4Error`] when none of `keys` is known to the pool: a read that
    /// was discarded cannot be waited for.
    pub(crate) fn wait_any(&self, keys: &[Key]) -> Result<Landed, Qwen4Error> {
        loop {
            if let Some(landed) = self.wait_any_for(keys, Duration::MAX)? {
                return Ok(landed);
            }
        }
    }

    /// As [`wait_any`](Self::wait_any), but `None` after `limit`.
    pub(crate) fn wait_any_for(
        &self,
        keys: &[Key],
        limit: Duration,
    ) -> Result<Option<Landed>, Qwen4Error> {
        let mut state = lock(&self.shared);
        let mut out_of_time = false;
        loop {
            let mut known = false;
            for &key in keys {
                if let Some(landed) = take_landed(&mut state, key) {
                    return Ok(Some(landed));
                }
                known |= state.entries.contains_key(&key);
            }
            if !known {
                return Err(Qwen4Error(
                    "waited for expert reads that the pool does not hold".to_string(),
                ));
            }
            if out_of_time {
                return Ok(None);
            }
            let waited = self.shared.done.wait_timeout(state, limit);
            let (now, timeout) = waited.unwrap_or_else(PoisonError::into_inner);
            state = now;
            out_of_time = timeout.timed_out();
        }
    }

    /// As [`wait_any`](Self::wait_any), but `None` when none of `keys` has
    /// landed yet.
    pub(crate) fn take_any(&self, keys: &[Key]) -> Option<Landed> {
        let mut state = lock(&self.shared);
        keys.iter().find_map(|&key| take_landed(&mut state, key))
    }

    /// Queues the read of expert `key` ahead of every other read in the
    /// queue, for a token that waits for it. A read that is running or done
    /// is left as it is.
    pub(crate) fn issue_first(&self, key: Key) {
        let mut state = lock(&self.shared);
        match state.entries.get(&key) {
            Some(Slot::Queued(_)) => state.queue.retain(|k| *k != key),
            Some(_) => return,
            None => {
                state.entries.insert(key, Slot::Queued(None));
            }
        }
        state.queue.push_front(key);
        drop(state);
        self.wake();
    }

    /// Whether `key` is queued, running or read and not taken.
    pub(crate) fn holds(&self, key: Key) -> bool {
        lock(&self.shared).entries.contains_key(&key)
    }

    /// The time so far with at least one and with at least two reads running.
    pub(crate) fn busy(&self) -> [Duration; 2] {
        let mut state = lock(&self.shared);
        let running = state.running;
        state.note_running(running);
        state.busy
    }

    /// Bytes of one entry, as the pool was started with.
    pub(crate) fn entry_bytes(&self) -> usize {
        self.entry_bytes
    }

    /// Hands a buffer back after its bytes were used.
    pub(crate) fn recycle(&self, buf: StagingBuf) {
        lock(&self.shared).free.push(buf);
    }

    /// Drops every read of `layer` that nobody took: the ones still queued
    /// are cancelled, a running one is let go when it ends. Returns how many
    /// there were. A read with a [`Target`] stays: whoever holds the memory it
    /// fills has to take it.
    pub(crate) fn discard_layer(&self, layer: usize) -> usize {
        let mut state = lock(&self.shared);
        let keys: Vec<Key> = state
            .entries
            .keys()
            .copied()
            .filter(|k| k.0 == layer)
            .collect();
        let mut dropped = 0;
        for key in &keys {
            match state.entries.remove(key) {
                Some(
                    in_place @ (Slot::Queued(Some(_))
                    | Slot::Reading { in_place: true, .. }
                    | Slot::Ready(None, _)),
                ) => {
                    state.entries.insert(*key, in_place);
                    continue;
                }
                Some(Slot::Ready(Some(buf), _)) => state.free.push(buf),
                _ => {}
            }
            dropped += 1;
        }
        dropped
    }

    /// Reads that are queued or running, for tests.
    #[cfg(test)]
    pub(crate) fn pending(&self) -> usize {
        lock(&self.shared)
            .entries
            .values()
            .filter(|s| matches!(s, Slot::Queued(_) | Slot::Reading { .. }))
            .count()
    }
}

/// See [`ReadAhead::hold`].
pub(crate) struct Hold<'a>(&'a Shared);

impl Drop for Hold<'_> {
    fn drop(&mut self) {
        lock(self.0).holds -= 1;
        self.0.work.notify_all();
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

fn reader(shared: &Shared, source: &dyn Qwen4Source, entry_bytes: usize, thread: usize) {
    loop {
        let (key, number, mut target, mut buf) = {
            let mut state = lock(shared);
            let (key, target) = loop {
                if state.closed {
                    return;
                }
                let next = match thread < state.readers && state.holds == 0 {
                    true => state.queue.pop_front(),
                    false => None,
                };
                let Some(key) = next else {
                    state = shared
                        .work
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                    continue;
                };
                // A cancelled read has no entry any more.
                let number = state.begun + 1;
                if let Some(slot @ Slot::Queued(_)) = state.entries.get_mut(&key) {
                    let reading = |in_place| Slot::Reading { in_place, number };
                    if let Slot::Queued(target) = std::mem::replace(slot, reading(false)) {
                        *slot = reading(target.is_some());
                        break (key, target);
                    }
                }
            };
            state.begun += 1;
            let number = state.begun;
            let buf = match target {
                Some(_) => None,
                None => state.free.pop(),
            };
            let running = state.running + 1;
            state.note_running(running);
            (key, number, target, buf)
        };
        let started = Instant::now();
        let (layer, expert) = (key.0, key.1 as usize);
        let result = match &mut target {
            Some(target) => source.expert_raw_into(layer, expert, target.bytes()),
            None => {
                let buf = buf.get_or_insert_with(|| StagingBuf::new(entry_bytes));
                source.expert_raw_staged(layer, expert, buf)
            }
        };
        let read_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        // Before the read counts as done, so that nobody else holds the slot
        // when it is taken.
        drop(target);
        let mut state = lock(shared);
        let running = state.running.saturating_sub(1);
        state.note_running(running);
        // A read that was discarded while it ran leaves a later one of the
        // same expert alone.
        let waiting = match state.entries.get(&key) {
            Some(Slot::Reading { number: open, .. }) => *open == number,
            _ => false,
        };
        match (waiting, result, buf) {
            (true, Ok(()), buf) => {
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
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// A source whose expert `e` of layer `l` is `entry` bytes of `l * 31 + e`.
    struct Fake {
        entry: usize,
        /// Readers inside a read now, and the most there ever were.
        inside: AtomicUsize,
        most: AtomicUsize,
        /// A read waits until this many are inside at once (0: no wait).
        rendezvous: usize,
        /// The first reads, in the order they begin, wait until theirs is open.
        gates: Vec<AtomicBool>,
        begun: AtomicUsize,
        fail: Option<(usize, usize)>,
    }

    impl Fake {
        fn new(rendezvous: usize) -> Self {
            Self {
                entry: 4608,
                inside: AtomicUsize::new(0),
                most: AtomicUsize::new(0),
                rendezvous,
                gates: Vec::new(),
                begun: AtomicUsize::new(0),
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
            let gate = self.gates.get(self.begun.fetch_add(1, Ordering::SeqCst));
            let waits = || {
                gate.is_some_and(|open| !open.load(Ordering::SeqCst))
                    || self.most.load(Ordering::SeqCst) < self.rendezvous
            };
            let started = Instant::now();
            while waits() && started.elapsed().as_secs() < 10 {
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
            out.push((
                landed.key,
                landed.result.map(|b| b.unwrap().entry().to_vec()),
            ));
        }
        out
    }

    #[test]
    fn no_read_starts_while_the_pool_is_held() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 2, 4).unwrap();
        let (first, second) = (pool.hold(), pool.hold());
        assert!(pool.issue((0, 1)) && pool.issue((0, 2)));
        pool.burst(true);
        drop(first);
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(lock(&pool.shared).queue.len(), 2);
        drop(second);
        assert_eq!(take_all(&pool, vec![(0, 1), (0, 2)]).len(), 2);
    }

    #[test]
    fn landed_reads_are_taken_without_waiting_for_the_others() {
        // No read ends before two are inside, so one alone stays running.
        let pool = ReadAhead::start(Arc::new(Fake::new(2)), 4608, 1, 2).unwrap();
        let keys = [(0, 3), (1, 4)];
        assert!(pool.issue(keys[0]) && pool.issue(keys[1]));
        assert!(pool.take_any(&keys).is_none());
        pool.burst(true);
        while pool.pending() > 0 {
            std::thread::yield_now();
        }
        // One that is not asked for stays.
        let landed = pool.take_any(&keys[1..]).unwrap();
        assert_eq!(landed.key, (1, 4));
        let entry = landed.result.unwrap().unwrap();
        assert!(entry.entry().iter().all(|b| *b == 35));
        assert!(pool.take_any(&keys[1..]).is_none());
        assert_eq!(pool.take_any(&keys).unwrap().key, (0, 3));
    }

    #[test]
    fn a_read_a_token_waits_for_goes_before_the_queue() {
        let pool = ReadAhead {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    queue: VecDeque::new(),
                    entries: HashMap::new(),
                    free: Vec::new(),
                    begun: 0,
                    readers: 0,
                    holds: 0,
                    closed: false,
                    running: 0,
                    since: Instant::now(),
                    busy: [Duration::ZERO; 2],
                }),
                work: Condvar::new(),
                done: Condvar::new(),
            }),
            threads: Vec::new(),
            entry_bytes: 4608,
            steady: 0,
        };
        pool.issue((0, 1));
        pool.issue((0, 2));
        pool.issue_first((0, 2));
        pool.issue_first((0, 3));
        let queue: Vec<Key> = lock(&pool.shared).queue.iter().copied().collect();
        assert_eq!(queue, vec![(0, 3), (0, 2), (0, 1)]);
    }

    #[test]
    fn every_issued_read_lands_with_its_own_bytes() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 4, 0).unwrap();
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
        let pool = ReadAhead::start(source.clone(), 4608, 4, 0).unwrap();
        let keys: Vec<Key> = (0..4).map(|e| (0, e)).collect();
        for &k in &keys {
            pool.issue(k);
        }
        assert_eq!(take_all(&pool, keys).len(), 4);
        assert_eq!(source.most.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn a_discarded_read_is_dropped_and_can_be_issued_again() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 1, 0).unwrap();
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
        let pool = ReadAhead::start(Arc::new(fake), 4608, 2, 0).unwrap();
        pool.issue((1, 2));
        pool.issue((1, 3));
        let got = take_all(&pool, vec![(1, 2), (1, 3)]);
        let err = got.iter().find(|(k, _)| *k == (1, 2)).unwrap();
        assert_eq!(err.1.as_ref().unwrap_err(), "disk gone");
        assert!(got.iter().find(|(k, _)| *k == (1, 3)).unwrap().1.is_ok());
    }

    #[test]
    fn a_burst_adds_readers_and_ends_with_them() {
        let fake = Arc::new(Fake::new(3));
        let pool = ReadAhead::start(fake.clone(), 4608, 1, 3).unwrap();
        for e in 0..3 {
            pool.issue((0, e));
        }
        // No read ends before three are inside, and only one may enter. On a
        // busy machine the first one can come late.
        while fake.most.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(pool.take_any(&[(0, 0), (0, 1), (0, 2)]).is_none());
        assert_eq!(fake.most.load(Ordering::SeqCst), 1);
        pool.burst(true);
        assert_eq!(take_all(&pool, vec![(0, 0), (0, 1), (0, 2)]).len(), 3);
        assert_eq!(fake.most.load(Ordering::SeqCst), 3);

        let fake = Arc::new(Fake::new(0));
        let pool = ReadAhead::start(fake.clone(), 4608, 1, 4).unwrap();
        pool.burst(true);
        pool.burst(false);
        // Every wake-up reaches the one thread that may read.
        for e in 0..200 {
            pool.issue((1, e));
            assert_eq!(take_all(&pool, vec![(1, e)]).len(), 1);
        }
        assert_eq!(fake.most.load(Ordering::SeqCst), 1);
    }

    /// Memory of a test that a read fills, shared with the test.
    struct Filled(Arc<Mutex<Vec<u8>>>, Vec<u8>);

    impl Target for Filled {
        fn bytes(&mut self) -> &mut [u8] {
            &mut self.1
        }
    }

    impl Drop for Filled {
        fn drop(&mut self) {
            self.0.lock().unwrap().clone_from(&self.1);
        }
    }

    fn target(memory: &Arc<Mutex<Vec<u8>>>) -> Box<dyn Target> {
        Box::new(Filled(memory.clone(), memory.lock().unwrap().clone()))
    }

    #[test]
    fn a_read_with_a_target_fills_it_and_no_buffer() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 2, 0).unwrap();
        let memory: Vec<_> = (0..4)
            .map(|_| Arc::new(Mutex::new(vec![255u8; 4608])))
            .collect();
        let reads = (0..4u32).zip(&memory).map(|(e, m)| ((2, e), target(m)));
        pool.issue_into(reads.collect(), &[]);
        let mut remaining: Vec<Key> = (0..4).map(|e| (2, e)).collect();
        while !remaining.is_empty() {
            let landed = pool.wait_any(&remaining).unwrap();
            remaining.retain(|k| *k != landed.key);
            assert!(landed.result.unwrap().is_none());
            // The pool has let go of the memory by the time it says so.
            let memory = memory[landed.key.1 as usize].lock().unwrap();
            assert!(memory.iter().all(|&b| b == (62 + landed.key.1) as u8));
        }
        assert!(lock(&pool.shared).free.is_empty());
    }

    #[test]
    fn a_discard_leaves_reads_with_a_target() {
        // The one reader waits in a read that needs a second one.
        let fake = Arc::new(Fake::new(2));
        let pool = ReadAhead::start(fake.clone(), 4608, 1, 1).unwrap();
        let memory: Vec<_> = (0..4)
            .map(|_| Arc::new(Mutex::new(vec![255u8; 4608])))
            .collect();
        pool.issue_into(vec![((1, 0), target(&memory[0]))], &[]);
        let waited = Instant::now();
        while !matches!(
            lock(&pool.shared).entries.get(&(1, 0)),
            Some(Slot::Reading { in_place: true, .. })
        ) {
            assert!(waited.elapsed().as_secs() < 10);
            std::thread::yield_now();
        }
        pool.issue_into(vec![((1, 2), target(&memory[2]))], &[]);
        pool.issue_into(vec![((1, 1), target(&memory[1]))], &[]);
        pool.issue_into(vec![((1, 3), target(&memory[3]))], &[(1, 1)]);
        assert_eq!(pool.discard_layer(1), 0);
        let queue: Vec<Key> = lock(&pool.shared).queue.iter().copied().collect();
        assert_eq!(queue, vec![(1, 1), (1, 3), (1, 2)]);
        // A second read lets the first one end.
        pool.burst(true);
        let mut remaining: Vec<Key> = (0..4).map(|e| (1, e)).collect();
        while !remaining.is_empty() {
            let landed = pool.wait_any(&remaining).unwrap();
            assert!(landed.result.unwrap().is_none());
            remaining.retain(|k| *k != landed.key);
            let memory = memory[landed.key.1 as usize].lock().unwrap();
            assert!(memory.iter().all(|&b| b == (31 + landed.key.1) as u8));
        }
    }

    #[test]
    fn a_discarded_read_does_not_end_a_later_one_of_the_same_expert() {
        let mut fake = Fake::new(0);
        fake.gates = vec![AtomicBool::new(false), AtomicBool::new(false)];
        let fake = Arc::new(fake);
        let pool = ReadAhead::start(fake.clone(), 4608, 2, 0).unwrap();
        let until = |done: &dyn Fn() -> bool| {
            let waited = Instant::now();
            while !done() {
                assert!(waited.elapsed().as_secs() < 5);
                std::thread::yield_now();
            }
        };
        let begun = |n| fake.begun.load(Ordering::SeqCst) == n;
        // The first read runs into a buffer of the pool when it is discarded,
        // and the second one of the same expert into memory of the test.
        pool.issue((1, 2));
        until(&|| begun(1));
        assert_eq!(pool.discard_layer(1), 1);
        let memory = Arc::new(Mutex::new(vec![255u8; 4608]));
        pool.issue_into(vec![((1, 2), target(&memory))], &[]);
        until(&|| begun(2));
        fake.gates[0].store(true, Ordering::SeqCst);
        until(&|| lock(&pool.shared).running == 1);
        assert!(pool.take_any(&[(1, 2)]).is_none());
        fake.gates[1].store(true, Ordering::SeqCst);
        let landed = pool.wait_any(&[(1, 2)]).unwrap();
        assert!(landed.result.unwrap().is_none());
        assert!(memory.lock().unwrap().iter().all(|&b| b == 33));
    }

    #[test]
    fn buffers_are_reused() {
        let pool = ReadAhead::start(Arc::new(Fake::new(0)), 4608, 1, 0).unwrap();
        for round in 0..5u32 {
            pool.issue((0, round));
            let landed = pool.wait_any(&[(0, round)]).unwrap();
            pool.recycle(landed.result.unwrap().unwrap());
        }
        // One thread and one buffer in flight at a time: one buffer made.
        assert_eq!(lock(&pool.shared).free.len(), 1);
    }
}
