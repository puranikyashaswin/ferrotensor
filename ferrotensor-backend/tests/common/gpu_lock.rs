//! A lock that makes the GPU tests of one binary run one at a time.
//!
//! The tests of a binary share one device, so the switches and counters kept
//! on it (the fusion and cooperative-matrix switches, the buffer pool, the
//! memory category) belong to whichever test ran last. Two tests on two
//! threads overwrite each other's settings and read each other's counts. Each
//! test holds [`lock`]'s guard for its whole body, so `--test-threads` of any
//! value gives the results of `--test-threads=1`.

use std::cell::RefCell;
use std::rc::{Rc, Weak};
use std::sync::{Mutex, MutexGuard, PoisonError};

static LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    /// The guard this thread holds, if any, so that a helper called from a
    /// test that already holds the lock does not wait for it.
    static HELD: RefCell<Weak<MutexGuard<'static, ()>>> = const { RefCell::new(Weak::new()) };
}

/// Proof that this thread holds the GPU lock; dropping the last one on a
/// thread releases it.
#[must_use = "the lock is released when the guard is dropped"]
pub struct GpuLock {
    _guard: Rc<MutexGuard<'static, ()>>,
}

/// Waits until no other test holds the GPU lock and takes it. A thread that
/// holds it already gets a second guard at once. A test that panicked while
/// holding the lock does not stop the others.
pub fn lock() -> GpuLock {
    HELD.with(|held| {
        if let Some(guard) = held.borrow().upgrade() {
            return GpuLock { _guard: guard };
        }
        let guard = Rc::new(LOCK.lock().unwrap_or_else(PoisonError::into_inner));
        *held.borrow_mut() = Rc::downgrade(&guard);
        GpuLock { _guard: guard }
    })
}
