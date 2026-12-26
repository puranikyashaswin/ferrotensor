//! Runs independent pieces of host work on the cores of the machine.
//!
//! The other crates of this workspace use it too. It is hidden from the docs
//! and is not a public API.

use std::cell::Cell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Mutex, PoisonError};

/// Most threads [`map`] uses, whatever the machine has.
const MAX_THREADS: usize = 32;

thread_local! {
    /// Set while this thread is working off the queue of a [`map`].
    static HELPING: Cell<bool> = const { Cell::new(false) };
}

/// Marks this thread as busy with a [`map`] until dropped, a panic included.
struct Helping(bool);

impl Helping {
    fn enter() -> Self {
        Self(HELPING.replace(true))
    }
}

impl Drop for Helping {
    fn drop(&mut self) {
        HELPING.set(self.0);
    }
}

/// `work(item)` for every item, in the order of `items`.
///
/// The items go out one at a time to the calling thread and to the helper
/// threads, so a slow item does not hold up the rest. With one item or one
/// core nothing is spawned. A `map` inside the work of a `map` that has helpers
/// stays on its own thread, because the outer one already uses the cores. A
/// panic in `work` panics the caller.
pub fn map<T: Send, R: Send>(items: Vec<T>, work: impl Fn(T) -> R + Sync) -> Vec<R> {
    map_with(items, work, || Ok(std::thread::Builder::new()))
}

/// [`map`] for work that can fail.
///
/// # Errors
/// The error of the first item, in the order of `items`, that failed, so the
/// answer does not depend on which thread finished first. A panic in `work`
/// panics the caller only when no item before it failed, as in a plain loop.
pub fn try_map<T: Send, R: Send, E: Send>(
    items: Vec<T>,
    work: impl Fn(T) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E> {
    // After a panic the results are dropped and the panic goes on, so nothing
    // that `work` left half done is used.
    map(items, |item| catch_unwind(AssertUnwindSafe(|| work(item))))
        .into_iter()
        .map(|result| result.unwrap_or_else(|panic| resume_unwind(panic)))
        .collect()
}

/// [`map`] with the source of the helper threads as a parameter, so that a test
/// can refuse them.
fn map_with<T: Send, R: Send>(
    items: Vec<T>,
    work: impl Fn(T) -> R + Sync,
    thread: impl Fn() -> std::io::Result<std::thread::Builder>,
) -> Vec<R> {
    let cores = if HELPING.get() {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    };
    let threads = cores.min(MAX_THREADS).min(items.len());
    if threads <= 1 {
        return items.into_iter().map(work).collect();
    }
    let queue = Mutex::new(items.into_iter().enumerate());
    let drain = || {
        let _helping = Helping::enter();
        let mut done = Vec::new();
        loop {
            // The queue is only read under the lock, so a poisoned lock
            // still holds a consistent iterator.
            let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((index, item)) = next else {
                return done;
            };
            done.push((index, work(item)));
        }
    };
    let mut done = std::thread::scope(|scope| {
        let mut helpers = Vec::with_capacity(threads - 1);
        for _ in 1..threads {
            match thread().and_then(|builder| builder.spawn_scoped(scope, drain)) {
                Ok(helper) => helpers.push(helper),
                // A thread that cannot start leaves its share of the queue to
                // the threads that did, the calling one included.
                Err(_) => break,
            }
        }
        let mut done = drain();
        for helper in helpers {
            match helper.join() {
                Ok(part) => done.extend(part),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        done
    });
    done.sort_by_key(|&(index, _)| index);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use super::{map, map_with, try_map};
    use std::collections::HashSet;
    use std::panic::catch_unwind;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::ThreadId;
    use std::time::Duration;

    /// The threads that eight slow items ran on.
    fn threads_of_a_map() -> HashSet<ThreadId> {
        map((0..8).collect(), |_: u32| {
            std::thread::sleep(Duration::from_millis(5));
            std::thread::current().id()
        })
        .into_iter()
        .collect()
    }

    #[test]
    fn results_keep_the_order_of_the_items() {
        let items: Vec<u64> = (0..1000).collect();
        let want: Vec<u64> = items.iter().map(|v| v * v + 1).collect();
        assert_eq!(map(items, |v| v * v + 1), want);
    }

    #[test]
    fn no_items_and_one_item() {
        assert_eq!(map(Vec::<u8>::new(), |v| v), Vec::<u8>::new());
        assert_eq!(map(vec![7u8], |v| v + 1), vec![8]);
    }

    #[test]
    fn items_can_hold_mutable_slices() {
        let mut data = vec![0u32; 100];
        let items: Vec<(usize, &mut [u32])> = data.chunks_mut(7).enumerate().collect();
        let sizes = map(items, |(i, chunk)| {
            chunk.fill(i as u32);
            chunk.len()
        });
        assert_eq!(sizes.iter().sum::<usize>(), 100);
        assert_eq!(data[0], 0);
        assert_eq!(data[7], 1);
        assert_eq!(data[99], 14);
    }

    #[test]
    fn try_map_gives_the_first_error_by_place_not_by_time() {
        let items: Vec<usize> = (0..512).collect();
        let got: Result<Vec<usize>, usize> = try_map(items.clone(), |i| match i {
            17 => {
                // Item 400 fails long before this one does.
                std::thread::sleep(Duration::from_millis(50));
                Err(i)
            }
            400 => Err(i),
            _ => Ok(i),
        });
        assert_eq!(got, Err(17));
        let all: Result<Vec<usize>, usize> = try_map(items.clone(), Ok);
        assert_eq!(all, Ok(items));
    }

    #[test]
    fn a_panic_does_not_hide_the_error_of_an_item_before_it() {
        let run = |bad: usize, panics: usize| {
            catch_unwind(|| {
                try_map((0..64).collect(), |i: usize| {
                    assert!(i != panics, "item {i}");
                    if i == bad {
                        return Err(i);
                    }
                    Ok(i)
                })
            })
        };
        assert!(matches!(run(3, 9), Ok(Err(3))), "the error comes first");
        assert!(run(9, 3).is_err(), "the panic comes first");
    }

    #[test]
    fn a_refused_thread_still_gives_the_whole_result() {
        let items: Vec<u32> = (0..100).collect();
        let want: Vec<u32> = items.iter().map(|v| v + 1).collect();
        for allowed in [0, 1] {
            let asked = AtomicUsize::new(0);
            let got = map_with(
                items.clone(),
                |v| v + 1,
                || {
                    if asked.fetch_add(1, Ordering::Relaxed) < allowed {
                        Ok(std::thread::Builder::new())
                    } else {
                        Err(std::io::Error::other("no more threads"))
                    }
                },
            );
            assert_eq!(got, want, "{allowed} helpers allowed");
        }
    }

    #[test]
    fn a_map_inside_a_map_stays_on_its_thread() {
        let stayed = map((0..8).collect(), |_: u32| {
            let outer = std::thread::current().id();
            threads_of_a_map().into_iter().all(|id| id == outer)
        });
        assert_eq!(stayed, vec![true; 8]);
    }

    #[test]
    fn only_a_map_with_helpers_holds_the_inner_one_back() {
        if std::thread::available_parallelism().map_or(1, usize::from) < 2 {
            return;
        }
        // One item starts no helper, so the map inside it gets the cores.
        let inner = map(vec![()], |()| threads_of_a_map());
        assert!(inner[0].len() > 1);
        // The mark ends with the map that set it.
        map((0..8).collect(), |i: u32| i);
        assert!(threads_of_a_map().len() > 1);
    }
}
