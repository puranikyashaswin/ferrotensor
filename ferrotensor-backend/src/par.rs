//! Runs independent pieces of host work on the cores of the machine.

use std::sync::{Mutex, PoisonError};

/// Most threads [`map`] uses, whatever the machine has.
const MAX_THREADS: usize = 32;

/// `work(item)` for every item, in the order of `items`.
///
/// The items go out one at a time to the calling thread and to the helper
/// threads, so a slow item does not hold up the rest. With one item or one
/// core nothing is spawned. A panic in `work` panics the caller.
pub(crate) fn map<T: Send, R: Send>(items: Vec<T>, work: impl Fn(T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_THREADS)
        .min(items.len());
    if threads <= 1 {
        return items.into_iter().map(work).collect();
    }
    let queue = Mutex::new(items.into_iter().enumerate());
    let drain = || {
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
            match std::thread::Builder::new().spawn_scoped(scope, drain) {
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
    use super::map;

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
}
