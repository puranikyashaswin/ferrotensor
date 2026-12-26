//! How much the experts of a layer are in use.
//!
//! Resident routing keeps the experts in slots that a layer asked for most,
//! and the uses of a token long ago count less than those of the last. An
//! expert is a number and a token is a tick of a counter that the caller owns.

use std::collections::HashMap;

/// The decayed use count of each expert of one layer: every use adds to
/// it, and the sum halves every half-life.
#[derive(Clone, Debug)]
pub(crate) struct UseScores {
    /// Per expert: the count as of the tick of its last use, and that tick.
    seen: HashMap<u32, (f64, u64)>,
    /// The factor of one tick.
    decay: f64,
}

impl UseScores {
    /// Empty counts for the given half-life, in ticks.
    pub(crate) fn new(half_life: u32) -> Self {
        Self {
            seen: HashMap::new(),
            decay: 0.5_f64.powf(1.0 / f64::from(half_life.max(1))),
        }
    }

    /// Adds `amount`, not negative, to the count of `expert` at `tick`.
    pub(crate) fn add(&mut self, expert: u32, tick: u64, amount: f64) {
        let decay = self.decay;
        let entry = self.seen.entry(expert).or_insert((0.0, tick));
        entry.0 = entry.0 * decay.powi(gap(tick, entry.1)) + amount;
        entry.1 = tick;
    }

    /// The count of `expert` as of `tick`; 0 for one that was never used.
    pub(crate) fn score(&self, expert: u32, tick: u64) -> f64 {
        self.seen.get(&expert).map_or(0.0, |&(count, last)| {
            count * self.decay.powi(gap(tick, last))
        })
    }

    /// The count as a key that sorts like the count: a count is never
    /// negative or not a number, and for those the bits of an `f64` sort as
    /// the numbers do.
    pub(crate) fn rank(&self, expert: u32, tick: u64) -> u64 {
        self.score(expert, tick).to_bits()
    }
}

/// Ticks from `last` to `tick`, as the exponent of a decay.
fn gap(tick: u64, last: u64) -> i32 {
    i32::try_from(tick.saturating_sub(last)).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::UseScores;

    #[test]
    fn a_count_halves_after_one_half_life_and_uses_add_up() {
        let mut scores = UseScores::new(16);
        scores.add(7, 10, 1.0);
        assert!((scores.score(7, 10) - 1.0).abs() < 1e-12);
        assert!((scores.score(7, 10 + 16) - 0.5).abs() < 1e-12);
        // A second use one half-life later: 0.5 left of the first, plus 1.
        scores.add(7, 10 + 16, 1.0);
        assert!((scores.score(7, 10 + 16) - 1.5).abs() < 1e-12);
        assert_eq!(scores.score(8, 10), 0.0);
    }

    #[test]
    fn ranks_sort_like_the_counts() {
        let mut scores = UseScores::new(4);
        scores.add(1, 1, 1.0);
        scores.add(2, 1, 1.0);
        scores.add(2, 2, 1.0);
        assert!(scores.rank(3, 2) < scores.rank(1, 2));
        assert!(scores.rank(1, 2) < scores.rank(2, 2));
        // 1 has decayed more than 2 by tick 30, and both less than before.
        assert!(scores.rank(1, 30) < scores.rank(1, 2));
        assert!(scores.rank(1, 30) < scores.rank(2, 30));
    }
}
