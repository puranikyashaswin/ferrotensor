//! How many tokens of a draft head a step checks.
//!
//! A round with a draft head is one pass of the head over a block for every reply
//! that runs, and then one step of the model with the last token of each reply and
//! the proposals after it. A proposal is right with some chance: the head says how
//! sure it is, and the rounds before say how often it was right when it was that
//! sure. A row more makes the step longer, by what the device was measured to take
//! at the start. [`Drafting::pick`] checks the proposals that give the most tokens a
//! second for all replies together, so that a full server does not spend its time on
//! proposals that are likely wrong.

use ferrotensor_graph::paged::Proposal;

/// Seconds by the number of rows, as measured, with straight lines between.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Curve(Vec<(usize, f64)>);

impl Curve {
    /// Adds what `rows` took, with more rows than any before. A longer step is never
    /// taken to be shorter.
    pub(super) fn add(&mut self, rows: usize, seconds: f64) {
        let before = self.0.last().map_or(0.0, |(_, s)| *s);
        self.0.push((rows, seconds.max(before)));
    }

    /// The seconds that `rows` take: past the last measurement, as many more as the
    /// rows are.
    pub(super) fn at(&self, rows: usize) -> f64 {
        let next = self.0.partition_point(|(r, _)| *r < rows);
        match (next.checked_sub(1).map(|i| self.0[i]), self.0.get(next)) {
            (_, Some(&(r, s))) if r == rows => s,
            (Some((r0, s0)), Some(&(r1, s1))) => {
                s0 + (s1 - s0) * (rows - r0) as f64 / (r1 - r0) as f64
            }
            (None, Some(&(_, s))) => s,
            (Some((r, s)), None) => s * rows as f64 / r as f64,
            (None, None) => 0.0,
        }
    }
}

/// How sure the head is, in parts of this many.
const PARTS: usize = 10;

/// How often proposals were right, by how sure the head was of them.
#[derive(Debug, Clone)]
struct Chances {
    /// Proposals looked at and right ones, those long ago counting less.
    seen: [(f64, f64); PARTS],
}

impl Chances {
    /// The share of the weight that an earlier proposal keeps with each later one.
    const KEEP: f64 = 0.98;

    fn new() -> Self {
        // The head is taken at its word until a few proposals say otherwise.
        let seen = std::array::from_fn(|i| {
            let sure = (i as f64 + 0.5) / PARTS as f64;
            (4.0, 4.0 * sure)
        });
        Self { seen }
    }

    fn part(sure: f32) -> usize {
        ((sure * PARTS as f32) as usize).min(PARTS - 1)
    }

    fn of(&self, sure: f32) -> f64 {
        let (seen, right) = self.seen[Self::part(sure)];
        right / seen
    }

    fn learn(&mut self, sure: f32, right: bool) {
        let entry = &mut self.seen[Self::part(sure)];
        entry.0 = entry.0 * Self::KEEP + 1.0;
        entry.1 = entry.1 * Self::KEEP + f64::from(u8::from(right));
    }
}

/// A reply that a round drafts for.
#[derive(Debug, Clone, Copy)]
pub(super) struct Drafted<'a> {
    pub(super) proposals: &'a [Proposal],
    /// Whether its tokens are the likeliest ones and not drawn.
    pub(super) greedy: bool,
}

/// What the rounds so far say, and what the device takes for a round.
#[derive(Debug, Clone)]
pub(super) struct Drafting {
    /// A step of the model, by its rows.
    step: Curve,
    /// A pass of the head, by the replies it drafts for.
    pass: Curve,
    /// Of replies that take the likeliest token, and of those that draw.
    chances: [Chances; 2],
    /// The tokens and the checked proposals of a reply in a round, on average.
    tokens: f64,
    checked: f64,
    /// Rounds without the head since the last one with it.
    skipped: usize,
}

impl Drafting {
    /// How much of an average the last round makes up.
    const NEW: f64 = 0.05;
    /// The rounds after which a head that did not pay is tried again.
    const TRY_AGAIN: usize = 32;

    pub(super) fn new(step: Curve, pass: Curve) -> Self {
        Self {
            step,
            pass,
            chances: [Chances::new(), Chances::new()],
            tokens: 4.0,
            checked: 7.0,
            skipped: 0,
        }
    }

    fn chances(&mut self, greedy: bool) -> &mut Chances {
        &mut self.chances[usize::from(!greedy)]
    }

    /// Whether a round with the head is likely to give `replies` replies more tokens a
    /// second than a step without it, beside `beside` rows of prompts.
    pub(super) fn pays(&mut self, replies: usize, beside: usize) -> bool {
        let n = replies as f64;
        let rows = beside + (n * (1.0 + self.checked)).round() as usize;
        let with = n * self.tokens / (self.pass.at(replies) + self.step.at(rows));
        let without = n / self.step.at(replies + beside);
        if with >= without || self.skipped + 1 >= Self::TRY_AGAIN {
            self.skipped = 0;
            return true;
        }
        self.skipped += 1;
        false
    }

    /// How many proposals of each of `drafted` the next step checks, beside `beside` rows
    /// of prompts and `replies` last tokens.
    pub(super) fn pick(
        &mut self,
        drafted: &[Drafted<'_>],
        (replies, beside): (usize, usize),
    ) -> Vec<usize> {
        // The chance that a proposal is taken: that it and all before it are right.
        let mut taken: Vec<(f64, usize)> = Vec::new();
        for (i, reply) in drafted.iter().enumerate() {
            let chances = self.chances(reply.greedy);
            let mut chance = 1.0;
            for proposal in reply.proposals {
                chance *= chances.of(proposal.sure);
                taken.push((chance, i));
            }
        }
        // The likeliest first; those of one reply stay in their order.
        taken.sort_by(|a, b| b.0.total_cmp(&a.0));
        let pass = self.pass.at(drafted.len());
        let rows = replies + beside;
        let mut tokens = replies as f64;
        let mut best = (tokens / (pass + self.step.at(rows)), 0);
        for (i, (chance, _)) in taken.iter().enumerate() {
            tokens += chance;
            let rate = tokens / (pass + self.step.at(rows + i + 1));
            if rate > best.0 {
                best = (rate, i + 1);
            }
        }
        let mut picked = vec![0; drafted.len()];
        for (_, i) in &taken[..best.1] {
            picked[*i] += 1;
        }
        picked
    }

    /// Learns from a round: of the proposals `checked` the first `right` were right, and
    /// the next one, if there is one, was wrong.
    pub(super) fn learn(&mut self, checked: Drafted<'_>, right: usize) {
        let chances = self.chances(checked.greedy);
        for (i, proposal) in checked.proposals.iter().enumerate().take(right + 1) {
            chances.learn(proposal.sure, i < right);
        }
        let mean = |old: f64, new: usize| old + Self::NEW * (new as f64 - old);
        self.tokens = mean(self.tokens, right + 1);
        self.checked = mean(self.checked, checked.proposals.len());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn curve(points: &[(usize, f64)]) -> Curve {
        let mut curve = Curve::default();
        points.iter().for_each(|&(r, s)| curve.add(r, s));
        curve
    }

    fn sure(shares: &[f32]) -> Vec<Proposal> {
        let one = |(id, &sure): (usize, &f32)| Proposal {
            id: id as u32,
            sure,
        };
        shares.iter().enumerate().map(one).collect()
    }

    fn greedy(proposals: &[Proposal]) -> Drafted<'_> {
        Drafted {
            proposals,
            greedy: true,
        }
    }

    #[test]
    fn a_curve_goes_through_what_was_measured() {
        let c = curve(&[(1, 2.0), (4, 5.0), (8, 4.0)]);
        assert_eq!(c.at(1), 2.0);
        assert_eq!(c.at(2), 3.0);
        assert_eq!(c.at(4), 5.0);
        // More rows are never taken to be faster.
        assert_eq!(c.at(8), 5.0);
        assert_eq!(c.at(16), 10.0);
        assert_eq!(c.at(0), 2.0);
        assert_eq!(Curve::default().at(3), 0.0);
    }

    #[test]
    fn one_reply_checks_as_many_as_pay_for_their_rows() {
        // A step of one row takes 20 ms, and every row more 1 ms.
        let step = curve(&[(1, 0.020), (101, 0.120)]);
        let mut d = Drafting::new(step, curve(&[(1, 0.005), (8, 0.012)]));
        let good = sure(&[0.96; 15]);
        assert_eq!(d.pick(&[greedy(&good)], (1, 0)), [15]);
        let bad = sure(&[0.04; 15]);
        assert_eq!(d.pick(&[greedy(&bad)], (1, 0)), [1]);
        // It ends before the proposal that the head doubts, whatever comes after it.
        let doubt = sure(&[0.96, 0.96, 0.96, 0.01, 0.96, 0.96]);
        assert_eq!(d.pick(&[greedy(&doubt)], (1, 0)), [3]);
        assert_eq!(d.pick(&[], (1, 0)), [0usize; 0]);
    }

    #[test]
    fn replies_share_the_rows_by_their_chances() {
        let step = curve(&[(1, 0.020), (1001, 1.020)]);
        let mut d = Drafting::new(step, curve(&[(1, 0.005), (8, 0.012)]));
        let (good, bad) = (sure(&[0.96; 15]), sure(&[0.25; 15]));
        let picked = d.pick(&[greedy(&good), greedy(&bad)], (2, 0));
        assert!(picked[0] > 3 * picked[1], "{picked:?}");
        // Many replies fill the step, so each checks fewer.
        let many = vec![greedy(&good); 32];
        let crowded = d.pick(&many, (32, 0));
        assert!(crowded.iter().all(|&k| k <= picked[0]), "{crowded:?}");
        assert!(crowded.iter().any(|&k| k > 0));
    }

    #[test]
    fn a_head_that_is_wrong_is_asked_less_and_tried_again() {
        let step = curve(&[(1, 0.020), (4, 0.030), (16, 0.040), (256, 0.300)]);
        let mut d = Drafting::new(step, curve(&[(1, 0.005), (8, 0.012)]));
        assert!(d.pays(1, 0));
        let proposals = sure(&[0.95; 7]);
        for _ in 0..200 {
            d.learn(greedy(&proposals), 0);
        }
        let waits: Vec<bool> = (0..64).map(|_| d.pays(1, 0)).collect();
        assert_eq!(waits.iter().filter(|w| **w).count(), 2, "{waits:?}");
        // What it says is now taken for what it was worth, for this kind of reply only.
        assert!(d.pick(&[greedy(&proposals)], (1, 0))[0] <= 1);
        let drawn = Drafted {
            proposals: &proposals,
            greedy: false,
        };
        assert_eq!(d.pick(&[drawn], (1, 0)), [7]);
        for _ in 0..200 {
            d.learn(greedy(&proposals), 7);
        }
        assert!(d.pays(1, 0));
        assert_eq!(d.pick(&[greedy(&proposals)], (1, 0)), [7]);
    }
}
