//! Resident routing: a decode in which a layer runs the wanted experts that
//! sit in a slot at once, and reads the heaviest of the others inside the pass
//! (see late.rs), so that a token waits little for the SSD.
//!
//! Per layer the router gives the experts it wants and their weights, exactly
//! as without the mode. A missing expert that is not read adds nothing.
//!
//! What stays in the slots is decided by the routing weight that each expert
//! was wanted with, summed over the tokens of the prompt and the reply and
//! halved every [`ResidentOptions::half_life`] tokens.

use super::super::expert_policy::UseScores;
use super::super::read_ahead::{Key, ReadAhead};
use super::super::Qwen4Error;
use super::{take_loads, Layer, SlotTable, StepTally};
use ferrotensor_backend::{MoeRouting, WgpuContext};
use std::cmp::Reverse;
use std::collections::HashMap;

/// The settings of resident routing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidentOptions {
    /// Tokens after which a routing weight counts half as much for what stays
    /// in the slots, at least 1.
    pub half_life: u32,
    /// An expert that came late gets a slot when it is worth more than this
    /// many times the one it pushes out. Most of the swaps that 1 lets through
    /// are between two experts of nearly the same value.
    pub load_gain: f32,
    /// The most missing experts of one layer that a pass reads, over all rows
    /// of a [`wide_step`](super::Qwen4Model::wide_step), at least 1. They run
    /// on the input that their own layer had, and are added to the streams
    /// some layers later.
    pub late: usize,
    /// An expert is read only when its share of the routing weight of its
    /// layer is at least this, 0 to 1.
    pub late_floor: f32,
    /// The layers that run between a layer and the sum of what it missed. The
    /// GPU works during the reads of a layer only when this is 1 or more. 0
    /// is exact when `late` is the number of picks times the rows of a pass
    /// and `late_floor` is 0.
    pub late_delay: usize,
    /// Threads that read the late experts of a pass together.
    pub readers: usize,
}

impl Default for ResidentOptions {
    fn default() -> Self {
        Self {
            half_life: 32,
            load_gain: 2.0,
            late: 8,
            late_floor: 0.12,
            late_delay: 1,
            readers: 4,
        }
    }
}

/// What resident routing did in one token, summed over the layers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResidentToken {
    /// Layers that routed.
    pub layers: u32,
    /// Experts the router wanted.
    pub picks: u32,
    /// Wanted experts that no slot held.
    pub substituted: u32,
    /// Router probability (the softmax over all experts) of the wanted
    /// experts that no slot held.
    pub missing_mass: f64,
    /// The same as a share of the probability of the exact top-k.
    pub missing_share: f64,
    /// The part of `missing_share` that ran late, inside this token. The rest
    /// never ran.
    pub late_share: f64,
    /// Bytes read for late experts.
    pub loaded_bytes: u64,
}

/// What the router of one layer wanted for one token and what ran of it,
/// judged with the slots that the layer had. It counts for the token and for
/// the values of the experts only once [`Resident::count`] has it, so a row of
/// a pass that is taken back leaves nothing.
#[derive(Clone, Debug, Default)]
pub(super) struct Judged {
    pub(super) layer: usize,
    pub(super) wanted: MoeRouting,
    /// The experts that ran at once.
    used: Vec<u32>,
    /// The wanted experts that no slot held, by their number in `wanted`.
    missing: Vec<usize>,
    missing_mass: f64,
    missing_share: f64,
    /// The part of `missing_share` that came late.
    pub(super) late_share: f64,
}

impl Judged {
    #[cfg(test)]
    pub(super) fn of(layer: usize, wanted: MoeRouting, missing: Vec<usize>) -> Self {
        Self {
            layer,
            wanted,
            missing,
            ..Self::default()
        }
    }

    /// The routing weight of the layer.
    pub(super) fn total(&self) -> f32 {
        self.wanted.weights.iter().sum()
    }

    /// The missing experts with their routing weights.
    fn missing(&self) -> impl Iterator<Item = (u32, f32)> + '_ {
        let of = |&i: &usize| Some((*self.wanted.experts.get(i)?, *self.wanted.weights.get(i)?));
        self.missing.iter().filter_map(of)
    }
}

/// An expert that runs late, with its routing weight in each row that wanted
/// it.
#[derive(Debug, PartialEq)]
pub(super) struct Late {
    pub(super) key: Key,
    pub(super) rows: Vec<(usize, f32)>,
}

/// Chooses the missing experts that one layer reads. `routes` has what each row
/// wanted of it, and `chances[r]` is how often row `r` is kept. The value of an
/// expert is the sum over the rows of the chance times the square of its share
/// of the routing weight; the most valuable go first, equal ones in the order
/// of their numbers. At most `late` are read, and none with less value than an
/// expert with a share of `late_floor` in a row that is sure to stay.
pub(super) fn choose_late(
    routes: &[Judged],
    chances: &[f32],
    options: &ResidentOptions,
) -> Vec<Late> {
    struct Candidate {
        late: Late,
        value: f32,
        weight: f32,
    }
    let mut found: Vec<Candidate> = Vec::new();
    for (row, (route, chance)) in routes.iter().zip(chances).enumerate() {
        let total = route.total();
        for (expert, weight) in route.missing() {
            let key = (route.layer, expert);
            let share = weight / total;
            let (value, expected) = (chance * share * share, chance * weight);
            if let Some(held) = found.iter_mut().find(|c| c.late.key == key) {
                held.late.rows.push((row, weight));
                held.value += value;
                held.weight += expected;
            } else {
                found.push(Candidate {
                    late: Late {
                        key,
                        rows: vec![(row, weight)],
                    },
                    value,
                    weight: expected,
                });
            }
        }
    }
    found.sort_by(|a, b| {
        let order = b.value.total_cmp(&a.value);
        order.then(a.late.key.cmp(&b.late.key))
    });
    let floor = options.late_floor * options.late_floor;
    let is_worth_it = |c: &Candidate| c.weight > 0.0 && c.value >= floor;
    let heavy = found.into_iter().filter(is_worth_it);
    heavy.take(options.late).map(|c| c.late).collect()
}

/// What a layer that the GPU routed wanted, and the router logits it had.
pub(super) struct LayerRoute {
    pub(super) wanted: MoeRouting,
    pub(super) logits: Vec<f32>,
}

/// The value of each expert of one layer: the decayed sum of the weights it
/// was wanted with, over the tokens that the layer has routed.
#[derive(Clone)]
pub(super) struct Wanted {
    scores: UseScores,
    tick: u64,
}

impl Wanted {
    pub(super) fn new(half_life: u32) -> Self {
        Self {
            scores: UseScores::new(half_life),
            tick: 0,
        }
    }

    pub(super) fn observe(&mut self, routing: &MoeRouting) {
        self.tick += 1;
        for (&expert, &weight) in routing.experts.iter().zip(&routing.weights) {
            self.scores
                .add(expert, self.tick, f64::from(weight.max(0.0)));
        }
    }

    /// The value as a key that sorts like it; 0 for an expert that no token
    /// wanted.
    pub(super) fn rank(&self, expert: u32) -> u64 {
        self.scores.rank(expert, self.tick)
    }

    /// The experts that a pool of `slots` keeps after these tokens, the most
    /// valuable first. One with room for all `experts` holds all of them.
    fn best(&self, experts: usize, slots: usize) -> Vec<u32> {
        let mut best: Vec<u32> = (0..experts as u32)
            .filter(|&e| slots >= experts || self.rank(e) > 0)
            .collect();
        best.sort_by_key(|&e| (Reverse(self.rank(e)), e));
        best.truncate(slots);
        best
    }
}

/// Resident routing of one model: the settings, whether the steps use it now
/// and what the current token has asked for.
pub(super) struct Resident {
    options: ResidentOptions,
    active: bool,
    /// Experts per layer.
    experts: usize,
    wanted: Vec<Wanted>,
    /// Per layer: the experts that the last token ran at once.
    ran: Vec<Vec<u32>>,
    token: ResidentToken,
    /// Whether a token has begun and not ended: a pass that begins now runs
    /// it again.
    open: bool,
}

impl Resident {
    pub(super) fn new(options: ResidentOptions, layers: usize, experts: usize) -> Self {
        Self {
            options,
            active: false,
            experts,
            wanted: vec![Wanted::new(options.half_life); layers],
            ran: vec![Vec::new(); layers],
            token: ResidentToken::default(),
            open: false,
        }
    }

    pub(super) fn is_active(&self) -> bool {
        self.active
    }

    /// The options, when the mode is on.
    pub(super) fn active_options(&self) -> Option<ResidentOptions> {
        self.active.then_some(self.options)
    }

    /// Counts what the exact routing of one token picks in `layer`, while
    /// the mode is off: the prompt decides which experts the slots start
    /// with.
    pub(super) fn observe(&mut self, layer: usize, routing: &MoeRouting) {
        self.wanted[layer].observe(routing);
    }

    /// Turns the mode on. The slots of every layer get the experts that the
    /// tokens so far wanted most; the ones that no slot holds are read now.
    /// Returns the bytes read.
    pub(super) fn start(
        &mut self,
        ctx: &WgpuContext,
        pool: &ReadAhead,
        layers: &mut [Layer],
    ) -> Result<u64, Qwen4Error> {
        self.halt();
        let mut tally = StepTally::default();
        for (l, layer) in layers.iter_mut().enumerate() {
            pool.discard_layer(l);
            let moe = &mut layer.moe;
            let best = self.wanted[l].best(self.experts, moe.table.expert_of.len());
            let loads = moe.table.fill(&best);
            for &(_, expert) in &loads {
                pool.issue_first((l, expert));
            }
            if let Err(e) = take_loads(ctx, pool, &moe.experts, l, &loads, &mut tally) {
                // The table names experts whose bytes never came.
                moe.table.fill(&[]);
                return Err(e);
            }
        }
        self.active = true;
        Ok(tally.bytes)
    }

    /// Turns the mode off. What was wanted so far still counts.
    pub(super) fn stop(&mut self, pool: &ReadAhead) {
        for l in 0..self.wanted.len() {
            pool.discard_layer(l);
        }
        self.halt();
    }

    /// Forgets the tokens so far, for a new sequence.
    pub(super) fn forget(&mut self) {
        self.wanted.fill(Wanted::new(self.options.half_life));
    }

    fn halt(&mut self) {
        self.active = false;
        self.ran.iter_mut().for_each(Vec::clear);
        self.token = ResidentToken::default();
        self.open = false;
    }

    /// The experts that the last token ran at once in `layer`.
    pub(super) fn ran(&self, layer: usize) -> &[u32] {
        self.ran.get(layer).map_or(&[], Vec::as_slice)
    }

    /// What the token that ran last did.
    pub(super) fn token(&self) -> ResidentToken {
        self.token
    }

    /// Before a token, or a pass that runs an open one again.
    pub(super) fn begin_token(&mut self) {
        if !std::mem::replace(&mut self.open, true) {
            self.token = ResidentToken::default();
        }
    }

    /// After a token.
    pub(super) fn end_token(&mut self) {
        self.open = false;
    }

    /// Judges what the router of `layer` wanted for one row, with the slots
    /// as they are now. Nothing changes.
    fn judge_row(layer: usize, table: &SlotTable, route: LayerRoute) -> Judged {
        let LayerRoute { wanted, logits } = route;
        let is_held = |i: &usize| table.slot_of.contains_key(&wanted.experts[*i]);
        let (held, missing): (Vec<usize>, Vec<usize>) =
            (0..wanted.experts.len()).partition(is_held);
        let (missing_mass, missing_share) = if missing.is_empty() {
            (0.0, 0.0)
        } else {
            // The probabilities of the exact router.
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp = |logit: f32| f64::from(logit - max).exp();
            let of = |i: usize| {
                logits
                    .get(wanted.experts[i] as usize)
                    .map_or(0.0, |&v| exp(v))
            };
            let total: f64 = logits.iter().map(|&v| exp(v)).sum();
            let picked: f64 = (0..wanted.experts.len()).map(of).sum();
            let gone: f64 = missing.iter().map(|&i| of(i)).sum();
            (gone / total, gone / picked)
        };
        Judged {
            layer,
            used: held.iter().map(|&i| wanted.experts[i]).collect(),
            missing,
            missing_mass,
            missing_share,
            late_share: 0.0,
            wanted,
        }
    }

    /// Counts a layer of the token: its experts are used now.
    fn count_layer(&mut self, judged: Judged, table: &mut SlotTable, tally: &mut StepTally) {
        let layer = judged.layer;
        self.wanted[layer].observe(&judged.wanted);
        let picks = u32::try_from(judged.wanted.experts.len()).unwrap_or(u32::MAX);
        let misses = u32::try_from(judged.missing.len()).unwrap_or(u32::MAX);
        table.hits += u64::from(picks - misses);
        table.misses += u64::from(misses);
        tally.hits += picks - misses;
        tally.misses += misses;
        self.ran[layer] = judged.used;
        self.token.layers += 1;
        self.token.picks += picks;
        self.token.substituted += misses;
        self.token.missing_mass += judged.missing_mass;
        self.token.missing_share += judged.missing_share;
        self.token.late_share += judged.late_share;
    }

    /// Judges `routes`, what the GPU routed for each row in layer `l`.
    pub(super) fn judge(
        l: usize,
        routes: Vec<LayerRoute>,
        layers: &[Layer],
    ) -> Result<Vec<Judged>, Qwen4Error> {
        let layer = layers.get(l);
        let layer = layer.ok_or_else(|| Qwen4Error(format!("a route of layer {l}")))?;
        let judge = |route| Self::judge_row(l, &layer.moe.table, route);
        Ok(routes.into_iter().map(judge).collect())
    }

    /// Counts what [`judge`](Self::judge) returned for the layers of a token
    /// that stays.
    pub(super) fn count(
        &mut self,
        routes: Vec<Judged>,
        layers: &mut [Layer],
        tally: &mut StepTally,
    ) {
        for route in routes {
            if let Some(layer) = layers.get_mut(route.layer) {
                self.count_layer(route, &mut layer.moe.table, tally);
            }
        }
    }

    /// Gives those of the experts `late` a slot that are worth more than the
    /// gain times the least valuable expert of their layer, the most valuable
    /// first. Returns the slots to write. `route` is what the first row of the
    /// pass, which always stays, wanted in the layer, and it is the only one
    /// whose use counts here: the slots do not tell which drafts ran.
    pub(super) fn keep_late(
        &self,
        layers: &mut [Layer],
        route: &Judged,
        late: &[Late],
    ) -> HashMap<Key, usize> {
        let mut slots = HashMap::new();
        let l = route.layer;
        let (Some(layer), Some(wanted), false) =
            (layers.get_mut(l), self.wanted.get(l), late.is_empty())
        else {
            return slots;
        };
        let mut keys: Vec<u32> = late.iter().map(|late| late.key.1).collect();
        let mut wanted = wanted.clone();
        wanted.observe(&route.wanted);
        keys.sort_by_key(|&e| (Reverse(wanted.rank(e)), e));
        let table = &mut layer.moe.table;
        // Their reads are under way, so none makes room for another.
        let mut given = Vec::with_capacity(keys.len());
        for expert in keys {
            let Some((slot, held)) = table.lowest(&wanted, &given) else {
                continue;
            };
            if is_worth_a_read(wanted.rank(expert), held, self.options.load_gain) {
                table.put(slot, expert);
                slots.insert((l, expert), slot);
                given.push(expert);
            }
        }
        slots
    }

    /// Counts `bytes` read inside the pass for late experts.
    pub(super) fn late_read(&mut self, bytes: u64) {
        self.token.loaded_bytes += bytes;
    }
}

/// Whether an expert with the key `rank` (see [`Wanted::rank`]) is worth more
/// than `gain` times the one with the key `held`. An empty slot is always
/// worth filling.
pub(super) fn is_worth_a_read(rank: u64, held: Option<u64>, gain: f32) -> bool {
    held.is_none_or(|held| f64::from_bits(rank) > f64::from_bits(held) * f64::from(gain))
}

impl SlotTable {
    /// Makes the pool hold `experts` and nothing else. Returns the (slot,
    /// expert) pairs to load.
    pub(super) fn fill(&mut self, experts: &[u32]) -> Vec<(usize, u32)> {
        for slot in 0..self.expert_of.len() {
            if self.expert_of[slot].is_some_and(|e| !experts.contains(&e)) {
                if let Some(old) = self.expert_of[slot].take() {
                    self.slot_of.remove(&old);
                }
            }
        }
        let mut loads = Vec::new();
        for &expert in experts {
            if self.slot_of.contains_key(&expert) {
                continue;
            }
            if let Some(slot) = self.expert_of.iter().position(Option::is_none) {
                self.put(slot, expert);
                loads.push((slot, expert));
            }
        }
        loads
    }

    /// The value of every slot from the lowest up, `None` for an empty one.
    pub(super) fn ranks(&self, wanted: &Wanted) -> Vec<Option<u64>> {
        let mut ranks: Vec<Option<u64>> = self
            .expert_of
            .iter()
            .map(|held| held.map(|e| wanted.rank(e)))
            .collect();
        ranks.sort_unstable();
        ranks
    }

    /// The slot of the lowest value among those that hold none of `keep`,
    /// with that value; `None` as value for an empty slot.
    fn lowest(&self, wanted: &Wanted, keep: &[u32]) -> Option<(usize, Option<u64>)> {
        (0..self.expert_of.len())
            .filter(|&s| self.expert_of[s].is_none_or(|e| !keep.contains(&e)))
            .map(|s| (s, self.expert_of[s].map(|e| wanted.rank(e))))
            .min_by_key(|&(s, value)| (value, s))
    }

    fn put(&mut self, slot: usize, expert: u32) {
        if let Some(old) = self.expert_of[slot].replace(expert) {
            self.slot_of.remove(&old);
        }
        self.slot_of.insert(expert, slot);
        self.used[slot] = self.tick;
    }

    /// Gives `expert` the slot of the lowest value, or `None` when it is in a
    /// slot already or no slot holds less.
    pub(super) fn admit(&mut self, expert: u32, wanted: &Wanted) -> Option<usize> {
        if self.slot_of.contains_key(&expert) {
            return None;
        }
        let (slot, held) = self.lowest(wanted, &[])?;
        if held >= Some(wanted.rank(expert)) {
            return None;
        }
        self.put(slot, expert);
        Some(slot)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use ferrotensor_backend::moe_route;

    const LOGITS: [f32; 6] = [2.0, 1.0, 0.5, 0.25, 0.0, -1.0];

    /// What a layer whose slots hold `held` makes of a row that wants the best
    /// three of `LOGITS`.
    fn judge(held: &[u32]) -> Judged {
        let mut table = SlotTable::new(held.len());
        table.fill(held);
        let route = LayerRoute {
            wanted: moe_route(&LOGITS, 3, true).unwrap(),
            logits: LOGITS.to_vec(),
        };
        Resident::judge_row(4, &table, route)
    }

    #[test]
    fn a_layer_with_all_wanted_experts_in_slots_misses_nothing() {
        let got = judge(&[5, 2, 1, 0]);
        assert_eq!((got.layer, got.used), (4, vec![0, 1, 2]));
        assert_eq!(got.missing, Vec::<usize>::new());
        assert_eq!((got.missing_mass, got.missing_share), (0.0, 0.0));
    }

    #[test]
    fn a_missing_expert_is_left_out_and_its_probability_counted() {
        let e = |i: usize| f64::from(LOGITS[i]).exp();
        let total: f64 = (0..6).map(e).sum();
        let picked = e(0) + e(1) + e(2);
        // 0 and 2 are missing, and 3 to 5 do not run in their place.
        let got = judge(&[1, 3, 4, 5]);
        assert_eq!(got.wanted, moe_route(&LOGITS, 3, true).unwrap());
        assert_eq!((got.used, got.missing), (vec![1], vec![0, 2]));
        assert!((got.missing_mass - (e(0) + e(2)) / total).abs() < 1e-7);
        assert!((got.missing_share - (e(0) + e(2)) / picked).abs() < 1e-7);
        // None of the wanted ones, and no expert at all: nothing runs.
        for held in [&[4, 5][..], &[]] {
            let got = judge(held);
            assert_eq!((got.used, got.missing), (vec![], vec![0, 1, 2]));
            assert!((got.missing_share - 1.0).abs() < 1e-12);
        }
    }

    fn wanted(tokens: &[&[(u32, f32)]]) -> Wanted {
        let mut wanted = Wanted::new(16);
        for token in tokens {
            wanted.observe(&MoeRouting {
                experts: token.iter().map(|p| p.0).collect(),
                weights: token.iter().map(|p| p.1).collect(),
            });
        }
        wanted
    }

    #[test]
    fn a_read_must_gain_the_given_factor() {
        let key = f64::to_bits;
        // Without a factor: anything worth more, as the order of the keys.
        assert!(is_worth_a_read(key(1.1), Some(key(1.0)), 1.0));
        assert!(!is_worth_a_read(key(1.0), Some(key(1.0)), 1.0));
        assert!(is_worth_a_read(key(0.1), Some(key(0.0)), 1.0));
        // With 2: more than twice as much, or an empty slot.
        assert!(!is_worth_a_read(key(2.0), Some(key(1.0)), 2.0));
        assert!(is_worth_a_read(key(2.1), Some(key(1.0)), 2.0));
        assert!(is_worth_a_read(key(0.1), None, 2.0));
    }

    #[test]
    fn a_pool_keeps_the_experts_with_the_most_routing_weight() {
        let mut w = wanted(&[&[(1, 0.9), (2, 0.1)], &[(3, 0.6), (4, 0.4)]]);
        assert_eq!(w.best(8, 3), vec![1, 3, 4]);
        // Fewer were wanted than there is room for.
        assert_eq!(w.best(8, 6), vec![1, 3, 4, 2]);
        // Room for all of them.
        assert_eq!(w.best(5, 5), vec![1, 3, 4, 2, 0]);
        // One half-life later the old weight counts half.
        for _ in 0..16 {
            w.observe(&MoeRouting {
                experts: vec![7],
                weights: vec![0.0],
            });
        }
        let expected = 0.9 * 0.5f64.powf(17.0 / 16.0);
        assert!((w.scores.score(1, w.tick) - expected).abs() < 1e-6);
    }

    #[test]
    fn a_filled_pool_holds_the_given_experts_and_nothing_else() {
        let mut t = SlotTable::new(3);
        t.place(&[1, 2, 3]).unwrap();
        let (kept, freed) = (t.slot_of[&2], t.slot_of[&1]);
        assert_eq!(t.fill(&[9, 2]), vec![(freed, 9)]);
        assert_eq!(t.slot_of.len(), 2);
        assert_eq!((t.slot_of[&2], t.slot_of[&9]), (kept, freed));
        assert_eq!(t.expert_of.iter().filter(|e| e.is_none()).count(), 1);
    }

    #[test]
    fn an_expert_worth_no_more_than_the_pool_is_not_admitted() {
        let w = wanted(&[&[(1, 0.5), (2, 0.3), (7, 0.2)], &[(8, 0.95), (7, 0.05)]]);
        // 7 is worth 0.24 now and 2 is worth 0.29.
        let mut t = SlotTable::new(2);
        t.fill(&[1, 2]);
        assert_eq!(t.admit(7, &w), None);
        assert_eq!(t.admit(1, &w), None);
        let slot_of_2 = t.slot_of[&2];
        assert_eq!(t.admit(8, &w), Some(slot_of_2));
        assert!(t.slot_of.contains_key(&1) && !t.slot_of.contains_key(&2));
        // An empty slot takes any expert that was wanted.
        let mut t = SlotTable::new(1);
        assert_eq!(t.admit(7, &w), Some(0));
    }
}
