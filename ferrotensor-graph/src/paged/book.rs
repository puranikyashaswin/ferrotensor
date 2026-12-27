//! Which sequence owns which pages of a cache, and what is kept for the prompts
//! to come. All of it is host-side bookkeeping: the device only sees the places.
//!
//! Every layer of a [`Group`] sees the same window of positions, so the layers of
//! a group store a position at the same place. A sequence owns a page for every
//! [`PAGE`] positions of a group without a window, and only the last pages of a
//! group with one. Groups whose pages have the same size take them from one pool,
//! so the memory goes to whichever group needs it: long conversations need pages of
//! the groups without a window, and many short ones those of the others.
//!
//! At the end of a prompt and at the end of a reply the state of a sequence can be
//! kept ([`PageBook::keep`]): its tokens and a share in its pages, which costs no
//! copy. A later prompt that starts with the same tokens takes the pages over and
//! runs only the rest ([`PageBook::begin`]). A page is written by the one sequence
//! that got it from the free list; a sequence that starts in the middle of a kept
//! page gets a copy of it.
//!
//! Some models also have layers that keep one state of the whole sequence, which every
//! token changes ([`PageBook::with_states`]). Each kept state has a place for these, and
//! each running sequence two: a step reads the one and writes the other, so that it can run
//! again until its tokens are taken. A prompt can only go on from a kept state whose tokens
//! it has all of, since such a state cannot go back.
//!
//! A kept state goes when its pages are needed: first those of a turn whose
//! conversation has gone on, then the one used longest ago. The two states of a
//! turn stay together, since a client may send the reply back as the model wrote
//! it or without its reasoning, and then the prompt parts from it at the start.

use ferrotensor_backend::{PagedSpan, PAGE};

/// Pages before the window that a sequence still owns, so that a prompt which
/// leaves a kept state a little before its end can still take it over.
const SLACK: usize = 4;

/// The fewest tokens that make it worth keeping a state where prompts part.
const MIN_BRANCH: usize = 256;

/// The most states kept: each new prompt is compared with all of them.
const MAX_KEPT: usize = 512;

/// A page to copy before the next step: its group, and from where to where.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageCopy {
    /// The group of layers.
    pub group: usize,
    /// The place of the page that is shared.
    pub from: u32,
    /// The place of the copy.
    pub to: u32,
}

/// What the layers that keep a state of a whole sequence have at one place, to copy to
/// another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateCopy {
    /// The place of the state that stays.
    pub from: u32,
    /// The place of the copy.
    pub to: u32,
}

/// The places of a sequence's pages in one group, by the number of the page in the
/// sequence; `None` for a page that is behind the window.
type Places = Vec<Option<u32>>;

/// A group of layers that store a position at the same place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Group {
    /// How many positions a row sees, itself included; `None` for all.
    pub window: Option<usize>,
    /// The pool that its pages come from.
    pub pool: usize,
    /// Whether this group lags the main sequence by 1 position (as an autoregressive
    /// draft head whose position `p` pairs `(streams_p, token_{p+1})`).
    pub draft: bool,
}

impl Group {
    /// Positions filled in this group when the sequence holds `len` tokens.
    fn filled_len(self, len: usize) -> usize {
        if self.draft {
            len.saturating_sub(1)
        } else {
            len
        }
    }

    /// The first page that a row at position `next` sees, or needs to keep.
    fn first_page(self, next: usize, slack: usize) -> usize {
        match self.window {
            Some(window) => ((next + 1).saturating_sub(window) / PAGE).saturating_sub(slack),
            None => 0,
        }
    }

    /// The most pages a sequence of `total` positions owns that runs at most
    /// `chunk` of them in a step.
    fn most(self, total: usize, chunk: usize) -> usize {
        let all = self.filled_len(total).div_ceil(PAGE);
        match self.window {
            Some(window) => all.min((window + chunk).div_ceil(PAGE) + 1 + SLACK),
            None => all,
        }
    }
}

/// Pages of one size.
#[derive(Debug, Default)]
struct Pool {
    /// How many sequences and kept states share each page.
    holders: Vec<u32>,
    free: Vec<u32>,
    /// Pages that the running sequences may come to own.
    reserved: usize,
}

impl Pool {
    fn grow(&mut self, pages: usize) {
        let new = self.holders.len()..pages.max(self.holders.len());
        self.holders.resize(new.end, 0);
        // The lowest place is taken first.
        let places = new.rev().filter_map(|p| u32::try_from(p).ok());
        self.free.splice(0..0, places);
    }

    /// A page that nothing holds, held by the caller from now on.
    fn take(&mut self) -> Option<u32> {
        let place = self.free.pop()?;
        self.holders[place as usize] = 1;
        Some(place)
    }

    fn share(&mut self, place: u32) {
        self.holders[place as usize] += 1;
    }

    fn release(&mut self, place: u32) {
        let holders = &mut self.holders[place as usize];
        *holders -= 1;
        if *holders == 0 {
            self.free.push(place);
        }
    }

    fn held(&self) -> usize {
        self.holders.len() - self.free.len()
    }
}

/// A sequence that runs: its tokens in the cache and where they are.
#[derive(Debug, Default)]
pub struct Sequence {
    ids: Vec<u32>,
    places: Vec<Places>,
    /// The places of its state as a whole, for a model that has one: the state itself, and
    /// what a step makes of it.
    states: Option<[u32; 2]>,
    /// The tokens that the one has gone through, and the other.
    seen: [usize; 2],
    /// Verification scratch generation saved by the most recent `run()` when this
    /// sequence ran with `Wanted::All` and more than one token.
    verify_gen: Option<u64>,
    /// The pages reserved for it in each pool.
    reserved: Vec<usize>,
    /// The tokens of its prompt.
    prompt: usize,
    /// The number of this turn, and of the one before it in the conversation.
    turn: u64,
    before: Option<u64>,
}

impl Sequence {
    /// The tokens whose keys and values are in the cache.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Positions in the cache, which is the position of the next token.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether nothing is in the cache yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The places of its state as a whole, for a model that has one: that of the state, and
    /// that for what a step makes of it.
    pub(super) fn states(&self) -> Option<[u32; 2]> {
        self.states
    }

    /// Whether the next token can go through its state as a whole, which has gone through
    /// all of its tokens. A step whose tokens were taken in part leaves it behind.
    pub(super) fn in_step(&self) -> bool {
        self.states.is_none() || self.seen[0] == self.len()
    }

    /// Takes note that a step with `rows` more tokens has made the state after them.
    pub(super) fn ran(&mut self, rows: usize) {
        self.seen[1] = self.len() + rows;
    }

    /// Sequence length after the most recent step (`self.len() + ran_rows`).
    pub(super) fn ran_end(&self) -> usize {
        self.seen[1]
    }

    /// Records the verification scratch generation for the most recent step.
    pub(super) fn set_verify_gen(&mut self, gen: Option<u64>) {
        self.verify_gen = gen;
    }

    /// Verification scratch generation saved by the most recent step, if any.
    pub(super) fn verify_gen(&self) -> Option<u64> {
        self.verify_gen
    }

    /// The state that the last step made is that of the sequence, if it is the one after
    /// all of its tokens.
    fn take_state(&mut self) {
        if let Some(places) = self
            .states
            .as_mut()
            .filter(|_| self.seen[1] == self.ids.len())
        {
            places.reverse();
            self.seen.reverse();
        }
    }

    /// Has its state count as that after its tokens, whatever it is.
    pub(super) fn pretend(&mut self) {
        self.seen[0] = self.len();
    }
}

/// The state of a sequence at some point, for later prompts.
#[derive(Debug)]
struct Kept {
    ids: Vec<u32>,
    places: Vec<Places>,
    /// The place of the state as a whole, for a model that has one.
    state: Option<u32>,
    /// When it was last used.
    used: u64,
    /// The turn it belongs to and the tokens it has of that turn's prompt; `None` for a
    /// state at a point where conversations part.
    turn: Option<(u64, usize)>,
    /// Whether the conversation has gone on from it.
    replaced: bool,
}

/// A sequence that can start, and what to do first.
#[derive(Debug)]
pub struct Begin {
    /// The sequence, with the tokens it takes over.
    pub sequence: Sequence,
    /// Pages to copy before its first step.
    pub copies: Vec<PageCopy>,
    /// The state as a whole to copy before it.
    pub state: Option<StateCopy>,
    /// Where the prompt parts from an earlier one whose state is gone: worth keeping
    /// a state at when the sequence gets there.
    pub branch: Option<usize>,
}

/// Why a sequence cannot start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    /// The running sequences hold the pages; it can start when one of them ends.
    Later,
    /// It needs more pages than the cache has, by pool.
    TooLong(Vec<usize>),
}

/// The pages of a cache.
#[derive(Debug)]
pub struct PageBook {
    groups: Vec<Group>,
    pools: Vec<Pool>,
    kept: Vec<Kept>,
    /// Counts uses and turns.
    clock: u64,
    /// The most tokens a sequence runs in one step.
    chunk: usize,
    /// The pool of places for states of whole sequences: the last one, if the model has
    /// layers that keep such a state.
    states: Option<usize>,
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

impl PageBook {
    /// The pages of `groups`, from pools of so many `pages`, for sequences that run at
    /// most `chunk` tokens in a step.
    #[must_use]
    pub fn new(groups: &[Group], pages: &[usize], chunk: usize) -> Self {
        let pool = |&n: &usize| {
            let mut pool = Pool::default();
            pool.grow(n);
            pool
        };
        Self {
            groups: groups.to_vec(),
            pools: pages.iter().map(pool).collect(),
            kept: Vec::new(),
            clock: 0,
            chunk: chunk.max(1),
            states: None,
        }
    }

    /// The same with the last pool, which no group takes pages from, as places for states
    /// of whole sequences: two for each running sequence and one for each state kept.
    #[must_use]
    pub fn with_states(mut self) -> Self {
        self.states = self.pools.len().checked_sub(1);
        self
    }

    /// The pool index holding whole-sequence recurrent states, if present.
    #[must_use]
    pub fn state_pool(&self) -> Option<usize> {
        self.states
    }

    /// The pages of each pool.
    #[must_use]
    pub fn pages(&self) -> Vec<usize> {
        self.pools.iter().map(|p| p.holders.len()).collect()
    }

    /// The pages of each pool that a sequence or a kept state holds.
    #[must_use]
    pub fn held(&self) -> Vec<usize> {
        self.pools.iter().map(Pool::held).collect()
    }

    /// The pages of each pool that the running sequences have reserved.
    #[must_use]
    pub fn reserved(&self) -> Vec<usize> {
        self.pools.iter().map(|p| p.reserved).collect()
    }

    /// The states kept.
    #[must_use]
    pub fn kept(&self) -> usize {
        self.kept.len()
    }

    /// The most pages of each pool that a sequence of `total` positions comes to own.
    #[must_use]
    pub fn need(&self, total: usize) -> Vec<usize> {
        let mut need = vec![0; self.pools.len()];
        for group in &self.groups {
            need[group.pool] += group.most(total, self.chunk);
        }
        if let Some(states) = self.states {
            need[states] += 2;
        }
        need
    }

    /// Makes the pools larger, to `pages` each where that is more.
    pub fn grow(&mut self, pages: &[usize]) {
        for (pool, &pages) in self.pools.iter_mut().zip(pages) {
            pool.grow(pages);
        }
    }

    /// How many tokens of `prompt` the kept state `kept` can stand for: those both
    /// start with, but the last token of the prompt, whose logits are needed. The
    /// second value says whether every page that the next token sees is there, and the
    /// state as a whole at that token, for a model that has one.
    fn covers(&self, kept: &Kept, prompt: &[u32]) -> (usize, bool) {
        let shared = common(&kept.ids, prompt).min(prompt.len().saturating_sub(1));
        let there = self.groups.iter().zip(&kept.places).all(|(group, places)| {
            let filled = group.filled_len(shared);
            let pages = group.first_page(filled, 0)..filled.div_ceil(PAGE);
            pages
                .into_iter()
                .all(|page| matches!(places.get(page), Some(Some(_))))
        });
        let state = self.states.is_none() || shared == kept.ids.len();
        (shared, there && state)
    }

    /// Starts a sequence for `prompt` that may grow to `total` positions, with as
    /// much of the prompt as a kept state has.
    ///
    /// # Errors
    /// [`Refused`] when the pages are not there.
    pub fn begin(&mut self, prompt: &[u32], total: usize) -> Result<Begin, Refused> {
        let need = self.need(total.max(prompt.len()));
        let lacks = |n: &dyn Fn(&Pool) -> usize| {
            let mut pairs = self.pools.iter().zip(&need);
            pairs.any(|(pool, need)| n(pool) + need > pool.holders.len())
        };
        if lacks(&|_| 0) {
            return Err(Refused::TooLong(need));
        }
        if lacks(&|pool| pool.reserved) {
            return Err(Refused::Later);
        }
        let mut best: Option<(usize, usize)> = None;
        let mut longest = 0;
        for (i, kept) in self.kept.iter().enumerate() {
            let (shared, there) = self.covers(kept, prompt);
            longest = longest.max(shared);
            if there && shared > best.map_or(0, |(shared, _)| shared) {
                best = Some((shared, i));
            }
        }
        for (pool, need) in self.pools.iter_mut().zip(&need) {
            pool.reserved += need;
        }
        self.clock += 1;
        let mut sequence = Sequence {
            ids: Vec::new(),
            places: vec![Places::new(); self.groups.len()],
            states: None,
            seen: [0; 2],
            verify_gen: None,
            reserved: need,
            prompt: prompt.len(),
            turn: self.clock,
            before: None,
        };
        let mut copies = Vec::new();
        let mut state = None;
        let mut reused = 0;
        if let Some((shared, i)) = best {
            reused = shared;
            self.kept[i].used = self.clock;
            // A prompt that has all of an earlier one continues its conversation.
            let turn = self.kept[i].turn.filter(|&(_, prompt)| shared >= prompt);
            sequence.before = turn.map(|(turn, _)| turn);
            sequence.ids.extend_from_slice(&prompt[..shared]);
            // Whole pages are shared. The holders are counted before any page is
            // taken, which can drop this very state.
            if let Some((pool, from)) = self.states.zip(self.kept[i].state) {
                self.pools[pool].share(from);
                state = Some(from);
            }
            let mut partial = Vec::new();
            for (g, group) in self.groups.iter().enumerate() {
                let pool = &mut self.pools[group.pool];
                let filled = group.filled_len(shared);
                let first = group.first_page(filled, SLACK);
                let from = &self.kept[i].places[g];
                let places = &mut sequence.places[g];
                for page in 0..filled / PAGE {
                    let place = from.get(page).copied().flatten().filter(|_| page >= first);
                    if let Some(place) = place {
                        pool.share(place);
                    }
                    places.push(place);
                }
                if !filled.is_multiple_of(PAGE) {
                    if let Some(place) = from.get(filled / PAGE).copied().flatten() {
                        pool.share(place);
                        partial.push((g, place));
                    }
                }
            }
            for (group, from) in partial {
                let to = self.take(group);
                sequence.places[group].push(Some(to));
                copies.push(PageCopy { group, from, to });
                // The copy runs before any later step writes to a page that is free
                // again, so the place need not stay held.
                self.pools[self.groups[group].pool].release(from);
            }
        }
        let state = self.states.and_then(|pool| {
            let places = [self.take_from(pool), self.take_from(pool)];
            sequence.states = Some(places);
            sequence.seen = [reused, 0];
            let to = places[0];
            let from = state?;
            self.pools[pool].release(from);
            Some(StateCopy { from, to })
        });
        let branch = (longest >= reused + MIN_BRANCH).then_some(longest);
        Ok(Begin {
            sequence,
            copies,
            state,
            branch,
        })
    }

    /// A free page of `group`, after dropping kept states when there is none.
    fn take(&mut self, group: usize) -> u32 {
        self.take_from(self.groups[group].pool)
    }

    /// A free page of `pool`, after dropping kept states when there is none.
    // The running sequences reserved their pages, so dropping every kept state
    // always frees enough.
    #[expect(
        clippy::panic,
        reason = "a sequence that takes more pages than it reserved is a bug in this module"
    )]
    fn take_from(&mut self, pool: usize) -> u32 {
        loop {
            if let Some(place) = self.pools[pool].take() {
                return place;
            }
            if !self.drop_one() {
                panic!("the pages of pool {pool} are all in use");
            }
        }
    }

    /// Drops the kept state that is worth least; `false` when there is none.
    /// Evicts superseded turns first, then single-conversation turns, and shared
    /// branch prefixes last (oldest use first within each tier).
    fn drop_one(&mut self) -> bool {
        let worst = self
            .kept
            .iter()
            .enumerate()
            .min_by_key(|(_, kept)| (!kept.replaced, kept.turn.is_none(), kept.used))
            .map(|(i, _)| i);
        let Some(worst) = worst else {
            return false;
        };
        let kept = self.kept.swap_remove(worst);
        self.release(&kept.places, kept.state.as_slice());
        true
    }

    fn release(&mut self, places: &[Places], states: &[u32]) {
        if let Some(pool) = self.states {
            states
                .iter()
                .for_each(|place| self.pools[pool].release(*place));
        }
        for (group, places) in self.groups.iter().zip(places) {
            for place in places.iter().flatten() {
                self.pools[group.pool].release(*place);
            }
        }
    }

    /// Gives `sequence` the pages for `rows` more tokens.
    pub fn extend(&mut self, sequence: &mut Sequence, rows: usize) {
        let total = sequence.len() + rows;
        for (g, places) in sequence.places.iter_mut().enumerate() {
            let pages = self.groups[g].filled_len(total).div_ceil(PAGE);
            while places.len() < pages {
                places.push(Some(self.take(g)));
            }
        }
    }

    /// Positions already committed in `group` for a sequence of `len` tokens.
    pub(super) fn group_filled_len(&self, group: usize, len: usize) -> usize {
        self.groups[group].filled_len(len)
    }

    /// Physical page at logical index `page` of `group` for `sequence`, if held.
    pub(super) fn page_at(&self, sequence: &Sequence, group: usize, page: usize) -> Option<u32> {
        sequence.places.get(group)?.get(page).copied().flatten()
    }

    /// Releases every page of `sequence` past its committed length (`sequence.len()`),
    /// discarding pages allocated by an aborted draft pass.
    pub fn discard_uncommitted(&mut self, sequence: &mut Sequence) {
        let len = sequence.len();
        for (g, places) in sequence.places.iter_mut().enumerate() {
            let keep = self.groups[g].filled_len(len).div_ceil(PAGE);
            while places.len() > keep {
                if let Some(Some(place)) = places.pop() {
                    self.pools[self.groups[g].pool].release(place);
                }
            }
        }
    }

    /// [`rows`](Self::rows) starting at an explicit logical `position` in `group`.
    pub fn rows_at(
        &self,
        sequence: &Sequence,
        (group, position, rows, block): (usize, usize, usize, bool),
        pages: &mut Vec<u32>,
    ) -> SpanAt {
        if rows == 0 {
            let empty = pages.len()..pages.len();
            return SpanAt {
                position,
                rows: 0,
                first_page: 0,
                pages: empty,
                block,
            };
        }
        let first_page = self.groups[group].first_page(position, 0);
        let start = pages.len();
        let end = (position + rows).div_ceil(PAGE);
        pages.extend(sequence.places[group][first_page..end].iter().flatten());
        SpanAt {
            position,
            rows,
            first_page,
            pages: start..pages.len(),
            block,
        }
    }

    /// The rows of the next `rows` tokens of `sequence` in `group`, whose pages
    /// [`extend`](Self::extend) gave it: their pages are appended to `pages`, and
    /// the span has to be made from them with [`SpanAt::span`]. The rows of a `block`
    /// see each other whole.
    pub fn rows(
        &self,
        sequence: &Sequence,
        (group, rows, block): (usize, usize, bool),
        pages: &mut Vec<u32>,
    ) -> SpanAt {
        let (position, span_rows) = if self.groups[group].draft {
            if sequence.is_empty() {
                (0, rows.saturating_sub(1))
            } else {
                (sequence.len() - 1, rows)
            }
        } else {
            (sequence.len(), rows)
        };
        self.rows_at(sequence, (group, position, span_rows, block), pages)
    }

    /// Takes note that a step has put `ids` into the cache for `sequence`, and
    /// frees the pages that are behind the window now.
    pub fn advance(&mut self, sequence: &mut Sequence, ids: &[u32]) {
        sequence.ids.extend_from_slice(ids);
        sequence.take_state();
        for (group, places) in self.groups.iter().zip(&mut sequence.places) {
            let pool = &mut self.pools[group.pool];
            let filled = group.filled_len(sequence.ids.len());
            let first = group.first_page(filled, SLACK).min(places.len());
            // The pages in front of the first `Some` are behind the window already.
            for place in places[..first].iter_mut().rev() {
                match place.take() {
                    Some(place) => pool.release(place),
                    None => break,
                }
            }
        }
    }

    /// Keeps the state of `sequence` as it is now for the next turn of its
    /// conversation. A state as a whole has to be copied before the next step.
    pub fn keep(&mut self, sequence: &Sequence) -> Option<StateCopy> {
        let prompt = sequence.prompt.min(sequence.len());
        let copy = self.keep_as(sequence, Some((sequence.turn, prompt)));
        for kept in &mut self.kept {
            let turn = kept.turn.map(|(turn, _)| turn);
            kept.replaced |= turn.is_some() && turn == sequence.before;
        }
        copy
    }

    /// Keeps the state of `sequence` as it is now for other conversations that start
    /// with the same tokens, as [`keep`](Self::keep) does for its own.
    pub fn keep_branch(&mut self, sequence: &Sequence) -> Option<StateCopy> {
        self.keep_as(sequence, None)
    }

    fn keep_as(&mut self, sequence: &Sequence, turn: Option<(u64, usize)>) -> Option<StateCopy> {
        if sequence.is_empty() || !sequence.in_step() {
            return None;
        }
        self.clock += 1;
        if let Some(kept) = self.kept.iter_mut().find(|k| k.ids == sequence.ids) {
            kept.used = self.clock;
            // A state where conversations part stays one.
            if kept.turn.is_some() {
                kept.turn = turn;
                kept.replaced = false;
            }
            return None;
        }
        if self.kept.len() >= MAX_KEPT {
            self.drop_one();
        }
        let mut copy = None;
        if let Some((pool, [from, _])) = self.states.zip(sequence.states) {
            // Another kept state goes for it, but the running sequences keep their places.
            let to = loop {
                if let Some(to) = self.pools[pool].take() {
                    break to;
                }
                if !self.drop_one() {
                    return None;
                }
            };
            copy = Some(StateCopy { from, to });
        }
        for (group, places) in self.groups.iter().zip(&sequence.places) {
            for place in places.iter().flatten() {
                self.pools[group.pool].share(*place);
            }
        }
        self.kept.push(Kept {
            ids: sequence.ids.clone(),
            places: sequence.places.clone(),
            state: copy.map(|copy| copy.to),
            used: self.clock,
            turn,
            replaced: false,
        });
        copy
    }

    /// Ends `sequence` and frees the pages that nothing else holds.
    pub fn finish(&mut self, sequence: Sequence) {
        for (pool, reserved) in self.pools.iter_mut().zip(&sequence.reserved) {
            pool.reserved -= reserved;
        }
        self.release(
            &sequence.places,
            sequence.states.as_ref().map_or(&[], |s| &s[..]),
        );
    }

    /// Drops every kept state.
    pub fn forget(&mut self) {
        while self.drop_one() {}
    }
}

/// A [`PagedSpan`] whose pages stand in a list of the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanAt {
    position: usize,
    rows: usize,
    first_page: usize,
    pages: std::ops::Range<usize>,
    block: bool,
}

impl SpanAt {
    /// Number of rows in this span.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// The span, with its pages in `pages`.
    #[must_use]
    pub fn span<'a>(&self, pages: &'a [u32]) -> PagedSpan<'a> {
        PagedSpan {
            position: self.position,
            rows: self.rows,
            first_page: self.first_page,
            pages: &pages[self.pages.clone()],
            block: self.block,
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    /// Numbers that repeat from run to run.
    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) as usize % n
        }
    }

    /// What a cache would hold: for every place and slot a number that stands for all
    /// the tokens up to that position, as a key and a value do.
    struct Mirror {
        groups: Vec<Group>,
        /// By pool: what a group writes to a page of another is seen.
        held: Vec<Vec<[u64; PAGE]>>,
        /// For every place of a state the number of all tokens it has gone through.
        states: Vec<u64>,
    }

    fn step(hash: u64, id: u32) -> u64 {
        (hash ^ u64::from(id))
            .wrapping_mul(0x0100_0000_01b3)
            .rotate_left(23)
            + 1
    }

    impl Mirror {
        fn copy(&mut self, copies: &[PageCopy]) {
            for c in copies {
                let held = &mut self.held[self.groups[c.group].pool];
                held[c.to as usize] = held[c.from as usize];
            }
        }

        fn copy_state(&mut self, copy: Option<StateCopy>) {
            if let Some(StateCopy { from, to }) = copy {
                assert_ne!(from, to);
                self.states[to as usize] = self.states[from as usize];
            }
        }

        /// The state of `sequence` goes through `ids`, after the tokens before them.
        fn run_state(&mut self, sequence: &mut Sequence, ids: &[u32]) {
            assert!(sequence.in_step());
            let Some([from, to]) = sequence.states() else {
                return;
            };
            let after = |hash, ids: &[u32]| ids.iter().fold(hash, |hash, &id| step(hash, id));
            let before = after(7, sequence.ids());
            assert!(
                sequence.is_empty() || self.states[from as usize] == before,
                "a state of other tokens"
            );
            self.states[to as usize] = after(before, ids);
            sequence.ran(ids.len());
        }

        /// Runs `ids` of `sequence`, writing first as a layer does, and checks that
        /// every row finds the tokens before it.
        fn run(&mut self, book: &mut PageBook, sequence: &mut Sequence, ids: &[u32]) {
            book.extend(sequence, ids.len());
            self.run_state(sequence, ids);
            let mut all = sequence.ids().to_vec();
            all.extend_from_slice(ids);
            let mut hashes = Vec::with_capacity(all.len());
            let mut hash = 7;
            for &id in &all {
                hash = step(hash, id);
                hashes.push(hash);
            }
            for (g, group) in self.groups.iter().enumerate() {
                let held = &mut self.held[group.pool];
                let hashes = hashes.iter().map(|hash| hash ^ g as u64);
                let hashes: Vec<u64> = hashes.collect();
                let mut pages = Vec::new();
                let at = book.rows(sequence, (g, ids.len(), false), &mut pages);
                let span = at.span(&pages);
                assert_eq!((span.position, span.rows), (sequence.len(), ids.len()));
                let place = |p: usize| (span.pages[p / PAGE - span.first_page] as usize, p % PAGE);
                for (p, hash) in hashes.iter().enumerate().skip(span.position) {
                    let (page, slot) = place(p);
                    held[page][slot] = *hash;
                }
                for p in span.position..span.position + span.rows {
                    let first = group.window.map_or(0, |w| (p + 1).saturating_sub(w));
                    for (q, hash) in hashes.iter().enumerate().take(p + 1).skip(first) {
                        let (page, slot) = place(q);
                        assert_eq!(held[page][slot], *hash, "row {p} sees {q}");
                    }
                }
            }
            book.advance(sequence, ids);
        }
    }

    /// Every page has as many holders as there are sequences and states with it.
    fn check(book: &PageBook, running: &[&Sequence]) {
        let groups = |of: usize| {
            let all = book.groups.iter().enumerate();
            all.filter(move |(_, g)| g.pool == of).map(|(g, _)| g)
        };
        for (p, pool) in book.pools.iter().enumerate() {
            let mut holders = vec![0; pool.holders.len()];
            if book.states == Some(p) {
                for kept in &book.kept {
                    holders[kept.state.expect("a place for each state") as usize] += 1;
                }
                for place in running.iter().flat_map(|s| s.states.expect("two places")) {
                    holders[place as usize] += 1;
                }
                assert!(holders.iter().all(|&n| n < 2), "two with one state");
            }
            for g in groups(p) {
                let kept = book.kept.iter().map(|k| &k.places[g]);
                for places in running.iter().map(|s| &s.places[g]).chain(kept) {
                    for place in places.iter().flatten() {
                        holders[*place as usize] += 1;
                    }
                }
            }
            assert_eq!(pool.holders, holders);
            let unused = holders.iter().filter(|&&n| n == 0).count();
            assert_eq!(pool.free.len(), unused);
            assert!(pool.reserved <= pool.holders.len());
            for s in running {
                let owned = groups(p).map(|g| s.places[g].iter().flatten().count());
                let owned: usize = owned.sum();
                assert!(owned <= s.reserved[p], "{owned} of {}", s.reserved[p]);
            }
        }
    }

    /// The same with so many places for states of whole sequences.
    fn with_states(
        (mut book, mut mirror): (PageBook, Mirror),
        places: usize,
    ) -> (PageBook, Mirror) {
        let mut pool = Pool::default();
        pool.grow(places);
        book.pools.push(pool);
        mirror.states = vec![0; places];
        (book.with_states(), mirror)
    }

    /// Groups with these windows and pools, whose pools have so many pages, and what the
    /// cache holds.
    fn book(
        groups: &[(Option<usize>, usize)],
        pages: &[usize],
        chunk: usize,
    ) -> (PageBook, Mirror) {
        let group = |&(window, pool): &(Option<usize>, usize)| Group {
            window,
            pool,
            draft: false,
        };
        let groups: Vec<Group> = groups.iter().map(group).collect();
        let book = PageBook::new(&groups, pages, chunk);
        let held = pages.iter().map(|&n| vec![[0; PAGE]; n]).collect();
        let states = Vec::new();
        let mirror = Mirror {
            groups,
            held,
            states,
        };
        (book, mirror)
    }

    /// A conversation that runs: its number, sequence and prompt, the tokens left of its
    /// reply, and where its prompt parts from another.
    type Running = (usize, Sequence, Vec<u32>, usize, Option<usize>);

    #[test]
    fn random_conversations_side_by_side_always_find_their_own_tokens() {
        for seed in 1..=12 {
            let mut r = Random(seed * 0x9E37_79B9);
            // Groups without a window and with one, each with its own pages or from one
            // pool, and barely the pages for a few conversations.
            let window = Some([200, 128, 700][seed as usize % 3]);
            let chunk = [64, 300, 128][seed as usize / 4 % 3];
            let (mut book, mut mirror) = if seed % 2 == 0 {
                book(&[(None, 0), (window, 1)], &[60, 50], chunk)
            } else {
                let groups = [(window, 0), (None, 0), (window, 0), (window, 1)];
                book(&groups, &[160, 50], chunk)
            };
            // Some models keep a state of the whole sequence too, with room for few or for
            // the last of every conversation.
            let places = [0, 7, 17][seed as usize / 2 % 3];
            if places > 0 {
                (book, mirror) = with_states((book, mirror), places);
            }
            let system: Vec<u32> = (0..600).map(|_| r.below(50) as u32).collect();
            let mut chats: Vec<Vec<u32>> = vec![system.clone(); 5];
            let mut running: Vec<Running> = Vec::new();
            let (mut reused, mut asked, mut turns) = (0, 0, 0);
            for _ in 0..6000 {
                let c = r.below(chats.len());
                if running.len() < 3 && running.iter().all(|(other, ..)| *other != c) {
                    if chats[c].len() > 2500 {
                        chats[c].truncate(600);
                    }
                    let more = 1 + r.below(300);
                    chats[c].extend((0..more).map(|_| r.below(50) as u32));
                    let reply = 1 + r.below(200);
                    let prompt = chats[c].clone();
                    match book.begin(&prompt, prompt.len() + reply) {
                        Ok(begin) => {
                            mirror.copy(&begin.copies);
                            mirror.copy_state(begin.state);
                            reused += begin.sequence.len();
                            asked += prompt.len();
                            turns += 1;
                            assert_eq!(begin.sequence.ids(), &prompt[..begin.sequence.len()]);
                            running.push((c, begin.sequence, prompt, reply, begin.branch));
                        }
                        Err(refused) => assert_eq!(refused, Refused::Later),
                    }
                }
                let Some(i) = running.len().checked_sub(1).map(|n| r.below(n + 1)) else {
                    continue;
                };
                let (c, sequence, prompt, left, branch) = &mut running[i];
                let at = sequence.len();
                if at < prompt.len() {
                    let mut end = prompt.len().min(at + chunk);
                    if let Some(b) = branch.filter(|b| (at + 1..=end).contains(b)) {
                        end = b;
                    }
                    mirror.run(&mut book, sequence, &prompt[at..end]);
                    if *branch == Some(end) {
                        mirror.copy_state(book.keep_branch(sequence));
                    }
                    if end == prompt.len() {
                        mirror.copy_state(book.keep(sequence));
                    }
                } else if *left > 0 {
                    let id = [r.below(50) as u32];
                    mirror.run(&mut book, sequence, &id);
                    *left -= 1;
                    chats[*c].push(id[0]);
                } else {
                    // Some clients send the reply back changed.
                    if r.below(2) == 0 {
                        let n = prompt.len();
                        chats[*c].truncate(n + r.below(3));
                    }
                    let (_, sequence, ..) = running.swap_remove(i);
                    mirror.copy_state(book.keep(&sequence));
                    book.finish(sequence);
                }
                check(&book, &running.iter().map(|r| &r.1).collect::<Vec<_>>());
            }
            assert!(
                turns > 40 && (reused * 2 > asked || places == 7),
                "seed {seed}: {reused} of {asked} tokens of {turns} turns reused"
            );
            for (_, sequence, ..) in running {
                book.finish(sequence);
            }
            assert!(book.reserved().iter().all(|&n| n == 0));
            book.forget();
            assert!(book.held().iter().all(|&n| n == 0));
        }
    }

    fn ids(n: usize, first: u32) -> Vec<u32> {
        (0..n as u32).map(|i| first + i).collect()
    }

    /// Runs `prompt` and a `reply` for it as a server does, and returns how many tokens
    /// of the prompt were there.
    fn turn(book: &mut PageBook, mirror: &mut Mirror, prompt: &[u32], reply: &[u32]) -> usize {
        let total = prompt.len() + reply.len();
        let begin = book.begin(prompt, total).expect("room for the turn");
        mirror.copy(&begin.copies);
        mirror.copy_state(begin.state);
        let mut sequence = begin.sequence;
        let reused = sequence.len();
        if let Some(branch) = begin.branch {
            mirror.run(book, &mut sequence, &prompt[reused..branch]);
            mirror.copy_state(book.keep_branch(&sequence));
        }
        let from = sequence.len();
        mirror.run(book, &mut sequence, &prompt[from..]);
        mirror.copy_state(book.keep(&sequence));
        for id in reply {
            mirror.run(book, &mut sequence, &[*id]);
        }
        mirror.copy_state(book.keep(&sequence));
        book.finish(sequence);
        check(book, &[]);
        reused
    }

    #[test]
    fn a_conversation_takes_over_its_last_turn_with_or_without_the_reply() {
        let groups = [(None, 0), (Some(256), 1)];
        let (mut book, mut mirror) = book(&groups, &[100, 40], 2000);
        let (first, reply) = (ids(1000, 0), ids(900, 5000));
        assert_eq!(turn(&mut book, &mut mirror, &first, &reply), 0);
        // The reply as it was, then the prompt's own state, since the window has moved
        // past it, then the same prompt again, whose last token has to run.
        let next = [&first[..], &reply[..], &ids(10, 9000)[..]].concat();
        assert_eq!(turn(&mut book, &mut mirror, &next, &reply), 1900);
        let without = [&first[..], &ids(20, 7000)[..]].concat();
        assert_eq!(turn(&mut book, &mut mirror, &without, &reply), 1000);
        assert_eq!(turn(&mut book, &mut mirror, &without, &reply), 1019);
    }

    #[test]
    fn a_second_conversation_with_the_same_start_leaves_a_state_for_the_third() {
        let groups = [(None, 0), (Some(256), 1)];
        let (mut book, mut mirror) = book(&groups, &[100, 100], 4000);
        let system = ids(1500, 0);
        let chat = |first: u32| [&system[..], &ids(2000, first)[..]].concat();
        // The window has moved past the common start by the end of the first prompt.
        assert_eq!(turn(&mut book, &mut mirror, &chat(10_000), &[1]), 0);
        assert_eq!(turn(&mut book, &mut mirror, &chat(20_000), &[1]), 0);
        assert_eq!(turn(&mut book, &mut mirror, &chat(30_000), &[1]), 1500);
        // Without a window the second one has it already.
        let (mut book, mut mirror) = super::tests::book(&[(None, 0)], &[100], 4000);
        assert_eq!(turn(&mut book, &mut mirror, &chat(10_000), &[1]), 0);
        assert_eq!(turn(&mut book, &mut mirror, &chat(20_000), &[1]), 1500);
    }

    #[test]
    fn a_state_of_the_whole_sequence_serves_prompts_that_have_all_of_it() {
        let (mut book, mut mirror) = with_states(book(&[(None, 0)], &[200], 4000), 8);
        let (first, reply) = (ids(1000, 0), ids(300, 5000));
        assert_eq!(turn(&mut book, &mut mirror, &first, &reply), 0);
        let next = [&first[..], &reply[..], &ids(10, 9000)[..]].concat();
        assert_eq!(turn(&mut book, &mut mirror, &next, &reply), 1300);
        // Without the reply, the state at the end of the first prompt.
        let without = [&first[..], &ids(500, 7000)[..]].concat();
        assert_eq!(turn(&mut book, &mut mirror, &without, &reply), 1000);
        // A prompt that parts from others before the end of any starts anew, and leaves a
        // state there for the next.
        let parts = |seed: u32| [&first[..600], &ids(400, seed)[..]].concat();
        assert_eq!(turn(&mut book, &mut mirror, &parts(20_000), &reply), 0);
        assert_eq!(turn(&mut book, &mut mirror, &parts(30_000), &reply), 600);
        // The same prompt again has a last token to run, which no state can give back.
        assert_eq!(turn(&mut book, &mut mirror, &parts(30_000), &reply), 600);
        // A step whose tokens are taken in part leaves the state behind them, and the
        // sequence can be neither run nor kept.
        let begin = book.begin(&first, 1100).expect("room");
        mirror.copy_state(begin.state);
        let mut sequence = begin.sequence;
        let next = &first[sequence.len()..];
        mirror.run_state(&mut sequence, next);
        book.extend(&mut sequence, next.len());
        book.advance(&mut sequence, &next[..1]);
        assert!(!sequence.in_step());
        assert_eq!(book.keep(&sequence), None);
        book.finish(sequence);
        check(&book, &[]);
    }

    #[test]
    fn a_long_conversation_drops_its_own_old_turns_before_those_of_another() {
        // Pages for the last state of both and a little more.
        let groups = [(None, 0), (Some(256), 1)];
        let (mut book, mut mirror) = book(&groups, &[40, 36], 4000);
        let mut quiet = ids(700, 50_000);
        turn(&mut book, &mut mirror, &quiet, &[1, 2, 3]);
        let mut busy = ids(700, 0);
        for i in 0..20 {
            let reused = turn(&mut book, &mut mirror, &busy, &[4, 5, 6]);
            assert!(
                i == 0 || reused + 100 >= busy.len() - 3,
                "turn {i}: {reused}"
            );
            busy.extend([4, 5, 6]);
            busy.extend(ids(90, 1000 * (i + 1)));
        }
        quiet.extend([1, 2, 3, 77]);
        assert_eq!(turn(&mut book, &mut mirror, &quiet, &[9]), 703);
    }

    #[test]
    fn a_sequence_waits_for_pages_and_one_that_never_fits_is_told() {
        let (mut book, _) = super::tests::book(&[(None, 0)], &[10], 1000);
        let one = book.begin(&ids(700, 0), 800).expect("room");
        assert_eq!(book.begin(&ids(600, 0), 700).err(), Some(Refused::Later));
        assert_eq!(
            book.begin(&ids(600, 0), 1281).err(),
            Some(Refused::TooLong(vec![11]))
        );
        assert!(book.begin(&ids(300, 0), 384).is_ok());
        book.finish(one.sequence);
        assert!(book.begin(&ids(600, 0), 700).is_ok());
        book.grow(&[20]);
        assert!(book.begin(&ids(600, 0), 700).is_ok());
        assert_eq!(book.pages(), [20]);
    }

    #[test]
    fn draft_group_copies_partial_page_at_exact_main_page_boundary() {
        let groups = [
            Group {
                window: None,
                pool: 0,
                draft: false,
            },
            Group {
                window: None,
                pool: 1,
                draft: true,
            },
        ];
        let mut book = PageBook::new(&groups, &[16, 16, 8], 256).with_states();
        let prefix = ids(PAGE, 100);
        let b0 = book.begin(&prefix, PAGE + 10).expect("room");
        let mut s0 = b0.sequence;
        book.extend(&mut s0, PAGE);
        s0.ran(PAGE);
        book.advance(&mut s0, &prefix);
        let _ = book.keep(&s0);
        book.finish(s0);

        // At T = 128, group 0 has filled 128 slots (whole page 0, shared in place) while
        // group 1 (draft) has filled 127 slots (partial page 0, must be copied on write).
        let prompt_a = [&prefix[..], &[901, 902]].concat();
        let prompt_b = [&prefix[..], &[903, 904]].concat();
        let ba = book.begin(&prompt_a, PAGE + 10).expect("room a");
        let bb = book.begin(&prompt_b, PAGE + 10).expect("room b");
        assert_eq!(ba.sequence.len(), PAGE);
        assert_eq!(bb.sequence.len(), PAGE);
        assert_eq!(ba.copies.len(), 1);
        assert_eq!(bb.copies.len(), 1);
        assert_eq!(ba.copies[0].group, 1);
        assert_eq!(bb.copies[0].group, 1);
        assert_ne!(ba.copies[0].to, bb.copies[0].to);
        // Main group 0 shares page 0 without copying; draft group 1 owns distinct pages.
        assert_eq!(ba.sequence.places[0][0], bb.sequence.places[0][0]);
        assert_ne!(ba.sequence.places[1][0], bb.sequence.places[1][0]);
        check(&book, &[&ba.sequence, &bb.sequence]);
        book.finish(ba.sequence);
        book.finish(bb.sequence);

        // At T = 129, draft group 1 has filled 128 slots so page 0 is now whole and shared.
        let p129 = ids(PAGE + 1, 100);
        let b129 = book.begin(&p129, PAGE + 10).expect("room 129");
        let mut s129 = b129.sequence;
        let rem = &p129[s129.len()..];
        book.extend(&mut s129, rem.len());
        s129.ran(rem.len());
        book.advance(&mut s129, rem);
        let _ = book.keep(&s129);
        book.finish(s129);

        let next129 = [&p129[..], &[999]].concat();
        let bc = book.begin(&next129, PAGE + 10).expect("room c");
        assert_eq!(bc.sequence.len(), PAGE + 1);
        // Group 0 copies partial page 1; draft group 1 has 128 slots (whole page 0) so 0 copies!
        assert_eq!(bc.copies.len(), 1);
        assert_eq!(bc.copies[0].group, 0);
        check(&book, &[&bc.sequence]);
        book.finish(bc.sequence);
    }

    #[test]
    fn shared_branch_survives_burst_of_single_turn_keeps() {
        // 24 state places = 8 concurrent sequences * 2 + 8 kept state places.
        let groups = [Group {
            window: None,
            pool: 0,
            draft: false,
        }];
        let mut book = PageBook::new(&groups, &[512, 24], 640).with_states();
        let prefix = ids(604, 1);

        // Seed the shared system-prefix branch state.
        let mut p0 = prefix.clone();
        p0.extend(ids(20, 10_000));
        let b0 = book.begin(&p0, 700).expect("seed");
        let mut s0 = b0.sequence;
        book.extend(&mut s0, 604);
        s0.ran(604);
        book.advance(&mut s0, &prefix);
        let _ = book.keep_branch(&s0);
        book.extend(&mut s0, 20);
        s0.ran(20);
        book.advance(&mut s0, &p0[604..]);
        book.finish(s0);

        // Run an 8-user concurrent burst that reuses the shared branch, then keeps all 8 turns.
        let mut running = Vec::new();
        for u in 0..8usize {
            let mut prompt = prefix.clone();
            prompt.extend(ids(24, 20_000 + u as u32 * 100));
            let b = book.begin(&prompt, 700).expect("burst begin");
            assert_eq!(b.sequence.len(), 604, "burst user {u} should hit branch");
            running.push((b.sequence, prompt));
        }
        let mut finished = Vec::new();
        for (mut seq, prompt) in running {
            let rem = &prompt[seq.len()..];
            book.extend(&mut seq, rem.len());
            seq.ran(rem.len());
            book.advance(&mut seq, rem);
            let _ = book.keep(&seq);
            finished.push(seq);
        }
        for seq in finished {
            book.finish(seq);
        }

        // The 9th user with the same shared system prefix must still hit the kept branch.
        let mut next = prefix.clone();
        next.extend(ids(24, 90_000));
        let b9 = book.begin(&next, 700).expect("after burst");
        assert_eq!(b9.sequence.len(), 604);
        book.finish(b9.sequence);
    }
}
