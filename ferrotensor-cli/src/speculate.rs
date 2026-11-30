//! Exact speculative decoding for greedy runs: a drafter guesses the next
//! tokens from the text so far, one pass of the model checks the guesses, and
//! the longest run of correct guesses is kept together with the token the
//! model picks after it. The tokens equal those of the loop that runs one
//! token per pass; a repeated text takes fewer passes.
//!
//! A pass of several rows costs more than a pass of one, and a guess that
//! is rejected costs its row for nothing. A [`Controller`] therefore watches
//! how many guesses are kept and how fast the run goes, shortens the guesses
//! when they are rejected, and hands the run back to the plain one-token loop
//! while that loop is faster, with a new try from time to time.

use crate::{argmax_buffer, decode_ahead, AheadEnd, DecodeCache, Loaded, Prompt, Result, Stretch};
use clap::{Args, ValueEnum};
use ferrotensor_autograd::no_grad;
use ferrotensor_backend::UnifiedTensor;
use ferrotensor_graph::lfm::Lfm2Model;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The longest run of tokens the drafter matches against the earlier text.
const MAX_NGRAM: usize = 3;

/// Where `--speculate` gets its draft tokens.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum Speculate {
    /// Prompt lookup: find the last 3, 2 or 1 tokens earlier in the prompt
    /// and the reply so far, and propose the tokens that followed them.
    Ngram,
}

/// Speculative decoding flags shared by `generate` and `chat`.
#[derive(Args, Debug, Clone)]
pub(crate) struct SpeculateArgs {
    /// Check guessed tokens with one pass of the model, so repeated text
    /// takes fewer passes. Greedy decoding with a KV cache only
    /// (--temperature 0); the tokens are those of decoding without it, up to
    /// rounding in the kernels that run more than one row.
    #[arg(long, value_enum, value_name = "DRAFTER")]
    speculate: Option<Speculate>,
    /// The most tokens guessed for one pass; used with --speculate. A run
    /// guesses fewer while its guesses are rejected, and none while decoding
    /// one token per pass is faster.
    #[arg(long, default_value_t = 8, value_name = "N")]
    draft_tokens: usize,
}

impl SpeculateArgs {
    /// The most tokens to guess per pass; 0 when speculation is off.
    pub(crate) fn max_draft(&self) -> usize {
        match self.speculate {
            Some(Speculate::Ngram) => self.draft_tokens,
            None => 0,
        }
    }

    /// Says on stderr when `--speculate` is set and the run cannot use it.
    pub(crate) fn explain_unused(&self, greedy: bool, cache: bool) {
        if self.speculate.is_none() {
            return;
        }
        if !greedy {
            eprintln!("--speculate needs greedy decoding (--temperature 0); decoding without it");
        } else if !cache {
            eprintln!("--speculate needs the KV cache; decoding without it");
        }
    }
}

/// Guesses the tokens that follow the text it has been given.
pub(crate) trait Drafter {
    /// Adds the next token of the text.
    fn push(&mut self, token: u32);

    /// Up to `max` tokens that may follow the text; none when it has no guess.
    fn draft(&self, max: usize) -> &[u32];
}

/// Prompt lookup: proposes the tokens that followed the latest earlier copy
/// of the last 3 tokens of the text, else of the last 2, else of the last 1.
///
/// Each push costs one hash insert per length, and a draft is a slice of the
/// text, so the cost does not grow with the length of the text.
#[derive(Debug, Default)]
pub(crate) struct NgramDrafter {
    tokens: Vec<u32>,
    /// For n = 1 to `MAX_NGRAM`, where the latest copy of each n-gram so far
    /// ends (the index after its last token); the key holds the n tokens and
    /// zeros after them.
    ends: [HashMap<[u32; MAX_NGRAM], usize>; MAX_NGRAM],
    /// For n = 1 to `MAX_NGRAM`, where the latest copy before the last one of
    /// the last n tokens ends, if there is one.
    earlier: [Option<usize>; MAX_NGRAM],
}

impl Drafter for NgramDrafter {
    fn push(&mut self, token: u32) {
        self.tokens.push(token);
        let len = self.tokens.len();
        let lengths = 1..=MAX_NGRAM;
        for (n, (ends, earlier)) in lengths.zip(self.ends.iter_mut().zip(&mut self.earlier)) {
            *earlier = if len < n {
                None
            } else {
                let mut key = [0; MAX_NGRAM];
                key[..n].copy_from_slice(&self.tokens[len - n..]);
                ends.insert(key, len)
            };
        }
    }

    fn draft(&self, max: usize) -> &[u32] {
        // The longest n-gram that has an earlier copy gives the guess.
        let Some(start) = self.earlier.iter().rev().find_map(|end| *end) else {
            return &[];
        };
        let end = self.tokens.len().min(start.saturating_add(max));
        self.tokens.get(start..end).unwrap_or(&[])
    }
}

/// Passes of one drafting phase before the controller judges it.
const PROBE_PASSES: usize = 3;

/// Tokens of plain decoding that measure the speed of the plain loop when
/// the run has not timed it yet.
const CALIBRATE_TOKENS: usize = 16;

/// Tokens of plain decoding after the first lost drafting phase; each later
/// lost phase doubles this up to `LONGEST_PLAIN`, so that the guesses wasted
/// on re-probing grow with the logarithm of the reply length.
const SHORTEST_PLAIN: usize = 32;

/// The most tokens of one plain stretch after a lost drafting phase.
const LONGEST_PLAIN: usize = 512;

/// Below this share of kept guesses, drafting stops without a look at the
/// clock. A pass of `k + 1` rows costs about `1 + c * k` decode steps and
/// keeps about `1 + a * k` tokens, so it pays when the share kept `a` is
/// above `c`; the lowest `c` backed out of the A10G speculation run (the
/// table of `notes/inference-run3-2026-11-30.md`) is 0.14. Not tuned.
const MIN_ACCEPT: f64 = 0.15;

/// The weight of the latest pass in the running share of kept guesses.
const ACCEPT_WEIGHT: f64 = 0.5;

/// A running share of kept guesses at or above this doubles the guesses of
/// a pass, up to `--draft-tokens`. Not tuned.
const GROW_ABOVE: f64 = 0.6;

/// A running share of kept guesses below this halves the guesses of a pass,
/// down to one. Not tuned.
const SHRINK_BELOW: f64 = 0.3;

/// How much of the older passes the speed of drafting keeps after a pass.
const SPEC_KEEP: f64 = 0.7;

/// How much of the older stretches the speed of plain decoding keeps.
const PLAIN_KEEP: f64 = 0.5;

/// What the run does next.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Passes with up to this many guesses.
    Draft(usize),
    /// Plain decoding of one token per pass, for this many more tokens.
    Plain(usize),
}

/// Tokens and seconds of recent work, older work counted for less.
#[derive(Copy, Clone, Debug, Default)]
struct Speed {
    tokens: f64,
    seconds: f64,
}

impl Speed {
    fn add(&mut self, tokens: usize, seconds: f64, keep: f64) {
        self.tokens = self.tokens * keep + tokens as f64;
        self.seconds = self.seconds * keep + seconds;
    }

    /// Tokens per second; `None` before any time has been counted.
    fn per_second(&self) -> Option<f64> {
        if self.seconds > 0.0 {
            Some(self.tokens / self.seconds)
        } else {
            None
        }
    }
}

/// Whether the run guesses or decodes one token per pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Phase {
    Draft,
    Plain(usize),
}

/// Decides how many tokens the next pass guesses, and whether the run should
/// stop guessing for a while. It only changes the speed: every token is still
/// the model's own pick, so the output does not depend on it.
///
/// Guesses are shortened while few of them are kept and lengthened while most
/// are, within `--draft-tokens`. A drafting phase that has run
/// [`PROBE_PASSES`] passes is judged after every pass, and ends in a plain
/// stretch when the share of kept guesses is below [`MIN_ACCEPT`] or when the
/// plain loop (which reads each id one step behind and so stalls less) did
/// more tokens per second than the passes did. Every plain stretch is
/// followed by a new drafting phase, which is how a repeated stretch later in
/// the reply is found again. The first stretch is [`CALIBRATE_TOKENS`] long
/// and times the plain loop; after a lost phase a stretch is
/// [`SHORTEST_PLAIN`] tokens long and each one after it is twice as long.
#[derive(Debug)]
pub(crate) struct Controller {
    max_draft: usize,
    /// False keeps `max_draft` guesses on every pass and never goes plain.
    adaptive: bool,
    draft: usize,
    /// Running share of guesses kept; starts neutral.
    accept: f64,
    /// Tokens per second of the passes of this drafting phase.
    spec: Speed,
    plain: Speed,
    phase: Phase,
    /// Passes of this drafting phase.
    passes: usize,
    /// Tokens of the plain stretch after the next lost drafting phase.
    interval: usize,
}

impl Controller {
    /// A controller for passes of at most `max_draft` guesses. Without
    /// `adaptive`, every pass gets `max_draft` guesses.
    pub(crate) fn new(max_draft: usize, adaptive: bool) -> Self {
        Self {
            max_draft,
            adaptive,
            draft: max_draft,
            accept: 0.5,
            spec: Speed::default(),
            plain: Speed::default(),
            phase: Phase::Draft,
            passes: 0,
            interval: SHORTEST_PLAIN,
        }
    }

    /// What the run does next.
    pub(crate) fn mode(&self) -> Mode {
        match self.phase {
            Phase::Plain(left) if self.adaptive => Mode::Plain(left),
            _ => Mode::Draft(self.draft),
        }
    }

    /// Records a pass that proposed and kept the given numbers of guesses,
    /// gave `tokens` tokens, and took `elapsed`.
    pub(crate) fn after_pass(
        &mut self,
        (proposed, accepted): (usize, usize),
        tokens: usize,
        elapsed: Duration,
    ) {
        if !self.adaptive {
            return;
        }
        self.passes += 1;
        self.spec.add(tokens, elapsed.as_secs_f64(), SPEC_KEEP);
        if proposed > 0 {
            let kept = accepted as f64 / proposed as f64;
            self.accept = ACCEPT_WEIGHT * kept + (1.0 - ACCEPT_WEIGHT) * self.accept;
            if self.accept >= GROW_ABOVE {
                self.draft = self.draft.saturating_mul(2).min(self.max_draft);
            } else if self.accept < SHRINK_BELOW {
                self.draft = (self.draft / 2).max(1);
            }
        }
        if self.passes >= PROBE_PASSES {
            self.judge();
        }
    }

    /// Records `tokens` tokens of plain decoding that took `elapsed`. After
    /// the last token of the stretch a new drafting phase begins.
    pub(crate) fn after_plain(&mut self, tokens: usize, elapsed: Duration) {
        let Phase::Plain(left) = self.phase else {
            return;
        };
        self.plain.add(tokens, elapsed.as_secs_f64(), PLAIN_KEEP);
        self.phase = match left.checked_sub(tokens).filter(|left| *left > 0) {
            Some(left) => Phase::Plain(left),
            None => {
                self.passes = 0;
                self.spec = Speed::default();
                Phase::Draft
            }
        };
    }

    /// Ends the drafting phase when the plain loop is the better choice, and
    /// times the plain loop first when the run has not done so yet.
    fn judge(&mut self) {
        let plain = self.plain.per_second();
        let lost = match (self.spec.per_second(), plain) {
            _ if self.accept < MIN_ACCEPT => true,
            (Some(drafting), Some(plain_loop)) => drafting < plain_loop,
            _ => false,
        };
        if lost {
            self.stop_drafting();
        } else if plain.is_none() {
            self.phase = Phase::Plain(CALIBRATE_TOKENS);
        } else {
            self.interval = SHORTEST_PLAIN;
        }
    }

    /// Starts a plain stretch: the short one that times the plain loop, or
    /// the next of the growing ones.
    fn stop_drafting(&mut self) {
        if self.plain.per_second().is_none() {
            self.phase = Phase::Plain(CALIBRATE_TOKENS);
        } else {
            self.phase = Phase::Plain(self.interval);
            self.interval = self.interval.saturating_mul(2).min(LONGEST_PLAIN);
        }
    }
}

/// The limits of one speculative run.
pub(crate) struct Plan {
    /// Tokens to generate at most.
    pub(crate) max_new: usize,
    /// The most tokens guessed for one pass.
    pub(crate) max_draft: usize,
    /// Whether a [`Controller`] shortens the guesses and falls back to plain
    /// decoding. Without it every pass has `max_draft` guesses, whatever
    /// the speed.
    pub(crate) adaptive: bool,
}

/// What [`decode_speculative`] did.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Speculated {
    /// Tokens streamed.
    pub(crate) new_tokens: usize,
    /// Tokens the model picked after the first, the ones that a plain run
    /// takes one pass each for.
    pub(crate) decode_steps: usize,
    /// Guessed tokens that went into a pass.
    pub(crate) proposed: usize,
    /// Guessed tokens that were the model's own pick.
    pub(crate) accepted: usize,
}

/// The reply of a run so far: its tokens and the text already streamed.
#[derive(Debug, Default)]
pub(crate) struct Reply {
    pub(crate) tokens: Vec<u32>,
    pub(crate) printed: String,
}

impl Reply {
    /// Adds `token` and streams the text it completes to `emit`.
    ///
    /// # Errors
    /// When the tokenizer cannot decode the reply.
    pub(crate) fn push(
        &mut self,
        base: &Loaded,
        token: u32,
        emit: &mut impl FnMut(&str),
    ) -> Result<()> {
        self.tokens.push(token);
        let text = base.tokenizer.decode(self.tokens.as_slice())?;
        if let Some(delta) = text.strip_prefix(self.printed.as_str()) {
            emit(delta);
            self.printed = text;
        }
        Ok(())
    }
}

/// Greedy decoding after the prompt with guessed tokens. `first` is the token
/// the prompt's pass picked and `drafter` holds the prompt. Each pass runs
/// the last token that the model picked and up to `plan.max_draft` guesses
/// of `drafter` (fewer when the [`Controller`] has shortened them), at the
/// positions after the ones `cache` holds, and returns the model's pick after
/// every one of them. The guesses that equal the picks before them are kept,
/// with the pick after the last of them; a wrong guess and the tokens after
/// it are dropped.
///
/// While the controller has stopped guessing, [`decode_ahead`] decodes one
/// token per pass for a stretch of tokens (a model that cannot look its next
/// token up on the GPU runs passes of one row). Every token of a stretch goes
/// to `drafter` too, so a later pass guesses from the whole reply.
///
/// A rejected guess leaves keys and values in the cache past the ones that
/// stay, but `cache.ids` ends before them and nothing reads them: a query
/// sees only the positions up to its own, and the next pass writes its rows
/// over them before it attends. At most `max_new - generated - 1` guesses go
/// into a pass, so a pass never writes a position past the last one a plain
/// run would write, and `cache.ids` ends where a plain run's would: the prompt
/// and the generated tokens that a pass fed, which is all of them after a stop
/// token and all but the last at `max_new`. A switch between guessing and
/// plain decoding happens with the pick that is not fed yet, so `cache.ids`
/// holds the same tokens at every switch.
///
/// A stop token ends the run when it is picked or when it is a kept guess;
/// the tokens after it are dropped. A stop string of `prompt.stop_text` or the
/// cancel flag of `prompt` is looked at after every token, kept guesses
/// and tokens of a plain stretch included, so the run ends at the token where
/// a plain run ends, and that token is not fed. Returns what the run did.
///
/// # Errors
/// When the tokenizer cannot decode the reply or a readback fails.
pub(crate) async fn decode_speculative(
    base: &Loaded,
    model: &Lfm2Model,
    prompt: &Prompt,
    plan: Plan,
    cache: &mut DecodeCache,
    (drafter, first): (&mut impl Drafter, u32),
    emit: &mut impl FnMut(&str),
) -> Result<Speculated> {
    let mut reply = Reply::default();
    let mut inputs: Vec<u32> = Vec::new();
    let mut run = Speculated {
        new_tokens: 0,
        decode_steps: 0,
        proposed: 0,
        accepted: 0,
    };
    let ahead = model.supports_token_buffer(&base.engine);
    let mut control = Controller::new(plan.max_draft, plan.adaptive);
    // Tokens the model picked, the first included.
    let mut picked = 0usize;
    let mut next = first;
    while reply.tokens.len() < plan.max_new {
        let began = Instant::now();
        let before = reply.tokens.len();
        let mode = control.mode();
        let max_draft = match mode {
            Mode::Draft(draft) => draft,
            Mode::Plain(count) if ahead => {
                // The pick `next` is not fed yet: a buffer holds its id for
                // the loop that reads each id a step behind.
                let stretch = Stretch {
                    token: UnifiedTensor::from_bytes(&base.ctx, &next.to_le_bytes(), &[1]),
                    next,
                    max_new: plan.max_new,
                    pause_at: before.saturating_add(count),
                };
                let done = decode_ahead(base, model, prompt, cache, stretch, &mut reply, emit)?;
                for &token in reply.tokens.get(before..).unwrap_or(&[]) {
                    drafter.push(token);
                }
                control.after_plain(reply.tokens.len() - before, began.elapsed());
                match done.end {
                    AheadEnd::Done => {
                        // The pick that ended the stretch has no step after it.
                        picked += done.decode_steps + 1;
                        break;
                    }
                    AheadEnd::Paused(pick) => {
                        picked += done.decode_steps;
                        next = pick;
                    }
                }
                continue;
            }
            Mode::Plain(_) => 0,
        };
        picked += 1;
        if prompt.stop.contains(&next) {
            break;
        }
        reply.push(base, next, emit)?;
        drafter.push(next);
        // Nothing would pick a token after a stop string or a cancel; the
        // token is not fed, as in the other loops.
        if prompt.halted(&reply.printed) {
            break;
        }
        // Nothing would pick a token after the last one.
        let Some(room) = plan
            .max_new
            .checked_sub(reply.tokens.len())
            .filter(|r| *r > 0)
        else {
            break;
        };
        inputs.clear();
        inputs.push(next);
        inputs.extend_from_slice(drafter.draft(max_draft.min(room - 1)));
        let ids = pick_rows(base, model, cache, &inputs).await?;
        let drafts = inputs.get(1..).unwrap_or(&[]);
        run.proposed += drafts.len();
        let accepted = drafts.iter().zip(&ids).take_while(|(d, p)| d == p).count();
        run.accepted += accepted;
        cache.ids.push(next);
        let mut stopped = false;
        for &token in drafts.iter().take(accepted) {
            picked += 1;
            if prompt.stop.contains(&token) {
                stopped = true;
                break;
            }
            reply.push(base, token, emit)?;
            drafter.push(token);
            // A stop string or a cancel ends the run at this token, which is
            // not fed, so the cache ends as in the other loops.
            if prompt.halted(&reply.printed) {
                stopped = true;
                break;
            }
            cache.ids.push(token);
        }
        if stopped {
            break;
        }
        let gained = reply.tokens.len() - before;
        match mode {
            Mode::Draft(_) => {
                control.after_pass((drafts.len(), accepted), gained, began.elapsed());
            }
            // A model without the GPU lookup: passes of one row are its plain
            // loop.
            Mode::Plain(_) => control.after_plain(gained, began.elapsed()),
        }
        next = ids
            .get(accepted)
            .copied()
            .ok_or("a pass returned fewer ids than it had rows")?;
    }
    run.new_tokens = reply.tokens.len();
    run.decode_steps = picked.saturating_sub(1);
    Ok(run)
}

/// Runs `inputs` after the ids `cache` holds, in one pass that writes their
/// keys and values at the positions after those ids, and returns the id the
/// model picks after each of them. `cache.ids` does not change.
async fn pick_rows(
    base: &Loaded,
    model: &Lfm2Model,
    cache: &mut DecodeCache,
    inputs: &[u32],
) -> Result<Vec<u32>> {
    let pos = cache.ids.len();
    let logits = no_grad(|| model.forward(&base.engine, inputs, pos, Some(&mut cache.kv), None));
    let picks = argmax_buffer(base, &logits.data);
    let ids = picks.to_vec(&base.ctx).await?;
    Ok(ids.iter().map(|id| id.to_bits()).collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    /// A drafter after `tokens` have been pushed.
    fn drafter(tokens: &[u32]) -> NgramDrafter {
        let mut d = NgramDrafter::default();
        for &t in tokens {
            d.push(t);
        }
        d
    }

    #[test]
    fn a_repeat_proposes_what_followed_it() {
        // The last two tokens, 1 2, were followed by 3 1 2.
        let d = drafter(&[1, 2, 3, 1, 2]);
        assert_eq!(d.draft(8), [3, 1, 2]);
        assert_eq!(d.draft(2), [3, 1]);
        assert_eq!(d.draft(0), [0u32; 0]);
    }

    #[test]
    fn the_latest_earlier_copy_wins() {
        // 1 2 was followed by 9 and later by 5; the later copy is the guess.
        let d = drafter(&[7, 1, 2, 9, 8, 1, 2, 5, 6, 1, 2]);
        assert_eq!(d.draft(3), [5, 6, 1]);
    }

    #[test]
    fn a_longer_match_wins_over_a_shorter_one() {
        // 4 1 2 has an earlier copy, followed by 9; 1 2 alone was last
        // followed by 8.
        let d = drafter(&[4, 1, 2, 9, 3, 1, 2, 8, 4, 1, 2]);
        assert_eq!(d.draft(3), [9, 3, 1]);
    }

    #[test]
    fn a_token_never_seen_before_has_no_guess() {
        assert_eq!(drafter(&[1, 2, 3]).draft(8), [0u32; 0]);
        assert_eq!(drafter(&[]).draft(8), [0u32; 0]);
    }

    #[test]
    fn the_guess_stops_at_the_end_of_the_text() {
        // The earlier copy of the last token or pair is followed by the
        // text up to the last token only.
        assert_eq!(drafter(&[5, 5]).draft(8), [5]);
        assert_eq!(drafter(&[5, 5, 5]).draft(8), [5]);
    }

    /// The guess by its definition: for n = 3, 2, 1, the tokens after the
    /// latest copy of the last n tokens that ends before the text does.
    fn naive_draft(tokens: &[u32], max: usize) -> Vec<u32> {
        for n in (1..=MAX_NGRAM).rev() {
            if tokens.len() < n {
                continue;
            }
            let tail = &tokens[tokens.len() - n..];
            let copy = (n..tokens.len()).rev().find(|&e| &tokens[e - n..e] == tail);
            if let Some(end) = copy {
                return tokens[end..tokens.len().min(end + max)].to_vec();
            }
        }
        Vec::new()
    }

    #[test]
    fn the_drafter_matches_a_search_of_the_text_after_every_token() {
        // A small alphabet repeats often, so that every length of n-gram has
        // matches and misses.
        for alphabet in [2u64, 4, 9] {
            let mut state = 12_345u64;
            let mut d = NgramDrafter::default();
            let mut tokens = Vec::new();
            for step in 0..300 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let token = ((state >> 33) % alphabet) as u32;
                tokens.push(token);
                d.push(token);
                for max in [0, 1, 3, 8] {
                    assert_eq!(
                        d.draft(max),
                        naive_draft(&tokens, max),
                        "alphabet {alphabet}, step {step}, max {max}"
                    );
                }
            }
        }
    }

    /// A pass of the given guesses, kept and tokens that took `ms` milliseconds.
    fn pass(c: &mut Controller, (proposed, accepted): (usize, usize), ms: u64) {
        let tokens = 1 + accepted;
        c.after_pass((proposed, accepted), tokens, Duration::from_millis(ms));
    }

    /// Runs the plain stretch `c` asks for in one go at `tokens_per_second`.
    fn run_plain(c: &mut Controller, tokens_per_second: u64) -> usize {
        let Mode::Plain(left) = c.mode() else {
            panic!("not in a plain stretch: {:?}", c.mode());
        };
        let ms = 1000 * left as u64 / tokens_per_second;
        c.after_plain(left, Duration::from_millis(ms));
        left
    }

    #[test]
    fn the_guesses_shrink_when_they_are_rejected() {
        let mut c = Controller::new(8, true);
        assert_eq!(c.mode(), Mode::Draft(8));
        // The share kept runs 0.25, then 0.125: each is below 0.3.
        pass(&mut c, (8, 0), 10);
        assert_eq!(c.mode(), Mode::Draft(4));
        pass(&mut c, (4, 0), 10);
        assert_eq!(c.mode(), Mode::Draft(2));
        // A pass with no guess changes nothing.
        let mut d = Controller::new(8, true);
        pass(&mut d, (0, 0), 10);
        assert_eq!(d.mode(), Mode::Draft(8));
    }

    #[test]
    fn the_guesses_grow_when_most_are_kept_up_to_the_flag() {
        let mut c = Controller::new(8, true);
        pass(&mut c, (8, 0), 10);
        assert_eq!(c.mode(), Mode::Draft(4));
        // 0.25 becomes 0.625: at or above 0.6, so the guesses double.
        pass(&mut c, (4, 4), 10);
        assert_eq!(c.mode(), Mode::Draft(8));
        // Never above `--draft-tokens`, which may be odd or 1.
        let mut four = Controller::new(4, true);
        pass(&mut four, (4, 4), 10);
        assert_eq!(four.mode(), Mode::Draft(4));
        let mut odd = Controller::new(5, true);
        pass(&mut odd, (5, 0), 10);
        assert_eq!(odd.mode(), Mode::Draft(2));
        pass(&mut odd, (2, 2), 10);
        assert_eq!(odd.mode(), Mode::Draft(4));
        let mut one = Controller::new(1, true);
        pass(&mut one, (1, 0), 10);
        assert_eq!(one.mode(), Mode::Draft(1));
    }

    #[test]
    fn drafting_stops_below_the_floor_whatever_the_clock_says() {
        let mut c = Controller::new(8, true);
        // Passes so fast that no plain loop could match them.
        for guesses in [8, 4, 2] {
            assert!(matches!(c.mode(), Mode::Draft(_)));
            pass(&mut c, (guesses, 0), 1);
        }
        // The plain loop has not been timed yet, so the stretch is the short
        // one that times it.
        assert_eq!(c.mode(), Mode::Plain(CALIBRATE_TOKENS));
    }

    #[test]
    fn the_plain_loop_is_timed_before_drafting_is_judged_against_it() {
        let mut c = Controller::new(8, true);
        // Half the guesses are kept, at 400 tokens per second.
        for _ in 0..PROBE_PASSES {
            pass(&mut c, (4, 2), 7);
        }
        assert_eq!(c.mode(), Mode::Plain(CALIBRATE_TOKENS));
        // Plain decoding does 100 tokens per second, so drafting is better
        // and goes on after the stretch.
        assert_eq!(run_plain(&mut c, 100), CALIBRATE_TOKENS);
        assert!(matches!(c.mode(), Mode::Draft(_)));
        for _ in 0..PROBE_PASSES + 2 {
            pass(&mut c, (4, 2), 7);
            assert!(matches!(c.mode(), Mode::Draft(_)), "{:?}", c.mode());
        }
    }

    #[test]
    fn drafting_stops_when_the_plain_loop_is_faster_and_tries_again_later() {
        let mut c = Controller::new(8, true);
        for _ in 0..PROBE_PASSES {
            pass(&mut c, (4, 2), 100);
        }
        assert_eq!(run_plain(&mut c, 200), CALIBRATE_TOKENS);
        // Drafting does 30 tokens per second against 200 for the plain loop.
        for pass_number in 1..=PROBE_PASSES {
            assert!(matches!(c.mode(), Mode::Draft(_)), "pass {pass_number}");
            pass(&mut c, (4, 2), 100);
        }
        // The first lost phase gets the shortest stretch, and each one after
        // it twice the one before, up to the cap.
        let mut expected = SHORTEST_PLAIN;
        for _ in 0..8 {
            assert_eq!(c.mode(), Mode::Plain(expected));
            assert_eq!(run_plain(&mut c, 200), expected);
            // A new phase: no judgment until it has run its passes.
            for _ in 0..PROBE_PASSES {
                assert!(matches!(c.mode(), Mode::Draft(_)));
                pass(&mut c, (4, 2), 100);
            }
            expected = (expected * 2).min(LONGEST_PLAIN);
        }
        assert_eq!(c.mode(), Mode::Plain(LONGEST_PLAIN));
    }

    #[test]
    fn a_stretch_ends_after_its_tokens_even_when_they_come_in_pieces() {
        let mut c = Controller::new(8, true);
        for _ in 0..PROBE_PASSES {
            pass(&mut c, (8, 0), 10);
        }
        assert_eq!(c.mode(), Mode::Plain(CALIBRATE_TOKENS));
        c.after_plain(1, Duration::from_millis(5));
        assert_eq!(c.mode(), Mode::Plain(CALIBRATE_TOKENS - 1));
        c.after_plain(CALIBRATE_TOKENS - 1, Duration::from_millis(75));
        assert!(matches!(c.mode(), Mode::Draft(_)));
    }

    #[test]
    fn a_repeated_stretch_later_wins_the_run_back() {
        let mut c = Controller::new(8, true);
        // A plain stretch that times the plain loop at 100 tokens per second.
        for _ in 0..PROBE_PASSES {
            pass(&mut c, (8, 0), 10);
        }
        run_plain(&mut c, 100);
        // The next phase loses against it: 20 tokens per second.
        for _ in 0..PROBE_PASSES {
            pass(&mut c, (4, 2), 150);
        }
        assert_eq!(run_plain(&mut c, 100), SHORTEST_PLAIN);
        // The text repeats now: most guesses are kept at 400 tokens per
        // second, so the phase stays, and the interval starts over.
        for _ in 0..PROBE_PASSES + 4 {
            assert!(matches!(c.mode(), Mode::Draft(_)));
            pass(&mut c, (8, 8), 22);
        }
        // The repeat ends: the passes slow down and their guesses are wrong,
        // so the run goes plain with the shortest stretch again.
        let mut passes = 0;
        while matches!(c.mode(), Mode::Draft(_)) {
            pass(&mut c, (8, 0), 150);
            passes += 1;
            assert!(passes < 20, "drafting never stopped");
        }
        assert_eq!(c.mode(), Mode::Plain(SHORTEST_PLAIN));
    }

    #[test]
    fn without_the_controller_every_pass_has_the_full_guesses() {
        let mut c = Controller::new(8, false);
        for _ in 0..10 {
            pass(&mut c, (8, 0), 1000);
            assert_eq!(c.mode(), Mode::Draft(8));
        }
        c.after_plain(5, Duration::from_millis(1));
        assert_eq!(c.mode(), Mode::Draft(8));
    }

    #[test]
    fn the_flags_turn_speculation_on_with_eight_draft_tokens() {
        #[derive(clap::Parser, Debug)]
        struct Cli {
            #[command(flatten)]
            speculate: SpeculateArgs,
        }
        let parse = |args: &[&str]| {
            let mut full = vec!["test"];
            full.extend_from_slice(args);
            <Cli as clap::Parser>::try_parse_from(full)
        };
        assert_eq!(parse(&[]).unwrap().speculate.max_draft(), 0);
        assert_eq!(
            parse(&["--speculate", "ngram"])
                .unwrap()
                .speculate
                .max_draft(),
            8
        );
        let four = parse(&["--speculate", "ngram", "--draft-tokens", "4"]);
        assert_eq!(four.unwrap().speculate.max_draft(), 4);
        assert_eq!(
            parse(&["--draft-tokens", "4"])
                .unwrap()
                .speculate
                .max_draft(),
            0
        );
        assert!(parse(&["--speculate", "other"]).is_err());
    }
}
