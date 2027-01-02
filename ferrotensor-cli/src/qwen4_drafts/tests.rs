use super::*;
use crate::qwen4_run::{chunked_prompt, Watcher};
use ferrotensor_graph::qwen4::{
    MtpChainOptions, PackSource, Qwen4Options, ReadAheadMode, ResidentOptions, WIDE_ROWS,
};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

#[test]
fn a_copy_needs_three_equal_tokens_and_gives_what_followed_them() {
    let rule = CopyRule::new(&[1, 2, 3, 4, 5, 9, 1, 2, 3]);
    assert_eq!(rule.draft(3, 3), [4, 5, 9]);
    assert_eq!(rule.draft(1, 3), [4]);
    assert!(rule.draft(0, 3).is_empty());
    assert!(rule.draft(3, 4).is_empty());
    // Two equal tokens are too few, also when the caller asks for less.
    assert!(CopyRule::new(&[1, 2, 7, 1, 2]).draft(3, 1).is_empty());
    for short in [&[][..], &[1], &[1, 1], &[1, 2, 3]] {
        assert!(CopyRule::new(short).draft(3, 3).is_empty());
    }
}

#[test]
fn the_longest_copy_wins_and_of_equal_ones_the_latest() {
    // `7 1 2 3` stood first, `1 2 3` alone after it.
    let text = [7, 1, 2, 3, 10, 8, 1, 2, 3, 20, 7, 1, 2, 3];
    assert_eq!(CopyRule::new(&text).draft(1, 3), [10]);
    let text = [7, 1, 2, 3, 10, 8, 1, 2, 3, 20, 6, 1, 2, 3];
    assert_eq!(CopyRule::new(&text).draft(1, 3), [20]);
}

#[test]
fn a_copy_that_reaches_the_end_repeats_itself() {
    assert_eq!(CopyRule::new(&[5, 5, 5, 5]).draft(4, 3), [5, 5, 5, 5]);
    let rule = CopyRule::new(&[1, 2, 1, 2, 1, 2]);
    assert_eq!(rule.draft(5, 3), [1, 2, 1, 2, 1]);
}

#[test]
fn a_rule_that_grows_is_the_rule_of_the_whole_text() {
    let text: Vec<u32> = (0..200u32).map(|i| i * i % 7 % 3).collect();
    let mut grown = CopyRule::default();
    for end in 1..=text.len() {
        grown.push(text[end - 1]);
        for min in [3, 8, 20] {
            let drafts = grown.draft(3, min);
            assert_eq!(drafts, CopyRule::new(&text[..end]).draft(3, min));
            // Checked against a search through every earlier place.
            let same = |place: usize| {
                let pairs = text[..place].iter().rev().zip(text[..end].iter().rev());
                pairs.take_while(|(a, b)| a == b).count()
            };
            let found = (1..end).any(|place| same(place) >= min);
            assert_eq!(!drafts.is_empty(), found, "{end} tokens, {min}");
        }
    }
}

/// The tiny model with a draft head, after a prompt. Every row waits for all
/// the experts it wants, so a pass and the steps it stands for run the same.
struct Rig {
    ctx: Rc<WgpuContext>,
    engine: Rc<ComputeEngine>,
    model: Qwen4Model,
    prompt: Vec<u32>,
    logits: Vec<f32>,
}

const VOCAB: u32 = 256;

thread_local! {
    /// One device and one set of compiled kernels for all rigs of a test.
    static GPU: (Rc<WgpuContext>, Rc<ComputeEngine>) = {
        let ctx = Rc::new(pollster::block_on(WgpuContext::new()));
        let engine = Rc::new(ComputeEngine::new(&ctx));
        (ctx, engine)
    };
}

impl Rig {
    /// `None` without `FERROTENSOR_QWEN4_DRAFT_FIXTURE`, a directory with the
    /// `config.json` of a tiny model with `mtp.*` tensors and its 4-bit pack
    /// `model.ft.gguf`.
    fn new(prompt: usize, head_slots: usize) -> Option<Self> {
        Self::with_head(prompt, (head_slots, MtpChainOptions::default(), true))
    }

    /// [`new`](Self::new) with the options of the chain, and whether the
    /// prompt reads experts for the head.
    fn with_head(
        prompt: usize,
        (head_slots, chain, warm): (usize, MtpChainOptions, bool),
    ) -> Option<Self> {
        let mut rig = Self::before_the_prompt((head_slots, chain))?;
        let Self {
            ctx,
            engine,
            model,
            logits,
            ..
        } = &mut rig;
        let prompt: Vec<u32> = (0..prompt as u32).map(|i| (i * 37 + 5) % VOCAB).collect();
        for (i, &token) in prompt.iter().enumerate() {
            *logits = model.step(ctx, engine, token).expect("prompt");
            if let Some(&after) = prompt.get(i + 1) {
                // A guess, not only the fill, reads experts for the head.
                model.mtp_next(ctx, engine, after, warm).expect("fill");
            }
        }
        model.start_resident_routing(ctx).expect("mode");
        rig.prompt = prompt;
        Some(rig)
    }

    /// The model with its head, and no token run.
    fn before_the_prompt((head_slots, chain): (usize, MtpChainOptions)) -> Option<Self> {
        let Ok(dir) = std::env::var("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
            eprintln!("skipping: set FERROTENSOR_QWEN4_DRAFT_FIXTURE");
            return None;
        };
        let dir = PathBuf::from(dir);
        let text = std::fs::read_to_string(dir.join("config.json")).expect("config");
        let mut config = Qwen4Config::from_json(&text).expect("config");
        assert_eq!(config.vocab, VOCAB as usize);
        // A budget of four groups: the indexer selects from token 20 on.
        config.indexer.budget = 4 * config.indexer.group;
        let (ctx, engine) = GPU.with(Clone::clone);
        let source = Arc::new(PackSource::open(&dir.join("model.ft.gguf")).expect("pack"));
        let options = Qwen4Options {
            f16_weights: false,
            positions: 256,
            expert_slots: 3,
            read_ahead: ReadAheadMode::Predict,
            read_threads: 2,
            resident: Some(ResidentOptions {
                late: config.top_k * WIDE_ROWS,
                late_floor: 0.0,
                late_delay: 0,
                ..ResidentOptions::default()
            }),
            ..Qwen4Options::default()
        };
        let mut model = Qwen4Model::build(&ctx, config, source, options).expect("model");
        model.enable_mtp(&ctx, head_slots, false).expect("head");
        model
            .enable_mtp_chain(&ctx, 250..VOCAB, chain)
            .expect("chain");
        Some(Self {
            ctx,
            engine,
            model,
            prompt: Vec::new(),
            logits: Vec::new(),
        })
    }

    /// The loop of `generate` without `--fast`.
    fn single(&mut self, sampler: &mut Sampler, max_new: usize, eos: u32) -> Vec<u32> {
        let mut logits = self.logits.clone();
        let mut ids = Vec::new();
        while ids.len() < max_new {
            let next = sampler.sample(&logits);
            if next == eos {
                break;
            }
            ids.push(next);
            if ids.len() == max_new {
                break;
            }
            logits = self
                .model
                .step(&self.ctx, &self.engine, next)
                .expect("step");
        }
        ids
    }

    fn rows(
        &mut self,
        sampler: &mut Sampler,
        (rows, max_new, eos): (usize, usize, u32),
        drafts: &mut impl Drafts,
    ) -> (Vec<u32>, RowsReport) {
        let written = self.written(sampler, (rows, max_new, eos), drafts);
        (written.ids, written.report)
    }

    fn written(
        &mut self,
        sampler: &mut Sampler,
        (rows, max_new, eos): (usize, usize, u32),
        drafts: &mut impl Drafts,
    ) -> Written {
        let row_loop = RowLoop {
            ctx: &self.ctx,
            engine: &self.engine,
            rows,
            max_new,
            ends: &[eos],
        };
        let mut seen = Vec::new();
        let mut kept = 0;
        let written = row_loop
            .run(
                &mut self.model,
                sampler,
                &self.logits,
                drafts,
                |ids| {
                    assert!(ids.len() > seen.len() && ids.starts_with(&seen));
                    seen = ids.to_vec();
                    Ok(true)
                },
                |_, n| {
                    kept += n;
                    Ok(())
                },
            )
            .expect("reply");
        assert_eq!(seen, written.ids);
        assert_eq!(kept, written.report.tokens);
        assert_eq!(self.model.position(), self.prompt.len() + kept);
        written
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32 % n
    }
}

/// Guesses that know the reply and are right `right` times in 4.
struct Scripted {
    truth: Vec<u32>,
    at: usize,
    right: u32,
    rng: Rng,
}

impl Drafts for Scripted {
    fn draft(
        &mut self,
        _: &mut Qwen4Model,
        accepted: &[u32],
        max: usize,
    ) -> Result<(Source, Vec<u32>)> {
        assert_eq!(accepted, &self.truth[self.at..self.at + accepted.len()]);
        self.at += accepted.len();
        let guesses = (self.at..self.at + max)
            .map(|i| match self.truth.get(i) {
                Some(&id) if self.rng.below(4) < self.right => id,
                _ => self.rng.below(VOCAB),
            })
            .collect();
        Ok((Source::Head, guesses))
    }
}

/// Runs the draft head after every pass, as [`ModelDrafts`] does, but knows
/// the reply and puts the right token in the place of 3 of 4 guesses. So the
/// head takes in several kept rows at once, which the guesses of a random
/// tiny model never bring about.
struct Helped {
    ctx: Rc<WgpuContext>,
    engine: Rc<ComputeEngine>,
    truth: Scripted,
}

impl Drafts for Helped {
    fn draft(
        &mut self,
        model: &mut Qwen4Model,
        accepted: &[u32],
        max: usize,
    ) -> Result<(Source, Vec<u32>)> {
        let guesses = model.mtp_chain(&self.ctx, &self.engine, accepted, max)?;
        assert_eq!(guesses.len(), max);
        self.truth.draft(model, accepted, max)
    }
}

const NO_EOS: u32 = u32::MAX;

/// The reply of passes of `rows` rows is the reply of the one-row loop,
/// for every source of guesses and for guesses that are right 0 to 4 times
/// in 4.
fn passes_give_the_reply_of_the_steps(rows: usize, sampler: fn() -> Sampler) {
    const NEW: usize = 48;
    let Some(mut one) = Rig::new(17, 8) else {
        return;
    };
    let truth = one.single(&mut sampler(), NEW, NO_EOS);
    assert_eq!(truth.len(), NEW);
    let script = |right| Scripted {
        truth: truth.clone(),
        at: 0,
        right,
        rng: Rng(u64::from(right) + 9),
    };
    // The copy rule has read the reply before, so its copies are right, or
    // only the prompt, so that the head guesses.
    for known in [&truth[..], &[]] {
        let mut rig = Rig::new(17, 8).expect("rig");
        let (ctx, engine) = (Rc::clone(&rig.ctx), Rc::clone(&rig.engine));
        let text = [known, &rig.prompt].concat();
        let mut drafts = ModelDrafts::new(&ctx, &engine, &text);
        let (ids, report) = rig.rows(&mut sampler(), (rows, NEW, NO_EOS), &mut drafts);
        assert!(ids == truth, "{rows} rows, {} known", known.len());
        assert_eq!(report.tokens, NEW - 1);
        assert!(report.head.passes > 0);
        if !known.is_empty() {
            assert!(report.copy.right[0] > 0, "no copy was right");
            assert!(report.passes < NEW - 1);
        }
    }
    for right in 0..=4 {
        let mut rig = Rig::new(17, 8).expect("rig");
        let (ids, report) = rig.rows(&mut sampler(), (rows, NEW, NO_EOS), &mut script(right));
        assert!(ids == truth, "{rows} rows, {right} of 4 right");
        assert_eq!(report.tokens, NEW - 1);
        if right == 4 {
            assert_eq!(report.passes, (NEW - 1).div_ceil(rows));
            assert_eq!(report.head.judged, report.head.right);
            assert_eq!(report.head.ran, report.head.right);
        }
    }
    let mut rig = Rig::new(17, 8).expect("rig");
    let mut helped = Helped {
        ctx: Rc::clone(&rig.ctx),
        engine: Rc::clone(&rig.engine),
        truth: script(3),
    };
    let (ids, report) = rig.rows(&mut sampler(), (rows, NEW, NO_EOS), &mut helped);
    assert!(ids == truth, "{rows} rows, helped head");
    assert!(report.passes < NEW - 1);
}

fn greedy() -> Sampler {
    Sampler::new(0.0, 0, 1.0, Some(1))
}

fn sampled() -> Sampler {
    Sampler::new(0.7, 0, 0.9, Some(2))
}

/// The logits of the tiny model are nearly flat, so a low temperature still
/// draws many different tokens.
fn cold() -> Sampler {
    Sampler::new(0.05, 20, 1.0, Some(3))
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn greedy_passes_of_2_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(2, greedy);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn greedy_passes_of_4_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(4, greedy);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn greedy_passes_of_8_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(8, greedy);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn sampled_passes_of_2_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(2, sampled);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn sampled_passes_of_4_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(4, sampled);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn sampled_passes_of_8_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(8, sampled);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn cold_passes_of_2_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(2, cold);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn cold_passes_of_4_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(4, cold);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn cold_passes_of_8_rows_give_the_reply_of_the_steps() {
    passes_give_the_reply_of_the_steps(8, cold);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_reply_ends_at_the_stop_token_and_at_the_length_in_any_row() {
    let sampler = || Sampler::new(0.7, 0, 0.9, Some(2));
    let Some(mut one) = Rig::new(9, 8) else {
        return;
    };
    let truth = one.single(&mut sampler(), 24, NO_EOS);
    let script = |right| Scripted {
        truth: truth.clone(),
        at: 0,
        right,
        rng: Rng(5),
    };
    for max_new in 0..=6 {
        let mut rig = Rig::new(9, 8).expect("rig");
        let (ids, report) = rig.rows(&mut sampler(), (4, max_new, NO_EOS), &mut script(4));
        assert_eq!(ids, truth[..max_new]);
        assert_eq!(report.tokens, max_new.saturating_sub(1));
    }
    let mut ends = 0;
    for end in 0..10 {
        let eos = truth[end];
        if truth[..end].contains(&eos) {
            continue;
        }
        ends += 1;
        for right in [0, 4] {
            let mut rig = Rig::new(9, 8).expect("rig");
            let (ids, report) = rig.rows(&mut sampler(), (4, 24, eos), &mut script(right));
            assert_eq!(ids, truth[..end], "stop at {end}, {right} of 4 right");
            // The stop token is chosen and never runs.
            assert_eq!(report.tokens, end);
        }
    }
    assert!(ends >= 6, "only {ends} different stop tokens");
}

/// A pass with a value that f16 cannot hold runs again: a prompt from the start of the whole
/// conversation, for its recurrent states cannot be taken back, and a pass of the reply alone.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_pass_that_runs_again_leaves_the_reply_as_it_is() {
    let text: Vec<u32> = (0..15).map(|i| (i * 37 + 5) % VOCAB).collect();
    let reply = |overflow_at: usize| {
        let mut rig = Rig::before_the_prompt((8, MtpChainOptions::default()))?;
        let (ctx, engine) = (rig.ctx.clone(), rig.engine.clone());
        let mut watcher = Watcher::new(None, None, 3);
        crate::OVERFLOW_AT.set(overflow_at);
        for (turn, held, end) in [(1, 0, 6), (2, 6, text.len())] {
            if held > 0 {
                let after = rig.model.mtp_next(&ctx, &engine, text[held], false);
                after.expect("the token after the turn before");
            }
            let (said, how) = ((&text[..end], held), (3, true));
            rig.logits = chunked_prompt(&ctx, &engine, &mut rig.model, &mut watcher, said, how)
                .expect("prompt");
            let left = overflow_at.saturating_sub(turn);
            assert_eq!(crate::OVERFLOW_AT.get(), left, "prompt {turn} was not read");
        }
        rig.model.start_resident_routing(&ctx).expect("mode");
        rig.prompt.clone_from(&text);
        let bits: Vec<u32> = rig.logits.iter().map(|v| v.to_bits()).collect();
        let mut drafts = ModelDrafts::new(&ctx, &engine, &text);
        let (ids, _) = rig.rows(&mut sampled(), (4, 12, VOCAB), &mut drafts);
        Some((bits, ids, crate::OVERFLOW_AT.get()))
    };
    let Some(calm) = reply(0) else {
        return;
    };
    // The prompts of two turns, then at least three passes of four rows.
    for pass in 1..=5 {
        assert_eq!(reply(pass), Some(calm.clone()), "pass {pass} runs again");
    }
}

/// A NaN can end a prompt with an error of the router, so an error hides no overflow: the prompt
/// runs again then, and its own error comes back.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_prompt_that_ends_with_an_error_is_looked_at_too() {
    let Some(mut rig) = Rig::before_the_prompt((8, MtpChainOptions::default())) else {
        return;
    };
    let (ctx, engine) = (rig.ctx.clone(), rig.engine.clone());
    let mut watcher = Watcher::new(None, None, 3);
    crate::OVERFLOW_AT.set(1);
    // The second chunk has a token that the model does not know.
    let said = [5, 6, 7, 8, VOCAB, 9];
    let ran = chunked_prompt(
        &ctx,
        &engine,
        &mut rig.model,
        &mut watcher,
        (&said, 0),
        (3, true),
    );
    let error = ran.expect_err("the token is refused").to_string();
    assert!(error.contains("outside the vocabulary"), "{error}");
    assert_eq!(crate::OVERFLOW_AT.get(), 0, "the counter was read");
}

/// After passes with rows taken back, the first guess of a chain is the guess
/// of a head that saw every token by itself, with all experts and the whole
/// output matrix; and the later guesses are those of a chain in that model.
/// So the head has the right keys and values for every position, and no guess
/// leaves a trace, before and after the indexer begins to select.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn the_head_guesses_as_one_that_saw_every_token_alone() {
    const DEPTH: usize = 3;
    let mut rng = Rng(3);
    let text: Vec<u32> = (0..90).map(|_| rng.below(VOCAB)).collect();
    // Every expert of the head has a slot, and the prompt loads them.
    let Some(mut exact) = Rig::new(40, 8) else {
        return;
    };
    let mut steps = Rig::new(40, 8).expect("rig");
    let mut wide = Rig::new(40, 8).expect("rig");
    let mut want = Vec::new();
    for pair in text.windows(2) {
        for rig in [&mut exact, &mut steps] {
            rig.model
                .step(&rig.ctx, &rig.engine, pair[0])
                .expect("step");
        }
        let first = exact
            .model
            .mtp_next(&exact.ctx, &exact.engine, pair[1], true)
            .expect("guess");
        let chain = steps
            .model
            .mtp_chain(&steps.ctx, &steps.engine, &pair[1..], DEPTH)
            .expect("chain");
        assert_eq!(first, Some(chain[0]), "position {}", exact.model.position());
        want.push(chain);
    }
    let mut at = 0;
    let mut seen = std::collections::HashSet::new();
    while at + 9 < text.len() {
        let rows = 1 + rng.below(8) as usize;
        let kept = 1 + rng.below(rows as u32) as usize;
        let pass: Vec<u32> = (0..rows)
            .map(|r| match r < kept {
                true => text[at + r],
                false => rng.below(VOCAB),
            })
            .collect();
        let Rig {
            ctx, engine, model, ..
        } = &mut wide;
        model.wide_step(ctx, engine, &pass).expect("pass");
        assert!(model.mtp_chain(ctx, engine, &pass[..1], 1).is_err());
        model.keep_rows(ctx, engine, kept).expect("keep");
        let accepted = &text[at + 1..=at + kept];
        at += kept;
        // Without a guess in some passes, as after a copy.
        let depth = rng.below(DEPTH as u32 + 1) as usize;
        let got = model
            .mtp_chain(ctx, engine, accepted, depth)
            .expect("chain");
        assert_eq!(got, want[at - 1][..depth], "after {at} tokens");
        seen.extend(got);
    }
    assert!(seen.len() > 8, "the head guesses {} ids only", seen.len());
}

/// A prompt in chunks, with a call of the head for each, leaves the head the
/// keys and values of the steps: it guesses the same afterwards, before and
/// after the indexer begins to select.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_prompt_in_chunks_fills_the_head_as_its_steps_do() {
    let chain = MtpChainOptions {
        exact: true,
        ..MtpChainOptions::default()
    };
    let mut rng = Rng(23);
    let text: Vec<u32> = (0..100).map(|_| rng.below(VOCAB)).collect();
    for (prompt, chunk) in [(12, 5), (13, 6), (70, 16), (70, 69)] {
        let Some(mut steps) = Rig::before_the_prompt((8, chain)) else {
            return;
        };
        let mut chunks = Rig::before_the_prompt((8, chain)).expect("rig");
        for pair in text[..prompt].windows(2) {
            let (ctx, engine) = (&steps.ctx, &steps.engine);
            steps.model.advance(ctx, engine, pair[0]).expect("step");
            let fill = steps.model.mtp_next(ctx, engine, pair[1], false);
            fill.expect("fill");
        }
        let (ctx, engine) = (&steps.ctx, &steps.engine);
        let last = text[prompt - 1];
        steps.model.advance(ctx, engine, last).expect("step");
        let model = &mut chunks.model;
        assert!(model.mtp_fill(ctx, engine, &[]).is_err());
        for start in (0..prompt).step_by(chunk) {
            let end = prompt.min(start + chunk);
            let part = &text[start..end];
            model
                .advance_chunked(ctx, engine, part, chunk)
                .expect("chunk");
            let known = prompt.min(end + 1);
            let fill = model.mtp_fill(ctx, engine, &text[start + 1..known]);
            fill.expect("fill");
        }
        for at in prompt..text.len() {
            let [a, b] = [&mut steps.model, &mut chunks.model].map(|model| {
                let guesses = model.mtp_chain(ctx, engine, &text[at..=at], 3);
                model.advance(ctx, engine, text[at]).expect("step");
                guesses.expect("chain")
            });
            assert_eq!(a, b, "prompt of {prompt} by {chunk}, position {at}");
        }
    }
}

/// The next turn of a chat finds the model and its head after a reply in
/// passes as after the same reply token by token: the same logits and guesses
/// follow. The replies end after `lens` tokens, at a stop token or by their
/// length.
fn a_turn_goes_on_as_after_the_steps(lens: &[usize], stop: bool) {
    const CLOSING: [u32; 2] = [251, 10];
    let mut rng = Rng(31);
    let turn: Vec<u32> = (0..45).map(|_| rng.below(VOCAB)).collect();
    let (turn, later) = turn.split_at(30);
    let Some(mut one) = Rig::new(17, 8) else {
        return;
    };
    let truth = one.single(&mut sampled(), 24, NO_EOS);
    for &len in lens {
        let (max_new, eos) = match stop {
            true => (24, truth[len]),
            false => (len, NO_EOS),
        };
        assert!(!truth[..len].contains(&eos), "another length: {truth:?}");
        let mut passes = Rig::new(17, 8).expect("rig");
        let mut drafts = Helped {
            ctx: Rc::clone(&passes.ctx),
            engine: Rc::clone(&passes.engine),
            truth: Scripted {
                truth: truth.clone(),
                at: 0,
                right: 3,
                rng: Rng(5),
            },
        };
        let written = passes.written(&mut sampled(), (4, max_new, eos), &mut drafts);
        assert_eq!(written.ids, truth[..len]);
        let (ctx, engine) = (&passes.ctx, &passes.engine);
        let model = &mut passes.model;
        let settled = written.settle((ctx, engine), model, CLOSING[0]);
        settled.expect("settle");
        model.stop_resident_routing();
        for (token, after) in [(CLOSING[0], CLOSING[1]), (CLOSING[1], turn[0])] {
            model.advance(ctx, engine, token).expect("step");
            model.mtp_next(ctx, engine, after, false).expect("fill");
        }
        let logits = model.prefill_chunked(ctx, engine, turn, turn.len());
        let mut got = logits.expect("chunk");
        model.mtp_fill(ctx, engine, &turn[1..]).expect("fill");

        let mut steps = Rig::new(17, 8).expect("rig");
        let all = [&truth[..len], &CLOSING, turn].concat();
        let model = &mut steps.model;
        let mut want = Vec::new();
        for (i, &token) in all.iter().enumerate() {
            model.mtp_next(ctx, engine, token, false).expect("fill");
            if i == len {
                model.stop_resident_routing();
            }
            want = model.step(ctx, engine, token).expect("step");
        }
        assert_eq!(model.position(), passes.model.position());
        for &token in later {
            let far = got.iter().zip(&want).map(|(a, b)| (a - b).abs());
            assert!(far.fold(0.0, f32::max) < 1e-3, "{len} tokens, stop {eos}");
            [got, want] = [&mut passes.model, &mut steps.model].map(|model| {
                let guesses = model.mtp_chain(ctx, engine, &[token], 3).expect("chain");
                let mut all = model.step(ctx, engine, token).expect("step");
                all.extend(guesses.iter().map(|&id| id as f32));
                all
            });
        }
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_turn_after_a_stopped_reply_goes_on_as_after_the_steps() {
    a_turn_goes_on_as_after_the_steps(&[0, 1, 3], true);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_turn_after_a_longer_stopped_reply_goes_on_as_after_the_steps() {
    a_turn_goes_on_as_after_the_steps(&[2, 6, 9], true);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_turn_after_a_cut_reply_goes_on_as_after_the_steps() {
    a_turn_goes_on_as_after_the_steps(&[1, 2, 5], false);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_turn_after_a_longer_cut_reply_goes_on_as_after_the_steps() {
    a_turn_goes_on_as_after_the_steps(&[4, 8, 9], false);
}

/// The chains of a head after each token of a text, on its own steps.
fn chains(head: (usize, MtpChainOptions, bool), tokens: usize) -> Option<(Vec<Vec<u32>>, u64)> {
    let mut rng = Rng(11);
    let mut rig = Rig::with_head(12, head)?;
    let Rig {
        ctx, engine, model, ..
    } = &mut rig;
    let guesses = (0..tokens)
        .map(|_| {
            model.step(ctx, engine, rng.below(VOCAB)).expect("step");
            let after = [rng.below(VOCAB)];
            model.mtp_chain(ctx, engine, &after, 3).expect("chain")
        })
        .collect();
    let reads = model.mtp_times().expect("head").reads;
    Some((guesses, reads))
}

/// The slots of the head fill between the chains, so with room for every
/// expert a head that began with none soon guesses as one that waits for each
/// expert it wants. With fewer slots some guesses differ, and they do not
/// depend on when a read lands.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn the_head_fills_its_slots_between_the_chains() {
    let (resident, tokens) = (MtpChainOptions::default(), 60);
    let exact = MtpChainOptions {
        exact: true,
        ..resident
    };
    let Some((want, reads)) = chains((8, exact, true), tokens) else {
        return;
    };
    assert_eq!(reads, 0, "an exact chain has no reads in the background");
    // Waiting for the reads gives the same guesses with the fewest slots.
    assert_eq!(chains((1, exact, false), tokens).expect("rig").0, want);
    let (cold, reads) = chains((8, resident, false), tokens).expect("rig");
    assert_ne!(cold[0], want[0], "the first chain has no expert");
    assert_eq!(cold[30..], want[30..]);
    assert!((1..=8).contains(&reads), "{reads} reads for 8 slots");
    let few = chains((3, resident, false), tokens).expect("rig");
    let same = few.0.iter().zip(&want).filter(|(a, b)| a == b).count();
    println!(
        "3 slots: {same} of {tokens} chains as with all, {} reads",
        few.1
    );
    assert!(same < tokens && few.1 > 3);
    assert_eq!(chains((3, resident, false), tokens).expect("rig"), few);
}

/// A sequence after a reset has the guesses of a new model: with 3 slots they
/// depend on what the head has read and wanted before.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn the_head_guesses_after_a_reset_as_a_new_one() {
    let Some(mut rig) = Rig::before_the_prompt((3, MtpChainOptions::default())) else {
        return;
    };
    let Rig {
        ctx, engine, model, ..
    } = &mut rig;
    let mut sequence = |seed: u64| -> Vec<Vec<u32>> {
        let mut rng = Rng(seed);
        let chain = |_| {
            model.step(ctx, engine, rng.below(VOCAB)).expect("step");
            let after = [rng.below(VOCAB)];
            model.mtp_chain(ctx, engine, &after, 3).expect("chain")
        };
        let guesses = (0..25).map(chain).collect();
        model.reset(ctx);
        guesses
    };
    let first = sequence(11);
    assert_ne!(sequence(12), first);
    assert_eq!(sequence(11), first);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_chain_ends_with_the_positions_and_refuses_what_it_cannot_take_in() {
    let Some(mut rig) = Rig::new(5, 2) else {
        return;
    };
    let Rig {
        ctx, engine, model, ..
    } = &mut rig;
    assert!(model.mtp_chain(ctx, engine, &[], 1).is_err());
    // No pass of several rows ran.
    assert!(model.mtp_chain(ctx, engine, &[1, 2], 1).is_err());
    assert!(model
        .enable_mtp_chain(ctx, 250..VOCAB + 1, MtpChainOptions::default())
        .is_err());
    while model.position() < 254 {
        model.step(ctx, engine, 7).expect("step");
        model.mtp_chain(ctx, engine, &[7], 0).expect("fill");
    }
    assert_eq!(model.mtp_chain(ctx, engine, &[7], 9).expect("end").len(), 3);
}
