//! Exact speculative decoding for greedy runs: a drafter guesses the next
//! tokens from the text so far, one pass of the model checks the guesses, and
//! the longest run of correct guesses is kept together with the token the
//! model picks after it. The tokens equal those of the loop that runs one
//! token per pass; a repeated text takes fewer passes.

use crate::{
    argmax_buffer, coop_may_run, coop_overflow_fallback, coop_overflows_before, DecodeCache,
    Loaded, Prompt, Result,
};
use clap::{Args, ValueEnum};
use ferrotensor_autograd::no_grad;
use ferrotensor_graph::lfm::Lfm2Model;
use std::collections::HashMap;

/// The longest run of tokens the drafter matches against the earlier text.
const MAX_NGRAM: usize = 3;

/// Where `--speculate` gets its draft tokens.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum Speculate {
    /// Prompt lookup: find the last 3, 2 or 1 tokens earlier in the prompt
    /// and the reply so far, and propose the tokens that followed them.
    Ngram,
    /// The multi-token-prediction head of a qwen4_moe pack guesses the token
    /// after the next one.
    Mtp,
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
    /// The most tokens guessed for one pass; used with --speculate.
    #[arg(long, default_value_t = 8, value_name = "N")]
    draft_tokens: usize,
}

impl SpeculateArgs {
    /// The most tokens to guess per pass; 0 when speculation is off.
    pub(crate) fn max_draft(&self) -> usize {
        match self.speculate {
            Some(Speculate::Ngram) => self.draft_tokens,
            Some(Speculate::Mtp) | None => 0,
        }
    }

    /// Whether any `--speculate` drafter is set.
    pub(crate) fn is_set(&self) -> bool {
        self.speculate.is_some()
    }

    /// Whether `--speculate mtp` is set.
    pub(crate) fn mtp(&self) -> bool {
        self.speculate == Some(Speculate::Mtp)
    }

    /// Says on stderr when `--speculate` is set and the run cannot use it.
    pub(crate) fn explain_unused(&self, greedy: bool, cache: bool) {
        if self.speculate.is_none() {
            return;
        }
        if self.mtp() {
            eprintln!(
                "--speculate mtp needs a qwen4_moe pack with `generate --raw`; decoding without it"
            );
        } else if !greedy {
            eprintln!("--speculate needs greedy decoding (--temperature 0); decoding without it");
        } else if !cache {
            eprintln!("--speculate needs the KV cache; decoding without it");
        }
    }

    fn unused_qwen4_message(&self) -> Option<&'static str> {
        (self.speculate == Some(Speculate::Ngram)).then_some(
            "--speculate ngram is not supported for qwen4_moe models (use --speculate mtp); decoding without it",
        )
    }

    /// Says on stderr when `--speculate` is set to a drafter `qwen4_moe`
    /// `generate` does not use.
    pub(crate) fn explain_unused_qwen4(&self) {
        if let Some(message) = self.unused_qwen4_message() {
            eprintln!("{message}");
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

/// The limits of one speculative run.
pub(crate) struct Plan {
    /// Tokens to generate at most.
    pub(crate) max_new: usize,
    /// The most tokens guessed for one pass.
    pub(crate) max_draft: usize,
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
    /// Staging threads of the passes that went past the f16 range in the
    /// cooperative-matrix kernels; each such pass ran again on the f32 ones.
    pub(crate) f16_overflows: u64,
}

/// Greedy decoding after the prompt with guessed tokens. `first` is the token
/// the prompt's pass picked and `drafter` holds the prompt. Each pass runs
/// the last token that the model picked and up to `plan.max_draft` guesses
/// of `drafter`, at the positions after the ones `cache` holds, and returns
/// the model's pick after every one of them. The guesses that equal the picks
/// before them are kept, with the pick after the last of them; a wrong guess
/// and the tokens after it are dropped.
///
/// A rejected guess leaves keys and values in the cache past the ones that
/// stay, but `cache.ids` ends before them and nothing reads them: a query
/// sees only the positions up to its own, and the next pass writes its rows
/// over them before it attends. At most `max_new - generated - 1` guesses go
/// into a pass, so a pass never writes a position past the last one a plain
/// run would write, and `cache.ids` ends where a plain run's would: the prompt
/// and the generated tokens that a pass fed, which is all of them after a stop
/// token and all but the last at `max_new`.
///
/// A stop token ends the run when it is picked or when it is a kept guess;
/// the tokens after it are dropped. A stop string of `prompt.stop_text` or the
/// cancel flag of `prompt` is looked at after every token, kept guesses
/// included, so the run ends at the token where a plain run ends, and that
/// token is not fed. Returns what the run did.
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
    let mut generated: Vec<u32> = Vec::new();
    let mut chars = crate::reply_text::ReplyChars::default();
    let mut inputs: Vec<u32> = Vec::new();
    let mut run = Speculated {
        new_tokens: 0,
        decode_steps: 0,
        proposed: 0,
        accepted: 0,
        f16_overflows: 0,
    };
    // Tokens the model picked, the first included.
    let mut picked = 0usize;
    let mut next = first;
    while generated.len() < plan.max_new {
        picked += 1;
        if prompt.stop.contains(&next) {
            break;
        }
        let halted = stream_token(base, &mut generated, &mut chars, prompt, next, emit)?;
        drafter.push(next);
        // Nothing would pick a token after a stop string or a cancel; the
        // token is not fed, as in the other loops.
        if halted {
            break;
        }
        // Nothing would pick a token after the last one.
        let Some(room) = plan.max_new.checked_sub(generated.len()).filter(|r| *r > 0) else {
            break;
        };
        inputs.clear();
        inputs.push(next);
        inputs.extend_from_slice(drafter.draft(plan.max_draft.min(room - 1)));
        let (ids, grown) = pick_rows(base, model, cache, &inputs).await?;
        run.f16_overflows += grown;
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
            let halted = stream_token(base, &mut generated, &mut chars, prompt, token, emit)?;
            drafter.push(token);
            // A stop string or a cancel ends the run at this token, which is
            // not fed, so the cache ends as in the other loops.
            if halted {
                stopped = true;
                break;
            }
            cache.ids.push(token);
        }
        if stopped {
            break;
        }
        next = ids
            .get(accepted)
            .copied()
            .ok_or("a pass returned fewer ids than it had rows")?;
    }
    chars.finish(emit);
    run.new_tokens = generated.len();
    run.decode_steps = picked.saturating_sub(1);
    Ok(run)
}

/// Adds `token` to `generated` and streams the text it completes to `emit`.
fn stream_token(
    base: &Loaded,
    generated: &mut Vec<u32>,
    chars: &mut crate::reply_text::ReplyChars,
    prompt: &Prompt,
    token: u32,
    emit: &mut impl FnMut(&str),
) -> Result<bool> {
    generated.push(token);
    let text = base.tokenizer.decode(generated.as_slice())?;
    Ok(chars.step(&text, prompt, emit))
}

/// Runs `inputs` after the ids `cache` holds, in one pass that writes their
/// keys and values at the positions after those ids, and returns the id the
/// model picks after each of them, and how many f16 overflows made the pass
/// run again on the f32 kernels. `cache.ids` does not change; a rerun writes
/// the same positions again.
async fn pick_rows(
    base: &Loaded,
    model: &Lfm2Model,
    cache: &mut DecodeCache,
    inputs: &[u32],
) -> Result<(Vec<u32>, u64)> {
    let pos = cache.ids.len();
    let before = if coop_may_run(base, inputs.len()) {
        coop_overflows_before(base).await?
    } else {
        None
    };
    let mut overflows = 0u64;
    loop {
        let logits =
            no_grad(|| model.forward(&base.engine, inputs, pos, Some(&mut cache.kv), None));
        let picks = argmax_buffer(base, &logits.data);
        let ids = picks.to_vec(&base.ctx).await?;
        match coop_overflow_fallback(base, before).await? {
            Some(grown) => overflows += grown,
            None => {
                let ids = ids.iter().map(|id| id.to_bits()).collect();
                return Ok((ids, overflows));
            }
        }
    }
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

    #[test]
    fn qwen4_unused_speculation_message_flags_ngram_only() {
        let none = SpeculateArgs {
            speculate: None,
            draft_tokens: 8,
        };
        let mtp = SpeculateArgs {
            speculate: Some(Speculate::Mtp),
            draft_tokens: 8,
        };
        let ngram = SpeculateArgs {
            speculate: Some(Speculate::Ngram),
            draft_tokens: 8,
        };
        assert_eq!(none.unused_qwen4_message(), None);
        assert_eq!(mtp.unused_qwen4_message(), None);
        let msg = ngram.unused_qwen4_message().expect("ngram notice");
        assert!(msg.contains("--speculate ngram"), "{msg}");
        assert!(msg.contains("decoding without it"), "{msg}");
    }
}
