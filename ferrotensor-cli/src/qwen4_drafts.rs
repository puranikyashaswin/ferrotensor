//! The reply loop of `--fast`: guesses of the next tokens run in one pass
//! with the last token, and the run of right ones is kept.
//!
//! The model still chooses every token. Row `j` of a pass holds the logits
//! after the token of that row, the sampler picks from them as it does after a
//! single step, and row `j + 1` counts only when the pick is the token that ran
//! in it. The sampler thus sees the logits of the loop of single steps in the
//! same order, one draw for each token, also with a temperature.

use crate::qwen4_run::overflowed;
use crate::Result;
use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::Qwen4Model;
use ferrotensor_loader::Sampler;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The tokens that make a key of the [`CopyRule`].
const COPY_KEY: usize = 3;

/// The last tokens that an earlier place must repeat before it is copied and
/// the draft head is not asked. On 30 replies of the model a copy of 3 to 7
/// tokens went on right for 0.8 to 1.6 of 3 tokens, one of 8 to 11 for 1.8
/// and a longer one for 2.6 to 3.
const COPY_MIN: usize = 8;

/// A copy this long is taken without a look for a longer one.
const COPY_ENOUGH: usize = 16;

/// Guesses by copying: finds the earlier place where the longest run of the
/// last tokens stood, the latest of equal ones, and proposes what followed.
#[derive(Debug, Default)]
pub(crate) struct CopyRule {
    text: Vec<u32>,
    /// For every run of [`COPY_KEY`] tokens the places after it, in order.
    after: HashMap<[u32; COPY_KEY], Vec<usize>>,
}

impl CopyRule {
    pub(crate) fn new(text: &[u32]) -> Self {
        let mut rule = Self::default();
        for &token in text {
            rule.push(token);
        }
        rule
    }

    /// Adds the next token of the text.
    pub(crate) fn push(&mut self, token: u32) {
        self.text.push(token);
        if let Some(key) = self.text.last_chunk::<COPY_KEY>() {
            self.after.entry(*key).or_default().push(self.text.len());
        }
    }

    /// Up to `max` tokens that followed an earlier copy of at least `min` of
    /// the last tokens. A copy that reaches the end of the text goes on with
    /// its own tokens, as text that repeats itself does.
    pub(crate) fn draft(&self, max: usize, min: usize) -> Vec<u32> {
        let text = self.text.as_slice();
        let places = text
            .last_chunk::<COPY_KEY>()
            .and_then(|key| self.after.get(key));
        let (mut from, mut longest) = (None, min.max(COPY_KEY) - 1);
        // The last place is the end of the text itself.
        for &place in places.into_iter().flatten().rev().skip(1) {
            let same = text[..place]
                .iter()
                .rev()
                .zip(text.iter().rev())
                .take(COPY_ENOUGH.max(min))
                .take_while(|(a, b)| a == b)
                .count();
            if same > longest {
                (from, longest) = (Some(place), same);
            }
            if longest >= COPY_ENOUGH.max(min) {
                break;
            }
        }
        let mut drafts: Vec<u32> = Vec::with_capacity(max);
        if let Some(from) = from {
            for i in from..from + max {
                drafts.push(match text.get(i) {
                    Some(&token) => token,
                    None => drafts[i - text.len()],
                });
            }
        }
        drafts
    }
}

/// Where the guesses of one pass came from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Head,
    Copy,
}

/// Makes the guesses of the loop.
pub(crate) trait Drafts {
    /// Up to `max` guesses of the tokens after `accepted`, the tokens the
    /// model chose since the call before, never none. It is called before every
    /// pass that follows new tokens, with a `max` of 0 when none may be guessed.
    fn draft(
        &mut self,
        model: &mut Qwen4Model,
        accepted: &[u32],
        max: usize,
    ) -> Result<(Source, Vec<u32>)>;
}

/// The guesses of `--fast`: a long copy when there is one, else the draft head.
pub(crate) struct ModelDrafts<'a> {
    ctx: &'a WgpuContext,
    engine: &'a ComputeEngine,
    copy: CopyRule,
}

impl<'a> ModelDrafts<'a> {
    /// The guesses after `text`, the conversation so far. The draft head of the
    /// model must have its chain and have taken in every token but the last.
    pub(crate) fn new(ctx: &'a WgpuContext, engine: &'a ComputeEngine, text: &[u32]) -> Self {
        let copy = CopyRule::new(text);
        Self { ctx, engine, copy }
    }
}

impl Drafts for ModelDrafts<'_> {
    fn draft(
        &mut self,
        model: &mut Qwen4Model,
        accepted: &[u32],
        max: usize,
    ) -> Result<(Source, Vec<u32>)> {
        for &token in accepted {
            self.copy.push(token);
        }
        let copied = self.copy.draft(max, COPY_MIN);
        // The head takes in the accepted tokens also when it does not guess.
        let depth = if copied.is_empty() { max } else { 0 };
        let guessed = model.mtp_chain(self.ctx, self.engine, accepted, depth)?;
        Ok(if copied.is_empty() {
            (Source::Head, guessed)
        } else {
            (Source::Copy, copied)
        })
    }
}

/// The guesses of one source against the tokens the model chose.
#[derive(serde::Serialize, Clone, Debug, Default, PartialEq)]
pub(crate) struct DraftCounts {
    /// Passes with at least one of its guesses.
    pub(crate) passes: usize,
    /// By depth: guesses that ran.
    pub(crate) ran: Vec<usize>,
    /// By depth: guesses with only right ones before them, which the model's
    /// choice then judged.
    pub(crate) judged: Vec<usize>,
    /// By depth: judged guesses that were the model's choice.
    pub(crate) right: Vec<usize>,
}

impl DraftCounts {
    fn new(depth: usize) -> Self {
        Self {
            passes: 0,
            ran: vec![0; depth],
            judged: vec![0; depth],
            right: vec![0; depth],
        }
    }
}

/// What the passes of a reply did.
#[derive(serde::Serialize, Clone, Debug)]
pub(crate) struct RowsReport {
    /// The most rows of a pass.
    pub(crate) rows: usize,
    /// Passes of the model.
    pub(crate) passes: usize,
    /// Rows that counted, one for each token the model has taken in.
    pub(crate) tokens: usize,
    /// `tokens / passes`.
    pub(crate) tokens_per_pass: f64,
    /// Milliseconds per pass, with the rows taken back.
    pub(crate) ms_per_pass: f64,
    /// The part of `ms_per_pass` in which the host waited for the GPU.
    pub(crate) ms_gpu_wait_per_pass: f64,
    /// Milliseconds per pass for the guesses.
    pub(crate) ms_drafts_per_pass: f64,
    /// The guesses of the draft head.
    pub(crate) head: DraftCounts,
    /// The guesses copied from the text.
    pub(crate) copy: DraftCounts,
}

/// The reply loop.
pub(crate) struct RowLoop<'a> {
    pub(crate) ctx: &'a WgpuContext,
    pub(crate) engine: &'a ComputeEngine,
    /// The most rows of a pass, the last token included.
    pub(crate) rows: usize,
    /// The most tokens of the reply.
    pub(crate) max_new: usize,
    /// The ids that end the reply.
    pub(crate) ends: &'a [u32],
}

/// What [`RowLoop::run`] wrote.
pub(crate) struct Written {
    pub(crate) ids: Vec<u32>,
    /// The number of the last `ids` that the draft head has not taken in.
    fresh: usize,
    /// Whether the reply stopped at the most tokens, not at an end. The model
    /// has then not run the last of `ids`.
    cut: bool,
    pub(crate) report: RowsReport,
}

impl Written {
    /// Makes the model ready for `end`, the token that follows the reply: the
    /// last token of a cut reply runs, and the draft head takes in every
    /// position up to the last of the reply.
    ///
    /// # Errors
    /// Fails when a kernel or a weight read does.
    pub(crate) fn settle(
        &self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        model: &mut Qwen4Model,
        end: u32,
    ) -> Result<()> {
        let mut after = self.ids[self.ids.len() - self.fresh..].to_vec();
        if !self.cut {
            after.push(end);
        }
        model.mtp_chain(ctx, engine, &after, 0)?;
        if let (true, Some(&last)) = (self.cut, self.ids.last()) {
            model.step(ctx, engine, last)?;
            model.mtp_next(ctx, engine, end, false)?;
        }
        Ok(())
    }
}

impl RowLoop<'_> {
    /// Writes the reply after `logits`, those of the last prompt token.
    /// `on_tokens` sees the ids so far each time some are added and returns
    /// `false` to stop decoding early; `on_pass` sees the model after each
    /// pass with the number of rows kept.
    pub(crate) fn run(
        &self,
        model: &mut Qwen4Model,
        sampler: &mut Sampler,
        logits: &[f32],
        drafts: &mut impl Drafts,
        mut on_tokens: impl FnMut(&[u32]) -> Result<bool>,
        mut on_pass: impl FnMut(&mut Qwen4Model, usize) -> Result<()>,
    ) -> Result<Written> {
        let deepest = self.rows.saturating_sub(1);
        let mut head = DraftCounts::new(deepest);
        let mut copy = DraftCounts::new(deepest);
        let (mut passes, mut tokens) = (0, 0);
        let (mut pass_time, mut draft_time) = (Duration::ZERO, Duration::ZERO);
        let mut pass_gpu_wait = Duration::ZERO;
        let mut ids: Vec<u32> = Vec::new();
        let mut ended = self.max_new == 0;
        let mut stopped = false;
        if !ended {
            let first = sampler.sample(logits);
            ended = self.ends.contains(&first);
            if !ended {
                ids.push(first);
                if !on_tokens(&ids)? {
                    stopped = true;
                }
            }
        }
        // The last tokens of `ids` that `drafts` has not seen. The last of
        // them is the one the model has not run.
        let mut fresh = ids.len();
        while !ended && !stopped && ids.len() < self.max_new {
            let start = Instant::now();
            let room = deepest.min(self.max_new - ids.len() - 1);
            let (source, mut guesses) = drafts.draft(model, &ids[ids.len() - fresh..], room)?;
            guesses.truncate(room);
            // Nothing runs after the end of the reply.
            if let Some(end) = guesses.iter().position(|t| self.ends.contains(t)) {
                guesses.truncate(end);
            }
            draft_time += start.elapsed();
            let counts = match source {
                Source::Head => &mut head,
                Source::Copy => &mut copy,
            };
            counts.passes += usize::from(!guesses.is_empty());
            for ran in &mut counts.ran[..guesses.len()] {
                *ran += 1;
            }

            let mut pass = vec![ids[ids.len() - 1]];
            pass.extend(&guesses);
            let (start, wait) = (Instant::now(), self.ctx.gpu_wait_time());
            let logits = loop {
                let scope = self.engine.begin_coop_overflow_scope(self.ctx);
                let logits = model.wide_step(self.ctx, self.engine, &pass)?;
                if !overflowed(self.ctx, self.engine, scope)? {
                    break logits;
                }
                model.keep_rows(self.ctx, self.engine, 0)?;
            };
            pass_time += start.elapsed();
            pass_gpu_wait += self.ctx.gpu_wait_time().saturating_sub(wait);
            let mut kept = 0;
            fresh = 0;
            for row in &logits {
                let next = sampler.sample(row);
                let guess = guesses.get(kept);
                if guess.is_some() {
                    counts.judged[kept] += 1;
                    counts.right[kept] += usize::from(guess == Some(&next));
                }
                kept += 1;
                ended = self.ends.contains(&next);
                if ended {
                    break;
                }
                ids.push(next);
                fresh += 1;
                if ids.len() == self.max_new || guess != Some(&next) {
                    break;
                }
            }
            let start = Instant::now();
            model.keep_rows(self.ctx, self.engine, kept)?;
            pass_time += start.elapsed();
            passes += 1;
            tokens += kept;
            if fresh > 0 && !on_tokens(&ids)? {
                stopped = true;
            }
            on_pass(model, kept)?;
        }
        let per_pass = |time: Duration| time.as_secs_f64() * 1e3 / f64::from(passes.max(1));
        let report = RowsReport {
            rows: self.rows,
            passes: passes as usize,
            tokens,
            tokens_per_pass: tokens as f64 / f64::from(passes.max(1)),
            ms_per_pass: per_pass(pass_time),
            ms_gpu_wait_per_pass: per_pass(pass_gpu_wait),
            ms_drafts_per_pass: per_pass(draft_time),
            head,
            copy,
        };
        Ok(Written {
            ids,
            fresh,
            cut: !ended,
            report,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
