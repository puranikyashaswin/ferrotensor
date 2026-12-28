//! `--fast` for Qwen4 mixture-of-experts models: a reply that reads
//! only a few of the experts that are not in memory.
//!
//! - A layer runs the experts it wants that sit in a slot. The missing ones
//!   with enough of the routing weight are read meanwhile, run on the input of
//!   their own layer and are added one layer later. The rest is left out.
//!   Adding experts late is the expert deferral of KTransformers, here for
//!   reads from the SSD.
//! - A pass of the model takes up to [`ROWS`] tokens: the last one and guesses
//!   of those after it, copied from the conversation or made by the draft head
//!   of the model. The model still chooses every token.
//! - On a Mac the weights stay in memory and the GPU clock stays up while a
//!   reply is written.
//!
//! The prompt runs with all its experts. The reply is not that of the exact
//! model: `docs/qwen4.md` has the measured difference.

use crate::qwen4_drafts::{ModelDrafts, RowLoop, RowsReport, Written};
use crate::qwen4_run::{Qwen4Input, Qwen4RunArgs, SlotsArg, Watcher};
use crate::reply_text::ReplyThread;
use crate::{unmet, ReadAheadArg, Result, SamplingArgs};
use ferrotensor_backend::{ComputeEngine, PinOptions, PinnedBytes, WgpuContext};
use ferrotensor_graph::qwen4::{MtpChainOptions, Qwen4Model, ResidentOptions, ResidentToken};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use ferrotensor_loader::{Sampler, Tokenizer};

/// The value of `--fast-floor` when it is not given. A higher one misspelled
/// words in replies of Qwen4-35B-A3B.
pub(crate) const FLOOR: f32 = 0.12;

/// Experts per layer in memory when `--expert-slots` names no number.
const SLOTS: usize = 32;

/// Prompt tokens that go through a layer together.
const PREFILL_CHUNK: usize = 256;

/// The most tokens of a pass.
const ROWS: usize = 4;

/// Experts of the draft head in memory. Its guesses leave out the others.
const DRAFT_SLOTS: usize = 32;

/// A guess runs only while the chance that it and those before it are right,
/// by the draft head's own probabilities, is at least this: a wrong one costs
/// the time of a row.
const LEAST_CHANCE: f32 = 0.5;

impl Qwen4RunArgs {
    /// With `--fast`, sets the flags it stands for. A temperature, a number of
    /// `--expert-slots`, `--read-ahead` and `--prefill-chunk` that the user
    /// gave stay.
    pub(crate) fn apply_fast(&mut self, sampling: &mut SamplingArgs) {
        if !self.fast {
            return;
        }
        // The speed and the quality were measured on greedy replies.
        sampling.temperature.get_or_insert(0.0);
        self.hyper_q4 = true;
        self.no_q8_sidecar = true;
        if self.expert_slots == SlotsArg::Auto {
            self.expert_slots = SlotsArg::Fixed(SLOTS);
        }
        self.read_ahead.get_or_insert(ReadAheadArg::Layer);
        self.prefill_chunk.get_or_insert(PREFILL_CHUNK);
    }

    /// How the model of `--fast` routes in a reply.
    pub(crate) fn resident(&self) -> Option<ResidentOptions> {
        self.fast.then(|| ResidentOptions {
            late_floor: self.fast_floor,
            ..ResidentOptions::default()
        })
    }
}

/// Refuses what `--fast` cannot run, before anything is loaded.
///
/// # Errors
/// For flags without reader threads or without chunks of the prompt, which
/// the draft head takes in, for a checkpoint directory and for a model without
/// a draft head.
pub(crate) fn check(flags: &Qwen4RunArgs, input: &Qwen4Input, config: &Qwen4Config) -> Result<()> {
    if flags.read_ahead() == ReadAheadArg::Off {
        return Err(unmet("--fast needs --read-ahead layer or predict"));
    }
    if flags.prefill_chunk() < 2 {
        return Err(unmet("--fast needs a --prefill-chunk of 2 or more"));
    }
    if matches!(input, Qwen4Input::Dir(_)) {
        return Err(unmet(
            "--fast needs a 4-bit pack: make one from the checkpoint with `ferrotensor pack`",
        ));
    }
    if config.mtp_layers != 1 {
        return Err(unmet(
            "--fast needs the draft head of the model (mtp.*), which this pack does not have",
        ));
    }
    Ok(())
}

/// Keeps the buffers made from now on in memory and the GPU awake, where the
/// system can. For a new context.
pub(crate) fn hold_machine(ctx: &WgpuContext) {
    ctx.pin_buffers(PinOptions::default());
    // Measured on Apple GPUs only; elsewhere the environment can start it.
    if ctx.profile().is_metal() {
        ctx.hold_gpu_clock();
    }
}

/// Says when the system keeps less of the model in memory than asked.
pub(crate) fn report_pins(ctx: &WgpuContext) {
    let PinnedBytes { pinned, wanted } = ctx.pinned_bytes();
    if pinned < wanted {
        eprintln!(
            "only {} of {} MB of the model stay in memory: replies are slower until other programs are closed",
            pinned / 1_000_000,
            wanted / 1_000_000
        );
    }
}

/// Loads the draft head of the model for the guesses.
///
/// # Errors
/// When the model has no draft head or it does not fit.
pub(crate) fn load_draft_head(
    ctx: &WgpuContext,
    model: &mut Qwen4Model,
    tokenizer: &Tokenizer,
    vocab: usize,
) -> Result<()> {
    model.enable_mtp(ctx, DRAFT_SLOTS, true)?;
    let chain = MtpChainOptions {
        least_chance: LEAST_CHANCE,
        ..MtpChainOptions::default()
    };
    Ok(model.enable_mtp_chain(ctx, special_ids(tokenizer, vocab), chain)?)
}

/// The ids that close the vocabulary of `tokenizer`, such as the end of a
/// turn and the marks of a tool call, below `vocab`: a guess can name them
/// beside the common ids.
fn special_ids(tokenizer: &Tokenizer, vocab: usize) -> std::ops::Range<u32> {
    let mut ids: Vec<u32> = tokenizer
        .hf_tokenizer
        .iter()
        .flat_map(|hf| hf.get_added_tokens_decoder().into_keys())
        .filter(|&id| (id as usize) < vocab)
        .collect();
    ids.sort_unstable();
    let Some(&last) = ids.last() else {
        return 0..0;
    };
    let run = ids.iter().rev().zip((0..=last).rev());
    let count = run.take_while(|(&id, at)| id == *at).count() as u32;
    last + 1 - count..last + 1
}

/// What made a fast reply.
#[derive(serde::Serialize, Debug)]
pub(crate) struct FastReport {
    /// Routing weight whose experts were added late, as a share of the weight
    /// of all wanted experts: the mean over the layers and passes.
    weight_late: f64,
    /// The same for the experts that were left out.
    weight_left_out: f64,
    /// Megabytes (10^6 bytes) of experts read per token.
    mb_read_per_token: f64,
    /// The passes of the model and their guesses.
    passes: RowsReport,
}

impl FastReport {
    /// From the counters of each pass.
    fn new(counters: &[ResidentToken], passes: RowsReport) -> Self {
        let mean = |share: &dyn Fn(&ResidentToken) -> f64| {
            let shares = counters
                .iter()
                .map(|pass| share(pass) / f64::from(pass.layers.max(1)));
            // Not `sum`, which is -0 without a pass.
            shares.fold(0.0, |sum, share| sum + share) / counters.len().max(1) as f64
        };
        let read: u64 = counters.iter().map(|pass| pass.loaded_bytes).sum();
        Self {
            weight_late: mean(&|pass| pass.late_share),
            weight_left_out: mean(&|pass| (pass.missing_share - pass.late_share).max(0.0)),
            mb_read_per_token: read as f64 / 1e6 / passes.tokens.max(1) as f64,
            passes,
        }
    }

    /// Tokens the model has taken in for the reply.
    pub(crate) fn tokens(&self) -> usize {
        self.passes.tokens
    }

    /// The short form for the line after a reply.
    pub(crate) fn line(&self) -> String {
        format!(
            "{:.2} tokens per pass of {:.0} ms, {:.0}% of the expert weight left out, {:.0} MB read per token",
            self.passes.tokens_per_pass,
            self.passes.ms_per_pass + self.passes.ms_drafts_per_pass,
            100.0 * self.weight_left_out,
            self.mb_read_per_token
        )
    }
}

/// Writes one reply.
pub(crate) struct FastReply<'a> {
    pub(crate) ctx: &'a WgpuContext,
    pub(crate) engine: &'a ComputeEngine,
    /// The conversation up to the reply, for the guesses copied from it.
    pub(crate) said: &'a [u32],
    /// The most tokens of the reply.
    pub(crate) max_new: usize,
    /// The ids that end the reply.
    pub(crate) ends: &'a [u32],
}

impl FastReply<'_> {
    /// Writes the reply after `logits`, those of the last prompt token, and
    /// sends its tokens to `text`. The model must be in resident routing and
    /// its draft head must have taken in every token but the last.
    ///
    /// # Errors
    /// As [`RowLoop::run`].
    pub(crate) fn write(
        &self,
        model: &mut Qwen4Model,
        watcher: &mut Watcher,
        sampler: &mut Sampler,
        logits: &[f32],
        text: &ReplyThread,
    ) -> Result<(Written, FastReport)> {
        let row_loop = RowLoop {
            ctx: self.ctx,
            engine: self.engine,
            rows: ROWS,
            max_new: self.max_new,
            ends: self.ends,
        };
        let mut drafts = ModelDrafts::new(self.ctx, self.engine, self.said);
        let mut counters = Vec::new();
        let mut sent = 0;
        let written = row_loop.run(
            model,
            sampler,
            logits,
            &mut drafts,
            |ids| {
                // Stop decoding as soon as the thread ends; its `finish` returns the error.
                let mut open = true;
                for &id in ids.iter().skip(sent) {
                    if !text.push(id) {
                        open = false;
                        break;
                    }
                }
                sent = ids.len();
                Ok(open)
            },
            |model, kept| {
                counters.extend(model.resident_token());
                watcher.after_tokens(self.ctx, model, kept, true)
            },
        )?;
        let report = FastReport::new(&counters, written.report.clone());
        Ok((written, report))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::qwen4_drafts::DraftCounts;
    use clap::Parser as _;

    #[derive(clap::Parser)]
    struct Wrapper {
        #[command(flatten)]
        flags: Qwen4RunArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
    }

    fn parsed(args: &[&str]) -> std::result::Result<Wrapper, clap::Error> {
        let mut all = Wrapper::try_parse_from(std::iter::once("t").chain(args.iter().copied()))?;
        all.flags.apply_fast(&mut all.sampling);
        Ok(all)
    }

    fn flags(args: &[&str]) -> std::result::Result<Qwen4RunArgs, clap::Error> {
        parsed(args).map(|all| all.flags)
    }

    #[test]
    fn fast_is_greedy_without_a_temperature_of_the_user() {
        let greedy = |args: &[&str]| {
            parsed(args)
                .unwrap()
                .sampling
                .sampler()
                .unwrap()
                .is_greedy()
        };
        assert!(!greedy(&[]));
        assert!(greedy(&["--fast"]));
        assert!(!greedy(&["--fast", "--temperature", "0.7"]));
    }

    #[test]
    fn fast_sets_its_flags_and_keeps_the_numbers_of_the_user() {
        let exact = flags(&[]).unwrap();
        assert!(!exact.hyper_q4 && exact.resident().is_none());
        assert_eq!(exact.expert_slots, SlotsArg::Auto);

        let fast = flags(&["--fast"]).unwrap();
        assert!(fast.hyper_q4 && fast.no_q8_sidecar);
        assert_eq!(fast.expert_slots, SlotsArg::Fixed(SLOTS));
        assert_eq!(fast.read_ahead(), ReadAheadArg::Layer);
        assert_eq!(fast.prefill_chunk(), PREFILL_CHUNK);
        assert_eq!(fast.resident().unwrap().late_floor, FLOOR);

        let own = [
            "--fast",
            "--expert-slots",
            "24",
            "--prefill-chunk",
            "16",
            "--read-ahead",
            "predict",
            "--fast-floor",
            "0.05",
        ];
        let own = flags(&own).unwrap();
        assert_eq!(own.expert_slots, SlotsArg::Fixed(24));
        assert_eq!(own.prefill_chunk(), 16);
        assert_eq!(own.read_ahead(), ReadAheadArg::Predict);
        assert_eq!(own.resident().unwrap().late_floor, 0.05);
    }

    #[test]
    fn fast_refuses_what_it_cannot_run_with() {
        for bad in [
            &["--fast-floor", "0.1"][..],
            &["--fast", "--fast-floor", "1.5"],
            &["--fast", "--fast-floor", "nan"],
            &["--fast", "--q8-sidecar", "file"],
            &["--fast", "--skip-experts", "0.1"],
            &["--fast", "--experts-per-token", "4"],
        ] {
            assert!(flags(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_report_averages_over_the_layers_and_passes() {
        let pass = |missing_share, late_share, loaded_bytes| ResidentToken {
            layers: 2,
            missing_share,
            late_share,
            loaded_bytes,
            ..ResidentToken::default()
        };
        let counts = DraftCounts {
            passes: 0,
            ran: Vec::new(),
            judged: Vec::new(),
            right: Vec::new(),
        };
        let passes = RowsReport {
            rows: 4,
            passes: 2,
            tokens: 6,
            tokens_per_pass: 3.0,
            ms_per_pass: 90.0,
            ms_gpu_wait_per_pass: 60.0,
            ms_drafts_per_pass: 10.0,
            head: counts.clone(),
            copy: counts,
        };
        let counters = [pass(0.5, 0.38, 9_000_000), pass(0.0, 0.0, 0)];
        let report = FastReport::new(&counters, passes);
        assert!((report.weight_late - 0.095).abs() < 1e-12);
        assert!((report.weight_left_out - 0.03).abs() < 1e-12);
        assert_eq!(report.mb_read_per_token, 1.5);
        assert_eq!(
            report.line(),
            "3.00 tokens per pass of 100 ms, 3% of the expert weight left out, 2 MB read per token"
        );
        // A reply of one token takes no pass.
        let none = FastReport::new(&[], report.passes).weight_left_out;
        assert_eq!(none.to_bits(), 0.0f64.to_bits());
    }
}
