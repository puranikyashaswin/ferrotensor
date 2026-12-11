//! The model side of the chat screen. It runs on the thread that owns the
//! model: it waits for jobs from the screen, runs the replies and sends text
//! and numbers back as events.

use super::state::{Event, ReplyStats, Who};
use crate::chat::{fit_conversation, ChatArgs};
use crate::plan::{self, Budget, BudgetArgs, BudgetSource, ModelShape};
use crate::{
    build_model, fuse_for_decode, generate_tokens, load_base_with, DecodeCache, GenerateSummary,
    Loaded, Prompt, Result,
};
use ferrotensor_backend::KernelTiming;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_loader::Sampler;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

/// What the screen asks the model thread to do.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Job {
    /// Answer this message.
    Ask(String),
    /// Forget the conversation and the KV cache.
    Clear,
    /// Set the system message, and forget the conversation.
    System(Option<String>),
    /// Turn the base-versus-adapter view on or off.
    Compare(bool),
}

/// One model with its own conversation and KV cache.
pub(super) struct Lane {
    base: Loaded,
    model: Lfm2Model,
    sampler: Sampler,
    cache: Option<DecodeCache>,
    turns: Vec<String>,
    said_dropped: bool,
}

impl Lane {
    /// A lane with an empty conversation.
    pub(super) fn new(base: Loaded, model: Lfm2Model, sampler: Sampler) -> Self {
        Self {
            base,
            model,
            sampler,
            cache: None,
            turns: Vec::new(),
            said_dropped: false,
        }
    }

    fn reset(&mut self) {
        self.turns.clear();
        self.cache = None;
        self.said_dropped = false;
    }

    /// Runs one reply to `text`, streaming the text to `emit`.
    // A failed reply leaves the conversation as it was before the message.
    async fn answer(
        &mut self,
        args: &ChatArgs,
        system: Option<&str>,
        text: String,
        cancel: &Arc<AtomicBool>,
        notice: impl FnMut(String),
        emit: impl FnMut(&str),
    ) -> Result<ReplyStats> {
        self.turns.push(text);
        let stats = self.generate(args, system, cancel, notice, emit).await;
        if stats.is_err() {
            self.turns.pop();
            self.cache = None;
        }
        stats
    }

    async fn generate(
        &mut self,
        args: &ChatArgs,
        system: Option<&str>,
        cancel: &Arc<AtomicBool>,
        mut notice: impl FnMut(String),
        mut emit: impl FnMut(&str),
    ) -> Result<ReplyStats> {
        let max_new = args
            .sampling
            .chat_max_new(self.base.config.max_position_embeddings);
        let (ids, dropped) = fit_conversation(&self.base, system, &mut self.turns, max_new)?;
        if dropped && !self.said_dropped {
            self.said_dropped = true;
            if let Some(limit) = self.base.config.max_position_embeddings {
                notice(format!(
                    "dropped the oldest turns to fit the model's {limit} positions"
                ));
            }
        }
        let template = self
            .base
            .tokenizer
            .chat_template()
            .unwrap_or(ferrotensor_loader::ChatTemplate::ChatMl);
        let mut prompt =
            Prompt::for_template(&self.base.tokenizer, &self.base.config, template, ids);
        prompt.cancel = Some(Arc::clone(cancel));
        if self.cache.is_none() {
            self.cache = DecodeCache::new(
                &self.base,
                &self.model,
                prompt.ids.len() + max_new,
                args.kv_cache.dtype(),
            );
        }
        let started = std::time::Instant::now();
        let mut reply = String::new();
        let decoded = generate_tokens(
            &self.base,
            &self.model,
            &prompt,
            max_new,
            &mut self.sampler,
            self.cache.as_mut(),
            args.speculate.max_draft(),
            |delta| {
                reply.push_str(delta);
                emit(delta);
            },
        )
        .await?;
        let summary = GenerateSummary::new(reply, prompt.ids.len(), &decoded, self.cache.is_some());
        let stats = ReplyStats {
            new_tokens: summary.new_tokens,
            tokens_per_second: (!summary.tokens_per_second.is_nan())
                .then_some(summary.tokens_per_second),
            decode_steps: decoded.decode_steps,
            decode_seconds: decoded.decode.as_secs_f32(),
            seconds: started.elapsed().as_secs_f32(),
            context_tokens: summary.prompt_tokens + summary.new_tokens,
            stopped: cancel.load(Ordering::Relaxed),
        };
        if summary.text.is_empty() {
            // Nothing was said: the conversation goes on as if it was not asked.
            self.turns.pop();
        } else {
            self.turns.push(summary.text);
        }
        Ok(stats)
    }
}

/// Why a second copy of the model cannot be loaded for `/compare`, or `None` when it fits `budget`
/// or the budget is only a guess.
// The planner's estimate of the weights (f16) is counted twice and the safety margin of `plan` is
// kept; the KV caches are small next to the weights and are left out.
fn compare_refusal(shape: &ModelShape, budget: &Budget) -> Option<String> {
    if budget.source == BudgetSource::Assumed {
        return None;
    }
    let need = 2 * shape.f16_weights_mib();
    let usable = plan::usable_mib(budget.mib);
    (need > usable).then(|| {
        format!(
            "/compare needs a second copy of the model: about {need} MiB of weights for two copies, and {usable} MiB of the {} MiB of GPU memory are usable",
            budget.mib
        )
    })
}

/// The GPU memory budget the way `ferrotensor plan` reads it.
fn gpu_budget() -> Budget {
    let adapter = ferrotensor_backend::adapters::list_adapters()
        .into_iter()
        .find(|a| a.selected);
    plan::budget(
        &BudgetArgs {
            memory_mib: None,
            vram_mib: None,
        },
        adapter.as_ref(),
        plan::total_ram_mib(),
        plan::nvidia_smi_total_mib,
    )
}

/// Loads the base model of `args` once more, without its adapter, for `/compare`.
// It prints nothing: the screen owns the terminal.
async fn load_plain_lane(args: &ChatArgs) -> Result<Lane> {
    let base = load_base_with(&args.model, KernelTiming::Off, true).await?;
    let mut model = build_model(&base, None, false)?;
    fuse_for_decode(&base, &mut model)?;
    Ok(Lane::new(base, model, args.sampling.sampler()?))
}

/// Sends `event` to the screen.
// When the screen has gone, the reply that runs is stopped.
fn send(events: &Sender<Event>, cancel: &AtomicBool, event: Event) {
    if events.send(event).is_err() {
        cancel.store(true, Ordering::Relaxed);
    }
}

/// One reply of `lane`, shown as `who`.
// Returns whether it went well.
async fn reply(
    lane: &mut Lane,
    who: Who,
    args: &ChatArgs,
    system: Option<&str>,
    text: String,
    link: (&Sender<Event>, &Arc<AtomicBool>),
) -> bool {
    let (events, cancel) = link;
    send(events, cancel, Event::Begin(who));
    let answer = lane
        .answer(
            args,
            system,
            text,
            cancel,
            |note| send(events, cancel, Event::Notice(note)),
            |delta| send(events, cancel, Event::Delta(who, delta.to_string())),
        )
        .await;
    match answer {
        Ok(stats) => {
            send(events, cancel, Event::Done(who, stats));
            true
        }
        Err(e) => {
            send(events, cancel, Event::Error(e.to_string()));
            false
        }
    }
}

/// Runs the jobs of the screen until it closes the channel.
pub(super) async fn serve(
    jobs: Receiver<Job>,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
    args: &ChatArgs,
    mut primary: Lane,
) {
    let mut base_lane: Option<Lane> = None;
    let mut compare = false;
    let mut system = args.system.clone();
    let link = (&events, &cancel);
    while let Ok(job) = jobs.recv() {
        match job {
            Job::Ask(text) => {
                cancel.store(false, Ordering::Relaxed);
                match base_lane.as_mut().filter(|_| compare) {
                    Some(base) => {
                        let first =
                            reply(base, Who::Base, args, system.as_deref(), text.clone(), link)
                                .await;
                        if first && !cancel.load(Ordering::Relaxed) {
                            reply(
                                &mut primary,
                                Who::Adapter,
                                args,
                                system.as_deref(),
                                text,
                                link,
                            )
                            .await;
                        }
                    }
                    None => {
                        reply(
                            &mut primary,
                            Who::Model,
                            args,
                            system.as_deref(),
                            text,
                            link,
                        )
                        .await;
                    }
                }
                send(&events, &cancel, Event::TurnEnd);
            }
            Job::Clear => {
                primary.reset();
                if let Some(base) = base_lane.as_mut() {
                    base.reset();
                }
            }
            Job::System(text) => {
                system = text;
                primary.reset();
                if let Some(base) = base_lane.as_mut() {
                    base.reset();
                }
            }
            Job::Compare(on) => {
                if on && base_lane.is_none() {
                    let shape = ModelShape::from_config(String::new(), &primary.base.config);
                    if let Some(line) = compare_refusal(&shape, &gpu_budget()) {
                        send(&events, &cancel, Event::Error(line));
                        send(&events, &cancel, Event::TurnEnd);
                        continue;
                    }
                    let note = "loading the base model next to the adapter".to_string();
                    send(&events, &cancel, Event::Notice(note));
                    match load_plain_lane(args).await {
                        Ok(lane) => base_lane = Some(lane),
                        Err(e) => {
                            let line = format!("cannot load the base model: {e}");
                            send(&events, &cancel, Event::Error(line));
                            send(&events, &cancel, Event::TurnEnd);
                            continue;
                        }
                    }
                }
                compare = on;
                primary.reset();
                if let Some(base) = base_lane.as_mut() {
                    base.reset();
                }
                send(&events, &cancel, Event::Compare(on));
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn shape() -> ModelShape {
        // SmolLM2-135M: 30 layers, hidden 576, 134.5 million parameters.
        let [small, _, _] = ModelShape::documented();
        small
    }

    fn budget(mib: u64, source: BudgetSource) -> Budget {
        Budget {
            mib,
            source,
            reason: String::new(),
        }
    }

    #[test]
    fn a_small_budget_refuses_the_second_copy_in_one_line() {
        let shape = shape();
        let need = 2 * shape.f16_weights_mib();
        let line = compare_refusal(&shape, &budget(need / 2, BudgetSource::User))
            .expect("two copies cannot fit half of their size");
        assert!(line.starts_with("/compare needs a second copy"), "{line}");
        assert!(!line.contains('\n'), "{line}");
        assert!(line.contains(&format!("{need} MiB")), "{line}");
    }

    #[test]
    fn a_budget_that_holds_two_copies_and_the_margin_allows_it() {
        let shape = shape();
        let need = 2 * shape.f16_weights_mib();
        let enough = (need as f64 / 0.85).ceil() as u64 + 1;
        assert_eq!(
            compare_refusal(&shape, &budget(enough, BudgetSource::Measured)),
            None
        );
        assert!(compare_refusal(&shape, &budget(need, BudgetSource::Measured)).is_some());
    }

    #[test]
    fn a_guessed_budget_never_refuses() {
        assert_eq!(
            compare_refusal(&shape(), &budget(1, BudgetSource::Assumed)),
            None
        );
    }
}
