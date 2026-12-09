//! The model side of the chat screen. It runs on the thread that owns the
//! model: it waits for jobs from the screen, runs the replies and sends text
//! and numbers back as events.

use super::state::{Event, ReplyStats, Who};
use crate::chat::{fit_conversation, ChatArgs};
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

    /// Runs one reply to `text`, streaming the text to `emit`. A failed reply
    /// leaves the conversation as it was before the message.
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
        let max_new = reply_budget(
            self.base.config.max_position_embeddings,
            args.sampling.max_new_tokens,
        );
        let (ids, dropped) = fit_conversation(&self.base, system, &mut self.turns, max_new)?;
        if dropped && !self.said_dropped {
            self.said_dropped = true;
            if let Some(limit) = self.base.config.max_position_embeddings {
                notice(format!(
                    "dropped the oldest turns to fit the model's {limit} positions"
                ));
            }
        }
        let mut prompt = Prompt::chatml(&self.base.tokenizer, &self.base.config, ids);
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

/// The most new tokens one reply may have. A model with a small context (a
/// model trained from scratch can have 128 positions) could not hold even a
/// short question next to the default reply length, so a reply gets at most
/// half of the positions. A model without a known limit keeps the request.
fn reply_budget(limit: Option<usize>, requested: usize) -> usize {
    match limit {
        Some(limit) => requested.min((limit / 2).max(1)),
        None => requested,
    }
}

/// Loads the base model of `args` once more, without its adapter, for
/// `/compare`. It prints nothing: the screen owns the terminal.
async fn load_plain_lane(args: &ChatArgs) -> Result<Lane> {
    let base = load_base_with(&args.model, KernelTiming::Off, true).await?;
    let mut model = build_model(&base, None, false)?;
    fuse_for_decode(&base, &mut model)?;
    Ok(Lane::new(base, model, args.sampling.sampler()?))
}

/// Sends `event` to the screen. When the screen has gone, the reply that
/// runs is stopped.
fn send(events: &Sender<Event>, cancel: &AtomicBool, event: Event) {
    if events.send(event).is_err() {
        cancel.store(true, Ordering::Relaxed);
    }
}

/// One reply of `lane`, shown as `who`. Returns whether it went well.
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
mod tests {
    use super::reply_budget;

    #[test]
    fn a_small_context_caps_the_reply_at_half_of_the_positions() {
        assert_eq!(reply_budget(Some(128), 256), 64);
        assert_eq!(reply_budget(Some(128), 32), 32);
        assert_eq!(reply_budget(Some(1), 256), 1);
    }

    #[test]
    fn a_large_or_unknown_context_keeps_the_requested_length() {
        assert_eq!(reply_budget(Some(8192), 256), 256);
        assert_eq!(reply_budget(None, 256), 256);
    }
}
