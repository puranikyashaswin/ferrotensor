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

/// Conversation turns and context-drop notice state of one [`Lane`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct History {
    turns: Vec<String>,
    said_dropped: bool,
    context_tokens: usize,
}

/// Outcome of one reply pass on a lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReplyOutcome {
    /// The model pass finished without an error.
    ok: bool,
    /// Non-empty reply text was pushed onto the lane's history alongside the user turn.
    kept: bool,
    /// Generation stopped because cancellation was requested.
    stopped: bool,
}

/// Notice posted when an incomplete `/compare` turn is rolled back so both lanes stay aligned.
const OMITTED_TURN_NOTE: &str =
    "turn left out of the conversation to keep both models on the same messages";

/// Keeps both `/compare` lanes on the same turns after an exchange.
/// Returns `true` when history was rolled back.
fn reconcile_compare(
    base: &mut History,
    primary: &mut History,
    base_saved: History,
    primary_saved: History,
    first: ReplyOutcome,
    second: Option<ReplyOutcome>,
) -> bool {
    match second {
        Some(second) if first.kept && second.kept => false,
        Some(_) => {
            *base = base_saved;
            *primary = primary_saved;
            true
        }
        None => {
            *base = base_saved;
            true
        }
    }
}

/// One model with its own conversation and KV cache.
pub(super) struct Lane {
    base: Loaded,
    model: Lfm2Model,
    sampler: Sampler,
    cache: Option<DecodeCache>,
    history: History,
}

impl Lane {
    /// A lane with an empty conversation.
    pub(super) fn new(base: Loaded, model: Lfm2Model, sampler: Sampler) -> Self {
        Self {
            base,
            model,
            sampler,
            cache: None,
            history: History::default(),
        }
    }

    fn reset(&mut self) {
        self.history = History::default();
        self.cache = None;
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
    ) -> Result<(ReplyStats, bool)> {
        self.history.turns.push(text);
        let stats = self.generate(args, system, cancel, notice, emit).await;
        if stats.is_err() {
            self.history.turns.pop();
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
    ) -> Result<(ReplyStats, bool)> {
        let max_new = args
            .sampling
            .chat_max_new(self.base.config.max_position_embeddings);
        let (ids, dropped) =
            fit_conversation(&self.base, system, &mut self.history.turns, max_new)?;
        if dropped && !self.history.said_dropped {
            self.history.said_dropped = true;
            if let Some(limit) = self.base.config.max_position_embeddings {
                notice(format!(
                    "dropped the oldest turns to fit the model's {limit} positions"
                ));
            }
        }
        let mut prompt = Prompt::for_model_chat(&self.base.tokenizer, &self.base.config, ids);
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
                if !delta.is_empty() {
                    reply.push_str(delta);
                    emit(delta);
                }
            },
        )
        .await?;
        let summary = GenerateSummary::new(reply, prompt.ids.len(), &decoded, self.cache.is_some());
        let kept = !summary.text.is_empty();
        let context_tokens = if kept {
            let total = summary.prompt_tokens + summary.new_tokens;
            self.history.turns.push(summary.text);
            self.history.context_tokens = total;
            total
        } else {
            // Nothing was said: the conversation goes on as if it was not asked.
            self.history.turns.pop();
            self.history.context_tokens
        };
        let stats = ReplyStats {
            new_tokens: summary.new_tokens,
            tokens_per_second: (!summary.tokens_per_second.is_nan())
                .then_some(summary.tokens_per_second),
            decode_steps: decoded.decode_steps,
            decode_seconds: decoded.decode.as_secs_f32(),
            seconds: started.elapsed().as_secs_f32(),
            context_tokens,
            stopped: cancel.load(Ordering::Relaxed),
        };
        Ok((stats, kept))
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
    let mut base = load_base_with(&args.model, KernelTiming::Off, true).await?;
    crate::set_up(&mut base, None, crate::Task::Generate, false);
    let mut model = build_model(&base, None, false)?;
    fuse_for_decode(&base, &mut model)?;
    Ok(Lane::new(base, model, args.sampling.sampler()?))
}

/// Sink for events sent from the model thread to the screen.
trait EventSink {
    fn send_event(&self, event: Event) -> bool;
}

impl EventSink for Sender<Event> {
    fn send_event(&self, event: Event) -> bool {
        self.send(event).is_ok()
    }
}

#[cfg(test)]
impl<F: Fn(Event) -> bool> EventSink for F {
    fn send_event(&self, event: Event) -> bool {
        self(event)
    }
}

/// Sends `event` to the screen.
// When the screen has gone, the reply that runs is stopped.
fn send(events: &dyn EventSink, cancel: &AtomicBool, event: Event) {
    if !events.send_event(event) {
        cancel.store(true, Ordering::Relaxed);
    }
}

/// One reply of `lane`, shown as `who`.
async fn reply(
    lane: &mut Lane,
    who: Who,
    args: &ChatArgs,
    system: Option<&str>,
    text: String,
    link: (&dyn EventSink, &Arc<AtomicBool>),
) -> ReplyOutcome {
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
        Ok((stats, kept)) => {
            let stopped = stats.stopped;
            send(events, cancel, Event::Done(who, stats));
            ReplyOutcome {
                ok: true,
                kept,
                stopped,
            }
        }
        Err(e) => {
            send(events, cancel, Event::Error(e.to_string()));
            ReplyOutcome {
                ok: false,
                kept: false,
                stopped: false,
            }
        }
    }
}

/// Runs one `/compare` exchange across `base` and `primary`, keeping both lanes
/// on the same conversation turns if either side stops early, fails, or stays
/// empty.
async fn compare_ask(
    base: &mut Lane,
    primary: &mut Lane,
    args: &ChatArgs,
    system: Option<&str>,
    text: String,
    link: (&dyn EventSink, &Arc<AtomicBool>),
) {
    let base_saved = base.history.clone();
    let primary_saved = primary.history.clone();
    let (events, cancel) = link;
    let first = reply(base, Who::Base, args, system, text.clone(), link).await;
    let second = if first.ok && !first.stopped && !cancel.load(Ordering::Relaxed) {
        Some(reply(primary, Who::Adapter, args, system, text, link).await)
    } else {
        None
    };
    let rolled_back = reconcile_compare(
        &mut base.history,
        &mut primary.history,
        base_saved,
        primary_saved,
        first,
        second,
    );
    if rolled_back {
        send(
            events,
            cancel,
            Event::Context(primary.history.context_tokens),
        );
        if first.kept || second.is_some_and(|s| s.kept) {
            send(events, cancel, Event::Notice(OMITTED_TURN_NOTE.to_string()));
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
    let link: (&dyn EventSink, &Arc<AtomicBool>) = (&events, &cancel);
    while let Ok(job) = jobs.recv() {
        match job {
            Job::Ask(text) => {
                cancel.store(false, Ordering::Relaxed);
                match base_lane.as_mut().filter(|_| compare) {
                    Some(base) => {
                        compare_ask(base, &mut primary, args, system.as_deref(), text, link).await;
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
#[allow(clippy::expect_used, clippy::panic)]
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

    #[test]
    fn a_stopped_or_failed_compare_turn_keeps_both_sides_on_the_same_turns() {
        let initial_base = History {
            turns: vec!["q1".into(), "base1".into()],
            said_dropped: false,
            context_tokens: 24,
        };
        let initial_primary = History {
            turns: vec!["q1".into(), "adapter1".into()],
            said_dropped: false,
            context_tokens: 26,
        };

        // 1. Stopped during Base after partial text: Adapter never ran -> Base rolls back.
        let mut base = History {
            turns: vec!["q1".into(), "base1".into(), "q2".into(), "partial".into()],
            said_dropped: true,
            context_tokens: 40,
        };
        let mut primary = initial_primary.clone();
        assert!(reconcile_compare(
            &mut base,
            &mut primary,
            initial_base.clone(),
            initial_primary.clone(),
            ReplyOutcome {
                ok: true,
                kept: true,
                stopped: true,
            },
            None,
        ));
        assert_eq!(base, initial_base);
        assert_eq!(primary, initial_primary);

        // 2. Stopped during Adapter after partial text: both kept a reply -> both keep the turn.
        let mut base = History {
            turns: vec!["q1".into(), "base1".into(), "q2".into(), "base2".into()],
            said_dropped: false,
            context_tokens: 48,
        };
        let mut primary = History {
            turns: vec!["q1".into(), "adapter1".into(), "q2".into(), "part".into()],
            said_dropped: false,
            context_tokens: 45,
        };
        assert!(!reconcile_compare(
            &mut base,
            &mut primary,
            initial_base.clone(),
            initial_primary.clone(),
            ReplyOutcome {
                ok: true,
                kept: true,
                stopped: false,
            },
            Some(ReplyOutcome {
                ok: true,
                kept: true,
                stopped: true,
            }),
        ));
        assert_eq!(base.turns.len(), 4);
        assert_eq!(primary.turns.len(), 4);
        assert_eq!(base.turns[2], "q2");
        assert_eq!(primary.turns[2], "q2");
        assert_eq!(base.context_tokens, 48);
        assert_eq!(primary.context_tokens, 45);

        // 3. Base finished, Adapter errored or stopped before first token -> both roll back.
        for second in [
            ReplyOutcome {
                ok: true,
                kept: false,
                stopped: true,
            },
            ReplyOutcome {
                ok: false,
                kept: false,
                stopped: false,
            },
        ] {
            let mut base = History {
                turns: vec!["q1".into(), "base1".into(), "q2".into(), "base2".into()],
                said_dropped: true,
                context_tokens: 48,
            };
            let mut primary = initial_primary.clone();
            assert!(reconcile_compare(
                &mut base,
                &mut primary,
                initial_base.clone(),
                initial_primary.clone(),
                ReplyOutcome {
                    ok: true,
                    kept: true,
                    stopped: false,
                },
                Some(second),
            ));
            assert_eq!(base, initial_base, "{second:?}");
            assert_eq!(primary, initial_primary, "{second:?}");
        }

        // 4. Base emitted empty text without cancel, Adapter replied -> Adapter rolls back.
        let mut base = initial_base.clone();
        let mut primary = History {
            turns: vec![
                "q1".into(),
                "adapter1".into(),
                "q2".into(),
                "adapter2".into(),
            ],
            said_dropped: false,
            context_tokens: 50,
        };
        assert!(reconcile_compare(
            &mut base,
            &mut primary,
            initial_base.clone(),
            initial_primary.clone(),
            ReplyOutcome {
                ok: true,
                kept: false,
                stopped: false,
            },
            Some(ReplyOutcome {
                ok: true,
                kept: true,
                stopped: false,
            }),
        ));
        assert_eq!(base, initial_base);
        assert_eq!(primary, initial_primary);

        // 5. Base errored -> Adapter never ran and Base rolls back.
        let mut base = History {
            turns: vec!["q1".into(), "base1".into()],
            said_dropped: true,
            context_tokens: 24,
        };
        let mut primary = initial_primary.clone();
        assert!(reconcile_compare(
            &mut base,
            &mut primary,
            initial_base.clone(),
            initial_primary.clone(),
            ReplyOutcome {
                ok: false,
                kept: false,
                stopped: false,
            },
            None,
        ));
        assert_eq!(base, initial_base);
        assert_eq!(primary, initial_primary);
    }

    /// The second model of `/compare` has an engine of its own, which needs the switch too.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_second_model_of_compare_sends_4_bit_weights_to_the_cooperative_matrices() {
        use clap::Parser as _;
        let dir = std::env::temp_dir().join(format!("ferrotensor-lane-{}", std::process::id()));
        drop(crate::tests::tiny_base_ctx(&dir, false, 64));
        let model = dir.to_str().expect("utf8");
        let words = ["ferrotensor", "chat", "--model", model, "--q4-weights"];
        let cli = crate::Cli::try_parse_from(words.iter().chain(&["--q4-group", "16"]));
        let crate::Command::Chat(args) = cli.expect("parse chat args").command else {
            panic!("expected chat command");
        };
        let lane = pollster::block_on(load_plain_lane(&args)).expect("load the lane");
        std::fs::remove_dir_all(&dir).expect("remove the model");
        let engine = &lane.base.engine;
        if !engine.coop_weight_gradient_active() {
            eprintln!("skipping: this device has no 16x16 cooperative matrices, or they are off");
            return;
        }
        let quant = std::env::var("FERROTENSOR_COOP_QUANT").unwrap_or_default();
        assert_eq!(engine.coop_quant_active(), matches!(quant.trim(), "" | "1"));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn stopping_base_in_compare_leaves_base_and_adapter_histories_aligned() {
        use clap::Parser as _;
        use std::cell::RefCell;
        use std::collections::HashMap;
        use std::path::PathBuf;

        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        const VOCAB: usize = 64;
        const HIDDEN: usize = 32;
        const FFN: usize = 64;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;

        let guard = TempDir(
            std::env::temp_dir().join(format!("ferrotensor-compare-stop-{}", std::process::id())),
        );
        let dir = &guard.0;
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).expect("create temp dir");

        let config = serde_json::json!({
            "model_type": "llama",
            "hidden_size": HIDDEN,
            "intermediate_size": FFN,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "num_hidden_layers": 1,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
        });
        std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");
        let kv = HIDDEN / HEADS * KV_HEADS;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        // Non-EOS word token w4 gets the highest logit so replies never hit EOS early.
        let mut embed = vec![0.01f32; VOCAB * HIDDEN];
        for c in 0..HIDDEN {
            embed[4 * HIDDEN + c] = 1.0;
        }
        tensors.push((
            "model.embed_tokens.weight".to_owned(),
            vec![VOCAB, HIDDEN],
            embed,
        ));
        let mut add = |name: &str, shape: Vec<usize>, val: f32| {
            let n = shape.iter().product();
            tensors.push((name.to_owned(), shape, vec![val; n]));
        };
        add(
            "model.layers.0.self_attn.q_proj.weight",
            vec![HIDDEN, HIDDEN],
            0.0,
        );
        add(
            "model.layers.0.self_attn.k_proj.weight",
            vec![kv, HIDDEN],
            0.0,
        );
        add(
            "model.layers.0.self_attn.v_proj.weight",
            vec![kv, HIDDEN],
            0.0,
        );
        add(
            "model.layers.0.self_attn.o_proj.weight",
            vec![HIDDEN, HIDDEN],
            0.0,
        );
        add(
            "model.layers.0.mlp.gate_proj.weight",
            vec![FFN, HIDDEN],
            0.0,
        );
        add("model.layers.0.mlp.up_proj.weight", vec![FFN, HIDDEN], 0.0);
        add(
            "model.layers.0.mlp.down_proj.weight",
            vec![HIDDEN, FFN],
            0.0,
        );
        add("model.layers.0.input_layernorm.weight", vec![HIDDEN], 1.0);
        add(
            "model.layers.0.post_attention_layernorm.weight",
            vec![HIDDEN],
            1.0,
        );
        add("model.norm.weight", vec![HIDDEN], 1.0);

        let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .into_iter()
            .map(|(n, s, v)| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
            .collect();
        let views: HashMap<String, safetensors::tensor::TensorView<'_>> = bytes
            .iter()
            .map(|(n, s, b)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                        .expect("view"),
                )
            })
            .collect();
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors::tensor::serialize(views, &None).expect("serialize"),
        )
        .expect("write weights");

        let mut vocab = serde_json::Map::new();
        for (id, tok) in ["<pad>", "<s>", "</s>", "<unk>"].iter().enumerate() {
            vocab.insert((*tok).to_owned(), serde_json::json!(id));
        }
        for id in 4..62 {
            vocab.insert(format!("w{id}"), serde_json::json!(id));
        }
        vocab.insert("<|im_start|>".to_owned(), serde_json::json!(62));
        vocab.insert("<|im_end|>".to_owned(), serde_json::json!(63));
        let tok = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 62, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 63, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
        });
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).expect("write tokenizer");

        let cli = crate::Cli::try_parse_from([
            "ferrotensor",
            "chat",
            "--model",
            dir.to_str().expect("utf8"),
            "--temperature",
            "0",
            "--max-new-tokens",
            "4",
        ])
        .expect("parse chat args");
        let crate::Command::Chat(args) = cli.command else {
            panic!("expected chat command");
        };

        let mut base = pollster::block_on(load_plain_lane(&args)).expect("load base lane");
        let mut primary = pollster::block_on(load_plain_lane(&args)).expect("load primary lane");

        // Turn 1: cancel synchronously on Who::Base's first delta.
        let seen1 = RefCell::new(Vec::new());
        let cancel = Arc::new(AtomicBool::new(false));
        let sink1 = |ev: Event| {
            if matches!(ev, Event::Delta(Who::Base, _)) {
                cancel.store(true, Ordering::Relaxed);
            }
            seen1.borrow_mut().push(ev);
            true
        };
        pollster::block_on(compare_ask(
            &mut base,
            &mut primary,
            &args,
            None,
            "w5".to_owned(),
            (&sink1, &cancel),
        ));
        let seen1 = seen1.into_inner();
        assert!(
            seen1
                .iter()
                .any(|e| matches!(e, Event::Done(Who::Base, s) if s.stopped)),
            "expected stopped base reply: {seen1:?}"
        );
        assert!(
            !seen1
                .iter()
                .any(|e| matches!(e, Event::Begin(Who::Adapter))),
            "adapter must not run after base was stopped: {seen1:?}"
        );
        assert!(
            seen1.contains(&Event::Context(0)),
            "expected context rollback to 0: {seen1:?}"
        );
        assert!(
            seen1.contains(&Event::Notice(OMITTED_TURN_NOTE.to_string())),
            "expected omitted-turn notice: {seen1:?}"
        );
        assert_eq!(base.history, primary.history);
        assert!(
            base.history.turns.is_empty(),
            "stopped base turn must not stay in history: {:?}",
            base.history.turns
        );

        // Turn 2: runs to completion on both sides with matching history and context.
        let seen2 = RefCell::new(Vec::new());
        cancel.store(false, Ordering::Relaxed);
        let sink2 = |ev: Event| {
            seen2.borrow_mut().push(ev);
            true
        };
        pollster::block_on(compare_ask(
            &mut base,
            &mut primary,
            &args,
            None,
            "w6".to_owned(),
            (&sink2, &cancel),
        ));
        let seen2 = seen2.into_inner();
        assert!(seen2.iter().any(|e| matches!(e, Event::Done(Who::Base, _))));
        assert!(seen2
            .iter()
            .any(|e| matches!(e, Event::Done(Who::Adapter, _))));
        assert!(
            !seen2.iter().any(|e| matches!(e, Event::Context(_))),
            "completed turn must not emit a context rollback: {seen2:?}"
        );
        assert!(
            !seen2
                .iter()
                .any(|e| matches!(e, Event::Notice(n) if n == OMITTED_TURN_NOTE)),
            "completed turn must not emit an omitted-turn notice: {seen2:?}"
        );
        assert_eq!(base.history.turns.len(), 2);
        assert_eq!(base.history.turns[0], "w6");
        assert_eq!(base.history, primary.history);
    }
}
