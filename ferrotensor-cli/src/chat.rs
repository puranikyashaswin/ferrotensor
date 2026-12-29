//! `ferrotensor chat`: a multi-turn conversation with a model in its chat
//! template, one user message per line of stdin.

use crate::{
    build_with_adapter, chat_tui, fuse_for_decode, generate_tokens, load_base, qwen4_run,
    stream_text, unmet, DecodeCache, GenerateSummary, KvCacheArgs, Loaded, ModelArgs, Prompt,
    ReadAheadArg, Result, SamplingArgs, SpeculateArgs,
};
use clap::Args;
use ferrotensor_backend::KernelTiming;
use ferrotensor_loader::Tokenizer;
use std::io::{BufRead as _, IsTerminal as _};
use std::path::PathBuf;

/// Options for `ferrotensor chat`.
#[derive(Args, Debug)]
pub struct ChatArgs {
    #[command(flatten)]
    pub(crate) model: ModelArgs,
    #[command(flatten)]
    pub(crate) kv_cache: KvCacheArgs,
    /// LoRA adapter to apply: a Ferrotensor file or a PEFT adapter directory.
    #[arg(long, value_name = "FILE")]
    pub(crate) lora: Option<PathBuf>,
    /// Optional system message; it is kept when old turns are dropped.
    #[arg(long)]
    pub(crate) system: Option<String>,
    #[command(flatten)]
    pub(crate) sampling: SamplingArgs,
    #[command(flatten)]
    pub(crate) speculate: SpeculateArgs,
    #[command(flatten)]
    pub(crate) qwen4: qwen4_run::Qwen4RunArgs,
    /// Stream each reply to stderr and print one JSON object per reply to
    /// stdout.
    #[arg(long)]
    pub json: bool,
    /// Keep the line-by-line chat in a terminal: no full-screen window.
    /// Piped input, piped output and `--json` always do.
    #[arg(long)]
    pub plain: bool,
    /// Run the whole conversation through the model every turn, with a new
    /// KV cache; tests compare it with the kept cache.
    #[arg(long, hide = true)]
    pub(crate) rerun_conversation: bool,
}

/// Whether `chat` opens the full-screen window: stdin and stdout are both
/// terminals and neither `--json` nor `--plain` was given.
fn opens_screen(args: &ChatArgs, stdin_is_terminal: bool, stdout_is_terminal: bool) -> bool {
    !args.json && !args.plain && stdin_is_terminal && stdout_is_terminal
}

/// Runs the conversation until end of input, `/exit` or `/quit`; in a
/// terminal, until the window is closed.
pub async fn run(args: ChatArgs) -> Result<()> {
    if let Some(input) = qwen4_run::detect(&args.model.model)? {
        qwen4_run::refuse_gpu_number(&args.model)?;
        return qwen4_run::chat(args, input).await;
    }
    if args.qwen4.read_ahead() != ReadAheadArg::Off {
        return Err(unmet("--read-ahead is for qwen4_moe models only"));
    }
    if args.qwen4.fast {
        return Err(unmet("--fast is for qwen4_moe models only"));
    }
    let base = load_base(&args.model, KernelTiming::Off).await?;
    base.engine.enable_inference_coop_quant();
    let tokenizer = &base.tokenizer;
    if !tokenizer.has_any_chat_template() {
        return Err(unmet(
            "chat found no supported chat template (chat_template.jinja, tokenizer_config.json, GGUF metadata, or ChatML, Llama 3, Zephyr, Mistral markers) in the tokenizer; use generate --raw",
        ));
    }
    let mut model = build_with_adapter(&base, args.lora.as_deref())?;
    fuse_for_decode(&base, &mut model)?;
    let mut sampler = args.sampling.sampler()?;
    args.speculate
        .explain_unused(sampler.is_greedy(), model.supports_kv_cache());
    if opens_screen(
        &args,
        std::io::stdin().is_terminal(),
        std::io::stdout().is_terminal(),
    ) {
        return chat_tui::run(&args, base, model).await;
    }
    let max_new = args
        .sampling
        .chat_max_new(base.config.max_position_embeddings);
    let system = args.system.as_deref();
    let interactive = std::io::stdin().is_terminal();
    if interactive {
        eprintln!("/reset clears the conversation, /exit ends it");
    }
    let mut turns: Vec<String> = Vec::new();
    let mut cache: Option<DecodeCache> = None;
    let mut said_dropped = false;
    let mut lines = std::io::stdin().lock().lines();
    loop {
        if interactive {
            eprint!("> ");
        }
        let Some(line) = lines.next().transpose()? else {
            break;
        };
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                turns.clear();
                continue;
            }
            _ => {}
        }
        turns.push(line);
        let (prompt_ids, dropped) = fit_conversation(&base, system, &mut turns, max_new)?;
        if dropped && !said_dropped {
            if let Some(limit) = base.config.max_position_embeddings {
                eprintln!("dropped the oldest turns to fit the model's {limit} positions");
            }
            said_dropped = true;
        }
        let mut prompt = Prompt::for_model_chat(&base.tokenizer, &base.config, prompt_ids);
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        prompt.cancel = Some(std::sync::Arc::clone(&cancel));
        if args.rerun_conversation || cache.is_none() {
            cache = DecodeCache::new(
                &base,
                &model,
                prompt.ids.len() + max_new,
                args.kv_cache.dtype(),
            );
        }
        let mut reply = String::new();
        let mut write_err: Option<std::io::Error> = None;
        let decoded = generate_tokens(
            &base,
            &model,
            &prompt,
            max_new,
            &mut sampler,
            cache.as_mut(),
            args.speculate.max_draft(),
            |delta| {
                reply.push_str(delta);
                if write_err.is_none() {
                    if let Err(err) = stream_text(delta, args.json) {
                        write_err = Some(err);
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            },
        )
        .await?;
        if let Some(err) = write_err {
            return Err(err.into());
        }
        stream_text("\n", args.json)?;
        let kv_cache = cache.is_some();
        let summary = GenerateSummary::new(reply, prompt.ids.len(), &decoded, kv_cache);
        eprintln!("{}", summary.stats_line());
        if args.json {
            let line = serde_json::json!({
                "reply": summary.text,
                "prompt_tokens": summary.prompt_tokens,
                "cached_tokens": decoded.cached_tokens,
                "new_tokens": summary.new_tokens,
                "tokens_per_second": summary.tokens_per_second,
                "prefill_seconds": summary.prefill_seconds,
                "f16_overflows": summary.f16_overflows,
                "draft_tokens_proposed": summary.draft_tokens_proposed,
                "draft_tokens_accepted": summary.draft_tokens_accepted,
            });
            crate::print_json_line(&line)?;
        }
        turns.push(summary.text);
    }
    Ok(())
}

/// The token ids of `turns`, which ends with the new user message.
///
/// # Errors
/// `Unmet` when the new message does not fit alone, and the
/// tokenizer's errors.
// When they and `max_new` reply tokens do not fit the model's context, the oldest exchanges are
// dropped from `turns` first; the flag tells whether any were.
pub(crate) fn fit_conversation(
    base: &Loaded,
    system: Option<&str>,
    turns: &mut Vec<String>,
    max_new: usize,
) -> Result<(Vec<u32>, bool)> {
    let tokenizer = &base.tokenizer;
    let mut prompt_ids = tokenizer.encode_conversation(system, turns)?;
    let mut dropped = false;
    if let Some(limit) = base.config.max_position_embeddings {
        let budget = limit.saturating_sub(max_new);
        if prompt_ids.len() > budget {
            drop_oldest_exchanges(tokenizer, system, turns, budget)?.ok_or_else(|| {
                unmet(format!(
                    "the message does not fit the model's {limit} positions with --max-new-tokens {max_new}"
                ))
            })?;
            prompt_ids = tokenizer.encode_conversation(system, turns)?;
            dropped = true;
        }
    }
    Ok((prompt_ids, dropped))
}

/// Drops the oldest exchanges (a user turn and its reply) from `turns`, which
/// ends with the new user message, until the conversation fits `budget`
/// tokens. `None`, with `turns` unchanged, when the new message does not fit
/// even alone.
fn drop_oldest_exchanges(
    tokenizer: &Tokenizer,
    system: Option<&str>,
    turns: &mut Vec<String>,
    budget: usize,
) -> Result<Option<()>> {
    // Every suffix starting at `2 * drop` begins with a user turn and ends with
    // the newest user turn, so released templates that inspect `messages[0]` or
    // `messages[-1]` always receive a valid conversation and exact length.
    let count = |turns: &[String]| {
        tokenizer
            .encode_conversation(system, turns)
            .map(|ids| ids.len())
    };
    let max_drop = turns.len() / 2;
    if count(&turns[2 * max_drop..])? > budget {
        return Ok(None);
    }
    let mut lo = 0;
    let mut hi = max_drop;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if count(&turns[2 * mid..])? <= budget {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    turns.drain(..2 * lo);
    Ok(Some(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Command};
    use clap::Parser;

    #[test]
    fn the_default_reply_length_is_128_or_half_of_the_positions() {
        use crate::default_chat_max_new;
        assert_eq!(default_chat_max_new(Some(128)), 64);
        assert_eq!(default_chat_max_new(Some(200)), 100);
        assert_eq!(default_chat_max_new(Some(256)), 128);
        assert_eq!(default_chat_max_new(Some(8192)), 128);
        assert_eq!(default_chat_max_new(Some(1)), 1);
        assert_eq!(default_chat_max_new(None), 128);
    }

    #[test]
    fn a_given_reply_length_is_used_as_it_is_and_the_default_is_not() -> Result<()> {
        let chat = |flags: &[&str]| -> Result<usize> {
            let args = ["ferrotensor", "chat", "--model", "m"].into_iter();
            let cli = Cli::try_parse_from(args.chain(flags.iter().copied()))?;
            match cli.command {
                Command::Chat(c) => Ok(c.sampling.chat_max_new(Some(128))),
                _ => Err("chat parsed as another command".into()),
            }
        };
        assert_eq!(chat(&[])?, 64);
        assert_eq!(chat(&["--max-new-tokens", "128"])?, 128);
        assert_eq!(chat(&["--max-new-tokens", "9"])?, 9);
        // A 128-position model: the default leaves room for a short message,
        // while `--max-new-tokens 128` leaves zero budget.
        let tokenizer = mistral_tokenizer()?;
        let budget = |max_new: usize| 128_usize.saturating_sub(max_new);
        let mut turns = vec!["hello".to_string()];
        assert!(drop_oldest_exchanges(&tokenizer, None, &mut turns, budget(chat(&[])?))?.is_some());
        assert!(drop_oldest_exchanges(
            &tokenizer,
            None,
            &mut turns,
            budget(chat(&["--max-new-tokens", "128"])?)
        )?
        .is_none());
        Ok(())
    }

    /// A byte-level tokenizer with Mistral's `<s>`, `</s>`, `[INST]` and
    /// `[/INST]` as added tokens.
    fn mistral_tokenizer() -> Result<Tokenizer> {
        let mut json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        let mut added = Vec::new();
        for (id, content) in [(1, "<s>"), (2, "</s>"), (259, "[INST]"), (260, "[/INST]")] {
            json["model"]["vocab"][content] = id.into();
            added.push(serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        }
        json["added_tokens"] = serde_json::Value::Array(added);
        let origin = std::path::Path::new("tokenizer.json");
        Ok(Tokenizer::from_json_text(origin, &json.to_string(), None)?)
    }

    #[test]
    fn a_mistral_system_message_stays_counted_after_a_drop() -> Result<()> {
        let tokenizer = mistral_tokenizer()?;
        let system = Some("answer in one word");
        let all: Vec<String> = ["a one", "b", "c two", "d", "e"].map(String::from).into();
        // One token less than the conversation without its first exchange.
        let budget = tokenizer.encode_conversation(system, &all[2..])?.len() - 1;
        let mut turns = all.clone();
        drop_oldest_exchanges(&tokenizer, system, &mut turns, budget)?.ok_or("nothing fits")?;
        assert_eq!(turns, all[4..]);
        assert!(tokenizer.encode_conversation(system, &turns)?.len() <= budget);
        Ok(())
    }

    #[test]
    fn keeps_every_exchange_that_fits() -> Result<()> {
        let tokenizer = mistral_tokenizer()?;
        let all: Vec<String> = ["one", "two", "three", "four", "five"]
            .map(String::from)
            .into();
        let exact = tokenizer.encode_conversation(None, &all)?.len();
        for budget in [exact + 20, exact] {
            let mut turns = all.clone();
            assert!(drop_oldest_exchanges(&tokenizer, None, &mut turns, budget)?.is_some());
            assert_eq!(turns, all);
        }
        Ok(())
    }

    #[test]
    fn drops_the_oldest_exchanges_first() -> Result<()> {
        let tokenizer = mistral_tokenizer()?;
        let all: Vec<String> = [
            "first user",
            "first reply",
            "second user",
            "second reply",
            "last",
        ]
        .map(String::from)
        .into();
        let len_drop_1 = tokenizer.encode_conversation(None, &all[2..])?.len();
        let len_drop_2 = tokenizer.encode_conversation(None, &all[4..])?.len();
        let mut turns = all.clone();
        assert!(drop_oldest_exchanges(&tokenizer, None, &mut turns, len_drop_1)?.is_some());
        assert_eq!(turns, all[2..]);
        let mut turns = all.clone();
        assert!(drop_oldest_exchanges(&tokenizer, None, &mut turns, len_drop_1 - 1)?.is_some());
        assert_eq!(turns, all[4..]);
        let mut turns = all.clone();
        assert!(drop_oldest_exchanges(&tokenizer, None, &mut turns, len_drop_2)?.is_some());
        assert_eq!(turns, all[4..]);
        Ok(())
    }

    #[test]
    fn a_message_that_does_not_fit_alone_is_refused() -> Result<()> {
        let tokenizer = mistral_tokenizer()?;
        let all: Vec<String> = ["a", "b", "this final message is too long"]
            .map(String::from)
            .into();
        let min_len = tokenizer.encode_conversation(None, &all[2..])?.len();
        let mut turns = all.clone();
        assert!(drop_oldest_exchanges(&tokenizer, None, &mut turns, min_len - 1)?.is_none());
        assert_eq!(turns, all);
        Ok(())
    }

    #[test]
    fn context_trimming_works_with_strict_released_jinja_template() -> Result<()> {
        // A released template that accesses `messages[0]['role']` and raises
        // when the conversation is empty or does not end with a user message.
        let json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        let cfg = serde_json::json!({
            "chat_template": "{% if messages | length == 0 or messages[-1]['role'] != 'user' %}{{ raise_exception('need user message') }}{% endif %}{% if messages[0]['role'] != 'system' %}<|sys|>default<|end|>{% endif %}{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}<|assistant|>"
        });
        let tokenizer = Tokenizer::from_json_text(
            std::path::Path::new("tokenizer.json"),
            &json.to_string(),
            Some(&cfg.to_string()),
        )?;
        let all: Vec<String> = [
            "oldest question with lots of words",
            "oldest answer with lots of words",
            "middle question",
            "middle answer",
            "newest question",
        ]
        .map(String::from)
        .into();
        let budget = tokenizer.encode_conversation(None, &all[2..])?.len();
        let mut turns = all.clone();
        assert!(drop_oldest_exchanges(&tokenizer, None, &mut turns, budget)?.is_some());
        assert_eq!(turns, all[2..]);
        Ok(())
    }

    #[test]
    fn generate_and_chat_share_the_sampling_flags() -> Result<()> {
        let set = [
            "--max-new-tokens",
            "9",
            "--temperature",
            "0.5",
            "--top-k",
            "7",
            "--top-p",
            "0.8",
            "--seed",
            "3",
        ];
        let defaults = (None, None, 50, 0.9, None);
        for command in ["generate", "chat"] {
            for (flags, want) in [
                (&set[..], (Some(9), Some(0.5), 7, 0.8, Some(3))),
                (&[][..], defaults),
            ] {
                let args = ["ferrotensor", command, "--model", "m"].into_iter();
                let cli = Cli::try_parse_from(args.chain(flags.iter().copied()))?;
                let s = match cli.command {
                    Command::Generate(g) => g.sampling,
                    Command::Chat(c) => c.sampling,
                    _ => return Err(format!("{command} parsed as another command").into()),
                };
                let got = (s.max_new_tokens, s.temperature, s.top_k, s.top_p, s.seed);
                assert_eq!(got, want, "{command} {flags:?}");
            }
        }
        Ok(())
    }
}
