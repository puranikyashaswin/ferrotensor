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
        return qwen4_run::chat(args, input).await;
    }
    if args.qwen4.read_ahead() != ReadAheadArg::Off {
        return Err(unmet("--read-ahead is for qwen4_moe models only"));
    }
    if args.qwen4.fast {
        return Err(unmet("--fast is for qwen4_moe models only"));
    }
    let base = load_base(&args.model, KernelTiming::Off).await?;
    let tokenizer = &base.tokenizer;
    let Some(template) = tokenizer.chat_template() else {
        return Err(unmet(
            "chat found no supported chat template (ChatML, Llama 3, Zephyr or Mistral) in the tokenizer; use generate --raw",
        ));
    };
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
        let mut prompt = Prompt::for_template(&base.tokenizer, &base.config, template, prompt_ids);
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
    // Encodings of growing prefixes give the token count of each exchange;
    // special tokens split turns, so the counts add up. They leave the system
    // message out, whose own count comes from the new message alone: Mistral
    // writes it before the last user turn, so it would move between prefixes.
    let count = |system: Option<&str>, turns: &[String]| {
        tokenizer
            .encode_conversation(system, turns)
            .map(|ids| ids.len())
    };
    let ends = (0..turns.len()).step_by(2).chain([turns.len()]);
    let lens: Vec<usize> = ends
        .map(|end| count(None, &turns[..end]))
        .collect::<std::result::Result<_, _>>()?;
    let exchanges: Vec<usize> = lens.windows(2).map(|w| w[1].saturating_sub(w[0])).collect();
    let newest = &turns[turns.len().saturating_sub(1)..];
    let system_len = count(system, newest)?.saturating_sub(count(None, newest)?);
    let Some(drop) = exchanges_to_drop(lens[0] + system_len, &exchanges, budget) else {
        return Ok(None);
    };
    turns.drain(..2 * drop);
    Ok(Some(()))
}

/// How many of the oldest exchanges to drop so that `fixed` tokens plus the
/// remaining `exchanges` fit in `budget`. The last exchange is never
/// dropped; `None` when it does not fit even alone.
fn exchanges_to_drop(fixed: usize, exchanges: &[usize], budget: usize) -> Option<usize> {
    let mut total = fixed + exchanges.iter().sum::<usize>();
    for (dropped, &count) in exchanges.iter().enumerate() {
        if total <= budget {
            return Some(dropped);
        }
        total -= count;
    }
    None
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
        // A 128-position model: the default leaves room for 20 tokens of
        // conversation and more, a given 128 leaves none.
        let budget = |max_new: usize| 128_usize.saturating_sub(max_new);
        assert_eq!(exchanges_to_drop(10, &[20], budget(chat(&[])?)), Some(0));
        assert_eq!(
            exchanges_to_drop(10, &[20], budget(chat(&["--max-new-tokens", "128"])?)),
            None
        );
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
    fn keeps_every_exchange_that_fits() {
        assert_eq!(exchanges_to_drop(10, &[30, 30, 20], 100), Some(0));
        assert_eq!(exchanges_to_drop(10, &[30, 30, 20], 90), Some(0));
    }

    #[test]
    fn drops_the_oldest_exchanges_first() {
        assert_eq!(exchanges_to_drop(10, &[30, 30, 20], 89), Some(1));
        assert_eq!(exchanges_to_drop(10, &[30, 30, 20], 60), Some(1));
        assert_eq!(exchanges_to_drop(10, &[30, 30, 20], 59), Some(2));
        assert_eq!(exchanges_to_drop(10, &[30, 30, 20], 30), Some(2));
    }

    #[test]
    fn a_message_that_does_not_fit_alone_is_refused() {
        assert_eq!(exchanges_to_drop(10, &[30, 30, 20], 29), None);
        assert_eq!(exchanges_to_drop(10, &[25], 34), None);
    }

    #[test]
    fn a_128_position_budget_drops_old_exchanges_and_keeps_the_last() {
        // 128 positions, 64 reserved for the reply: 64 tokens of conversation.
        let budget = 128 - 64;
        assert_eq!(exchanges_to_drop(6, &[20, 20, 20], budget), Some(1));
        assert_eq!(exchanges_to_drop(6, &[20, 20, 20, 20], budget), Some(2));
        // A question of 70 tokens does not fit next to a 64-token reply.
        assert_eq!(exchanges_to_drop(6, &[20, 70], budget), None);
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
