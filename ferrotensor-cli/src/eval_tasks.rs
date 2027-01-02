//! `eval --task choices`: scores given answers by the rules of
//! lm-evaluation-harness for its `loglikelihood` requests.
//!
//! The data is JSONL, one item `{"id", "context", "choices"}` per line. For
//! each choice the model gives the sum of the natural log probabilities of the
//! choice's tokens after the context, and whether each of them is the most
//! likely token at its position. No chat template is applied.

use crate::{
    build_with_adapter, coop_overflow_fallback, coop_overflows_before, load_base, print_json_line,
    unmet, EvalArgs, Loaded, Result,
};
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{KernelTiming, UnifiedTensor};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_loader::Tokenizer;
use ferrotensor_trainer::{
    default_head_memory_limit, head_bytes_within_binding, head_chunk_rows_within,
};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// One line of the data file.
#[derive(serde::Deserialize, Debug)]
struct Item {
    /// Its line in the file, counted from 1.
    #[serde(skip)]
    line: usize,
    id: Value,
    context: String,
    choices: Vec<String>,
}

/// The tokens of one choice after its context.
#[derive(Debug, PartialEq, Eq)]
struct Split {
    /// The context tokens, then the answer tokens; at least one of each.
    ids: Vec<u32>,
    /// How many tokens at the end of `ids` are the answer.
    answer: usize,
}

/// What the model gives for one choice.
#[derive(serde::Serialize, Debug)]
struct ChoiceScore {
    /// Sum of the natural log probabilities of the answer's tokens.
    logprob: f64,
    /// Whether every answer token is the most likely one at its position.
    greedy: bool,
    tokens: usize,
}

/// What `eval --task choices --json` prints for one item.
#[derive(serde::Serialize, Debug)]
struct ItemScore<'a> {
    id: &'a Value,
    choices: Vec<ChoiceScore>,
}

/// The items of the JSONL file at `path`. Blank lines are skipped. A line that
/// is not an item, an item with no choices and an id used twice are errors
/// that name the line.
fn read_items(path: &Path) -> Result<Vec<Item>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| unmet(format!("cannot read {}: {e}", path.display())))?;
    let mut items = Vec::new();
    let mut seen = HashMap::new();
    let rows = text.strip_prefix('\u{feff}').unwrap_or(&text).lines();
    for (i, row) in rows.enumerate() {
        if row.trim().is_empty() {
            continue;
        }
        let line = i + 1;
        let at = |message: String| unmet(format!("{}: line {line}: {message}", path.display()));
        let mut item: Item = serde_json::from_str(row).map_err(|e| {
            // The row is parsed alone, so serde's line is always 1.
            let e = e.to_string().replace(" at line 1 column ", " at column ");
            at(format!(
                "expected {{\"id\", \"context\", \"choices\": [text, ...]}}: {e}"
            ))
        })?;
        item.line = line;
        if item.choices.is_empty() {
            return Err(at("\"choices\" is empty".to_string()));
        }
        if let Some(first) = seen.insert(item.id.to_string(), line) {
            return Err(at(format!("id {} is also on line {first}", item.id)));
        }
        items.push(item);
    }
    if items.is_empty() {
        return Err(unmet(format!("{} has no items", path.display())));
    }
    Ok(items)
}

/// Splits texts into the tokens of the context and of the answer.
struct Splitter<'a> {
    tokenizer: &'a Tokenizer,
    /// The special tokens the tokenizer puts before a text.
    start: Vec<u32>,
    /// The one context token of an empty context.
    prefix: u32,
    /// Most tokens the model takes, if its config says.
    limit: Option<usize>,
}

impl<'a> Splitter<'a> {
    fn new(tokenizer: &'a Tokenizer, limit: Option<usize>) -> Result<Self> {
        let bare = tokenizer.encode_continuation("a")?;
        let full = tokenizer.encode("a")?;
        let at = full
            .windows(bare.len().max(1))
            .position(|w| w == bare)
            .ok_or("cannot tell the tokenizer's special tokens from the text")?;
        Ok(Self {
            tokenizer,
            start: full[..at].to_vec(),
            prefix: tokenizer.prefix_token_id(),
            limit,
        })
    }

    /// The tokens of `choice` after `context`, and whether the context was cut
    /// to fit the model.
    ///
    /// Whitespace at the end of the context moves to the front of the answer.
    /// The answer tokens are those of the joined text past the number of
    /// context tokens. A context that starts with the prefix token gets no
    /// special tokens before it, and after an empty context a prefix token at
    /// the start of the answer is not scored.
    fn split(&self, context: &str, choice: &str) -> Result<(Split, bool)> {
        let kept = context.trim_end();
        let answer = format!("{}{choice}", &context[kept.len()..]);
        let mut ids = Vec::new();
        let mut context_len = 0;
        if !kept.is_empty() {
            let encoded = self.tokenizer.encode_continuation(kept)?;
            context_len = encoded.len();
            // A chat template may have written the prefix token already.
            if encoded.first() != Some(&self.prefix) {
                ids.extend_from_slice(&self.start);
            }
            ids.extend(encoded);
        }
        if ids.is_empty() {
            ids.push(self.prefix);
        }
        let whole = self
            .tokenizer
            .encode_continuation(&format!("{kept}{answer}"))?;
        let mut answer = whole.get(context_len..).unwrap_or_default();
        // The context of an empty context is already that one token.
        if context_len == 0 && answer.first() == Some(&self.prefix) {
            answer = &answer[1..];
        }
        if answer.is_empty() {
            return Err("has no tokens of its own".into());
        }
        let mut cut = false;
        if let Some(limit) = self.limit {
            if answer.len() > limit {
                return Err(format!(
                    "is {} tokens, more than the {limit} the model takes",
                    answer.len()
                )
                .into());
            }
            // The last token is predicted and not fed to the model.
            let room = limit + 1 - answer.len();
            if ids.len() > room {
                ids.drain(..ids.len() - room);
                cut = true;
            }
        }
        ids.extend_from_slice(answer);
        Ok((
            Split {
                ids,
                answer: answer.len(),
            },
            cut,
        ))
    }
}

/// Scores the answer of `split`. Only the positions that predict it reach
/// `lm_head`, in chunks within the head memory bound, as in the loss of
/// `eval`.
async fn score(base: &Loaded, model: &Lfm2Model, split: &Split) -> Result<ChoiceScore> {
    let (ctx, engine) = (&base.ctx, &base.engine);
    let len = split.ids.len();
    let targets = &split.ids[len - split.answer..];
    let positions: Vec<u32> = (len - split.answer - 1..len - 1)
        .map(|p| p as u32)
        .collect();
    let hidden =
        no_grad(|| model.forward_head_input(engine, &split.ids[..len - 1], None, Some(&positions)))
            .ok_or("the model cannot give its hidden states for the head")?;
    let width = hidden.data.shape.last().copied().unwrap_or(1);
    let vocab = model.lm_head.out_features();
    let limit = head_bytes_within_binding(
        base.head_memory
            .unwrap_or_else(|| default_head_memory_limit(vocab)),
        ctx.device.limits().max_storage_buffer_binding_size,
    );
    let chunk = head_chunk_rows_within(split.answer, vocab, limit).unwrap_or(split.answer);
    let row_bytes = width * std::mem::size_of::<f32>();
    let mut loss = 0.0f64;
    let mut greedy = true;
    for (i, targets) in targets.chunks(chunk).enumerate() {
        let rows = targets.len();
        let part = UnifiedTensor::empty(ctx, &[rows, width]);
        engine.copy_tensor_slice(
            ctx,
            &hidden.data,
            i * chunk * row_bytes,
            &part,
            0,
            rows * row_bytes,
        );
        let logits = no_grad(|| {
            let logits = model
                .lm_head
                .forward(engine, &Tensor::frozen(ctx.clone(), part));
            model.finish_logits(engine, logits)
        });
        // The loss kernel of training, one value per row. Its gradient has
        // weight 0 and is dropped.
        let bytes: Vec<u8> = targets.iter().flat_map(|t| t.to_le_bytes()).collect();
        let target_buf = UnifiedTensor::from_bytes(ctx, &bytes, &[rows]);
        let weights = UnifiedTensor::new(ctx, &vec![0.0; rows], &[rows]);
        let grad = UnifiedTensor::empty(ctx, &logits.data.shape);
        let row_loss = UnifiedTensor::empty(ctx, &[rows]);
        engine.masked_cross_entropy_weighted(
            ctx,
            &logits.data,
            &target_buf,
            &weights,
            &grad,
            &row_loss,
        );
        let picks = UnifiedTensor::empty(ctx, &[rows]);
        engine.argmax_rows(ctx, &logits.data, &picks);
        loss += row_loss
            .to_vec(ctx)
            .await?
            .iter()
            .map(|&l| f64::from(l))
            .sum::<f64>();
        let picks = picks.to_vec(ctx).await?;
        greedy &= picks.iter().zip(targets).all(|(p, &t)| p.to_bits() == t);
    }
    Ok(ChoiceScore {
        logprob: -loss,
        greedy,
        tokens: split.answer,
    })
}

/// [`score`], run again on the f32 kernels when the f16 staging of the
/// cooperative-matrix kernels overflows.
async fn score_guarded(base: &Loaded, model: &Lfm2Model, split: &Split) -> Result<ChoiceScore> {
    let before = coop_overflows_before(base).await?;
    loop {
        let scored = score(base, model, split).await?;
        if coop_overflow_fallback(base, before).await?.is_none() {
            return Ok(scored);
        }
    }
}

pub(crate) async fn eval(args: &EvalArgs) -> Result<()> {
    if args.data.loss_mask.is_some() {
        return Err(unmet("--loss-mask goes with --task pretrain"));
    }
    // A bad data file fails before the model loads.
    let path = &args.data.data;
    let mut items = read_items(path)?;
    if let Some(n) = args.data.max_samples {
        items.truncate(n);
    }
    let mut base = load_base(&args.model, KernelTiming::Off).await?;
    crate::use_coop_for_quantized(&base);
    base.head_memory = args.head_memory_mib.map(crate::head_memory_bytes);
    // Every choice is split before the first is scored, so that a bad one
    // fails before any output.
    let splitter = Splitter::new(&base.tokenizer, base.config.max_position_embeddings)?;
    let vocab = base.config.vocab_size;
    let mut cut = 0usize;
    let mut splits = Vec::with_capacity(items.len());
    for item in &items {
        let mut of_item = Vec::with_capacity(item.choices.len());
        for (i, choice) in item.choices.iter().enumerate() {
            let at = |message: String| {
                unmet(format!(
                    "{}: line {}: choices[{i}] {message}",
                    path.display(),
                    item.line
                ))
            };
            let (split, was_cut) = splitter
                .split(&item.context, choice)
                .map_err(|e| at(e.to_string()))?;
            if let Some(id) = split.ids.iter().find(|&&id| id as usize >= vocab) {
                return Err(at(format!(
                    "has token id {id}, outside the model's vocabulary of {vocab}"
                )));
            }
            cut += usize::from(was_cut);
            of_item.push(split);
        }
        splits.push(of_item);
    }
    if cut > 0 {
        eprintln!("note: {cut} contexts were cut from the left to fit the model");
    }
    let model = build_with_adapter(&base, args.lora.as_deref())?;
    let t = Instant::now();
    if !args.json {
        println!(
            "{:<20} {:>6} {:>12} {:>6} {:>6}",
            "id", "choice", "logprob", "greedy", "tokens"
        );
    }
    let mut choices = 0usize;
    for (item, of_item) in items.iter().zip(&splits) {
        let mut scored = Vec::with_capacity(of_item.len());
        for split in of_item {
            scored.push(score_guarded(&base, &model, split).await?);
        }
        choices += scored.len();
        if args.json {
            print_json_line(&ItemScore {
                id: &item.id,
                choices: scored,
            })?;
        } else {
            let id = item.id.to_string();
            for (i, c) in scored.iter().enumerate() {
                println!(
                    "{id:<20} {i:>6} {:>12.4} {:>6} {:>6}",
                    c.logprob,
                    if c.greedy { "yes" } else { "no" },
                    c.tokens
                );
            }
        }
    }
    if !args.json {
        println!(
            "eval: {} items, {choices} choices ({:.1}s)",
            items.len(),
            t.elapsed().as_secs_f32()
        );
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::{Device, ModelArgs, Q4Args};
    use ferrotensor_loader::tokenizer::{
        byte_level_tokenizer_json, BYTE_LEVEL_FIRST_BYTE_ID, BYTE_LEVEL_VOCAB_SIZE,
    };
    use std::path::PathBuf;

    /// The byte-level tokenizer: one token per byte, no special tokens added.
    fn bytes_tokenizer() -> Tokenizer {
        let json = byte_level_tokenizer_json().to_string();
        Tokenizer::from_json_text(Path::new("tokenizer.json"), &json, None).unwrap()
    }

    fn ids(text: &str) -> Vec<u32> {
        text.bytes()
            .map(|b| u32::from(b) + BYTE_LEVEL_FIRST_BYTE_ID)
            .collect()
    }

    fn joined(context: &[u32], answer: &[u32]) -> Split {
        Split {
            ids: [context, answer].concat(),
            answer: answer.len(),
        }
    }

    fn split(limit: Option<usize>, context: &str, choice: &str) -> Result<(Split, bool)> {
        let tokenizer = bytes_tokenizer();
        Splitter::new(&tokenizer, limit)?.split(context, choice)
    }

    #[test]
    fn whitespace_at_the_end_of_the_context_moves_to_the_answer() {
        for (context, kept, moved) in [
            ("Q: a", "Q: a", ""),
            ("A:  ", "A:", "  "),
            ("A:\n", "A:", "\n"),
        ] {
            let (got, cut) = split(None, context, "yes").unwrap();
            assert_eq!(got, joined(&ids(kept), &ids(&format!("{moved}yes"))));
            assert!(!cut);
        }
    }

    /// The byte-level tokenizer has `<s>` as a plain word, so it has a bos.
    #[test]
    fn an_empty_context_is_the_one_bos_token() {
        let tokenizer = bytes_tokenizer();
        let bos = tokenizer.bos_token_id;
        let (got, _) = split(None, "", "ab").unwrap();
        assert_eq!(got, joined(&[bos], &ids("ab")));
        let (got, _) = split(None, "  ", "ab").unwrap();
        assert_eq!(got, joined(&[bos], &ids("  ab")));
    }

    /// A word-level vocabulary whose id 1 is an ordinary word has no bos.
    #[test]
    fn a_tokenizer_without_bos_takes_eos_for_an_empty_context() {
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "unk_token": "<unk>",
                      "vocab": {"<unk>": 0, "cat": 1, "</s>": 2}}
        })
        .to_string();
        let tokenizer =
            Tokenizer::from_json_text(Path::new("tokenizer.json"), &json, None).unwrap();
        let splitter = Splitter::new(&tokenizer, None).unwrap();
        let (got, _) = splitter.split("", "cat").unwrap();
        assert_eq!(got, joined(&[2], &[1]));
    }

    /// Qwen2.5 and Qwen3 have `"bos_token": null` and `<|im_start|>` in the
    /// vocabulary, SmolLM2-Instruct names it as its bos.
    #[test]
    fn an_empty_context_follows_the_declared_bos_token() {
        let special = |id: u32, content: &str| {
            serde_json::json!({"id": id, "content": content, "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})
        };
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [special(1, "<|im_start|>"), special(2, "<|im_end|>")],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "unk_token": "<unk>",
                      "vocab": {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "cat": 3}}
        })
        .to_string();
        for (config, prefix) in [
            (
                r#"{"bos_token": null, "eos_token": "<|im_end|>"}"#,
                "<|im_end|>",
            ),
            (r#"{"bos_token": "<|im_start|>"}"#, "<|im_start|>"),
        ] {
            let tokenizer =
                Tokenizer::from_json_text(Path::new("tokenizer.json"), &json, Some(config))
                    .unwrap();
            let splitter = Splitter::new(&tokenizer, None).unwrap();
            let (empty, _) = splitter.split("", "cat").unwrap();
            let (named, _) = splitter.split(prefix, "cat").unwrap();
            assert_eq!(empty, joined(&[tokenizer.vocab[prefix]], &[3]), "{config}");
            assert_eq!(empty, named, "{config}");
        }
    }

    /// A word-level tokenizer whose post_processor puts `<s>` before a text:
    /// `<s>` is 1, `cat` 3, `sat` 4 and `dog` 5.
    fn start_tokenizer() -> Tokenizer {
        let special = |id: u32, content: &str| {
            serde_json::json!({"id": id, "content": content, "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})
        };
        let start = serde_json::json!({"SpecialToken": {"id": "<s>", "type_id": 0}});
        let text = serde_json::json!({"Sequence": {"id": "A", "type_id": 0}});
        let json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [special(1, "<s>"), special(2, "</s>")],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": {"type": "TemplateProcessing",
                "single": [start, text],
                "pair": [start, text, {"Sequence": {"id": "B", "type_id": 1}}],
                "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}},
            "decoder": null,
            "model": {"type": "WordLevel", "unk_token": "<unk>",
                      "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "cat": 3, "sat": 4, "dog": 5}}
        })
        .to_string();
        Tokenizer::from_json_text(Path::new("tokenizer.json"), &json, None).unwrap()
    }

    #[test]
    fn a_context_gets_the_start_token_once_and_the_answer_none() {
        let tokenizer = start_tokenizer();
        assert_eq!(tokenizer.encode("cat").unwrap(), [1, 3]);
        let splitter = Splitter::new(&tokenizer, None).unwrap();
        let (got, _) = splitter.split("cat sat ", "dog").unwrap();
        assert_eq!(got, joined(&[1, 3, 4], &[5]));
        let (got, _) = splitter.split("", "dog").unwrap();
        assert_eq!(got, joined(&[1], &[5]));
        // A context that a chat template made starts with the token already.
        let (got, _) = splitter.split("<s> cat sat", " dog").unwrap();
        assert_eq!(got, joined(&[1, 3, 4], &[5]));
    }

    #[test]
    fn after_an_empty_context_the_start_token_of_the_answer_is_the_context() {
        let tokenizer = start_tokenizer();
        let splitter = Splitter::new(&tokenizer, None).unwrap();
        let (got, _) = splitter.split("", "<s> cat").unwrap();
        assert_eq!(got, joined(&[1], &[3]));
        let empty = splitter.split("", "<s>").unwrap_err().to_string();
        assert_eq!(empty, "has no tokens of its own");
        // After a context it is a token of the answer like any other.
        let (got, _) = splitter.split("cat", "<s>").unwrap();
        assert_eq!(got, joined(&[1, 3], &[1]));
    }

    #[test]
    fn a_long_context_is_cut_from_the_left_and_the_answer_is_kept() {
        // Seven input tokens: "defg" and "xy" without the predicted "z".
        let (got, cut) = split(Some(6), "abcdefg", "xyz").unwrap();
        assert_eq!(got, joined(&ids("defg"), &ids("xyz")));
        assert!(cut);
        let (got, cut) = split(Some(6), "abc", "xyz").unwrap();
        assert_eq!(got, joined(&ids("abc"), &ids("xyz")));
        assert!(!cut);
        // An answer as long as the limit leaves one context token.
        let (got, cut) = split(Some(3), "abc", "xyz").unwrap();
        assert_eq!(got, joined(&ids("c"), &ids("xyz")));
        assert!(cut);
    }

    #[test]
    fn an_answer_that_does_not_fit_or_has_no_tokens_is_refused() {
        let too_long = split(Some(2), "abc", "xyz").unwrap_err().to_string();
        assert_eq!(too_long, "is 3 tokens, more than the 2 the model takes");
        let empty = split(None, "abc", "").unwrap_err().to_string();
        assert_eq!(empty, "has no tokens of its own");
    }

    fn data_file(name: &str, text: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-choices-{name}-{}.jsonl",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn a_bad_line_is_refused_with_its_number() {
        let good = r#"{"id": 1, "context": "a", "choices": ["b"], "answer": 0}"#;
        for (name, bad, message) in [
            ("json", "{", "expected"),
            (
                "id",
                r#"{"context": "a", "choices": ["b"]}"#,
                "missing field `id`",
            ),
            (
                "choice",
                r#"{"id": 2, "context": "a", "choices": ["b", 3]}"#,
                "invalid type",
            ),
            (
                "none",
                r#"{"id": 2, "context": "a", "choices": []}"#,
                "\"choices\" is empty",
            ),
            (
                "twice",
                r#"{"id": 1, "context": "c", "choices": ["d"]}"#,
                "id 1 is also on line 1",
            ),
        ] {
            let path = data_file(name, &format!("{good}\n\n{bad}\n"));
            let error = read_items(&path).unwrap_err().to_string();
            std::fs::remove_file(&path).unwrap();
            assert!(error.contains("line 3: "), "{error}");
            assert!(error.contains(message), "{error}");
        }
        // A byte order mark at the start is skipped.
        let path = data_file("good", &format!("\u{feff}\n{good}\n"));
        let items = read_items(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((items.len(), items[0].line), (1, 2));
    }

    /// The log probability and greedy flag of `split` from the logits of the
    /// whole pass, computed on the host.
    fn host_score(base: &Loaded, model: &Lfm2Model, split: &Split) -> (f64, bool, Vec<u32>) {
        let len = split.ids.len();
        let logits = model.forward(&base.engine, &split.ids[..len - 1], 0, None, None);
        let logits = pollster::block_on(logits.data.to_vec(&base.ctx)).unwrap();
        let vocab = base.config.vocab_size;
        let mut sum = 0.0;
        let mut greedy = true;
        let mut picks = Vec::new();
        for i in len - split.answer..len {
            let row = &logits[(i - 1) * vocab..i * vocab];
            let target = split.ids[i];
            let z: f64 = row.iter().map(|&x| f64::from(x).exp()).sum();
            sum += f64::from(row[target as usize]) - z.ln();
            let pick = ferrotensor_loader::argmax(row);
            greedy &= pick == target;
            picks.push(pick);
        }
        (sum, greedy, picks)
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn scores_equal_log_softmax_of_the_full_logits() {
        check_scores("llama", serde_json::json!({}));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn granite_scores_equal_log_softmax_of_the_full_logits() {
        check_scores(
            "granite",
            serde_json::json!({
                "model_type": "granite",
                "embedding_multiplier": 12.0,
                "residual_multiplier": 0.22,
                "attention_multiplier": 0.25,
                "logits_scaling": 2.0,
            }),
        );
    }

    /// Holds [`score_guarded`] against [`host_score`] on a random Llama whose
    /// config gets the keys of `changes`.
    fn check_scores(name: &str, changes: serde_json::Value) {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            eprintln!("skipping the choices score test; set FERROTENSOR_RUN_GPU_TESTS=1");
            return;
        }
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-choices-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let size = ferrotensor_trainer::pretrain::LlamaSize {
            layers: 2,
            hidden: 16,
            heads: 2,
            mlp_hidden: 32,
            context: 64,
            vocab: BYTE_LEVEL_VOCAB_SIZE,
        };
        ferrotensor_trainer::pretrain::write_random_llama(&dir, &size, 0).unwrap();
        let config_path = dir.join("config.json");
        let mut config: Value =
            serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        for (key, value) in changes.as_object().unwrap() {
            config[key] = value.clone();
        }
        std::fs::write(&config_path, config.to_string()).unwrap();
        let tokenizer = byte_level_tokenizer_json().to_string();
        std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
        let mut base = pollster::block_on(load_base(
            &ModelArgs {
                model: dir.clone(),
                device: Device::Auto,
                f32_weights: false,
                f16_weights: false,
                q4_weights: false,
                q8_weights: false,
                q4: Q4Args::default(),
            },
            KernelTiming::Off,
        ))
        .unwrap();
        let model = build_with_adapter(&base, None).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();

        // The greedy continuation of a context, from the host.
        let mut greedy = ids("The sky is");
        let context = greedy.len();
        for _ in 0..5 {
            greedy.push(0);
            let next = Split {
                ids: greedy.clone(),
                answer: 1,
            };
            let (_, _, picks) = host_score(&base, &model, &next);
            *greedy.last_mut().unwrap() = picks[0];
        }
        // The same with its last token changed: greedy up to there only.
        let mut almost = greedy.clone();
        *almost.last_mut().unwrap() ^= 1;
        let splitter = Splitter::new(&base.tokenizer, Some(size.context)).unwrap();
        let cases = [
            Split {
                ids: greedy,
                answer: 5,
            },
            Split {
                ids: almost.clone(),
                answer: almost.len() - context,
            },
            splitter.split("The sky is ", "blue").unwrap().0,
            splitter.split("", "green").unwrap().0,
            splitter.split(&"long ".repeat(30), "cut").unwrap().0,
        ];
        // The whole head at once, then two rows of logits at a time.
        let two_rows = 2 * BYTE_LEVEL_VOCAB_SIZE as u64 * 8;
        for head_memory in [None, Some(two_rows)] {
            base.head_memory = head_memory;
            for (i, case) in cases.iter().enumerate() {
                let got = pollster::block_on(score_guarded(&base, &model, case)).unwrap();
                let (want, greedy, _) = host_score(&base, &model, case);
                assert!(
                    (got.logprob - want).abs() < 1e-3,
                    "case {i}: {} and {want}",
                    got.logprob
                );
                assert_eq!(got.greedy, greedy, "case {i}");
                assert_eq!(got.greedy, i == 0, "case {i}");
                assert_eq!(got.tokens, case.answer, "case {i}");
            }
        }
    }
}
