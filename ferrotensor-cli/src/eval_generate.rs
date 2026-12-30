//! `eval --task generate`: writes an answer to each prompt by the rules of
//! lm-evaluation-harness for its `generate_until` requests.
//!
//! The data is JSONL, one item
//! `{"id", "context", "until", "max_new_tokens"}` per line. `until` is a list
//! of stop strings and defaults to empty. `max_new_tokens` defaults to 256.
//! No chat template is applied.

use crate::{
    build_with_adapter, fuse_for_decode, generate_tokens, load_base, print_json_line, unmet,
    DecodeCache, EvalArgs, Prompt, Result,
};
use ferrotensor_backend::KernelTiming;
use ferrotensor_graph::KvCacheDtype;
use ferrotensor_loader::{Sampler, Tokenizer};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

const DEFAULT_MAX_NEW_TOKENS: usize = 256;

/// One line of the data file.
#[derive(serde::Deserialize, Debug)]
struct Item {
    /// Its line in the file, counted from 1.
    #[serde(skip)]
    line: usize,
    id: Value,
    context: String,
    #[serde(default)]
    until: Vec<String>,
    #[serde(default = "default_max_new_tokens")]
    max_new_tokens: usize,
}

fn default_max_new_tokens() -> usize {
    DEFAULT_MAX_NEW_TOKENS
}

/// The ids and length of one prompt, cut to fit the model.
#[derive(Debug, PartialEq, Eq)]
struct Cut {
    ids: Vec<u32>,
    /// Whether tokens were dropped from the left.
    cut: bool,
}

/// What `eval --task generate --json` prints for one item.
#[derive(serde::Serialize, Debug)]
struct ItemAnswer<'a> {
    id: &'a Value,
    text: String,
    prompt_tokens: usize,
    new_tokens: usize,
    stopped: &'static str,
}

/// The items of the JSONL file at `path`. Blank lines are skipped. A line that
/// is not an item, a `max_new_tokens` of 0 and an id used twice are errors that
/// name the line.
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
                "expected {{\"id\", \"context\", \"until\": [text, ...], \"max_new_tokens\": 1 or more}}: {e}"
            ))
        })?;
        item.line = line;
        if item.max_new_tokens == 0 {
            return Err(at("\"max_new_tokens\" must be at least 1".to_string()));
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

/// Encodes `context` with the tokenizer's special tokens. When the context
/// already starts with a bos token, encode it as a continuation so that the
/// bos is not doubled.
fn context_ids(tokenizer: &Tokenizer, context: &str) -> Result<Vec<u32>> {
    let continuation = tokenizer.encode_continuation(context)?;
    if continuation.first() == Some(&tokenizer.bos_token_id) {
        Ok(continuation)
    } else {
        tokenizer
            .encode(context)
            .map_err(|e| unmet(format!("cannot encode the context: {e}")))
    }
}

/// Keeps only the last `limit - max_new_tokens` ids when `max_new_tokens`
/// leaves room, and reports whether the prompt was cut.
fn cut_left(ids: Vec<u32>, limit: Option<usize>, max_new_tokens: usize) -> Result<Cut> {
    let Some(limit) = limit else {
        return Ok(Cut { ids, cut: false });
    };
    if max_new_tokens >= limit {
        return Err(format!(
            "\"max_new_tokens\" is {max_new_tokens}, not less than the model's {limit} positions"
        )
        .into());
    }
    let room = limit - max_new_tokens;
    if ids.len() > room {
        Ok(Cut {
            ids: ids[ids.len() - room..].to_vec(),
            cut: true,
        })
    } else {
        Ok(Cut { ids, cut: false })
    }
}

/// The answer text, cut before each stop text in the order given. Returns the
/// text and whether a stop text was found. Empty stop texts never match.
fn cut_at_stop(text: &str, until: &[String]) -> (String, bool) {
    let mut answer = text.to_string();
    let mut found = false;
    for stop in until {
        if stop.is_empty() {
            continue;
        }
        if let Some(at) = answer.find(stop) {
            answer.truncate(at);
            found = true;
        }
    }
    (answer, found)
}

/// The ids that end an answer: the end tokens of the model, and each stop text
/// that is one special token, which the decoded text of the answer hides.
fn stop_ids(tokenizer: &Tokenizer, config_eos: &[u32], until: &[String]) -> Vec<u32> {
    let mut stop = vec![tokenizer.eos_token_id];
    stop.extend(config_eos);
    let hidden = |id: &&u32| tokenizer.decode(&[**id]).is_ok_and(|text| text.is_empty());
    stop.extend(
        until
            .iter()
            .filter_map(|text| tokenizer.vocab.get(text).filter(hidden)),
    );
    stop
}

fn stop_name(stopped: bool, new_tokens: usize, max_new_tokens: usize) -> &'static str {
    if stopped {
        "text"
    } else if new_tokens >= max_new_tokens {
        "length"
    } else {
        "token"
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
    base.head_memory = args.head_memory_mib.map(crate::head_memory_bytes);
    // Every prompt is encoded and cut before the first is generated, so that a
    // bad one fails before any output.
    let vocab = base.config.vocab_size;
    let mut cut = 0usize;
    let mut cuts = Vec::with_capacity(items.len());
    for item in &items {
        let at =
            |message: String| unmet(format!("{}: line {}: {message}", path.display(), item.line));
        let ids = context_ids(&base.tokenizer, &item.context).map_err(|e| at(e.to_string()))?;
        if ids.is_empty() {
            return Err(at("context encodes to no tokens".to_string()));
        }
        if let Some(id) = ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(at(format!(
                "context has token id {id}, outside the model's vocabulary of {vocab}"
            )));
        }
        let result = cut_left(
            ids,
            base.config.max_position_embeddings,
            item.max_new_tokens,
        )
        .map_err(|e| at(e.to_string()))?;
        cut += usize::from(result.cut);
        cuts.push(result);
    }
    if cut > 0 {
        eprintln!("note: {cut} contexts were cut from the left to fit the model");
    }
    let mut model = build_with_adapter(&base, args.lora.as_deref())?;
    fuse_for_decode(&base, &mut model)?;
    let mut sampler = Sampler::new(0.0, 0, 1.0, None);
    let capacity = cuts
        .iter()
        .zip(&items)
        .map(|(cut, item)| cut.ids.len().saturating_add(item.max_new_tokens))
        .max()
        .unwrap_or(0);
    let mut cache = DecodeCache::new(&base, &model, capacity, KvCacheDtype::F16);
    let t = Instant::now();
    for (item, cut) in items.iter().zip(&cuts) {
        let prompt = Prompt {
            ids: cut.ids.clone(),
            stop: stop_ids(&base.tokenizer, &base.config.eos_token_ids, &item.until),
            stop_text: item.until.clone(),
            cancel: None,
        };
        if let Some(cache) = &mut cache {
            // An answer must not depend on the item before it.
            cache.ids.clear();
        }
        let mut text = String::new();
        let decoded = generate_tokens(
            &base,
            &model,
            &prompt,
            item.max_new_tokens,
            &mut sampler,
            cache.as_mut(),
            0,
            |delta| text.push_str(delta),
        )
        .await?;
        let (answer, found) = cut_at_stop(&text, &item.until);
        let stopped = stop_name(found, decoded.new_tokens, item.max_new_tokens);
        if args.json {
            print_json_line(&ItemAnswer {
                id: &item.id,
                text: answer,
                prompt_tokens: prompt.ids.len(),
                new_tokens: decoded.new_tokens,
                stopped,
            })?;
        } else {
            println!("id: {}", item.id);
            println!("{answer}");
        }
    }
    if !args.json {
        println!(
            "eval: {} items ({:.1}s)",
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
    use ferrotensor_loader::tokenizer::BYTE_LEVEL_FIRST_BYTE_ID;
    use std::path::PathBuf;

    fn ids(text: &str) -> Vec<u32> {
        text.bytes()
            .map(|b| u32::from(b) + BYTE_LEVEL_FIRST_BYTE_ID)
            .collect()
    }

    fn data_file(name: &str, text: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-generate-{name}-{}.jsonl",
            std::process::id()
        ));
        std::fs::write(&path, text).unwrap();
        path
    }

    fn read_error(name: &str, text: &str) -> String {
        let path = data_file(name, text);
        let error = read_items(&path).unwrap_err().to_string();
        std::fs::remove_file(&path).unwrap();
        error
    }

    #[test]
    fn reads_defaults_and_skips_blank_lines() {
        let good = r#"{"id": 1, "context": "a"}"#;
        let path = data_file(
            "good",
            &format!("\u{feff}\n{good}\n\n{{\"id\": [2], \"context\": \"b\", \"until\": [\"x\"], \"max_new_tokens\": 5}}\n"),
        );
        let items = read_items(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!((items[0].line, items[0].max_new_tokens), (2, 256));
        assert!(items[0].until.is_empty());
        assert_eq!(
            (items[1].max_new_tokens, items[1].until.as_slice()),
            (5, ["x".to_string()].as_slice())
        );
    }

    #[test]
    fn a_bad_line_and_duplicate_id_name_the_line() {
        let good = r#"{"id": 1, "context": "a"}"#;
        for (name, bad, message) in [
            ("json", "{", "expected"),
            ("id", r#"{"context": "a"}"#, "missing field `id`"),
            ("context", r#"{"id": 2, "context": 7}"#, "invalid type"),
            (
                "zero",
                r#"{"id": 2, "context": "a", "max_new_tokens": 0}"#,
                "at least 1",
            ),
            (
                "twice",
                r#"{"id": 1, "context": "c"}"#,
                "id 1 is also on line 1",
            ),
        ] {
            let error = read_error(name, &format!("{good}\n\n{bad}\n"));
            assert!(error.contains("line 3: "), "{error}");
            assert!(error.contains(message), "{error}");
        }
        let empty = read_error("empty", "\n \n");
        assert!(empty.contains("has no items"), "{empty}");
    }

    #[test]
    fn a_long_prompt_is_cut_from_the_left() {
        let got = cut_left(ids("abcdef"), Some(5), 2).unwrap();
        assert!(got.cut);
        assert_eq!(got.ids, ids("def"));
        let got = cut_left(ids("abc"), Some(5), 2).unwrap();
        assert!(!got.cut);
        assert_eq!(got.ids, ids("abc"));
        let got = cut_left(ids("abcdef"), Some(6), 1).unwrap();
        assert_eq!(got.ids, ids("bcdef"));
        assert!(got.cut);
    }

    #[test]
    fn max_new_tokens_must_leave_at_least_one_position() {
        let error = cut_left(ids("abc"), Some(3), 3).unwrap_err().to_string();
        assert!(
            error.contains("not less than the model's 3 positions"),
            "{error}"
        );
        assert!(cut_left(ids("abc"), Some(3), 4).is_err());
    }

    /// Puts `<s>` before a text. `<s>` and `<|endoftext|>` are special, `Hi` and
    /// `END` are words.
    fn word_tokenizer() -> Tokenizer {
        let special = |id: u32, content: &str| {
            serde_json::json!({
                "id": id, "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false,
                "special": true
            })
        };
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [special(1, "<s>"), special(3, "<|endoftext|>")],
            "normalizer": null,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"SpecialToken": {"id": "B", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 0}}
                ],
                "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}}
            },
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<s>": 1, "Hi": 2, "<|endoftext|>": 3, "END": 4},
                "unk_token": "<s>"
            }
        });
        Tokenizer::from_json_text(Path::new("tokenizer.json"), &json.to_string(), None).unwrap()
    }

    #[test]
    fn context_starts_with_bos_without_doubling_it() {
        let tokenizer = word_tokenizer();
        assert_eq!(context_ids(&tokenizer, "Hi").unwrap(), [1, 2]);
        assert_eq!(context_ids(&tokenizer, "<s> Hi").unwrap(), [1, 2]);
    }

    #[test]
    fn a_stop_text_cuts_the_answer() {
        let stops = |v: &[&str]| v.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        assert_eq!(
            cut_at_stop("abc", &stops(&["bc", "ab"])),
            ("a".to_string(), true)
        );
        assert_eq!(
            cut_at_stop("abc", &stops(&["ab", "bc"])),
            (String::new(), true)
        );
        assert_eq!(
            cut_at_stop("abcdef", &stops(&["", "bc"])),
            ("a".to_string(), true)
        );
        assert_eq!(
            cut_at_stop("abcdef", &stops(&["zz"])),
            ("abcdef".to_string(), false)
        );
        assert_eq!(
            cut_at_stop("abcdef", &stops(&[])),
            ("abcdef".to_string(), false)
        );
        assert_eq!(
            cut_at_stop("abcdef", &stops(&["ab"])),
            ("".to_string(), true)
        );
    }

    /// The decoded text of an answer hides special tokens, so a stop text that
    /// is one has to end the answer by its id.
    #[test]
    fn a_stop_text_that_is_a_special_token_stops_by_its_id() {
        let mut tokenizer = word_tokenizer();
        tokenizer.eos_token_id = 9;
        let stops = |until: &[&str]| {
            let until: Vec<_> = until.iter().map(|s| (*s).to_string()).collect();
            stop_ids(&tokenizer, &[8], &until)
        };
        assert_eq!(stops(&["END", "", "</s>", "<s>"]), [9, 8, 1]);
        // `<|endoftext|>` ends an answer only when it is asked for.
        assert_eq!(stops(&["END"]), [9, 8]);
        assert_eq!(stops(&["<|endoftext|>"]), [9, 8, 3]);
    }

    #[test]
    fn stopped_names_text_length_and_token() {
        assert_eq!(stop_name(true, 5, 5), "text");
        assert_eq!(stop_name(false, 5, 5), "length");
        assert_eq!(stop_name(false, 4, 5), "token");
    }
}
