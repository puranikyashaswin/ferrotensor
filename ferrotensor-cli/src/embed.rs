//! `ferrotensor embed`: one vector per text from a BERT-style encoder
//! (BERT, RoBERTa, XLM-RoBERTa), such as bge-m3.
//!
//! Texts are read from stdin or `--input`, tokenized with truncation, sorted
//! by length into batches that fit the GPU, run, and written back in the order
//! they came in.

use crate::{load_checkpoint, resolve_model, unmet, Loaded, ModelArgs, Result};
use clap::Args;
use ferrotensor_backend::{KernelTiming, WgpuContext};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::{EncodeError, EncoderModel};
use std::cmp::Reverse;
use std::ffi::OsStr;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Options for `ferrotensor embed`.
#[derive(Args, Debug)]
pub struct EmbedArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Texts to embed: a `.txt` file with one text per line, or a `.jsonl`
    /// file with one object per line that holds a string `text`. Without it,
    /// stdin is read as one text per line.
    #[arg(long, value_name = "FILE")]
    input: Option<PathBuf>,
    /// Texts per batch, from 1 to the smaller of 4096 divided by the number of
    /// attention heads and 1024. A batch also stays within the token budget
    /// of the GPU.
    #[arg(long, default_value_t = 32, value_name = "N")]
    batch_size: usize,
    /// Tokens per text, the two special tokens included; longer texts are cut.
    /// Default: `max_seq_length` of `sentence_bert_config.json` in the model
    /// directory when that file exists, else the most the model's position
    /// table holds.
    #[arg(long, value_name = "N")]
    max_length: Option<usize>,
    /// Write the raw first-token state instead of the unit-length vector.
    #[arg(long)]
    no_normalize: bool,
    /// Print one JSON object with the vectors and token counts.
    #[arg(long)]
    pub json: bool,
}

/// Fewest tokens a text may be cut to: the tokenizer takes its special tokens
/// off `--max-length`, and a value of 2 or less leaves no room for text.
const MIN_MAX_LENGTH: usize = 3;
/// Rows of one batch times attention heads may not pass this: the attention
/// grid holds one group per row and head, and a dispatch dimension stops at
/// 65,535.
const GRID_LIMIT: usize = 4096;
/// Most texts in one batch, whatever the number of heads.
const BATCH_LIMIT: usize = 1024;

/// Embeds the texts and prints the result.
///
/// # Errors
/// An error that exits with code 2 for a request this machine or this model
/// cannot meet, and one that exits with 1 for a GPU or I/O failure.
pub async fn run(args: EmbedArgs) -> Result<()> {
    if args.batch_size == 0 {
        return Err(unmet("--batch-size must be at least 1"));
    }
    if let Some(max_length) = args.max_length.filter(|&m| m < MIN_MAX_LENGTH) {
        return Err(unmet(format!(
            "--max-length {max_length} is below {MIN_MAX_LENGTH}: two ids go to the special tokens"
        )));
    }
    let dir = resolve_model(&args.model.model)?;
    let texts = read_texts(args.input.as_deref())?;

    let load_started = Instant::now();
    let base = load_checkpoint(&args.model, KernelTiming::Off, false, true).await?;
    let heads = base.config.num_attention_heads.max(1);
    let largest_batch = (GRID_LIMIT / heads).min(BATCH_LIMIT);
    if args.batch_size > largest_batch {
        return Err(unmet(format!(
            "--batch-size {} is above {largest_batch}, the most that fits the grid of a model with {heads} attention heads",
            args.batch_size
        )));
    }
    let model = build_encoder_model(&base)?;
    let load_seconds = load_started.elapsed().as_secs_f64();

    let max_length = resolve_max_length(&dir, args.max_length, model.max_tokens())?;
    let encoded = base
        .tokenizer
        .encode_for_encoder(&texts, max_length)
        .map_err(unmet)?;
    let lengths: Vec<usize> = encoded.iter().map(|(ids, _)| ids.len()).collect();
    let truncated = encoded.iter().filter(|(_, cut)| *cut).count();
    let ids: Vec<Vec<u32>> = encoded.into_iter().map(|(ids, _)| ids).collect();

    let budget = token_budget(&base.ctx, base.config.intermediate_size);
    if let Some(longest) = lengths.iter().copied().filter(|&n| n > budget).max() {
        return Err(unmet(format!(
            "a text of {longest} tokens does not fit one GPU buffer (at most {budget} tokens): lower --max-length"
        )));
    }

    let batches = plan_batches(&lengths, args.batch_size, budget);
    let started = Instant::now();
    let vectors = embed_in_order(&ids, &batches, |rows| {
        model.embed_batch(&base.engine, rows, !args.no_normalize)
    })
    .map_err(encode_failure)?;
    let seconds = started.elapsed().as_secs_f64();

    if args.json {
        let result = serde_json::json!({
            "model": dir,
            "dimensions": model.hidden_size(),
            "normalized": !args.no_normalize,
            "texts": texts.len(),
            "tokens": lengths,
            "truncated": truncated,
            "vectors": vectors,
            "seconds": seconds,
            "load_seconds": load_seconds,
        });
        // One line: a pretty-printed vector would put every float on its own line.
        println!("{}", serde_json::to_string(&result)?);
    } else {
        for vector in &vectors {
            let line: Vec<String> = vector.iter().map(f32::to_string).collect();
            println!("{}", line.join(" "));
        }
        eprintln!(
            "embedded {} texts ({truncated} cut to {max_length} tokens) into {} dimensions in {seconds:.2}s; loading took {load_seconds:.2}s",
            texts.len(),
            model.hidden_size()
        );
    }
    Ok(())
}

/// The encoder of a loaded checkpoint.
fn build_encoder_model(base: &Loaded) -> Result<EncoderModel> {
    // Taken, so the checkpoint is unmapped once the model holds its own copy.
    let weights = base
        .weights
        .take()
        .ok_or("the checkpoint was already used to build a model")?;
    let mut builder = Lfm2ModelBuilder::new(
        base.ctx.clone(),
        base.engine.clone(),
        &weights,
        base.config.clone(),
    )
    .with_f16_weights(base.f16_weights)
    .with_q8_weights(base.q8);
    if let Some(q4) = base.q4.clone() {
        builder = builder.with_q4_selection(q4);
    }
    // A build error is a checkpoint this code cannot load, or an option it
    // refuses for an encoder (4-bit and 8-bit weights).
    builder.build_encoder().map_err(|e| unmet(e.to_string()))
}

/// A bad input is the caller's to fix (exit 2); a failed readback is not.
fn encode_failure(error: EncodeError) -> Box<dyn std::error::Error> {
    match error {
        EncodeError::Readback(_) | EncodeError::Internal(_) => Box::new(error),
        EncodeError::EmptyRow { .. }
        | EncodeError::TokenOutOfRange { .. }
        | EncodeError::TooLong { .. } => unmet(error.to_string()),
    }
}

/// `--max-length`, or the default, checked against the model.
fn resolve_max_length(dir: &Path, given: Option<usize>, model_max: usize) -> Result<usize> {
    let (value, origin) = match given {
        Some(value) => (value, "--max-length"),
        None => match sentence_bert_max_length(dir)? {
            Some(value) => (value, "max_seq_length of sentence_bert_config.json"),
            None => return Ok(model_max),
        },
    };
    if value < MIN_MAX_LENGTH {
        return Err(unmet(format!(
            "{origin} is {value}, below {MIN_MAX_LENGTH}: two ids go to the special tokens"
        )));
    }
    if value > model_max {
        return Err(unmet(format!(
            "{origin} is {value}, but the model takes at most {model_max} tokens: pass a smaller --max-length"
        )));
    }
    Ok(value)
}

/// `max_seq_length` of the `sentence_bert_config.json` in `dir`, when the file
/// has the key.
///
/// # Errors
///
/// If the file is not JSON, or the key holds anything but a whole number
/// that is 0 or more (`-1`, `1.5` and `"512"` are refused, not ignored).
fn sentence_bert_max_length(dir: &Path) -> Result<Option<usize>> {
    let path = dir.join("sentence_bert_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)?;
    let json: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| unmet(format!("{} is not valid JSON: {e}", path.display())))?;
    let Some(value) = json.get("max_seq_length") else {
        return Ok(None);
    };
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .map(Some)
        .ok_or_else(|| {
            unmet(format!(
                "{}: max_seq_length is {value}, not a whole number of tokens",
                path.display()
            ))
        })
}

/// How the lines of the input are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputFormat {
    /// One text per line.
    Text,
    /// One JSON object with a string `text` per line.
    Jsonl,
}

/// The format a `--input` file name asks for.
fn input_format(path: &Path) -> Result<InputFormat> {
    match path.extension().and_then(OsStr::to_str) {
        Some(ext) if ext.eq_ignore_ascii_case("txt") => Ok(InputFormat::Text),
        Some(ext) if ext.eq_ignore_ascii_case("jsonl") => Ok(InputFormat::Jsonl),
        _ => Err(unmet(format!(
            "{}: --input must be a .txt or a .jsonl file",
            path.display()
        ))),
    }
}

/// The texts of `--input`, or of stdin.
fn read_texts(input: Option<&Path>) -> Result<Vec<String>> {
    let (content, format, origin) = match input {
        Some(path) => {
            let format = input_format(path)?;
            (
                std::fs::read_to_string(path),
                format,
                path.display().to_string(),
            )
        }
        None => {
            let mut content = String::new();
            let read = std::io::stdin()
                .read_to_string(&mut content)
                .map(|_| content);
            (read, InputFormat::Text, "stdin".to_string())
        }
    };
    let content = content.map_err(|e| -> Box<dyn std::error::Error> {
        if e.kind() == std::io::ErrorKind::InvalidData {
            unmet(format!("{origin} is not valid UTF-8"))
        } else {
            Box::new(e)
        }
    })?;
    parse_texts(&content, format).map_err(|e| unmet(format!("{origin}: {e}")))
}

/// The texts in `content`, one per line. A line is kept as written except for
/// its `\n` or `\r\n`. The error names the 1-based line.
fn parse_texts(content: &str, format: InputFormat) -> std::result::Result<Vec<String>, String> {
    let mut texts = Vec::new();
    for (index, line) in content.lines().enumerate() {
        let number = index + 1;
        let text = match format {
            InputFormat::Text => line.to_string(),
            InputFormat::Jsonl => {
                let value: serde_json::Value = serde_json::from_str(line)
                    .map_err(|e| format!("line {number} is not valid JSON: {e}"))?;
                match value.get("text").and_then(serde_json::Value::as_str) {
                    Some(text) => text.to_string(),
                    None => return Err(format!("line {number} has no string \"text\"")),
                }
            }
        };
        if text.is_empty() {
            return Err(format!("line {number} holds an empty text"));
        }
        texts.push(text);
    }
    Ok(texts)
}

/// Most tokens one batch may hold: the largest tensor of the forward is the
/// feed-forward intermediate `[tokens, intermediate]` in f32, and it has to fit
/// one buffer binding.
fn token_budget(ctx: &WgpuContext, intermediate_size: usize) -> usize {
    let limits = ctx.device.limits();
    budget_from_limits(
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        intermediate_size,
    )
}

/// [`token_budget`] from the two device limits, in bytes.
fn budget_from_limits(binding_bytes: u64, buffer_bytes: u64, intermediate_size: usize) -> usize {
    let per_token = u64::try_from(intermediate_size)
        .unwrap_or(u64::MAX)
        .saturating_mul(4)
        .max(1);
    usize::try_from(binding_bytes.min(buffer_bytes) / per_token).unwrap_or(usize::MAX)
}

/// Cuts the texts into batches of indices: longest first, so that a failure
/// from too little memory shows on the first batch, with equal lengths in
/// input order. A batch holds at most `batch_size` texts and at most
/// `token_budget` padded tokens (`rows * longest row`), except that a text
/// longer than the budget gets a batch of its own.
fn plan_batches(lengths: &[usize], batch_size: usize, token_budget: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    // A stable sort.
    order.sort_by_key(|&index| Reverse(lengths[index]));
    let mut batches: Vec<Vec<usize>> = Vec::new();
    for index in order {
        if let Some(current) = batches.last_mut() {
            // The first row of a batch is its longest, so it sets the width.
            let width = lengths[current[0]];
            if current.len() < batch_size && (current.len() + 1) * width <= token_budget {
                current.push(index);
                continue;
            }
        }
        batches.push(vec![index]);
    }
    batches
}

/// Runs `embed` on each batch and puts every vector at the index of its text.
fn embed_in_order<F>(
    ids: &[Vec<u32>],
    batches: &[Vec<usize>],
    mut embed: F,
) -> std::result::Result<Vec<Vec<f32>>, EncodeError>
where
    F: FnMut(&[Vec<u32>]) -> std::result::Result<Vec<Vec<f32>>, EncodeError>,
{
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); ids.len()];
    for batch in batches {
        let rows: Vec<Vec<u32>> = batch.iter().map(|&index| ids[index].clone()).collect();
        let vectors = embed(&rows).map_err(|e| text_index(e, batch))?;
        if vectors.len() != batch.len() {
            return Err(EncodeError::Internal(format!(
                "a batch of {} texts gave {} vectors",
                batch.len(),
                vectors.len()
            )));
        }
        for (&index, vector) in batch.iter().zip(vectors) {
            out[index] = vector;
        }
    }
    Ok(out)
}

/// `error` with the row of the batch replaced by the index of the text.
fn text_index(error: EncodeError, batch: &[usize]) -> EncodeError {
    let text = |row: usize| batch.get(row).copied().unwrap_or(row);
    match error {
        EncodeError::EmptyRow { row } => EncodeError::EmptyRow { row: text(row) },
        EncodeError::TokenOutOfRange { row, id, vocab } => EncodeError::TokenOutOfRange {
            row: text(row),
            id,
            vocab,
        },
        EncodeError::TooLong { row, tokens, max } => EncodeError::TooLong {
            row: text(row),
            tokens,
            max,
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_run_longest_first_and_equal_lengths_keep_their_order() {
        let lengths = [3, 9, 3, 5, 9, 1];
        assert_eq!(
            plan_batches(&lengths, 2, usize::MAX),
            [vec![1, 4], vec![3, 0], vec![2, 5]]
        );
        assert_eq!(
            plan_batches(&lengths, 100, usize::MAX),
            [vec![1, 4, 3, 0, 2, 5]]
        );
        assert_eq!(
            plan_batches(&lengths, 1, usize::MAX).concat(),
            [1, 4, 3, 0, 2, 5]
        );
    }

    #[test]
    fn a_batch_stays_within_the_token_budget_of_its_padded_rows() {
        let lengths = [10, 10, 10, 4, 4, 4, 4, 2];
        let batches = plan_batches(&lengths, 8, 25);
        // Two rows of width 10 are 20 tokens and a third would make 30. The
        // row 2 starts a batch of width 10, which takes one short row (20) but
        // not two (30). Then rows 4 to 7 share the width 4 (16 tokens).
        assert_eq!(batches, [vec![0, 1], vec![2, 3], vec![4, 5, 6, 7]]);
        for batch in &batches {
            let width = batch.iter().map(|&i| lengths[i]).max().unwrap_or(0);
            assert!(batch.len() * width <= 25, "{batch:?}");
        }
    }

    #[test]
    fn a_text_over_the_budget_gets_a_batch_of_its_own_and_every_text_is_planned_once() {
        let lengths = [30, 5, 5, 40];
        let batches = plan_batches(&lengths, 4, 20);
        assert_eq!(batches, [vec![3], vec![0], vec![1, 2]]);
        let mut all = batches.concat();
        all.sort_unstable();
        assert_eq!(all, [0, 1, 2, 3]);
        assert!(plan_batches(&[], 4, 20).is_empty());
    }

    #[test]
    fn the_budget_is_the_smaller_limit_over_four_bytes_of_the_intermediate() {
        // 128 MiB / (4 * 4096) = 8192 tokens.
        assert_eq!(budget_from_limits(128 << 20, 1 << 32, 4096), 8192);
        assert_eq!(budget_from_limits(1 << 32, 64 << 20, 4096), 4096);
        // 64 intermediate units, as in the small test model.
        assert_eq!(budget_from_limits(1 << 20, 1 << 20, 64), 4096);
    }

    #[test]
    fn vectors_come_back_in_the_order_of_the_texts() -> std::result::Result<(), EncodeError> {
        let ids: Vec<Vec<u32>> = vec![vec![7], vec![8, 8, 8], vec![9, 9], vec![6, 6, 6]];
        let lengths: Vec<usize> = ids.iter().map(Vec::len).collect();
        let batches = plan_batches(&lengths, 2, usize::MAX);
        assert_eq!(batches, [vec![1, 3], vec![2, 0]]);
        let mut calls = 0;
        // The fake vector of a row is its first id and its length.
        let out = embed_in_order(&ids, &batches, |rows| {
            calls += 1;
            Ok(rows
                .iter()
                .map(|r| vec![r[0] as f32, r.len() as f32])
                .collect())
        })?;
        assert_eq!(calls, 2);
        assert_eq!(
            out,
            [
                vec![7.0, 1.0],
                vec![8.0, 3.0],
                vec![9.0, 2.0],
                vec![6.0, 3.0]
            ]
        );
        Ok(())
    }

    #[test]
    fn a_row_error_names_the_text_and_a_wrong_count_is_internal() {
        let ids: Vec<Vec<u32>> = vec![vec![1], vec![2, 2], vec![3]];
        let batches = plan_batches(&[1, 2, 1], 3, usize::MAX);
        assert_eq!(batches, [vec![1, 0, 2]]);
        let error = embed_in_order(&ids, &batches, |_| Err(EncodeError::EmptyRow { row: 1 })).err();
        assert!(
            matches!(error, Some(EncodeError::EmptyRow { row: 0 })),
            "{error:?}"
        );
        let error = embed_in_order(&ids, &batches, |_| Ok(vec![vec![0.0]])).err();
        assert!(matches!(error, Some(EncodeError::Internal(_))), "{error:?}");
    }

    #[test]
    fn a_bad_row_exits_2_and_a_failed_readback_exits_1() {
        let bad = encode_failure(EncodeError::TooLong {
            row: 4,
            tokens: 9,
            max: 8,
        });
        assert!(bad.is::<crate::Unmet>(), "{bad}");
        assert_eq!(
            bad.to_string(),
            "row 4 has 9 tokens, but the model takes at most 8"
        );
        let internal = encode_failure(EncodeError::Internal("x".into()));
        assert!(!internal.is::<crate::Unmet>());
    }

    #[test]
    fn text_lines_are_kept_as_written_except_the_line_end() -> std::result::Result<(), String> {
        let texts = parse_texts(" a  b \r\nsecond\tline\n\u{e9}\\n\n", InputFormat::Text)?;
        assert_eq!(texts, [" a  b ", "second\tline", "\u{e9}\\n"]);
        // No trailing newline, and no input at all.
        assert_eq!(parse_texts("one", InputFormat::Text)?, ["one"]);
        assert!(parse_texts("", InputFormat::Text)?.is_empty());
        Ok(())
    }

    #[test]
    fn an_empty_text_line_is_refused_with_its_number() {
        let error = parse_texts("a\nb\n\nc\n", InputFormat::Text).err();
        assert_eq!(error.as_deref(), Some("line 3 holds an empty text"));
        let error = parse_texts("\n", InputFormat::Text).err();
        assert_eq!(error.as_deref(), Some("line 1 holds an empty text"));
    }

    #[test]
    fn jsonl_lines_need_a_string_text() -> std::result::Result<(), String> {
        let content =
            "{\"text\": \"hello\", \"id\": 4}\n{\"id\": 5, \"text\": \"caf\\u00e9 \\\"x\\\"\"}\n";
        assert_eq!(
            parse_texts(content, InputFormat::Jsonl)?,
            ["hello", "caf\u{e9} \"x\""]
        );
        let cases = [
            (
                "{\"text\": \"a\"}\n{\"txt\": \"b\"}\n",
                "line 2 has no string \"text\"",
            ),
            ("{\"text\": 5}\n", "line 1 has no string \"text\""),
            ("{\"text\": null}\n", "line 1 has no string \"text\""),
            ("[\"a\"]\n", "line 1 has no string \"text\""),
            ("{\"text\": \"\"}\n", "line 1 holds an empty text"),
        ];
        for (content, message) in cases {
            let error = parse_texts(content, InputFormat::Jsonl).err();
            assert_eq!(error.as_deref(), Some(message), "{content}");
        }
        let error = parse_texts("{\"text\": \"a\"}\nnot json\n", InputFormat::Jsonl).err();
        assert!(
            error.is_some_and(|e| e.starts_with("line 2 is not valid JSON")),
            "a malformed line names its number"
        );
        Ok(())
    }

    #[test]
    fn the_extension_picks_the_format_and_others_are_refused() -> Result<()> {
        assert_eq!(input_format(Path::new("a/b.txt"))?, InputFormat::Text);
        assert_eq!(input_format(Path::new("b.JSONL"))?, InputFormat::Jsonl);
        for name in ["b.csv", "b", "b.txt.gz"] {
            let error = input_format(Path::new(name)).err().map(|e| e.to_string());
            assert!(
                error.is_some_and(|e| e.contains("must be a .txt or a .jsonl file")),
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_default_length_comes_from_the_sentence_bert_file_and_is_checked() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ferrotensor-embed-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        // No file: the position table decides.
        assert_eq!(resolve_max_length(&dir, None, 64)?, 64);
        std::fs::write(
            dir.join("sentence_bert_config.json"),
            "{\"max_seq_length\": 16, \"do_lower_case\": false}",
        )?;
        assert_eq!(resolve_max_length(&dir, None, 64)?, 16);
        // A flag wins over the file.
        assert_eq!(resolve_max_length(&dir, Some(8), 64)?, 8);
        for (given, message) in [
            (Some(2), "--max-length is 2, below 3"),
            (
                Some(65),
                "--max-length is 65, but the model takes at most 64",
            ),
        ] {
            let error = resolve_max_length(&dir, given, 64)
                .err()
                .map(|e| e.to_string());
            assert!(error.is_some_and(|e| e.contains(message)), "{message}");
        }
        // A file value above the model is refused, not cut.
        let error = resolve_max_length(&dir, None, 8)
            .err()
            .map(|e| e.to_string());
        assert!(
            error.is_some_and(|e| e.contains("max_seq_length of sentence_bert_config.json is 16")),
            "the file value is named"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_malformed_max_seq_length_is_refused_with_the_file_and_the_key_named() -> Result<()> {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-embed-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let file = dir.join("sentence_bert_config.json");
        for (text, shown) in [
            ("{\"max_seq_length\": -1}", "-1"),
            ("{\"max_seq_length\": 1.5}", "1.5"),
            ("{\"max_seq_length\": \"512\"}", "\"512\""),
        ] {
            std::fs::write(&file, text)?;
            let error = resolve_max_length(&dir, None, 64)
                .err()
                .ok_or("a bad max_seq_length was accepted")?;
            assert!(error.downcast_ref::<crate::Unmet>().is_some(), "{text}");
            let message = error.to_string();
            assert!(
                message.contains("sentence_bert_config.json")
                    && message.contains(&format!("max_seq_length is {shown}")),
                "{text}: {message}"
            );
        }
        // A whole number is taken, and a file without the key is not an error.
        std::fs::write(&file, "{\"max_seq_length\": 512}")?;
        assert_eq!(sentence_bert_max_length(&dir)?, Some(512));
        std::fs::write(&file, "{\"do_lower_case\": true}")?;
        assert_eq!(sentence_bert_max_length(&dir)?, None);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
