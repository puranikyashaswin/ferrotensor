//! `ferrotensor embed`: one vector per text from a BERT-style encoder
//! (BERT, RoBERTa, XLM-RoBERTa), such as bge-m3.
//!
//! Texts are read from stdin or `--input`, tokenized with truncation, sorted
//! by length into batches that fit the GPU, run, and written back in the order
//! they came in. The loading and the batching are in the `engine` module.

mod engine;

use crate::{resolve_model, unmet, ModelArgs, Result};
use clap::Args;
use engine::{EmbedEngine, Embedded, EncoderArgs};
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
    #[command(flatten)]
    encoder: EncoderArgs,
    /// Write the raw first-token state instead of the unit-length vector.
    #[arg(long)]
    no_normalize: bool,
    /// Print one JSON object with the vectors and token counts.
    #[arg(long)]
    pub json: bool,
}

/// Embeds the texts and prints the result.
///
/// # Errors
/// An error that exits with code 2 for a request this machine or this model
/// cannot meet, and one that exits with 1 for a GPU or I/O failure.
pub async fn run(args: EmbedArgs) -> Result<()> {
    args.encoder.check()?;
    let dir = resolve_model(&args.model.model)?;
    let texts = read_texts(args.input.as_deref())?;

    let engine = EmbedEngine::load(&args.model, args.encoder).await?;
    let started = Instant::now();
    // The engine refuses an empty list; an empty input is a success with no vectors.
    let out = if texts.is_empty() {
        Embedded::default()
    } else {
        engine.embed(&texts, !args.no_normalize)?
    };
    let seconds = started.elapsed().as_secs_f64();
    let truncated = out.truncated.iter().filter(|&&cut| cut).count();
    let load_seconds = engine.load_seconds();

    if args.json {
        let result = serde_json::json!({
            "model": dir,
            "dimensions": engine.dimensions(),
            "normalized": !args.no_normalize,
            "texts": texts.len(),
            "tokens": out.tokens,
            "truncated": truncated,
            "vectors": out.vectors,
            "seconds": seconds,
            "load_seconds": load_seconds,
        });
        // One line: a pretty-printed vector would put every float on its own line.
        println!("{}", serde_json::to_string(&result)?);
    } else {
        for vector in &out.vectors {
            let line: Vec<String> = vector.iter().map(f32::to_string).collect();
            println!("{}", line.join(" "));
        }
        eprintln!(
            "embedded {} texts ({truncated} cut to {} tokens) into {} dimensions in {seconds:.2}s; loading took {load_seconds:.2}s",
            texts.len(),
            engine.max_length(),
            engine.dimensions()
        );
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
