//! `ferrotensor embed`: one vector per text from a BERT-style encoder
//! (BERT, RoBERTa, XLM-RoBERTa), such as bge-m3.
//!
//! Texts are read from stdin or `--input`, tokenized with truncation, sorted
//! by length into batches that fit the GPU, run, and written back in the order
//! they came in. The loading and the batching are in the `engine` module.

pub(crate) mod engine;

use crate::{resolve_model, unmet, ModelArgs, Result};
use clap::Args;
use engine::{EmbedEngine, EmbedError, Embedded, EncoderArgs, MAX_INPUTS};
use serde_json::Value;
use std::ffi::OsStr;
use std::io::{self, BufRead, Read as _, Write};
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
    /// Stay open: read one JSON request per line of stdin and write one JSON
    /// line per request to stdout, until stdin closes. The output is always
    /// JSON lines, so `--json` changes nothing.
    #[arg(long, conflicts_with = "input")]
    stdio: bool,
}

impl EmbedArgs {
    /// Whether the command stays open and answers one request per line.
    pub fn stdio(&self) -> bool {
        self.stdio
    }
}

/// A failure that `embed --stdio` has already put on stdout as the error line
/// of its request, or could not, because stdout itself failed. `main` prints
/// it on stderr only, so that stdout never gets a second line without an `id`
/// and a closed pipe is not written to again. It exits with code 1.
#[derive(Debug)]
pub(crate) struct Reported(String);

impl std::fmt::Display for Reported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Reported {}

/// Most bytes in one request line, the same as the body of an HTTP request to
/// `serve`.
const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Embeds the texts and prints the result.
///
/// # Errors
/// An error that exits with code 2 for a request this machine or this model
/// cannot meet, and one that exits with 1 for a GPU or I/O failure.
pub async fn run(args: EmbedArgs) -> Result<()> {
    if args.stdio {
        return run_stdio(args).await;
    }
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

/// Loads the model once, then answers one request per line of stdin.
async fn run_stdio(args: EmbedArgs) -> Result<()> {
    let engine = EmbedEngine::load(&args.model, args.encoder).await?;
    // On stderr, so that stdout carries reply lines only.
    eprintln!(
        "ready: {} dimensions, max length {}, model {}",
        engine.dimensions(),
        engine.max_length(),
        engine.name()
    );
    let normalize = !args.no_normalize;
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_lines(stdin.lock(), stdout.lock(), |texts| {
        engine.embed(texts, normalize)
    })
}

/// One request of the line protocol of `--stdio`.
struct StdioRequest {
    /// Echoed back exactly as sent; `null` when the request has none.
    id: Value,
    texts: Vec<String>,
}

/// How [`read_line_capped`] ended.
#[derive(Debug, PartialEq, Eq)]
enum LineRead {
    /// The input ended before any byte of a new line.
    Eof,
    /// A line is in the buffer, without its `\n`.
    Line,
    /// The line was longer than the limit; it was read to its end and dropped.
    TooLong,
}

/// The request loop, apart from the GPU so that tests can drive it with a
/// fake `embed`. Every reply is flushed before the next line is read.
///
/// # Errors
/// A failed read, a failed write to `output` (a [`Reported`] error, since
/// there is no stdout to tell), and a device error from `embed` after its
/// one error line (also a [`Reported`] error).
fn serve_lines<R, W, F>(mut input: R, mut output: W, mut embed: F) -> Result<()>
where
    R: BufRead,
    W: Write,
    F: FnMut(&[String]) -> std::result::Result<Embedded, EmbedError>,
{
    let mut line = Vec::new();
    let mut number = 0_usize;
    loop {
        line.clear();
        let read = read_line_capped(&mut input, &mut line, MAX_LINE_BYTES)?;
        if read == LineRead::Eof {
            return Ok(());
        }
        number += 1;
        if read == LineRead::TooLong {
            let message = format!("line {number} is longer than 16 MiB");
            write_json_line(&mut output, &error_line(&Value::Null, &message))?;
            continue;
        }
        // A blank line is not a request.
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let request = match parse_line(number, &line) {
            Ok(request) => request,
            Err((id, message)) => {
                write_json_line(&mut output, &error_line(&id, &message))?;
                continue;
            }
        };
        let started = std::time::Instant::now();
        match embed(&request.texts) {
            Ok(out) => {
                let seconds = started.elapsed().as_secs_f64();
                write_json_line(&mut output, &reply_line(&request.id, &out, seconds))?;
            }
            Err(error @ EmbedError::Input(_)) => {
                write_json_line(&mut output, &error_line(&request.id, &error.to_string()))?;
            }
            Err(error) => {
                // The device does not come back, so the loop ends here. The
                // error line above is the only one this request gets.
                let message = error.to_string();
                write_json_line(&mut output, &error_line(&request.id, &message))?;
                return Err(Box::new(Reported(message)));
            }
        }
    }
}

/// Writes `value` and a newline, and flushes, so that a caller that waits for
/// its reply never waits on a buffer and a closed pipe fails at once. A
/// failure is a [`Reported`] error: there is no line to write about it.
fn write_json_line(output: &mut impl Write, value: &Value) -> Result<()> {
    let written = serde_json::to_writer(&mut *output, value)
        .map_err(io::Error::from)
        .and_then(|()| output.write_all(b"\n"))
        .and_then(|()| output.flush());
    written.map_err(|e| Reported(format!("cannot write to stdout: {e}")).into())
}

/// Reads one line into `buf` without its `\n`. A line of more than `limit`
/// bytes is read to its end and dropped, so that it never sits in memory whole.
fn read_line_capped(
    reader: &mut impl BufRead,
    buf: &mut Vec<u8>,
    limit: usize,
) -> io::Result<LineRead> {
    let mut too_long = false;
    let mut any = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            break;
        }
        any = true;
        let newline = available.iter().position(|&byte| byte == b'\n');
        let chunk = newline.map_or(available, |at| &available[..at]);
        if !too_long {
            if buf.len() + chunk.len() > limit {
                too_long = true;
                buf.clear();
            } else {
                buf.extend_from_slice(chunk);
            }
        }
        let used = chunk.len() + usize::from(newline.is_some());
        reader.consume(used);
        if newline.is_some() {
            break;
        }
    }
    Ok(if too_long {
        LineRead::TooLong
    } else if any {
        LineRead::Line
    } else {
        LineRead::Eof
    })
}

/// The request in line `number`. The error holds the id to echo (`null` when
/// the line has none that can be read) and the message.
fn parse_line(number: usize, line: &[u8]) -> std::result::Result<StdioRequest, (Value, String)> {
    let text = std::str::from_utf8(line)
        .map_err(|_| (Value::Null, format!("line {number} is not valid UTF-8")))?;
    let value: Value = serde_json::from_str(text).map_err(|e| {
        (
            Value::Null,
            format!("line {number} is not a JSON object: {e}"),
        )
    })?;
    let Value::Object(mut object) = value else {
        return Err((Value::Null, format!("line {number} is not a JSON object")));
    };
    let id = object.remove("id").unwrap_or(Value::Null);
    let texts = match object.remove("texts") {
        Some(Value::Array(items)) if !items.is_empty() => items,
        _ => return Err((id, "texts must be a non-empty array of strings".to_string())),
    };
    if texts.len() > MAX_INPUTS {
        let message = format!(
            "texts holds {} texts; at most {MAX_INPUTS} per request",
            texts.len()
        );
        return Err((id, message));
    }
    let mut strings = Vec::with_capacity(texts.len());
    for (index, item) in texts.into_iter().enumerate() {
        match item {
            Value::String(text) if text.is_empty() => {
                return Err((id, format!("texts[{index}] is empty")));
            }
            Value::String(text) => strings.push(text),
            _ => return Err((id, "texts must be a non-empty array of strings".to_string())),
        }
    }
    Ok(StdioRequest { id, texts: strings })
}

/// The reply to one request.
fn reply_line(id: &Value, out: &Embedded, seconds: f64) -> Value {
    serde_json::json!({
        "id": id,
        "vectors": out.vectors,
        "tokens": out.tokens,
        "truncated_indices": out.truncated_indices(),
        "seconds": seconds,
    })
}

/// The reply to a request that failed.
fn error_line(id: &Value, message: &str) -> Value {
    serde_json::json!({ "id": id, "error": message })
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

    /// What a fake embed gives: the vector of a text is its length in bytes and
    /// 0.5, its token count is the length plus two, and a text with "cut" in it
    /// counts as cut.
    fn fake_embed(texts: &[String]) -> std::result::Result<Embedded, EmbedError> {
        Ok(Embedded {
            vectors: texts.iter().map(|t| vec![t.len() as f32, 0.5]).collect(),
            tokens: texts.iter().map(|t| t.len() + 2).collect(),
            truncated: texts.iter().map(|t| t.contains("cut")).collect(),
        })
    }

    /// The lines `serve_lines` wrote for `input`, and how it ended.
    fn run_lines<F>(input: &[u8], embed: F) -> (Vec<Value>, Result<()>)
    where
        F: FnMut(&[String]) -> std::result::Result<Embedded, EmbedError>,
    {
        let mut output = Vec::new();
        let outcome = serve_lines(input, &mut output, embed);
        let lines = output
            .split(|&byte| byte == b'\n')
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_slice(line).unwrap_or(Value::Null))
            .collect();
        (lines, outcome)
    }

    #[test]
    fn every_id_is_echoed_as_sent_and_replies_keep_the_request_order() -> Result<()> {
        let input = concat!(
            "{\"id\": \"a\", \"texts\": [\"x\", \"yy cut\"]}\n",
            "{\"id\": 7, \"texts\": [\"zzz\"]}\n",
            "{\"id\": {\"k\": 1}, \"texts\": [\"w\"], \"other\": true}\n",
            "{\"texts\": [\"vv\"]}\n",
        );
        let (lines, outcome) = run_lines(input.as_bytes(), fake_embed);
        outcome?;
        let ids: Vec<&Value> = lines.iter().map(|l| &l["id"]).collect();
        assert_eq!(
            ids,
            [
                &serde_json::json!("a"),
                &serde_json::json!(7),
                &serde_json::json!({"k": 1}),
                &Value::Null
            ]
        );
        assert_eq!(
            lines[0]["vectors"],
            serde_json::json!([[1.0, 0.5], [6.0, 0.5]])
        );
        assert_eq!(lines[0]["tokens"], serde_json::json!([3, 8]));
        assert_eq!(lines[0]["truncated_indices"], serde_json::json!([1]));
        assert!(lines[0]["seconds"].as_f64().is_some());
        assert_eq!(lines[1]["vectors"], serde_json::json!([[3.0, 0.5]]));
        assert_eq!(lines[1]["truncated_indices"], serde_json::json!([]));
        assert_eq!(lines[3]["vectors"], serde_json::json!([[2.0, 0.5]]));
        Ok(())
    }

    #[test]
    fn a_bad_line_gets_an_error_line_and_the_next_line_is_answered() -> Result<()> {
        let input = concat!(
            "not json\n",
            "\n",
            "   \t\n",
            "[1, 2]\n",
            "{\"id\": 5, \"texts\": []}\n",
            "{\"id\": 6, \"texts\": [\"a\", 3]}\n",
            "{\"id\": 8, \"texts\": [\"a\", \"\"]}\n",
            "{\"id\": 9}\n",
            "{\"id\": \"ok\", \"texts\": [\"fine\"]}",
        );
        let (lines, outcome) = run_lines(input.as_bytes(), fake_embed);
        outcome?;
        // The two blank lines get no reply, and the last line has no newline.
        assert_eq!(lines.len(), 7);
        let message = |line: &Value| line["error"].as_str().unwrap_or("").to_string();
        assert_eq!(lines[0]["id"], Value::Null);
        assert!(message(&lines[0]).starts_with("line 1 is not a JSON object: "));
        assert_eq!(message(&lines[1]), "line 4 is not a JSON object");
        assert_eq!(lines[2]["id"], 5);
        assert_eq!(
            message(&lines[2]),
            "texts must be a non-empty array of strings"
        );
        assert_eq!(
            message(&lines[3]),
            "texts must be a non-empty array of strings"
        );
        assert_eq!(lines[4]["id"], 8);
        assert_eq!(message(&lines[4]), "texts[1] is empty");
        assert_eq!(lines[5]["id"], 9);
        assert!(lines[5].get("vectors").is_none());
        assert_eq!(lines[6]["id"], "ok");
        assert_eq!(lines[6]["vectors"], serde_json::json!([[4.0, 0.5]]));
        Ok(())
    }

    #[test]
    fn a_line_that_is_not_utf8_gets_its_number_and_more_than_2048_texts_are_refused() -> Result<()>
    {
        let mut input = b"{\"texts\": [\"\xff\"]}\n".to_vec();
        let many = vec!["a"; MAX_INPUTS + 1];
        input.extend(
            serde_json::json!({"id": 2, "texts": many})
                .to_string()
                .bytes(),
        );
        input.push(b'\n');
        let few = vec!["a"; MAX_INPUTS];
        input.extend(
            serde_json::json!({"id": 3, "texts": few})
                .to_string()
                .bytes(),
        );
        let (lines, outcome) = run_lines(&input, fake_embed);
        outcome?;
        assert_eq!(lines[0]["error"], "line 1 is not valid UTF-8");
        assert_eq!(lines[0]["id"], Value::Null);
        assert_eq!(
            lines[1]["error"],
            "texts holds 2049 texts; at most 2048 per request"
        );
        assert_eq!(
            lines[2]["vectors"].as_array().map(Vec::len),
            Some(MAX_INPUTS)
        );
        Ok(())
    }

    #[test]
    fn a_line_over_16_mib_gets_an_error_line_and_the_next_line_is_answered() -> Result<()> {
        let mut input = vec![b'x'; MAX_LINE_BYTES + 1];
        input.push(b'\n');
        input.extend_from_slice(b"{\"id\": 1, \"texts\": [\"after\"]}\n");
        let (lines, outcome) = run_lines(&input, fake_embed);
        outcome?;
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["id"], Value::Null);
        assert_eq!(lines[0]["error"], "line 1 is longer than 16 MiB");
        assert_eq!(lines[1]["id"], 1);
        assert_eq!(lines[1]["vectors"], serde_json::json!([[5.0, 0.5]]));
        Ok(())
    }

    #[test]
    fn a_line_is_read_up_to_its_newline_whatever_the_size_of_the_reads() -> Result<()> {
        // A reader that hands out two bytes at a time splits every line.
        let data: &[u8] = b"ab\ncde\n\nfg";
        let mut reader = io::BufReader::with_capacity(2, data);
        let mut buf = Vec::new();
        let mut got = Vec::new();
        loop {
            buf.clear();
            match read_line_capped(&mut reader, &mut buf, 3)? {
                LineRead::Eof => break,
                kind => got.push((kind, buf.clone())),
            }
        }
        assert_eq!(
            got,
            [
                (LineRead::Line, b"ab".to_vec()),
                (LineRead::Line, b"cde".to_vec()),
                (LineRead::Line, Vec::new()),
                (LineRead::Line, b"fg".to_vec()),
            ]
        );
        let mut reader = io::BufReader::with_capacity(2, &b"abcd\nxy"[..]);
        buf.clear();
        assert_eq!(
            read_line_capped(&mut reader, &mut buf, 3)?,
            LineRead::TooLong
        );
        buf.clear();
        assert_eq!(read_line_capped(&mut reader, &mut buf, 3)?, LineRead::Line);
        assert_eq!(buf, b"xy");
        Ok(())
    }

    #[test]
    fn a_device_error_gets_an_error_line_and_ends_the_loop_with_an_error() {
        let input = "{\"id\": 1, \"texts\": [\"a\"]}\n{\"id\": 2, \"texts\": [\"b\"]}\n";
        let (lines, outcome) = run_lines(input.as_bytes(), |_| {
            Err(EmbedError::Device(
                ferrotensor_graph::EncodeError::Internal("gpu gone".into()),
            ))
        });
        assert_eq!(lines.len(), 1, "the second request is not read");
        assert_eq!(lines[0]["id"], 1);
        assert!(lines[0]["error"]
            .as_str()
            .is_some_and(|m| m.contains("gpu gone")));
        let error = outcome.err();
        assert!(
            error.as_ref().is_some_and(|e| !e.is::<crate::Unmet>()),
            "a device error is not an exit-2 error: {error:?}"
        );
        // The request has its one error line; `main` must not add a second.
        assert!(
            error.as_ref().is_some_and(|e| e.is::<Reported>()),
            "the error is marked as reported: {error:?}"
        );
    }

    /// A stdout that the reader has closed.
    struct ClosedPipe;

    impl Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }
    }

    #[test]
    fn a_closed_stdout_ends_the_loop_with_a_reported_error_after_one_request() {
        let input = "{\"id\": 1, \"texts\": [\"a\"]}\n{\"id\": 2, \"texts\": [\"b\"]}\n";
        let mut calls = 0_usize;
        let outcome = serve_lines(input.as_bytes(), ClosedPipe, |texts| {
            calls += 1;
            fake_embed(texts)
        });
        assert_eq!(calls, 1, "the second request is not run");
        let error = outcome.err();
        assert!(
            error.as_ref().is_some_and(|e| e.is::<Reported>()),
            "a failed write is a reported error: {error:?}"
        );
        assert!(
            error
                .as_ref()
                .is_some_and(|e| e.to_string().contains("cannot write to stdout")),
            "{error:?}"
        );
        // The same when the line that fails is the error line of a device error.
        let outcome = serve_lines(input.as_bytes(), ClosedPipe, |_| {
            Err(EmbedError::Device(
                ferrotensor_graph::EncodeError::Internal("gpu gone".into()),
            ))
        });
        let error = outcome.err();
        assert!(
            error
                .as_ref()
                .is_some_and(|e| e.is::<Reported>() && e.to_string().contains("stdout")),
            "{error:?}"
        );
    }

    #[test]
    fn a_reported_error_exits_with_1_not_2() {
        assert_eq!(
            crate::Exit::for_error(&Reported("gpu gone".to_string())),
            crate::Exit::RuntimeError
        );
    }

    #[test]
    fn an_input_error_from_the_engine_is_an_error_line_and_the_loop_goes_on() -> Result<()> {
        let input = "{\"id\": 1, \"texts\": [\"bad\"]}\n{\"id\": 2, \"texts\": [\"good\"]}\n";
        let (lines, outcome) = run_lines(input.as_bytes(), |texts| {
            if texts[0] == "bad" {
                Err(EmbedError::Input("a text of 9 tokens does not fit".into()))
            } else {
                fake_embed(texts)
            }
        });
        outcome?;
        assert_eq!(lines[0]["error"], "a text of 9 tokens does not fit");
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[1]["vectors"], serde_json::json!([[4.0, 0.5]]));
        // No input, and a closed input after a reply, end with success.
        let (lines, outcome) = run_lines(b"", fake_embed);
        outcome?;
        assert!(lines.is_empty());
        Ok(())
    }
}
