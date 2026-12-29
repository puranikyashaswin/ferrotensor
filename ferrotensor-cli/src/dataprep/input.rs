//! The raw files of `ferrotensor data`: which files a path stands for, what kind of rows they
//! hold, and each row in its training form or the reason it cannot be used.

use super::csv::{Columns, CsvReader};
use crate::{unmet, Result};
use ferrotensor_trainer::data::skip_byte_order_mark;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// Lines per chunk that one thread works on; a chunk also ends after [`CHUNK_BYTES`].
const CHUNK_LINES: usize = 1024;
const CHUNK_BYTES: usize = 8 << 20;

/// What one run reads and writes: prompt and response rows, or plain documents.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `{prompt, response[, system]}` rows, as `finetune` reads them.
    Rows,
    /// Plain text documents, as `pretrain` and `train --task pretrain` read them.
    Documents,
}

/// How a file holds its rows.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    /// One JSON object a line.
    Jsonl,
    /// One JSON array of objects.
    JsonArray,
    /// An RFC 4180 CSV file with a supervised-row header.
    Csv,
    /// One document a line.
    Text,
}

/// One input file.
#[derive(Debug)]
pub(crate) struct InputFile {
    pub(crate) path: PathBuf,
    pub(crate) format: Format,
}

/// Why a row cannot be used. The names are the keys of `invalid_reasons` in the report.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Invalid {
    NotUtf8,
    NotJson,
    NotAnObject,
    UnknownShape,
    MissingField,
    NotText,
    Empty,
    BadConversation,
    LongConversation,
    OtherKind,
    BrokenText,
    WrongColumns,
}

impl Invalid {
    /// Every reason, in the order the report lists them.
    pub(crate) const ALL: [Self; 12] = [
        Self::NotUtf8,
        Self::NotJson,
        Self::NotAnObject,
        Self::UnknownShape,
        Self::MissingField,
        Self::NotText,
        Self::Empty,
        Self::BadConversation,
        Self::LongConversation,
        Self::OtherKind,
        Self::BrokenText,
        Self::WrongColumns,
    ];

    /// The reason's name in the report and in `dropped.jsonl`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::NotUtf8 => "not_utf8",
            Self::NotJson => "not_json",
            Self::NotAnObject => "not_an_object",
            Self::UnknownShape => "unknown_shape",
            Self::MissingField => "missing_field",
            Self::NotText => "not_text",
            Self::Empty => "empty",
            Self::BadConversation => "bad_conversation",
            Self::LongConversation => "long_conversation",
            Self::OtherKind => "other_kind",
            Self::BrokenText => "broken_text",
            Self::WrongColumns => "wrong_columns",
        }
    }
}

/// A row in the form it is written in.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Record {
    /// A prompt and its response.
    Exchange {
        prompt: String,
        response: String,
        system: Option<String>,
    },
    /// A plain document.
    Document(String),
}

#[derive(serde::Serialize)]
struct ExchangeLine<'a> {
    prompt: &'a str,
    response: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<&'a str>,
}

impl Record {
    fn kind(&self) -> Kind {
        match self {
            Self::Exchange { .. } => Kind::Rows,
            Self::Document(_) => Kind::Documents,
        }
    }

    /// Number of characters used by `--min-chars` and `--max-chars`: prompt, one separator line
    /// break, and response together for an exchange, or the document itself.
    pub(crate) fn char_count(&self) -> usize {
        match self {
            Self::Exchange {
                prompt, response, ..
            } => prompt.chars().count() + 1 + response.chars().count(),
            Self::Document(text) => text.chars().count(),
        }
    }

    /// Appends the row as one line of the output file.
    ///
    /// # Errors
    ///
    /// If the row cannot be written as JSON.
    pub(crate) fn write_line(&self, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Exchange {
                prompt,
                response,
                system,
            } => {
                let line = ExchangeLine {
                    prompt,
                    response,
                    system: system.as_deref(),
                };
                serde_json::to_writer(&mut *out, &line)?;
            }
            Self::Document(text) => out.extend_from_slice(text.as_bytes()),
        }
        out.push(b'\n');
        Ok(())
    }
}

/// The format a file name stands for, or why it is not read.
fn format_of(path: &Path) -> std::result::Result<Format, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("jsonl") => Ok(Format::Jsonl),
        Some("json") => Ok(Format::JsonArray),
        Some("csv") => Ok(Format::Csv),
        Some("txt") => Ok(Format::Text),
        _ => Err("not .jsonl, .json, .csv or .txt".to_string()),
    }
}

/// The files of a run.
pub(crate) struct Listing {
    /// The files that are read, in order.
    pub(crate) files: Vec<InputFile>,
    /// Files in a folder that are not read, with the reason.
    pub(crate) skipped: Vec<(PathBuf, String)>,
}

/// Whether `path` holds nothing but optional UTF-8 BOM and ASCII whitespace.
fn is_blank_file(path: &Path) -> Result<bool> {
    let mut reader = open(path)?;
    loop {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(true);
        }
        if !buf.trim_ascii().is_empty() {
            return Ok(false);
        }
        let n = buf.len();
        reader.consume(n);
    }
}

/// The files that `paths` stand for, in order: a file as given, a folder with every file in
/// it and its subfolders, sorted by path. Files or folders that are not read (unsupported
/// extensions, hidden entries, already-visited symlinked folders, or blank `.json` files) are
/// returned apart, with the reason.
///
/// # Errors
///
/// An unmet request for a path that does not exist, a file given by name that is not read,
/// and a folder that cannot be listed.
pub(crate) fn list_files(paths: &[PathBuf]) -> Result<Listing> {
    let mut files = Vec::new();
    let mut skipped = Vec::new();
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    for path in paths {
        if path.is_dir() {
            let canon = std::fs::canonicalize(path)
                .map_err(|e| unmet(format!("cannot open {}: {e}", path.display())))?;
            if !visited_dirs.insert(canon) {
                skipped.push((path.clone(), "directory already visited".to_string()));
                continue;
            }
            let mut found = Vec::new();
            walk(path, &mut visited_dirs, &mut found, &mut skipped)?;
            found.sort();
            for file in found {
                match format_of(&file) {
                    Ok(Format::JsonArray) if is_blank_file(&file)? => {
                        skipped.push((file, "empty .json file".to_string()));
                    }
                    Ok(format) => files.push(InputFile { path: file, format }),
                    Err(why) => skipped.push((file, why)),
                }
            }
        } else if path.is_file() {
            let format =
                format_of(path).map_err(|why| unmet(format!("{}: {why}", path.display())))?;
            if format == Format::JsonArray && is_blank_file(path)? {
                skipped.push((path.clone(), "empty .json file".to_string()));
            } else {
                files.push(InputFile {
                    path: path.clone(),
                    format,
                });
            }
        } else {
            return Err(unmet(format!("{} does not exist", path.display())));
        }
    }
    skipped.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Listing { files, skipped })
}

fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|n| n.as_encoded_bytes().starts_with(b"."))
}

fn walk(
    dir: &Path,
    visited_dirs: &mut HashSet<PathBuf>,
    found: &mut Vec<PathBuf>,
    skipped: &mut Vec<(PathBuf, String)>,
) -> Result<()> {
    let entries =
        std::fs::read_dir(dir).map_err(|e| unmet(format!("cannot list {}: {e}", dir.display())))?;
    let mut paths = Vec::new();
    for entry in entries {
        paths.push(entry?.path());
    }
    paths.sort();
    for path in paths {
        // Hidden files and directories (editor backups, `.DS_Store`, `.git`) are skipped by name.
        if is_hidden(&path) {
            let reason = if path.is_dir() {
                "hidden directory"
            } else {
                "hidden file"
            };
            skipped.push((path, reason.to_string()));
            continue;
        }
        if path.is_dir() {
            let canon = std::fs::canonicalize(&path)
                .map_err(|e| unmet(format!("cannot list {}: {e}", path.display())))?;
            if !visited_dirs.insert(canon) {
                skipped.push((path, "directory already visited".to_string()));
                continue;
            }
            walk(&path, visited_dirs, found, skipped)?;
        } else if path.is_file() {
            found.push(path);
        }
    }
    Ok(())
}

/// The fields of a row that `ferrotensor data` reads; any other field is ignored.
#[derive(Deserialize)]
struct RawRow {
    prompt: Option<Value>,
    response: Option<Value>,
    system: Option<Value>,
    instruction: Option<Value>,
    input: Option<Value>,
    output: Option<Value>,
    messages: Option<Value>,
    text: Option<Value>,
}

impl RawRow {
    fn kind(&self) -> Option<Kind> {
        if self.messages.is_some()
            || self.prompt.is_some()
            || self.response.is_some()
            || self.instruction.is_some()
            || self.output.is_some()
        {
            Some(Kind::Rows)
        } else if self.text.is_some() {
            Some(Kind::Documents)
        } else {
            None
        }
    }
}

fn string(value: Option<Value>) -> std::result::Result<Option<String>, Invalid> {
    match value {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(Invalid::NotText),
    }
}

fn required(value: Option<Value>) -> std::result::Result<String, Invalid> {
    string(value)?.ok_or(Invalid::MissingField)
}

/// One user and one assistant message, with an optional system message first.
fn exchange_of_messages(messages: Value) -> std::result::Result<Record, Invalid> {
    let Value::Array(messages) = messages else {
        return Err(Invalid::BadConversation);
    };
    let mut turns = Vec::with_capacity(messages.len());
    for message in messages {
        let Value::Object(mut fields) = message else {
            return Err(Invalid::BadConversation);
        };
        let role = match fields.remove("role") {
            Some(Value::String(role)) => role,
            _ => return Err(Invalid::BadConversation),
        };
        let content = match fields.remove("content") {
            Some(Value::String(content)) => content,
            _ => return Err(Invalid::BadConversation),
        };
        turns.push((role, content));
    }
    let system = match turns.first() {
        Some((role, _)) if role == "system" => Some(turns.remove(0).1),
        _ => None,
    };
    let roles_ok = turns
        .iter()
        .enumerate()
        .all(|(i, (role, _))| role == if i % 2 == 0 { "user" } else { "assistant" });
    if !roles_ok || turns.len() < 2 || turns.len() % 2 != 0 {
        return Err(Invalid::BadConversation);
    }
    if turns.len() > 2 {
        return Err(Invalid::LongConversation);
    }
    let mut turns = turns.into_iter().map(|(_, content)| content);
    match (turns.next(), turns.next()) {
        (Some(prompt), Some(response)) => Ok(Record::Exchange {
            prompt,
            response,
            system,
        }),
        _ => Err(Invalid::BadConversation),
    }
}

/// Builds the prompt from `instruction` and optional `input`. A blank instruction is returned as
/// is so `checked` rejects it as `empty` in `.json`, `.jsonl` and `.csv` alike.
pub(crate) fn join_instruction(instruction: String, input: Option<String>) -> String {
    if instruction.trim().is_empty() {
        return instruction;
    }
    match input {
        Some(extra) if !extra.trim().is_empty() => format!("{instruction}\n\n{extra}"),
        _ => instruction,
    }
}

impl TryFrom<RawRow> for Record {
    type Error = Invalid;

    // One shape per row, the first that fits: messages, prompt and response, instruction and
    // output, text.
    fn try_from(row: RawRow) -> std::result::Result<Self, Invalid> {
        if let Some(messages) = row.messages {
            return exchange_of_messages(messages);
        }
        let system = string(row.system)?;
        if row.prompt.is_some() || row.response.is_some() {
            return Ok(Self::Exchange {
                prompt: required(row.prompt)?,
                response: required(row.response)?,
                system,
            });
        }
        if row.instruction.is_some() || row.output.is_some() {
            let instruction = required(row.instruction)?;
            let response = required(row.output)?;
            let prompt = join_instruction(instruction, string(row.input)?);
            return Ok(Self::Exchange {
                prompt,
                response,
                system,
            });
        }
        match row.text {
            Some(text) => Ok(Self::Document(required(Some(text))?)),
            None => Err(Invalid::UnknownShape),
        }
    }
}

/// Text that came through a wrong decoding (U+FFFD) or holds control characters other than
/// tab, line feed, carriage return and form feed.
fn is_broken(text: &str) -> bool {
    text.chars()
        .any(|c| c == '\u{FFFD}' || (c.is_control() && !matches!(c, '\t' | '\n' | '\r' | '\x0c')))
}

pub(crate) fn checked(record: Record, kind: Kind) -> std::result::Result<Record, Invalid> {
    if record.kind() != kind {
        return Err(Invalid::OtherKind);
    }
    let fields: Vec<&str> = match &record {
        Record::Exchange {
            prompt,
            response,
            system,
        } => {
            if prompt.trim().is_empty() || response.trim().is_empty() {
                return Err(Invalid::Empty);
            }
            [
                Some(prompt.as_str()),
                Some(response.as_str()),
                system.as_deref(),
            ]
            .into_iter()
            .flatten()
            .collect()
        }
        Record::Document(text) => {
            if text.trim().is_empty() {
                return Err(Invalid::Empty);
            }
            vec![text.as_str()]
        }
    };
    if fields.iter().any(|f| is_broken(f)) {
        return Err(Invalid::BrokenText);
    }
    Ok(record)
}

/// The row of one JSON value.
pub(crate) fn parse_value(value: Value, kind: Kind) -> std::result::Result<Record, Invalid> {
    if !value.is_object() {
        return Err(Invalid::NotAnObject);
    }
    let raw = serde_json::from_value::<RawRow>(value).map_err(|_| Invalid::NotJson)?;
    checked(Record::try_from(raw)?, kind)
}

/// The row of one line of a `.jsonl` or `.txt` file, without its line end.
pub(crate) fn parse_line(
    line: &[u8],
    format: Format,
    kind: Kind,
) -> std::result::Result<Record, Invalid> {
    let text = std::str::from_utf8(line).map_err(|_| Invalid::NotUtf8)?;
    if format == Format::Text {
        return checked(Record::Document(text.to_string()), kind);
    }
    if !text.trim_start().starts_with('{') {
        return Err(
            if serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok() {
                Invalid::NotAnObject
            } else {
                Invalid::NotJson
            },
        );
    }
    let raw = serde_json::from_str::<RawRow>(text).map_err(|_| Invalid::NotJson)?;
    checked(Record::try_from(raw)?, kind)
}

/// A line without its `\n` or `\r\n`; `None` for a blank one, which is not a row.
pub(crate) fn row_line(line: &[u8]) -> Option<&[u8]> {
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    (!line.trim_ascii().is_empty()).then_some(line)
}

/// A piece of one file that one thread works on.
pub(crate) enum Chunk {
    /// Whole lines of a `.jsonl` or `.txt` file; `first_line` is the number of the first.
    Lines { first_line: u64, data: Vec<u8> },
    /// Elements of a `.json` array; `first_item` is the number of the first.
    Items { first_item: u64, items: Vec<Value> },
    /// Records of a `.csv` file, each with its starting 1-based line number.
    Csv {
        columns: Columns,
        blank_lines: usize,
        records: Vec<(u64, Vec<String>)>,
    },
}

fn open(path: &Path) -> Result<BufReader<File>> {
    let file =
        File::open(path).map_err(|e| unmet(format!("cannot open {}: {e}", path.display())))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    skip_byte_order_mark(&mut reader)?;
    Ok(reader)
}

fn read_array(path: &Path) -> Result<Vec<Value>> {
    let mut text = Vec::new();
    open(path)?.read_to_end(&mut text)?;
    if text.trim_ascii().is_empty() {
        return Ok(Vec::new());
    }
    serde_json::from_slice::<Vec<Value>>(&text)
        .map_err(|e| unmet(format!("{}: not a JSON array: {e}", path.display())))
}

/// Calls `send` with the chunks of `file` in order. The chunks are the same on every read of
/// an unchanged file, which lets a second pass find the rows of the first.
///
/// # Errors
///
/// If the file cannot be read, a `.json` file is not one array, or `send` fails.
pub(crate) fn chunks(file: &InputFile, mut send: impl FnMut(Chunk) -> Result<()>) -> Result<()> {
    if file.format == Format::JsonArray {
        let mut items = read_array(&file.path)?.into_iter().peekable();
        let mut first_item = 1;
        while items.peek().is_some() {
            let part: Vec<Value> = items.by_ref().take(CHUNK_LINES).collect();
            let next = first_item + part.len() as u64;
            send(Chunk::Items {
                first_item,
                items: part,
            })?;
            first_item = next;
        }
        return Ok(());
    }
    if file.format == Format::Csv {
        let (columns, mut blank_lines, mut reader) = CsvReader::open(&file.path)?;
        loop {
            let mut records = Vec::new();
            let mut bytes = 0;
            while records.len() < CHUNK_LINES && bytes < CHUNK_BYTES {
                let Some((line, fields)) = reader.next_record(&mut blank_lines)? else {
                    break;
                };
                bytes += fields.iter().map(String::len).sum::<usize>() + fields.len();
                records.push((line, fields));
            }
            if records.is_empty() && blank_lines == 0 {
                return Ok(());
            }
            let blanks = std::mem::take(&mut blank_lines);
            let done = records.is_empty();
            send(Chunk::Csv {
                columns,
                blank_lines: blanks,
                records,
            })?;
            if done {
                return Ok(());
            }
        }
    }
    let mut reader = open(&file.path)?;
    let mut first_line = 1;
    loop {
        let mut data = Vec::new();
        let mut lines = 0;
        while lines < CHUNK_LINES && data.len() < CHUNK_BYTES {
            if reader.read_until(b'\n', &mut data)? == 0 {
                break;
            }
            lines += 1;
        }
        if lines == 0 {
            return Ok(());
        }
        send(Chunk::Lines { first_line, data })?;
        first_line += lines as u64;
    }
}

/// The kind of the first row of `file` that has a known shape, if any.
///
/// # Errors
///
/// If the file cannot be read or a `.json` file is not one array.
pub(crate) fn first_kind(file: &InputFile) -> Result<Option<Kind>> {
    match file.format {
        Format::Text => Ok(Some(Kind::Documents)),
        Format::Csv => {
            let _ = CsvReader::open(&file.path)?;
            Ok(Some(Kind::Rows))
        }
        Format::JsonArray => Ok(read_array(&file.path)?.into_iter().find_map(|item| {
            serde_json::from_value::<RawRow>(item)
                .ok()
                .and_then(|r| r.kind())
        })),
        Format::Jsonl => {
            let mut reader = open(&file.path)?;
            let mut line = Vec::new();
            loop {
                line.clear();
                if reader.read_until(b'\n', &mut line)? == 0 {
                    return Ok(None);
                }
                if let Some(kind) = row_line(&line)
                    .and_then(|l| serde_json::from_slice::<RawRow>(l).ok())
                    .and_then(|r| r.kind())
                {
                    return Ok(Some(kind));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(line: &str) -> std::result::Result<Record, Invalid> {
        parse_line(line.as_bytes(), Format::Jsonl, Kind::Rows)
    }

    fn exchange(prompt: &str, response: &str, system: Option<&str>) -> Record {
        Record::Exchange {
            prompt: prompt.into(),
            response: response.into(),
            system: system.map(Into::into),
        }
    }

    #[test]
    fn every_row_shape_becomes_a_prompt_and_a_response() {
        assert_eq!(
            rows(r#"{"prompt": "p", "response": "r", "system": "s", "id": 3}"#),
            Ok(exchange("p", "r", Some("s")))
        );
        assert_eq!(
            rows(r#"{"instruction": "i", "input": "x", "output": "o"}"#),
            Ok(exchange("i\n\nx", "o", None))
        );
        assert_eq!(
            rows(r#"{"instruction": "i", "input": " ", "output": "o"}"#),
            Ok(exchange("i", "o", None))
        );
        assert_eq!(
            rows(
                r#"{"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}"#
            ),
            Ok(exchange("u", "a", Some("s")))
        );
    }

    #[test]
    fn each_bad_row_has_its_reason() {
        let long = r#"{"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}"#;
        assert_eq!(rows(long), Err(Invalid::LongConversation));
        let reversed = r#"{"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "u"}]}"#;
        assert_eq!(rows(reversed), Err(Invalid::BadConversation));
        assert_eq!(rows(r#"{"prompt": "p""#), Err(Invalid::NotJson));
        assert_eq!(rows("[1, 2]"), Err(Invalid::NotAnObject));
        assert_eq!(rows(r#"{"question": "q"}"#), Err(Invalid::UnknownShape));
        assert_eq!(rows(r#"{"prompt": "p"}"#), Err(Invalid::MissingField));
        assert_eq!(
            rows(r#"{"prompt": "p", "response": 4}"#),
            Err(Invalid::NotText)
        );
        assert_eq!(
            rows(r#"{"prompt": "p", "response": " "}"#),
            Err(Invalid::Empty)
        );
        assert_eq!(rows(r#"{"text": "t"}"#), Err(Invalid::OtherKind));
        assert_eq!(
            rows(r#"{"prompt": "p", "response": "caf\ufffd"}"#),
            Err(Invalid::BrokenText)
        );
        assert_eq!(
            rows("{\"prompt\": \"p\", \"response\": \"a\\u0093b\"}"),
            Err(Invalid::BrokenText)
        );
        assert_eq!(
            rows(r#"{"instruction": "", "input": "only input", "output": "o"}"#),
            Err(Invalid::Empty)
        );
        assert_eq!(
            rows("{\"prompt\": \"p\", \"response\": \"page 1\\fpage 2\"}"),
            Ok(exchange("p", "page 1\x0cpage 2", None))
        );
        assert_eq!(
            parse_line(b"caf\xe9", Format::Text, Kind::Documents),
            Err(Invalid::NotUtf8)
        );
    }

    #[test]
    fn blank_lines_are_not_rows() {
        assert_eq!(row_line(b" \r\n"), None);
        assert_eq!(row_line(b"a\r\n"), Some(&b"a"[..]));
        assert_eq!(row_line(b"a"), Some(&b"a"[..]));
    }
}
