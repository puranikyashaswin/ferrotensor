//! Reads supervised rows from a CSV file as RFC 4180 describes it: fields
//! between commas, a field in double quotes when it holds a comma, a quote
//! (doubled) or a line break, and lines that end with LF or CRLF. The first
//! line names the columns.
//!
//! Nothing is guessed: a file with other columns, another separator or a row
//! that does not fit is refused with its line, because a row that is read
//! wrong would be trained on in silence.

use crate::{unmet, Result};
use ferrotensor_loader::Tokenizer;
use ferrotensor_trainer::{SftRow, TextDataset};
use std::path::Path;

/// What the first line may name, for messages.
const COLUMNS: &str = "`prompt`, `response` and an optional `system`, or `instruction`, an \
                       optional `input` and `output`";

/// The examples of the CSV file at `path`, encoded as those of a JSONL file,
/// with one run-wide chat template decision.
///
/// # Errors
///
/// As [`read`], and when the tokenizer fails on a row.
pub(crate) fn load_with_format(
    path: &Path,
    tokenizer: &Tokenizer,
    chat: bool,
    allow_shipped: bool,
    seq_len: usize,
) -> Result<(TextDataset, bool, Option<String>)> {
    let rows = read(path)?;
    TextDataset::from_sft_rows_with_format(&rows, "line", tokenizer, chat, allow_shipped, seq_len)
        .map_err(|e| format!("{}: {e}", path.display()).into())
}

/// The rows of the CSV file at `path`, each with the line it starts on.
///
/// # Errors
///
/// Exit code 2 when the file is not UTF-8 text or not valid CSV, has other
/// columns than those of an [`SftRow`], or has a row with an empty prompt or
/// response; the message names the line. A runtime error when it cannot be
/// read.
pub(crate) fn read(path: &Path) -> Result<Vec<(usize, SftRow)>> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    parse(&bytes).map_err(|e| unmet(format!("{}: {e}", path.display())))
}

/// Which field of a record is what.
enum Columns {
    Prompt {
        prompt: usize,
        response: usize,
        system: Option<usize>,
    },
    Instruction {
        instruction: usize,
        input: Option<usize>,
        output: usize,
    },
}

impl Columns {
    fn from_header(names: &[String]) -> std::result::Result<Self, String> {
        let at = |name: &str| names.iter().position(|column| column.trim() == name);
        let refuse = || {
            let found: Vec<String> = names.iter().map(|n| format!("`{}`", n.trim())).collect();
            let hint = if names.len() == 1 && names[0].contains([';', '\t']) {
                "separate the columns with commas"
            } else {
                "rename or remove columns in the first line"
            };
            Err(format!(
                "the columns are {}, and {COLUMNS} are needed; {hint}",
                found.join(", ")
            ))
        };
        let (columns, known) = match (
            at("prompt"),
            at("response"),
            at("instruction"),
            at("output"),
        ) {
            (Some(prompt), Some(response), None, None) => {
                let system = at("system");
                let known = 2 + usize::from(system.is_some());
                (
                    Self::Prompt {
                        prompt,
                        response,
                        system,
                    },
                    known,
                )
            }
            (None, None, Some(instruction), Some(output)) => {
                let input = at("input");
                let known = 2 + usize::from(input.is_some());
                (
                    Self::Instruction {
                        instruction,
                        input,
                        output,
                    },
                    known,
                )
            }
            _ => return refuse(),
        };
        // A column that is not used, or one named twice, would be left out in
        // silence.
        if known == names.len() {
            Ok(columns)
        } else {
            refuse()
        }
    }

    /// Makes a row of a record that has as many fields as the header.
    fn row(&self, fields: &mut [String]) -> std::result::Result<SftRow, String> {
        let mut take = |at: usize| std::mem::take(&mut fields[at]);
        let filled = |text: String, name: &str| {
            if text.trim().is_empty() {
                Err(format!("the {name} is empty"))
            } else {
                Ok(text)
            }
        };
        match *self {
            Self::Prompt {
                prompt,
                response,
                system,
            } => Ok(SftRow {
                prompt: filled(take(prompt), "prompt")?,
                response: filled(take(response), "response")?,
                system: system.map(&mut take).filter(|text| !text.trim().is_empty()),
            }),
            Self::Instruction {
                instruction,
                input,
                output,
            } => {
                let instruction = filled(take(instruction), "instruction")?;
                let output = filled(take(output), "output")?;
                let input = input.map(&mut take);
                Ok(SftRow::from_instruction(
                    instruction,
                    input.as_deref(),
                    output,
                ))
            }
        }
    }
}

fn parse(bytes: &[u8]) -> std::result::Result<Vec<(usize, SftRow)>, String> {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let text = std::str::from_utf8(bytes).map_err(|e| {
        let line = 1 + bytes[..e.valid_up_to()]
            .iter()
            .filter(|&&b| b == b'\n')
            .count();
        format!("line {line}: not UTF-8 text; save the file as UTF-8")
    })?;
    let mut records = Records {
        rest: text,
        line: 1,
    };
    let Some((_, header)) = records.next_record()? else {
        return Err(format!(
            "the file is empty; its first line has to name {COLUMNS}"
        ));
    };
    let columns = Columns::from_header(&header).map_err(|e| format!("line 1: {e}"))?;
    let mut rows = Vec::new();
    while let Some((line, mut fields)) = records.next_record()? {
        if fields.len() != header.len() {
            return Err(format!(
                "line {line}: {} fields, and the first line names {} columns; put a field that \
                 holds a comma or a line break in double quotes",
                fields.len(),
                header.len()
            ));
        }
        let row = columns
            .row(&mut fields)
            .map_err(|e| format!("line {line}: {e}"))?;
        rows.push((line, row));
    }
    Ok(rows)
}

/// The records of a CSV text, one after the other.
struct Records<'a> {
    rest: &'a str,
    /// The line `rest` starts on, from 1.
    line: usize,
}

/// What came after a field.
enum End {
    Field,
    Record,
}

impl Records<'_> {
    /// The next record with the line it starts on; `None` at the end. Empty
    /// lines are passed over.
    fn next_record(&mut self) -> std::result::Result<Option<(usize, Vec<String>)>, String> {
        while let Some(rest) = self
            .rest
            .strip_prefix("\r\n")
            .or_else(|| self.rest.strip_prefix('\n'))
        {
            self.rest = rest;
            self.line += 1;
        }
        if self.rest.is_empty() {
            return Ok(None);
        }
        let start = self.line;
        let mut fields = Vec::new();
        loop {
            let (field, end) = match self.rest.strip_prefix('"') {
                Some(rest) => {
                    self.rest = rest;
                    self.quoted()?
                }
                None => self.unquoted()?,
            };
            fields.push(field);
            if matches!(end, End::Record) {
                return Ok(Some((start, fields)));
            }
        }
    }

    /// The rest of a field whose opening quote is taken.
    fn quoted(&mut self) -> std::result::Result<(String, End), String> {
        let opened = self.line;
        let mut field = String::new();
        loop {
            let Some((before, after)) = self.rest.split_once('"') else {
                return Err(format!(
                    "line {opened}: a double quote opens a field here and nothing closes it"
                ));
            };
            field.push_str(before);
            self.line += before.matches('\n').count();
            self.rest = after;
            if let Some(rest) = after.strip_prefix('"') {
                field.push('"');
                self.rest = rest;
                continue;
            }
            return match self.end_of_field() {
                Some(end) => Ok((field, end)),
                None => Err(format!(
                    "line {}: text after the double quote that closes a field; a quote inside a \
                     field is written twice",
                    self.line
                )),
            };
        }
    }

    /// A field without quotes, up to the comma or the end of the line.
    fn unquoted(&mut self) -> std::result::Result<(String, End), String> {
        let len = self.rest.find([',', '\n']).unwrap_or(self.rest.len());
        let field = &self.rest[..len];
        let field = match self.rest[len..].starts_with('\n') {
            true => field.strip_suffix('\r').unwrap_or(field),
            false => field,
        };
        if field.contains('"') {
            return Err(format!(
                "line {}: a double quote inside a field that does not start with one; put the \
                 whole field in double quotes and write the quote inside it twice",
                self.line
            ));
        }
        let field = field.to_string();
        self.rest = &self.rest[field.len()..];
        // What `field` stops at is one of these.
        Ok((field, self.end_of_field().unwrap_or(End::Record)))
    }

    /// Takes the comma or line end that `rest` starts with; `None` when it
    /// starts with something else.
    fn end_of_field(&mut self) -> Option<End> {
        if self.rest.is_empty() {
            return Some(End::Record);
        }
        if let Some(rest) = self.rest.strip_prefix(',') {
            self.rest = rest;
            return Some(End::Field);
        }
        let rest = self
            .rest
            .strip_prefix("\r\n")
            .or_else(|| self.rest.strip_prefix('\n'))?;
        self.rest = rest;
        self.line += 1;
        Some(End::Record)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn row(line: usize, prompt: &str, response: &str, system: Option<&str>) -> (usize, SftRow) {
        (
            line,
            SftRow {
                prompt: prompt.to_string(),
                response: response.to_string(),
                system: system.map(str::to_string),
            },
        )
    }

    fn error(text: &str) -> String {
        parse(text.as_bytes()).expect_err("a refusal")
    }

    /// Text that Python 3.12's `csv.writer` wrote for these rows, in its
    /// default form (CRLF, quotes where they are needed), after a byte order
    /// mark.
    #[test]
    fn quotes_commas_line_breaks_crlf_and_a_byte_order_mark() {
        let text = "\u{feff}prompt,response,system\r\n\
                    \"a, b\",\"He said \"\"no\"\".\",\r\n\
                    \"two\nlines\",\"x\r\ny\",Be brief\r\n\
                    \"\"\"\",é,\"\"\"q\"\"\"\r\n";
        assert_eq!(
            parse(text.as_bytes()).expect("rows"),
            [
                row(2, "a, b", "He said \"no\".", None),
                row(3, "two\nlines", "x\r\ny", Some("Be brief")),
                row(6, "\"", "é", Some("\"q\"")),
            ]
        );
    }

    #[test]
    fn lf_no_last_line_end_any_column_order_and_empty_lines() {
        let expected = [row(2, "p", "r", None), row(4, "q", "s", None)];
        for text in [
            "response,prompt\nr,p\n\ns,q",
            "response,prompt\nr,p\n\ns,q\n\n\n",
            "response,prompt\r\nr,p\r\n\r\ns,q\r\n",
            "\"response\", prompt\n\"r\",p\n\n\"s\",\"q\"",
        ] {
            assert_eq!(parse(text.as_bytes()).expect("rows"), expected, "{text:?}");
        }
        assert_eq!(parse(b"prompt,response\n").expect("no rows"), []);
    }

    #[test]
    fn instruction_columns_join_the_input_after_an_empty_line() {
        assert_eq!(
            parse(b"instruction,input,output\nAdd,1 2,3\nSay hi,,hi\n").expect("rows"),
            [
                row(2, "Add\n\n1 2", "3", None),
                row(3, "Say hi", "hi", None)
            ]
        );
        assert_eq!(
            parse(b"output,instruction\n3,Add\n").expect("rows"),
            [row(2, "Add", "3", None)]
        );
    }

    #[test]
    fn other_columns_are_refused_with_what_was_found() {
        for (header, found) in [
            ("question,answer", "`question`, `answer`"),
            ("prompt,output", "`prompt`, `output`"),
            ("prompt,response,topic", "`prompt`, `response`, `topic`"),
            ("prompt,response,prompt", "`prompt`, `response`, `prompt`"),
            ("prompt,response,input", "`prompt`, `response`, `input`"),
            ("Prompt,Response", "`Prompt`, `Response`"),
            ("prompt", "`prompt`"),
        ] {
            let error = error(&format!("{header}\na,b\n"));
            let start = format!("line 1: the columns are {found}, and `prompt`, `response` and");
            assert!(error.starts_with(&start), "{error}");
        }
        assert!(error("prompt;response\na;b\n").ends_with("separate the columns with commas"));
        assert!(error("").starts_with("the file is empty"));
    }

    #[test]
    fn a_bad_row_names_its_line() {
        for (rows, message) in [
            ("a,b\nc\n", "line 3: 1 fields"),
            ("a,b\n\"x\ny\",b,c\n", "line 3: 3 fields"),
            ("a,b\nc,\"d\ne\n", "line 3: a double quote opens"),
            ("\"a\nb\"c,d\n", "line 3: text after the double quote"),
            ("a,b\nit is 5\" long,d\n", "line 3: a double quote inside"),
            ("a,b\n\n,d\n", "line 4: the prompt is empty"),
            ("a,b\nc,\" \"\n", "line 3: the response is empty"),
        ] {
            let error = error(&format!("prompt,response\n{rows}"));
            assert!(error.starts_with(message), "{rows:?}: {error}");
        }
        let latin = parse(b"prompt,response\na,b\nc,caf\xe9\n").expect_err("a refusal");
        assert!(latin.starts_with("line 3: not UTF-8 text"), "{latin}");
    }
}
