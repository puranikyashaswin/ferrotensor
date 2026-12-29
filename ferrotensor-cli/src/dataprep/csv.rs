//! Reads supervised rows from an RFC 4180 CSV file: fields between commas, a field in double
//! quotes when it holds a comma, a quote (doubled) or a line break, and lines ending with LF or
//! CRLF. The first non-empty line names the columns: `prompt`, `response` and an optional
//! `system`, or `instruction`, an optional `input` and `output`.

use super::input::{checked, Invalid, Kind, Record};
use crate::{unmet, Result};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// What the first line may name, for messages.
const COLUMNS: &str = "`prompt`, `response` and an optional `system`, or `instruction`, an \
                       optional `input` and `output`";

const BYTE_ORDER_MARK: &[u8] = b"\xEF\xBB\xBF";

/// Which field of a CSV record is what.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Columns {
    Prompt {
        prompt: usize,
        response: usize,
        system: Option<usize>,
        len: usize,
    },
    Instruction {
        instruction: usize,
        input: Option<usize>,
        output: usize,
        len: usize,
    },
}

impl Columns {
    pub(crate) fn from_header(names: &[String]) -> std::result::Result<Self, String> {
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
                        len: known,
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
                        len: known,
                    },
                    known,
                )
            }
            _ => return refuse(),
        };
        if known == names.len() {
            Ok(columns)
        } else {
            refuse()
        }
    }

    fn expected_len(self) -> usize {
        match self {
            Self::Prompt { len, .. } | Self::Instruction { len, .. } => len,
        }
    }

    /// Converts one CSV data record into a checked [`Record`], or the reason it is invalid.
    pub(crate) fn parse_row(
        self,
        mut fields: Vec<String>,
        kind: Kind,
    ) -> std::result::Result<Record, Invalid> {
        if fields.len() != self.expected_len() {
            return Err(Invalid::WrongColumns);
        }
        let mut take = |at: usize| std::mem::take(&mut fields[at]);
        let record = match self {
            Self::Prompt {
                prompt,
                response,
                system,
                ..
            } => Record::Exchange {
                prompt: take(prompt),
                response: take(response),
                system: system.map(&mut take).filter(|text| !text.trim().is_empty()),
            },
            Self::Instruction {
                instruction,
                input,
                output,
                ..
            } => {
                let instruction = take(instruction);
                let output = take(output);
                let prompt = if instruction.trim().is_empty() {
                    instruction
                } else {
                    match input.map(&mut take) {
                        Some(extra) if !extra.trim().is_empty() => {
                            format!("{instruction}\n\n{extra}")
                        }
                        _ => instruction,
                    }
                };
                Record::Exchange {
                    prompt,
                    response: output,
                    system: None,
                }
            }
        };
        checked(record, kind)
    }
}

/// Streams RFC 4180 records from a buffered reader, tracking 1-based line numbers.
pub(crate) struct CsvReader<R> {
    reader: R,
    path: PathBuf,
    line: u64,
    buf: Vec<u8>,
}

impl CsvReader<BufReader<File>> {
    /// Opens `path`, skips a leading UTF-8 BOM, and validates its header record.
    ///
    /// # Errors
    ///
    /// An unmet request when the file cannot be opened, is empty, is not UTF-8, has broken CSV
    /// quoting in the header, or names other columns than those of a supervised row.
    pub(crate) fn open(path: &Path) -> Result<(Columns, usize, Self)> {
        let file =
            File::open(path).map_err(|e| unmet(format!("cannot open {}: {e}", path.display())))?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        if reader.fill_buf()?.starts_with(BYTE_ORDER_MARK) {
            reader.consume(BYTE_ORDER_MARK.len());
        }
        Self::from_reader(reader, path.to_path_buf())
    }
}

impl<R: BufRead> CsvReader<R> {
    fn from_reader(reader: R, path: PathBuf) -> Result<(Columns, usize, Self)> {
        let mut csv = Self {
            reader,
            path,
            line: 1,
            buf: Vec::new(),
        };
        let mut blank_lines = 0;
        let Some((header_line, header)) = csv.next_record(&mut blank_lines)? else {
            return Err(unmet(format!(
                "{}: the file is empty; its first line has to name {COLUMNS}",
                csv.path.display()
            )));
        };
        let columns = Columns::from_header(&header)
            .map_err(|e| unmet(format!("{}: line {header_line}: {e}", csv.path.display())))?;
        Ok((columns, blank_lines, csv))
    }

    fn read_physical_line(&mut self) -> Result<Option<(u64, String)>> {
        self.buf.clear();
        let n = self.reader.read_until(b'\n', &mut self.buf)?;
        if n == 0 {
            return Ok(None);
        }
        let num = self.line;
        self.line += 1;
        let text = std::str::from_utf8(&self.buf).map_err(|_| {
            unmet(format!(
                "{}: line {num}: not UTF-8 text; save the file as UTF-8",
                self.path.display()
            ))
        })?;
        Ok(Some((num, text.to_owned())))
    }

    /// Reads the next non-empty CSV record with its 1-based starting line number, counting any
    /// skipped blank lines in `blank_lines`.
    ///
    /// # Errors
    ///
    /// An unmet request on invalid UTF-8 or broken RFC 4180 quoting; an I/O error on read failure.
    pub(crate) fn next_record(
        &mut self,
        blank_lines: &mut usize,
    ) -> Result<Option<(u64, Vec<String>)>> {
        let (start_line, mut current_line_num, mut line_buf) = loop {
            let Some((num, text)) = self.read_physical_line()? else {
                return Ok(None);
            };
            if text == "\n" || text == "\r\n" {
                *blank_lines += 1;
                continue;
            }
            break (num, num, text);
        };

        let mut fields = Vec::new();
        let mut offset = 0;
        loop {
            let rest = &line_buf[offset..];
            if rest.starts_with('"') {
                let opened = current_line_num;
                offset += 1;
                let mut field = String::new();
                loop {
                    let rest = &line_buf[offset..];
                    if let Some(pos) = rest.find('"') {
                        field.push_str(&rest[..pos]);
                        offset += pos + 1;
                        if line_buf[offset..].starts_with('"') {
                            field.push('"');
                            offset += 1;
                            continue;
                        }
                        let tail = &line_buf[offset..];
                        if tail.starts_with(',') {
                            fields.push(field);
                            offset += 1;
                            break;
                        }
                        if tail.is_empty() || tail == "\n" || tail == "\r\n" {
                            fields.push(field);
                            return Ok(Some((start_line, fields)));
                        }
                        return Err(unmet(format!(
                            "{}: line {current_line_num}: text after the double quote that closes \
                             a field; a quote inside a field is written twice",
                            self.path.display()
                        )));
                    }
                    field.push_str(rest);
                    let Some((next_num, next_text)) = self.read_physical_line()? else {
                        return Err(unmet(format!(
                            "{}: line {opened}: a double quote opens a field here and nothing \
                             closes it",
                            self.path.display()
                        )));
                    };
                    current_line_num = next_num;
                    line_buf = next_text;
                    offset = 0;
                }
            } else if let Some(comma) = rest.find(',') {
                let raw = &rest[..comma];
                if raw.contains('"') {
                    return Err(unmet(format!(
                        "{}: line {current_line_num}: a double quote inside a field that does not \
                         start with one; put the whole field in double quotes and write the quote \
                         inside it twice",
                        self.path.display()
                    )));
                }
                fields.push(raw.to_string());
                offset += comma + 1;
            } else {
                let raw = match rest.strip_suffix('\n') {
                    Some(before_lf) => before_lf.strip_suffix('\r').unwrap_or(before_lf),
                    None => rest,
                };
                if raw.contains('"') {
                    return Err(unmet(format!(
                        "{}: line {current_line_num}: a double quote inside a field that does not \
                         start with one; put the whole field in double quotes and write the quote \
                         inside it twice",
                        self.path.display()
                    )));
                }
                fields.push(raw.to_string());
                return Ok(Some((start_line, fields)));
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use std::io::Cursor;

    type ParsedRow = (u64, std::result::Result<Record, Invalid>);

    fn parse_all(bytes: &[u8]) -> Result<(usize, Vec<ParsedRow>)> {
        let stripped = bytes.strip_prefix(BYTE_ORDER_MARK).unwrap_or(bytes);
        let (columns, mut blanks, mut reader) =
            CsvReader::from_reader(Cursor::new(stripped), PathBuf::from("test.csv"))?;
        let mut out = Vec::new();
        while let Some((line, fields)) = reader.next_record(&mut blanks)? {
            out.push((line, columns.parse_row(fields, Kind::Rows)));
        }
        Ok((blanks, out))
    }

    fn exchange(prompt: &str, response: &str, system: Option<&str>) -> Record {
        Record::Exchange {
            prompt: prompt.into(),
            response: response.into(),
            system: system.map(Into::into),
        }
    }

    #[test]
    fn quotes_commas_line_breaks_crlf_and_bom() {
        let text = "\u{feff}prompt,response,system\r\n\
                    \"a, b\",\"He said \"\"no\"\".\",\r\n\
                    \"two\nlines\",\"x\r\ny\",Be brief\r\n\
                    \"\"\"\",é,\"\"\"q\"\"\"\r\n";
        let (blanks, rows) = parse_all(text.as_bytes()).expect("rows");
        assert_eq!(blanks, 0);
        assert_eq!(
            rows,
            [
                (2, Ok(exchange("a, b", "He said \"no\".", None))),
                (3, Ok(exchange("two\nlines", "x\r\ny", Some("Be brief")))),
                (6, Ok(exchange("\"", "é", Some("\"q\"")))),
            ]
        );
    }

    #[test]
    fn lf_no_trailing_newline_any_order_and_blank_lines() {
        let expected = [
            (2, Ok(exchange("p", "r", None))),
            (4, Ok(exchange("q", "s", None))),
        ];
        for (text, want_blanks) in [
            ("response,prompt\nr,p\n\ns,q", 1),
            ("response,prompt\nr,p\n\ns,q\n\n\n", 3),
            ("response,prompt\r\nr,p\r\n\r\ns,q\r\n", 1),
            ("\"response\", prompt\n\"r\",p\n\n\"s\",\"q\"", 1),
        ] {
            let (blanks, rows) = parse_all(text.as_bytes()).expect("rows");
            assert_eq!(blanks, want_blanks, "{text:?}");
            assert_eq!(rows, expected, "{text:?}");
        }
        let (_, rows) = parse_all(b"prompt,response\n").expect("header only");
        assert!(rows.is_empty());
    }

    #[test]
    fn instruction_columns_join_input_and_handle_empty_instruction() {
        let (_, rows) =
            parse_all(b"instruction,input,output\nAdd,1 2,3\nSay hi,,hi\n,only input,out\n")
                .expect("rows");
        assert_eq!(
            rows,
            [
                (2, Ok(exchange("Add\n\n1 2", "3", None))),
                (3, Ok(exchange("Say hi", "hi", None))),
                (4, Err(Invalid::Empty)),
            ]
        );
    }

    #[test]
    fn row_level_errors_report_reason_and_line() {
        let text = "prompt,response\n\
                    a,b\n\
                    only_one\n\
                    too,many,fields\n\
                    ,empty_prompt\n\
                    empty_response,\" \"\n\
                    bad,caf\u{fffd}\n";
        let (_, rows) = parse_all(text.as_bytes()).expect("rows");
        assert_eq!(
            rows,
            [
                (2, Ok(exchange("a", "b", None))),
                (3, Err(Invalid::WrongColumns)),
                (4, Err(Invalid::WrongColumns)),
                (5, Err(Invalid::Empty)),
                (6, Err(Invalid::Empty)),
                (7, Err(Invalid::BrokenText)),
            ]
        );
    }

    #[test]
    fn bad_headers_and_csv_syntax_errors_are_refused() {
        for (header, found) in [
            ("question,answer", "`question`, `answer`"),
            ("prompt,output", "`prompt`, `output`"),
            ("prompt,response,topic", "`prompt`, `response`, `topic`"),
            ("prompt,response,prompt", "`prompt`, `response`, `prompt`"),
            ("prompt,response,input", "`prompt`, `response`, `input`"),
            ("Prompt,Response", "`Prompt`, `Response`"),
            ("prompt", "`prompt`"),
        ] {
            let err = parse_all(format!("{header}\na,b\n").as_bytes())
                .expect_err("bad header")
                .to_string();
            assert!(
                err.contains(&format!(
                    "line 1: the columns are {found}, and `prompt`, `response` and"
                )),
                "{err}"
            );
        }
        let semi = parse_all(b"prompt;response\na;b\n")
            .expect_err("semicolon")
            .to_string();
        assert!(semi.ends_with("separate the columns with commas"), "{semi}");
        let empty = parse_all(b"").expect_err("empty").to_string();
        assert!(empty.contains("the file is empty"), "{empty}");

        for (body, message) in [
            ("a,b\nc,\"d\ne\n", "line 3: a double quote opens"),
            ("\"a\nb\"c,d\n", "line 3: text after the double quote"),
            ("a,b\nit is 5\" long,d\n", "line 3: a double quote inside"),
        ] {
            let err = parse_all(format!("prompt,response\n{body}").as_bytes())
                .expect_err("bad csv")
                .to_string();
            assert!(err.contains(message), "{body:?}: {err}");
        }
        let latin = parse_all(b"prompt,response\na,b\nc,caf\xe9\n")
            .expect_err("latin1")
            .to_string();
        assert!(latin.contains("line 3: not UTF-8 text"), "{latin}");
    }
}
