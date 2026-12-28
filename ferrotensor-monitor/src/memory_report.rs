//! Reader for `memory_report.json` written by `ferrotensor train --memory-report`
//! and `ferrotensor finetune --memory-report`.

use std::io::Read as _;
use std::path::Path;

/// Default filename written alongside `training_state.json`.
pub const MEMORY_REPORT_FILE_NAME: &str = "memory_report.json";

/// Maximum `memory_report.json` size read per tick (1 MiB).
const MAX_REPORT_BYTES: u64 = 1024 * 1024;

/// Real GPU memory fields extracted from a `memory_report.json` file written
/// by `MemoryRecorder::to_json`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MeasuredGpuMemory {
    /// Highest tracked GPU memory in bytes reported across the sampled phases.
    pub peak_bytes: u64,
}

/// Reads and parses a `memory_report.json` file from `path`.
/// Returns `None` if the file cannot be opened, exceeds [`MAX_REPORT_BYTES`],
/// is malformed JSON, or contains no measured peak bytes.
pub(crate) fn load_memory_report(path: &Path) -> Option<MeasuredGpuMemory> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => return None,
    };
    let mut text = String::new();
    match file.take(MAX_REPORT_BYTES + 1).read_to_string(&mut text) {
        Ok(_) => {}
        Err(_) => return None,
    }
    if text.len() as u64 > MAX_REPORT_BYTES {
        return None;
    }
    parse_memory_report(&text)
}

/// Parses a `memory_report.json` payload.
pub(crate) fn parse_memory_report(text: &str) -> Option<MeasuredGpuMemory> {
    let root = parse_json(text)?;
    let obj = root.as_object()?;

    let peak_bytes = if let Some(reports_val) = obj_get(obj, "reports") {
        let reports = reports_val.as_array()?;
        let mut max_peak: Option<u64> = None;
        for entry in reports {
            let entry_obj = entry.as_object()?;
            if let Some(bytes) = extract_report_peak_bytes(entry_obj) {
                max_peak = Some(max_peak.map_or(bytes, |cur| cur.max(bytes)));
            }
        }
        max_peak?
    } else {
        extract_report_peak_bytes(obj)?
    };

    Some(MeasuredGpuMemory { peak_bytes })
}

fn extract_report_peak_bytes(obj: &[(String, JsonValue)]) -> Option<u64> {
    for key in [
        "overall_peak_total_bytes",
        "peak_total_bytes",
        "overall_peak_held_bytes",
        "peak_held_bytes",
    ] {
        if let Some(bytes) = obj_get(obj, key).and_then(JsonValue::as_u64) {
            return Some(bytes);
        }
    }
    for snapshot_key in ["overall_peak", "peak"] {
        if let Some(bytes) = obj_get(obj, snapshot_key)
            .and_then(JsonValue::as_object)
            .and_then(|snap| obj_get(snap, "live_bytes"))
            .and_then(JsonValue::as_u64)
        {
            return Some(bytes);
        }
    }
    None
}

fn obj_get<'a>(obj: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    obj.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

#[derive(Debug)]
enum JsonValue {
    Null,
    Bool,
    Uint(u64),
    Number(f64),
    String,
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint(v) => Some(v),
            Self::Number(v)
                if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= u64::MAX as f64 =>
            {
                Some(v as u64)
            }
            _ => None,
        }
    }
}

const MAX_JSON_DEPTH: usize = 64;

fn parse_json(text: &str) -> Option<JsonValue> {
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    (parser.pos == parser.bytes.len()).then_some(value)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn consume_bytes(&mut self, expected: &[u8]) -> bool {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            true
        } else {
            false
        }
    }

    fn parse_value(&mut self, depth: usize) -> Option<JsonValue> {
        if depth > MAX_JSON_DEPTH {
            return None;
        }
        self.skip_ws();
        match self.peek()? {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(|_| JsonValue::String),
            b't' => self.consume_bytes(b"true").then_some(JsonValue::Bool),
            b'f' => self.consume_bytes(b"false").then_some(JsonValue::Bool),
            b'n' => self.consume_bytes(b"null").then_some(JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => None,
        }
    }

    fn parse_object(&mut self, depth: usize) -> Option<JsonValue> {
        if self.bump() != Some(b'{') {
            return None;
        }
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') {
                return None;
            }
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.bump()? {
                b',' => continue,
                b'}' => return Some(JsonValue::Object(entries)),
                _ => return None,
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Option<JsonValue> {
        if self.bump() != Some(b'[') {
            return None;
        }
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.bump()? {
                b',' => continue,
                b']' => return Some(JsonValue::Array(items)),
                _ => return None,
            }
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.bump() != Some(b'"') {
            return None;
        }
        let mut out = String::new();
        let mut chunk_start = self.pos;
        loop {
            let b = self.peek()?;
            match b {
                b'"' => {
                    let chunk = match std::str::from_utf8(self.bytes.get(chunk_start..self.pos)?) {
                        Ok(s) => s,
                        Err(_) => return None,
                    };
                    out.push_str(chunk);
                    self.pos += 1;
                    return Some(out);
                }
                b'\\' => {
                    let chunk = match std::str::from_utf8(self.bytes.get(chunk_start..self.pos)?) {
                        Ok(s) => s,
                        Err(_) => return None,
                    };
                    out.push_str(chunk);
                    self.pos += 1;
                    let esc = self.bump()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if !self.consume_bytes(b"\\u") {
                                    return None;
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return None;
                                }
                                let combined = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                char::from_u32(combined)?
                            } else {
                                char::from_u32(u32::from(code))?
                            };
                            out.push(ch);
                        }
                        _ => return None,
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1F => return None,
                _ => {
                    self.pos += 1;
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        let mut val = 0u16;
        for _ in 0..4 {
            let digit = match self.bump()? {
                b @ b'0'..=b'9' => u16::from(b - b'0'),
                b @ b'a'..=b'f' => u16::from(b - b'a' + 10),
                b @ b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return None,
            };
            val = (val << 4) | digit;
        }
        Some(val)
    }

    fn parse_number(&mut self) -> Option<JsonValue> {
        let start = self.pos;
        let negative = if self.peek() == Some(b'-') {
            self.pos += 1;
            true
        } else {
            false
        };

        match self.bump()? {
            b'0' => {}
            b'1'..=b'9' => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return None,
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return None;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let slice = match std::str::from_utf8(self.bytes.get(start..self.pos)?) {
            Ok(s) => s,
            Err(_) => return None,
        };
        if !negative && !is_float {
            if let Ok(v) = slice.parse::<u64>() {
                return Some(JsonValue::Uint(v));
            }
        }
        let v = match slice.parse::<f64>() {
            Ok(v) => v,
            Err(_) => return None,
        };
        v.is_finite().then_some(JsonValue::Number(v))
    }
}
