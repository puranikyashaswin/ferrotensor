//! The Qwen4 chat template, written out in Rust from the Jinja file that
//! ships with the checkpoint (`chat_template.jinja` beside the tokenizer).
//!
//! The template is the unit of truth: [`TEMPLATE_FNV`] names the text this
//! code was checked against, and a checkpoint with another template should be
//! reported by the caller. The token ids of five conversations equal those of
//! `apply_chat_template` in transformers 5.26.0 (the test in
//! `tests/qwen4_chat.rs`).
//!
//! Messages and tool specs are [`Json`] values that keep the order of their
//! keys, as Python dicts do, because the template prints tool specs and
//! argument lists in that order with `tojson`.

use super::Qwen4Error;
use std::fmt::Write as _;

/// FNV-1a 64 (see [`fnv1a`](super::fnv1a)) of the `chat_template.jinja` text
/// this module was written against.
pub const TEMPLATE_FNV: u64 = 0x032c_55d1_91c2_e0f3;

type Result<T> = std::result::Result<T, Qwen4Error>;

fn err<T>(message: impl Into<String>) -> Result<T> {
    Err(Qwen4Error(message.into()))
}

/// A JSON value whose objects keep the order of their keys.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    /// `null`
    Null,
    /// `true` or `false`
    Bool(bool),
    /// A number as written in the text it came from.
    Number(String),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<Json>),
    /// An object, in the order of its keys.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// A string value.
    #[must_use]
    pub fn str(text: impl Into<String>) -> Self {
        Self::String(text.into())
    }

    /// An object from `(key, value)` pairs.
    #[must_use]
    pub fn object<K: Into<String>>(pairs: impl IntoIterator<Item = (K, Json)>) -> Self {
        let mut out = Self::Object(Vec::new());
        for (key, value) in pairs {
            out.set(key, value);
        }
        out
    }

    /// A message with a role and a text.
    #[must_use]
    pub fn message(role: &str, content: &str) -> Self {
        Self::object([("role", Self::str(role)), ("content", Self::str(content))])
    }

    /// Sets `key` (replacing a value in place, or appending a new key).
    pub fn set(&mut self, key: impl Into<String>, value: Json) {
        if let Self::Object(pairs) = self {
            let key = key.into();
            match pairs.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => pairs.push((key, value)),
            }
        }
    }

    /// The value of `key` when this is an object that has it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The text when this is a string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    fn is_mapping(&self) -> bool {
        matches!(self, Self::Object(_))
    }

    /// Parses JSON text.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] for text that is not valid JSON.
    pub fn parse(text: &str) -> Result<Self> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            at: 0,
            depth: 0,
        };
        let value = parser.value()?;
        parser.space();
        if parser.at != parser.bytes.len() {
            return err(format!("JSON: extra text at byte {}", parser.at));
        }
        Ok(value)
    }

    /// The text Python's `json.dumps(value, ensure_ascii=False)` gives:
    /// `", "` between items and `": "` after keys. This is what `tojson` of
    /// the template prints.
    #[must_use]
    pub fn dumps(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => out.push_str(&python_number(n)),
            Self::String(s) => write_string(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Self::Object(pairs) => {
                out.push('{');
                for (i, (key, value)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_string(out, key);
                    out.push_str(": ");
                    value.write(out);
                }
                out.push('}');
            }
        }
    }

    /// What Jinja prints for the value with `~` or `{{ }}`: a string as it
    /// is, `None` as `None`, a bool as `True` or `False`.
    fn display(&self) -> String {
        match self {
            Self::String(s) => s.clone(),
            Self::Null => "None".to_string(),
            Self::Bool(true) => "True".to_string(),
            Self::Bool(false) => "False".to_string(),
            Self::Number(n) => python_number(n),
            other => other.dumps(),
        }
    }
}

fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// An integer as written; a float as Python's `repr` writes it.
fn python_number(lexeme: &str) -> String {
    if !lexeme.contains(['.', 'e', 'E']) {
        return lexeme.to_string();
    }
    let Ok(value) = lexeme.parse::<f64>() else {
        return lexeme.to_string();
    };
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_string();
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-4..16).contains(&exponent) {
        let text = format!("{value}");
        if text.contains('.') {
            text
        } else {
            format!("{text}.0")
        }
    } else {
        let text = format!("{value:e}");
        let (mantissa, power) = text.split_once('e').unwrap_or((&text, "0"));
        let power: i32 = power.parse().unwrap_or(0);
        let sign = if power < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", power.abs())
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.at += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> Result<()> {
        if self.bytes.get(self.at) == Some(&byte) {
            self.at += 1;
            Ok(())
        } else {
            err(format!(
                "JSON: expected `{}` at byte {}",
                byte as char, self.at
            ))
        }
    }

    fn word(&mut self, word: &str, value: Json) -> Result<Json> {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(value)
        } else {
            err(format!("JSON: bad value at byte {}", self.at))
        }
    }

    fn value(&mut self) -> Result<Json> {
        self.space();
        self.depth += 1;
        if self.depth > 64 {
            return err("JSON: nested more than 64 levels");
        }
        let value = match self.bytes.get(self.at) {
            Some(b'{') => self.object()?,
            Some(b'[') => self.array()?,
            Some(b'"') => Json::String(self.string()?),
            Some(b't') => self.word("true", Json::Bool(true))?,
            Some(b'f') => self.word("false", Json::Bool(false))?,
            Some(b'n') => self.word("null", Json::Null)?,
            Some(b'-' | b'0'..=b'9') => self.number()?,
            _ => return err(format!("JSON: bad value at byte {}", self.at)),
        };
        self.depth -= 1;
        Ok(value)
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.at;
        while matches!(
            self.bytes.get(self.at),
            Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        ) {
            self.at += 1;
        }
        let text = String::from_utf8_lossy(&self.bytes[start..self.at]).into_owned();
        if text.parse::<f64>().is_err() {
            return err(format!("JSON: bad number at byte {start}"));
        }
        Ok(Json::Number(text))
    }

    fn string(&mut self) -> Result<String> {
        self.eat(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&byte) = self.bytes.get(self.at) else {
                return err("JSON: a string is not closed");
            };
            self.at += 1;
            match byte {
                b'"' => break,
                b'\\' => {
                    let Some(&escape) = self.bytes.get(self.at) else {
                        return err("JSON: a string is not closed");
                    };
                    self.at += 1;
                    let ch = match escape {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => self.unicode()?,
                        _ => return err(format!("JSON: bad escape at byte {}", self.at)),
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                b => out.push(b),
            }
        }
        String::from_utf8(out).map_err(|_| Qwen4Error("JSON: a string is not UTF-8".to_string()))
    }

    fn hex4(&mut self) -> Result<u32> {
        let digits = self
            .bytes
            .get(self.at..self.at + 4)
            .and_then(|d| std::str::from_utf8(d).ok())
            .and_then(|d| u32::from_str_radix(d, 16).ok());
        let Some(code) = digits else {
            return err(format!("JSON: bad \\u escape at byte {}", self.at));
        };
        self.at += 4;
        Ok(code)
    }

    fn unicode(&mut self) -> Result<char> {
        let first = self.hex4()?;
        let code = if (0xD800..0xDC00).contains(&first) {
            if self.bytes.get(self.at..self.at + 2) != Some(b"\\u") {
                return err("JSON: a lone surrogate in a string");
            }
            self.at += 2;
            let second = self.hex4()?;
            if !(0xDC00..0xE000).contains(&second) {
                return err("JSON: a lone surrogate in a string");
            }
            0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
        } else {
            first
        };
        char::from_u32(code).map_or_else(|| err("JSON: a lone surrogate in a string"), Ok)
    }

    fn array(&mut self) -> Result<Json> {
        self.eat(b'[')?;
        let mut items = Vec::new();
        self.space();
        if self.bytes.get(self.at) == Some(&b']') {
            self.at += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.space();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                _ => return err(format!("JSON: expected `,` or `]` at byte {}", self.at)),
            }
        }
    }

    fn object(&mut self) -> Result<Json> {
        self.eat(b'{')?;
        let mut out = Json::Object(Vec::new());
        self.space();
        if self.bytes.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Ok(out);
        }
        loop {
            self.space();
            let key = self.string()?;
            self.space();
            self.eat(b':')?;
            let value = self.value()?;
            out.set(key, value);
            self.space();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(out);
                }
                _ => return err(format!("JSON: expected `,` or `}}` at byte {}", self.at)),
            }
        }
    }
}

/// The reasoning efforts the template accepts (`reasoning_effort`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    /// `xhigh`
    Xhigh,
    /// `high`, what the template uses when nothing is set.
    High,
    /// `low`
    Low,
    /// `off`: the generation prompt closes the thinking block.
    Off,
}

impl Effort {
    /// The word the template prints.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::Xhigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

/// The variables of the template that a caller may set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatOptions {
    /// `reasoning_effort`; `None` leaves it unset.
    pub reasoning_effort: Option<Effort>,
    /// `enable_thinking`; `None` leaves it unset.
    pub enable_thinking: Option<bool>,
    /// `preserve_thinking`; the template's default is `true`.
    pub preserve_thinking: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            enable_thinking: None,
            preserve_thinking: true,
        }
    }
}

/// The chat template with its options settled.
#[derive(Clone, Copy, Debug)]
pub struct ChatTemplate {
    effort: Effort,
    preserve_thinking: bool,
}

const MEDIA: [(&str, &str); 3] = [
    ("image", "<|vision_start|><|image_pad|><|vision_end|>"),
    ("video", "<|vision_start|><|video_pad|><|vision_end|>"),
    ("audio", "<|audio_start|><|audio_pad|><|audio_end|>"),
];

impl ChatTemplate {
    /// Settles `effort` from the options as the template does, and refuses
    /// the combinations it refuses.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] for `enable_thinking` true with effort `off`,
    /// or `enable_thinking` false with an effort other than `off`.
    pub fn new(options: ChatOptions) -> Result<Self> {
        let effort = match (options.enable_thinking, options.reasoning_effort) {
            (None, effort) => effort.unwrap_or(Effort::High),
            (Some(true), Some(Effort::Off)) => {
                return err("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
            }
            (Some(true), effort) => effort.unwrap_or(Effort::High),
            (Some(false), Some(e)) if e != Effort::Off => {
                return err(format!(
                    "Conflicting thinking settings: enable_thinking=false with reasoning_effort={}.",
                    e.word()
                ));
            }
            (Some(false), _) => Effort::Off,
        };
        Ok(Self {
            effort,
            preserve_thinking: options.preserve_thinking,
        })
    }

    /// The effort the template will print.
    #[must_use]
    pub fn effort(&self) -> Effort {
        self.effort
    }

    /// The system turn the template always opens with, with the tool block
    /// when `tools` is not empty.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] for a tool spec that is not an object.
    pub fn header(&self, tools: &[Json]) -> Result<String> {
        let mut out = format!(
            "<|im_start|>system\nReasoning effort is set to {}.",
            self.effort.word()
        );
        if !tools.is_empty() {
            out.push_str("\n\n");
            out.push_str(&render_tools(tools)?);
        }
        out.push_str("<|im_end|>\n");
        Ok(out)
    }

    /// What follows the last message when the model is to answer.
    #[must_use]
    pub fn generation_prompt(&self) -> &'static str {
        if self.effort == Effort::Off {
            "<|im_start|>assistant\n<think></think>"
        } else {
            "<|im_start|>assistant\n<think>"
        }
    }

    /// The whole text of a conversation: header, messages and, when
    /// `add_generation_prompt`, the opening of the reply.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] where the template raises an exception.
    pub fn render(
        &self,
        messages: &[Json],
        tools: &[Json],
        add_generation_prompt: bool,
    ) -> Result<String> {
        let mut out = self.header(tools)?;
        out.push_str(&self.body(messages)?);
        if add_generation_prompt {
            out.push_str(self.generation_prompt());
        }
        Ok(out)
    }

    /// The text of `messages` alone, in the order the template renders them
    /// (runs of tool results sorted by the call they answer).
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] where the template raises an exception.
    pub fn body(&self, messages: &[Json]) -> Result<String> {
        let messages = order_tool_results(messages);
        let mut last_user: Option<usize> = None;
        if !self.preserve_thinking {
            for (i, m) in messages.iter().enumerate() {
                if role(m) == Some("user") {
                    last_user = Some(i);
                }
            }
        }
        let mut out = String::new();
        for (index, message) in messages.iter().enumerate() {
            let message_role = match role(message) {
                Some("developer") => Some("system"),
                other => other,
            };
            match message_role {
                Some(r @ ("system" | "user")) => {
                    out.push_str("<|im_start|>");
                    out.push_str(r);
                    out.push('\n');
                    out.push_str(&render_content(message.get("content"))?);
                    out.push_str("<|im_end|>\n");
                }
                Some("assistant") => {
                    let hidden = !self.preserve_thinking && last_user.is_some_and(|u| index < u);
                    let reasoning = if hidden {
                        String::new()
                    } else if let Some(value) = message.get("reasoning_content") {
                        py_trim(&render_reasoning(value)?)
                    } else if let Some(value) = message.get("reasoning") {
                        py_trim(&render_reasoning(value)?)
                    } else {
                        String::new()
                    };
                    let content = py_trim(&render_content(message.get("content"))?);
                    out.push_str("<|im_start|>assistant\n<think>");
                    if self.effort == Effort::Off && reasoning.is_empty() {
                        out.push_str("</think>");
                    } else {
                        out.push_str(&reasoning);
                        out.push_str("</think>");
                    }
                    out.push_str(&content);
                    match message.get("tool_calls") {
                        Some(Json::Array(calls)) if !calls.is_empty() => {
                            out.push_str(&render_tool_calls(calls)?);
                        }
                        Some(Json::Array(_) | Json::Null) | None => {}
                        Some(other) if !truthy(other) => {}
                        Some(_) => return err("tool_calls must be a list"),
                    }
                    out.push_str("<|im_end|>\n");
                }
                Some("tool") => {
                    out.push_str("<|im_start|>tool\n");
                    out.push_str(&render_content(message.get("content"))?);
                    out.push_str("\n<|im_end|>\n");
                }
                _ => {
                    return err(format!(
                        "Unexpected message role {}. Supported roles are system, developer, user, assistant and tool.",
                        message.get("role").map_or_else(|| "None".to_string(), Json::display)
                    ));
                }
            }
        }
        Ok(out)
    }
}

/// Python's `str.strip()` and the `trim` filter: Python counts the four
/// separator controls U+001C to U+001F as white space, Rust does not.
fn py_trim(text: &str) -> String {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        .to_string()
}

fn role(message: &Json) -> Option<&str> {
    message.get("role").and_then(Json::as_str)
}

/// Python truthiness of a value.
fn truthy(value: &Json) -> bool {
    match value {
        Json::Null | Json::Bool(false) => false,
        Json::String(s) => !s.is_empty(),
        Json::Number(n) => n.parse::<f64>().is_ok_and(|v| v != 0.0),
        Json::Array(items) => !items.is_empty(),
        Json::Object(pairs) => !pairs.is_empty(),
        Json::Bool(true) => true,
    }
}

fn text_of_part(part: &Json) -> Result<String> {
    // `item.get('text', '') | default('', true)`
    match part.get("text") {
        None => Ok(String::new()),
        Some(value) if !truthy(value) => Ok(String::new()),
        Some(value) => Ok(value.display()),
    }
}

fn render_content(content: Option<&Json>) -> Result<String> {
    let mut out = String::new();
    match content {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) => out.push_str(s),
        Some(Json::Array(items)) => {
            for item in items {
                if let Json::String(s) = item {
                    out.push_str(s);
                    continue;
                }
                if !item.is_mapping() {
                    return err("a content part must be a string or an object");
                }
                let kind = item.get("type").and_then(Json::as_str);
                match kind {
                    Some("text") => out.push_str(&text_of_part(item)?),
                    Some(k) => {
                        let base = k.strip_suffix("_url").unwrap_or(k);
                        match MEDIA.iter().find(|(name, _)| *name == base) {
                            Some((_, tokens)) => out.push_str(tokens),
                            None => return unexpected_part(item),
                        }
                    }
                    None => return unexpected_part(item),
                }
            }
        }
        Some(other) => out.push_str(&other.dumps()),
    }
    Ok(out)
}

fn unexpected_part<T>(item: &Json) -> Result<T> {
    err(format!(
        "Unexpected content part type {}. Supported types are text, image, image_url, video, video_url, audio and audio_url.",
        item.get("type").map_or_else(|| "None".to_string(), Json::display)
    ))
}

fn render_reasoning(reasoning: &Json) -> Result<String> {
    let mut out = String::new();
    match reasoning {
        Json::Null => {}
        Json::String(s) => out.push_str(s),
        Json::Array(items) => {
            for item in items {
                if let Json::String(s) = item {
                    out.push_str(s);
                    continue;
                }
                if !item.is_mapping() {
                    return err("a reasoning part must be a string or an object");
                }
                match item.get("type") {
                    None | Some(Json::Null) => out.push_str(&text_of_part(item)?),
                    Some(Json::String(k)) if k == "text" => out.push_str(&text_of_part(item)?),
                    Some(_) => out.push_str(&item.dumps()),
                }
            }
        }
        other => out.push_str(&other.dumps()),
    }
    Ok(out)
}

fn render_tools(tools: &[Json]) -> Result<String> {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        if !tool.is_mapping() {
            return err(format!(
                "Unexpected tool spec {}. Expected a function schema dict.",
                tool.display()
            ));
        }
        let spec = match (tool.get("type"), tool.get("function")) {
            (Some(Json::String(t)), Some(_)) if t == "function" => tool.clone(),
            (_, Some(function)) => Json::object([
                ("type", Json::str("function")),
                ("function", function.clone()),
            ]),
            _ => Json::object([("type", Json::str("function")), ("function", tool.clone())]),
        };
        out.push_str(&spec.dumps());
        out.push('\n');
    }
    out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    out.push_str("<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    Ok(out)
}

fn render_tool_calls(calls: &[Json]) -> Result<String> {
    let mut out = String::new();
    for call in calls {
        let holder = match call.get("function") {
            Some(function) if function.is_mapping() => function,
            _ => call,
        };
        let name = holder.get("name").map_or_else(String::new, Json::display);
        let arguments = holder.get("arguments");
        out.push_str("<tool_call>\n<function=");
        out.push_str(&name);
        out.push_str(">\n");
        match arguments {
            Some(Json::Object(pairs)) => {
                for (key, value) in pairs {
                    out.push_str("<parameter=");
                    out.push_str(key);
                    out.push_str(">\n");
                    match value {
                        Json::String(s) => out.push_str(s),
                        other => out.push_str(&other.dumps()),
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            None | Some(Json::Null) => {}
            Some(Json::String(s)) if s.trim().is_empty() => {}
            Some(_) => return err("Unexpected argument types. Expected dict."),
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(out)
}

/// The order the template renders messages in: a run of text-only tool
/// results is sorted by the position of the call each answers in the last
/// assistant message, when every result names a call that message made.
fn order_tool_results(messages: &[Json]) -> Vec<Json> {
    let mut ordered: Vec<Json> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut pending: Vec<(Option<usize>, Json)> = Vec::new();
    let mut unresolved = false;
    let flush = |ordered: &mut Vec<Json>,
                 pending: &mut Vec<(Option<usize>, Json)>,
                 unresolved: &mut bool| {
        if !*unresolved {
            pending.sort_by_key(|(position, _)| *position);
        }
        ordered.extend(pending.drain(..).map(|(_, m)| m));
        *unresolved = false;
    };
    for message in messages {
        if role(message) != Some("tool") {
            flush(&mut ordered, &mut pending, &mut unresolved);
            if role(message) == Some("assistant") {
                call_ids.clear();
                if let Some(Json::Array(calls)) = message.get("tool_calls") {
                    for call in calls {
                        if let Some(id) = call.get("id").filter(|id| !matches!(id, Json::Null)) {
                            call_ids.push(id.display());
                        }
                    }
                }
            }
            ordered.push(message.clone());
            continue;
        }
        match message.get("content") {
            Some(Json::Array(parts)) => {
                for part in parts {
                    let text = part.is_mapping()
                        && part.get("type").and_then(Json::as_str) == Some("text");
                    if !matches!(part, Json::String(_)) && !text {
                        unresolved = true;
                    }
                }
            }
            Some(Json::String(_) | Json::Null) | None => {}
            Some(_) => unresolved = true,
        }
        let position = match message.get("tool_call_id") {
            Some(id) if !matches!(id, Json::Null) => {
                let id = id.display();
                call_ids.iter().position(|call| *call == id)
            }
            _ => None,
        };
        if position.is_none() {
            unresolved = true;
        }
        pending.push((position, message.clone()));
    }
    flush(&mut ordered, &mut pending, &mut unresolved);
    ordered
}

/// The added tokens of the tokenizer (`<|im_start|>`, `<think>` and the
/// rest), special or not: the encoder matches all of them in plain text.
#[must_use]
pub fn special_token_strings(tokenizer: &ferrotensor_loader::Tokenizer) -> Vec<String> {
    let mut found: Vec<String> = tokenizer
        .hf_tokenizer
        .as_ref()
        .map(|t| {
            t.get_added_tokens_decoder()
                .values()
                .map(|token| token.content.clone())
                .collect()
        })
        .unwrap_or_default();
    found.sort_unstable();
    found
}

/// Refuses a message or tool spec whose text holds a control token: the
/// tokenizer would turn it into the control token and change the turns of
/// the conversation, where the official encoder keeps it as plain text.
///
/// # Errors
/// Returns a [`Qwen4Error`] naming the token.
pub fn check_plain_text(values: &[Json], specials: &[String]) -> Result<()> {
    fn walk(value: &Json, specials: &[String]) -> Result<()> {
        match value {
            Json::String(s) => {
                if let Some(token) = specials.iter().find(|t| s.contains(t.as_str())) {
                    return err(format!(
                        "the text holds the control token {token}: it would end or open a turn; remove it or write it another way"
                    ));
                }
                Ok(())
            }
            Json::Array(items) => items.iter().try_for_each(|i| walk(i, specials)),
            Json::Object(pairs) => pairs.iter().try_for_each(|(k, v)| {
                walk(&Json::String(k.clone()), specials)?;
                walk(v, specials)
            }),
            _ => Ok(()),
        }
    }
    values.iter().try_for_each(|v| walk(v, specials))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]

    use super::*;

    fn template() -> ChatTemplate {
        ChatTemplate::new(ChatOptions::default()).unwrap()
    }

    #[test]
    fn json_round_trips_with_python_spacing_and_key_order() {
        let text = r#"{"b": [1, 2.5, true, null], "a": {"z": "x\nyé\"", "y": 1e-7}}"#;
        let value = Json::parse(text).unwrap();
        assert_eq!(
            value.dumps(),
            "{\"b\": [1, 2.5, true, null], \"a\": {\"z\": \"x\\ny\u{e9}\\\"\", \"y\": 1e-07}}"
        );
        assert_eq!(Json::parse("1e16").unwrap().dumps(), "1e+16");
        assert_eq!(Json::parse("100.0").unwrap().dumps(), "100.0");
        assert_eq!(
            Json::parse("\"\\ud83d\\ude00\"").unwrap().dumps(),
            "\"\u{1f600}\""
        );
        assert!(Json::parse("{\"a\": 1,}").is_err());
        assert!(Json::parse("[1] x").is_err());
    }

    #[test]
    fn a_plain_conversation_renders_as_the_template_does() {
        let messages = [
            Json::message("system", "Be brief."),
            Json::message("user", "Hi"),
            Json::message("assistant", " Hello \n"),
            Json::message("user", "Bye"),
        ];
        assert_eq!(
            template().render(&messages, &[], true).unwrap(),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
             <|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think></think>Hello<|im_end|>\n\
             <|im_start|>user\nBye<|im_end|>\n\
             <|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn effort_off_closes_the_thinking_block_of_the_prompt_and_options_conflict() {
        let off = ChatTemplate::new(ChatOptions {
            reasoning_effort: Some(Effort::Off),
            ..ChatOptions::default()
        })
        .unwrap();
        assert_eq!(
            off.render(&[Json::message("user", "x")], &[], true)
                .unwrap(),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        let thinking_off = ChatTemplate::new(ChatOptions {
            enable_thinking: Some(false),
            ..ChatOptions::default()
        })
        .unwrap();
        assert_eq!(thinking_off.effort(), Effort::Off);
        assert!(ChatTemplate::new(ChatOptions {
            enable_thinking: Some(false),
            reasoning_effort: Some(Effort::Low),
            ..ChatOptions::default()
        })
        .is_err());
        assert!(ChatTemplate::new(ChatOptions {
            enable_thinking: Some(true),
            reasoning_effort: Some(Effort::Off),
            ..ChatOptions::default()
        })
        .is_err());
    }

    #[test]
    fn tool_results_follow_the_order_of_the_calls_they_answer() {
        let call = |id: &str, name: &str| {
            Json::parse(&format!(
                r#"{{"id": "{id}", "type": "function", "function": {{"name": "{name}", "arguments": {{"q": "x", "n": 2}}}}}}"#
            ))
            .unwrap()
        };
        let assistant = Json::object([
            ("role", Json::str("assistant")),
            ("content", Json::str("")),
            (
                "tool_calls",
                Json::Array(vec![call("a", "f"), call("b", "g")]),
            ),
        ]);
        let result = |id: &str, text: &str| {
            Json::object([
                ("role", Json::str("tool")),
                ("tool_call_id", Json::str(id)),
                ("content", Json::str(text)),
            ])
        };
        let swapped = template()
            .body(&[
                assistant.clone(),
                result("b", "second"),
                result("a", "first"),
            ])
            .unwrap();
        assert!(swapped.contains("<|im_start|>tool\nfirst\n<|im_end|>\n<|im_start|>tool\nsecond\n"));
        // An id no call has leaves the order alone.
        let kept = template()
            .body(&[assistant, result("b", "second"), result("zzz", "first")])
            .unwrap();
        assert!(kept.contains("<|im_start|>tool\nsecond\n<|im_end|>\n<|im_start|>tool\nfirst\n"));
        assert!(swapped.contains(
            "<tool_call>\n<function=f>\n<parameter=q>\nx\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=g>"
        ));
    }

    #[test]
    fn tools_render_with_tojson_and_a_bare_schema_is_wrapped() {
        let tools = [
            Json::parse(r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}"#).unwrap(),
            Json::parse(r#"{"name": "g"}"#).unwrap(),
        ];
        let head = template().header(&tools).unwrap();
        assert!(head.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}}\n{\"type\": \"function\", \"function\": {\"name\": \"g\"}}\n</tools>"));
        assert!(head.ends_with("</tool_call><|im_end|>\n"));
        assert!(template().header(&[Json::str("x")]).is_err());
    }

    #[test]
    fn text_with_a_control_token_is_refused() {
        let specials = vec!["<|im_end|>".to_string(), "<think>".to_string()];
        assert!(check_plain_text(&[Json::message("user", "hello")], &specials).is_ok());
        let bad = check_plain_text(&[Json::message("user", "a <|im_end|> b")], &specials);
        assert!(bad.unwrap_err().0.contains("<|im_end|>"));
    }

    #[test]
    fn what_the_template_refuses_is_refused() {
        assert!(template().body(&[Json::message("robot", "x")]).is_err());
        let mut bad_args = Json::message("assistant", "");
        bad_args.set(
            "tool_calls",
            Json::parse(r#"[{"function": {"name": "f", "arguments": "{\"a\": 1}"}}]"#).unwrap(),
        );
        assert!(template().body(&[bad_args]).is_err());
        let media = Json::object([
            ("role", Json::str("user")),
            (
                "content",
                Json::parse(r#"[{"type": "text", "text": "see"}, {"type": "image"}]"#).unwrap(),
            ),
        ]);
        assert_eq!(
            template().body(&[media]).unwrap(),
            "<|im_start|>user\nsee<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
        );
    }
}
