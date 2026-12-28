//! The Qwen4 chat template, written out by hand, and the parser for the tool
//! calls of a reply.
//!
//! The template is `chat_template.jinja` of the model with
//! `reasoning_effort="off"`. JSON that the template prints with `tojson` goes
//! through [`Json::dumps`], which writes what Python's `json.dumps` writes
//! (`", "` and `": "` as separators, keys in the order they came in, no
//! escaping of non-ASCII text), because that is the text the model was
//! trained on.

use serde::de::{Deserializer, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use std::collections::HashMap;
use std::fmt;

/// A JSON value that keeps the order of the keys of an object.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Json {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

struct JsonVisitor;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Json;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_none<E: serde::de::Error>(self) -> Result<Json, E> {
        Ok(Json::Null)
    }

    fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Json, E> {
        Ok(Json::Bool(v))
    }

    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Json, E> {
        Ok(Json::Number(v.into()))
    }

    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Json, E> {
        Ok(Json::Number(v.into()))
    }

    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Json, E> {
        serde_json::Number::from_f64(v)
            .map(Json::Number)
            .ok_or_else(|| E::custom("a number that is not finite"))
    }

    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Json, E> {
        Ok(Json::String(v.to_owned()))
    }

    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Json, E> {
        Ok(Json::String(v))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Json, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(Json::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Json, A::Error> {
        let mut entries = Vec::new();
        while let Some(entry) = map.next_entry::<String, Json>()? {
            entries.push(entry);
        }
        Ok(Json::Object(entries))
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(JsonVisitor)
    }
}

impl Json {
    /// The value of `key` when this is an object that has it.
    pub(super) fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The text when this is a string.
    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    /// Whether Python would call the value true: not null, false, zero or empty.
    fn truthy(&self) -> bool {
        match self {
            Json::Null => false,
            Json::Bool(b) => *b,
            Json::Number(n) => n.as_f64() != Some(0.0),
            Json::String(s) => !s.is_empty(),
            Json::Array(a) => !a.is_empty(),
            Json::Object(o) => !o.is_empty(),
        }
    }

    /// The value as `json.dumps(value, ensure_ascii=False)` writes it.
    pub(super) fn dumps(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Number(n) => out.push_str(&n.to_string()),
            Json::String(s) => write_string(out, s),
            Json::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Object(entries) => {
                out.push('{');
                for (i, (key, value)) in entries.iter().enumerate() {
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
}

/// Writes `text` as a JSON string the way Python does with `ensure_ascii=False`:
/// only the quote, the backslash and the control characters are escaped.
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
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
}

type Rendered<T> = Result<T, String>;

/// The start of the generation prompt: the open assistant turn with the
/// empty think block that `reasoning_effort="off"` adds.
pub(super) const GENERATION_PROMPT: &str = "<|im_start|>assistant\n<think></think>";

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

/// The conversation as the template renders it, ending with the open
/// assistant turn.
///
/// # Errors
/// A message that says what the template would refuse.
pub(super) fn render(messages: &[Json], tools: &[Json]) -> Rendered<String> {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.");
    if !tools.is_empty() {
        out.push_str("\n\n");
        out.push_str(&render_tools(tools)?);
    }
    out.push_str("<|im_end|>\n");
    for message in order_tool_results(messages) {
        render_message(&mut out, message)?;
    }
    out.push_str(GENERATION_PROMPT);
    Ok(out)
}

fn render_tools(tools: &[Json]) -> Rendered<String> {
    let mut out = String::from(TOOLS_HEAD);
    for tool in tools {
        if !matches!(tool, Json::Object(_)) {
            return Err(format!(
                "Unexpected tool spec {}. Expected a function schema dict.",
                tool.dumps()
            ));
        }
        let wrapped = match (tool.get("type"), tool.get("function")) {
            (Some(Json::String(kind)), Some(_)) if kind == "function" => tool.dumps(),
            (_, Some(function)) => format!(
                "{{\"type\": \"function\", \"function\": {}}}",
                function.dumps()
            ),
            _ => format!("{{\"type\": \"function\", \"function\": {}}}", tool.dumps()),
        };
        out.push_str(&wrapped);
        out.push('\n');
    }
    out.push_str(TOOLS_TAIL);
    Ok(out)
}

/// The text of a message `content`: a string, or a list of strings and text
/// parts. Parts that are not text need a vision or audio model.
fn render_content(content: Option<&Json>) -> Rendered<String> {
    match content {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::String(text)) => Ok(text.clone()),
        Some(Json::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                match part {
                    Json::String(piece) => text.push_str(piece),
                    Json::Object(_) if part.get("type").and_then(Json::as_str) == Some("text") => {
                        if let Some(piece) = part.get("text").and_then(Json::as_str) {
                            text.push_str(piece);
                        }
                    }
                    _ => {
                        return Err(
                            "this model reads text only: a content part is not text".to_owned()
                        )
                    }
                }
            }
            Ok(text)
        }
        Some(other) => Ok(other.dumps()),
    }
}

/// The reasoning text of an assistant message: `reasoning_content`, else
/// `reasoning`, else nothing.
fn reasoning_of(message: &Json) -> String {
    let value = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"));
    let text = match value {
        None | Some(Json::Null) => String::new(),
        Some(Json::String(text)) => text.clone(),
        Some(Json::Array(items)) => items
            .iter()
            .map(|item| match item {
                Json::String(text) => text.clone(),
                other => other
                    .get("text")
                    .and_then(Json::as_str)
                    .map_or_else(|| other.dumps(), str::to_owned),
            })
            .collect(),
        Some(other) => other.dumps(),
    };
    text.trim().to_owned()
}

fn render_message(out: &mut String, message: &Json) -> Rendered<()> {
    let role = match message.get("role") {
        Some(Json::String(role)) => role.as_str(),
        _ => return Err("a message has no role".to_owned()),
    };
    match role {
        "system" | "developer" | "user" => {
            let role = if role == "developer" { "system" } else { role };
            let content = render_content(message.get("content"))?;
            out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
        }
        "assistant" => {
            let reasoning = reasoning_of(message);
            let content = render_content(message.get("content"))?;
            out.push_str("<|im_start|>assistant\n<think>");
            out.push_str(&reasoning);
            out.push_str("</think>");
            out.push_str(content.trim());
            if let Some(calls) = message.get("tool_calls").filter(|calls| calls.truthy()) {
                render_tool_calls(out, calls)?;
            }
            out.push_str("<|im_end|>\n");
        }
        "tool" => {
            let content = render_content(message.get("content"))?;
            out.push_str(&format!("<|im_start|>tool\n{content}\n<|im_end|>\n"));
        }
        other => {
            return Err(format!(
                "Unexpected message role {other}. Supported roles are system, developer, user, assistant and tool."
            ))
        }
    }
    Ok(())
}

fn render_tool_calls(out: &mut String, calls: &Json) -> Rendered<()> {
    let Json::Array(calls) = calls else {
        return Err("tool_calls must be an array".to_owned());
    };
    for call in calls {
        let (name, arguments) = match call.get("function") {
            Some(function @ Json::Object(_)) => (function.get("name"), function.get("arguments")),
            _ => (call.get("name"), call.get("arguments")),
        };
        let name = name.and_then(Json::as_str).unwrap_or("");
        out.push_str(&format!("<tool_call>\n<function={name}>\n"));
        // OpenAI clients send the arguments as a JSON string; the template
        // wants a mapping, so the string is read first.
        let parsed;
        let arguments = match arguments {
            Some(Json::String(text)) if !text.trim().is_empty() => {
                parsed = serde_json::from_str::<Json>(text)
                    .map_err(|e| format!("tool call arguments are not valid JSON: {e}"))?;
                Some(&parsed)
            }
            Some(Json::String(_) | Json::Null) | None => None,
            Some(other) => Some(other),
        };
        match arguments {
            None => {}
            Some(Json::Object(entries)) => {
                for (key, value) in entries {
                    let text = match value {
                        Json::String(text) => text.clone(),
                        other => other.dumps(),
                    };
                    out.push_str(&format!("<parameter={key}>\n{text}\n</parameter>\n"));
                }
            }
            Some(_) => return Err("Unexpected argument types. Expected dict.".to_owned()),
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(())
}

/// The messages in the order the template renders them: a run of tool
/// results goes in the order of the tool calls it answers, when every result
/// is text and names a call of the assistant message before it.
fn order_tool_results(messages: &[Json]) -> Vec<&Json> {
    let mut ordered: Vec<&Json> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<String> = Vec::new();
    let mut run: Vec<(Option<usize>, &Json)> = Vec::new();
    let mut unresolved = false;
    fn flush<'m>(
        ordered: &mut Vec<&'m Json>,
        run: &mut Vec<(Option<usize>, &'m Json)>,
        unresolved: &mut bool,
    ) {
        if !*unresolved {
            // A stable sort, as Jinja's `sort` is.
            run.sort_by_key(|(position, _)| *position);
        }
        ordered.extend(run.drain(..).map(|(_, message)| message));
        *unresolved = false;
    }
    for message in messages {
        let role = message.get("role").and_then(Json::as_str);
        if role != Some("tool") {
            flush(&mut ordered, &mut run, &mut unresolved);
            if role == Some("assistant") {
                call_ids = match message.get("tool_calls") {
                    Some(Json::Array(calls)) => calls
                        .iter()
                        .filter_map(|call| match call.get("id") {
                            Some(Json::String(id)) => Some(id.clone()),
                            Some(Json::Number(n)) => Some(n.to_string()),
                            _ => None,
                        })
                        .collect(),
                    _ => Vec::new(),
                };
            }
            ordered.push(message);
            continue;
        }
        let text_only = match message.get("content") {
            Some(Json::Array(parts)) => parts.iter().all(|part| {
                matches!(part, Json::String(_))
                    || part.get("type").and_then(Json::as_str) == Some("text")
            }),
            None | Some(Json::Null | Json::String(_)) => true,
            Some(_) => false,
        };
        if !text_only {
            unresolved = true;
        }
        let wanted = match message.get("tool_call_id") {
            Some(Json::String(id)) => Some(id.clone()),
            Some(Json::Number(n)) => Some(n.to_string()),
            _ => None,
        };
        let position = wanted.and_then(|id| call_ids.iter().position(|known| *known == id));
        if position.is_none() {
            unresolved = true;
        }
        run.push((position, message));
    }
    flush(&mut ordered, &mut run, &mut unresolved);
    ordered
}

// ---------------------------------------------------------------------------
// Tools of a request, and the calls of a reply

/// The JSON type each parameter of each tool declares: function name, then
/// parameter name. It turns the text of a parameter back into a value.
#[derive(Debug, Clone, Default, PartialEq)]
pub(in crate::serve) struct Schemas(HashMap<String, HashMap<String, String>>);

impl Schemas {
    pub(in crate::serve) fn into_map(self) -> HashMap<String, HashMap<String, String>> {
        self.0
    }

    pub(super) fn from_tools(tools: &[Json]) -> Self {
        let mut functions = HashMap::new();
        for tool in tools {
            let function = tool.get("function").unwrap_or(tool);
            let Some(name) = function.get("name").and_then(Json::as_str) else {
                continue;
            };
            let mut types = HashMap::new();
            if let Some(Json::Object(properties)) = function
                .get("parameters")
                .and_then(|parameters| parameters.get("properties"))
            {
                for (key, schema) in properties {
                    let kind = match schema.get("type") {
                        Some(Json::String(kind)) => Some(kind.clone()),
                        // `["string", "null"]` is a string for our purpose.
                        Some(Json::Array(kinds)) => kinds
                            .iter()
                            .filter_map(Json::as_str)
                            .find(|kind| *kind != "null")
                            .map(str::to_owned),
                        _ => None,
                    };
                    if let Some(kind) = kind {
                        types.insert(key.clone(), kind);
                    }
                }
            }
            functions.insert(name.to_owned(), types);
        }
        Self(functions)
    }

    /// The value of a parameter from its text: a string when the tool says
    /// so, else the JSON the text holds, else the text itself.
    fn value(&self, function: &str, parameter: &str, text: &str) -> Json {
        let declared = self
            .0
            .get(function)
            .and_then(|types| types.get(parameter))
            .map(String::as_str);
        if declared == Some("string") {
            return Json::String(text.to_owned());
        }
        match serde_json::from_str::<Json>(text) {
            Ok(Json::String(_)) | Err(_) => Json::String(text.to_owned()),
            Ok(value) => value,
        }
    }
}

/// One tool call read from a reply.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ToolCall {
    pub(super) name: String,
    /// The arguments as a JSON object text, the form OpenAI clients expect.
    pub(super) arguments: String,
}

/// Reads the body between `<tool_call>` and `</tool_call>`:
/// `<function=NAME>` and a `<parameter=KEY>` block for each argument.
fn parse_call(body: &str, schemas: &Schemas) -> Option<ToolCall> {
    let rest = body.trim_start().strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let mut entries = Vec::new();
    while let Some(start) = rest.find("<parameter=") {
        let after = &rest[start + "<parameter=".len()..];
        let (key, after) = after.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        // The template writes a newline after the opening tag and before
        // the closing one.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        entries.push((key.to_owned(), schemas.value(name, key, value)));
        rest = after;
    }
    Some(ToolCall {
        name: name.to_owned(),
        arguments: Json::Object(entries).dumps(),
    })
}

/// A piece of a reply: text for the reader, or a tool call.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Piece {
    Text(String),
    Call(ToolCall),
}

pub(super) const CALL_OPEN: &str = "<tool_call>";
pub(super) const CALL_CLOSE: &str = "</tool_call>";

/// Splits the text of a reply, as it arrives, into content and tool calls.
///
/// The content has its leading and trailing whitespace taken off, as the
/// template does when it writes the reply back into a conversation, so that
/// the tokens of the reply match the tokens of the next prompt.
#[derive(Debug)]
pub(super) struct ReplyParser {
    schemas: Schemas,
    buffer: String,
    in_call: bool,
    /// Whitespace at the start of the reply or after a call is dropped.
    skip_space: bool,
}

impl ReplyParser {
    pub(super) fn new(schemas: Schemas) -> Self {
        Self {
            schemas,
            buffer: String::new(),
            in_call: false,
            skip_space: true,
        }
    }

    /// Takes the next text of the reply and returns what is ready.
    pub(super) fn push(&mut self, text: &str) -> Vec<Piece> {
        self.buffer.push_str(text);
        let mut pieces = Vec::new();
        loop {
            if self.in_call {
                let Some(at) = self.buffer.find(CALL_CLOSE) else {
                    return pieces;
                };
                let body: String = self.buffer.drain(..at).collect();
                self.buffer.drain(..CALL_CLOSE.len());
                self.in_call = false;
                self.skip_space = true;
                pieces.push(match parse_call(&body, &self.schemas) {
                    Some(call) => Piece::Call(call),
                    // A call the parser cannot read stays visible as text.
                    None => Piece::Text(format!("{CALL_OPEN}{body}{CALL_CLOSE}")),
                });
                continue;
            }
            if self.skip_space {
                let kept = self.buffer.trim_start().len();
                self.buffer.drain(..self.buffer.len() - kept);
                if self.buffer.is_empty() {
                    return pieces;
                }
                self.skip_space = false;
            }
            if let Some(at) = self.buffer.find(CALL_OPEN) {
                let before: String = self.buffer.drain(..at).collect();
                self.buffer.drain(..CALL_OPEN.len());
                self.in_call = true;
                let before = before.trim_end();
                if !before.is_empty() {
                    pieces.push(Piece::Text(before.to_owned()));
                }
                continue;
            }
            let hold = self.held_len();
            let release = self.buffer.len() - hold;
            if release > 0 {
                pieces.push(Piece::Text(self.buffer.drain(..release).collect()));
            }
            return pieces;
        }
    }

    /// The length of the end of the buffer that is not ready: a start of the
    /// opening tag, and the whitespace before it or before more text.
    fn held_len(&self) -> usize {
        let mut tag = 0;
        for (end, _) in CALL_OPEN.char_indices().skip(1) {
            if self.buffer.ends_with(&CALL_OPEN[..end]) {
                tag = end;
            }
        }
        let before = self.buffer[..self.buffer.len() - tag].trim_end();
        self.buffer.len() - before.len()
    }

    /// Ends the reply and returns what was held back.
    pub(super) fn finish(&mut self) -> Vec<Piece> {
        let mut rest = std::mem::take(&mut self.buffer);
        if self.in_call {
            // The reply ended inside a call: keep the text.
            rest.insert_str(0, CALL_OPEN);
            self.in_call = false;
        } else {
            rest.truncate(rest.trim_end().len());
        }
        if rest.is_empty() {
            Vec::new()
        } else {
            vec![Piece::Text(rest)]
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn list(text: &str) -> Vec<Json> {
        serde_json::from_str(text).unwrap()
    }

    const HEAD: &str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
    const OPEN: &str = "<|im_start|>assistant\n<think></think>";

    #[test]
    fn one_user_message_gets_the_system_block_and_the_open_turn() {
        let text = render(&list(r#"[{"role":"user","content":"Hi"}]"#), &[]).unwrap();
        assert_eq!(
            text,
            format!("{HEAD}<|im_start|>user\nHi<|im_end|>\n{OPEN}")
        );
    }

    #[test]
    fn a_conversation_keeps_its_system_message_and_trims_the_reply_it_replays() {
        let messages = list(
            r#"[{"role":"developer","content":"Be brief."},
                {"role":"user","content":[{"type":"text","text":"a"},"b"]},
                {"role":"assistant","content":"  c \n"},
                {"role":"user","content":"d"}]"#,
        );
        assert_eq!(
            render(&messages, &[]).unwrap(),
            format!(
                "{HEAD}<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nab<|im_end|>\n{OPEN}c<|im_end|>\n<|im_start|>user\nd<|im_end|>\n{OPEN}"
            )
        );
    }

    #[test]
    fn tools_are_listed_in_the_system_block_as_the_template_writes_them() {
        let tools = list(
            r#"[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#,
        );
        let messages = list(r#"[{"role":"user","content":"Weather in Paris?"}]"#);
        let want = concat!(
            "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n",
            "You may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Weather\", ",
            "\"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, ",
            "\"required\": [\"city\"]}}}\n",
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n",
            "{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
            "<|im_start|>user\nWeather in Paris?<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>",
        );
        assert_eq!(render(&messages, &tools).unwrap(), want);
    }

    #[test]
    fn a_bare_function_schema_is_wrapped_like_the_template_wraps_it() {
        let wrapped = list(r#"[{"function":{"name":"f"}}]"#);
        let bare = list(r#"[{"name":"f"}]"#);
        let user = list(r#"[{"role":"user","content":"x"}]"#);
        let one = render(&user, &wrapped).unwrap();
        let two = render(&user, &bare).unwrap();
        assert!(one.contains(
            "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\"}}\n</tools>"
        ));
        assert!(two.contains(
            "<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\"}}\n</tools>"
        ));
    }

    #[test]
    fn a_tool_call_and_its_result_are_written_back_as_the_template_writes_them() {
        let messages = list(
            r#"[{"role":"user","content":"W?"},
                {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function",
                  "function":{"name":"get_weather","arguments":"{\"city\": \"Paris\", \"days\": 2}"}}]},
                {"role":"tool","tool_call_id":"c1","content":"Sunny"}]"#,
        );
        assert_eq!(
            render(&messages, &[]).unwrap(),
            format!(
                "{HEAD}<|im_start|>user\nW?<|im_end|>\n{OPEN}<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nSunny\n<|im_end|>\n{OPEN}"
            )
        );
    }

    #[test]
    fn arguments_that_are_not_strings_are_written_the_way_python_writes_json() {
        let messages = list(
            r#"[{"role":"assistant","tool_calls":[{"id":"x","function":{"name":"f",
                "arguments":"{\"o\":{\"b\":[1,2.5,true,null],\"a\":\"é\\\"\\n\"}}"}}]}]"#,
        );
        let text = render(&messages, &[]).unwrap();
        assert!(
            text.contains(
                "<parameter=o>\n{\"b\": [1, 2.5, true, null], \"a\": \"é\\\"\\n\"}\n</parameter>\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn results_of_one_call_round_go_in_the_order_of_the_calls() {
        let call = r#"{"role":"assistant","tool_calls":[{"id":"a","function":{"name":"f"}},{"id":"b","function":{"name":"f"}}]}"#;
        let ordered = list(&format!(
            r#"[{call},{{"role":"tool","tool_call_id":"b","content":"B"}},{{"role":"tool","tool_call_id":"a","content":"A"}}]"#
        ));
        let text = render(&ordered, &[]).unwrap();
        let (a, b) = (
            text.find("tool\nA\n").unwrap(),
            text.find("tool\nB\n").unwrap(),
        );
        assert!(a < b, "{text}");
        // A result that names no call of the message keeps the input order.
        let unknown = list(&format!(
            r#"[{call},{{"role":"tool","tool_call_id":"b","content":"B"}},{{"role":"tool","tool_call_id":"zz","content":"Z"}},{{"role":"tool","tool_call_id":"a","content":"A"}}]"#
        ));
        let text = render(&unknown, &[]).unwrap();
        let places: Vec<usize> = ["tool\nB\n", "tool\nZ\n", "tool\nA\n"]
            .iter()
            .map(|part| text.find(part).unwrap())
            .collect();
        assert!(places[0] < places[1] && places[1] < places[2], "{text}");
    }

    #[test]
    fn what_the_template_refuses_is_an_error() {
        let role = render(&list(r#"[{"role":"bot","content":"x"}]"#), &[]).unwrap_err();
        assert!(role.contains("Unexpected message role bot"), "{role}");
        let image =
            list(r#"[{"role":"user","content":[{"type":"image_url","image_url":{"url":"u"}}]}]"#);
        assert!(render(&image, &[]).unwrap_err().contains("text only"));
        let tool = render(
            &list(r#"[{"role":"user","content":"x"}]"#),
            &list(r#"["f"]"#),
        )
        .unwrap_err();
        assert!(tool.contains("Unexpected tool spec"), "{tool}");
        let args = list(
            r#"[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}]"#,
        );
        assert!(render(&args, &[]).unwrap_err().contains("Expected dict"));
    }

    fn schemas() -> Schemas {
        Schemas::from_tools(&list(
            r#"[{"type":"function","function":{"name":"edit","parameters":{"properties":{
                "path":{"type":"string"},"count":{"type":"integer"},"text":{"type":["string","null"]}}}}}]"#,
        ))
    }

    #[test]
    fn a_call_is_read_with_the_types_of_the_tool() {
        let body = "\n<function=edit>\n<parameter=path>\n/a b\n</parameter>\n<parameter=count>\n3\n</parameter>\n<parameter=text>\n3\n</parameter>\n</function>\n";
        let call = parse_call(body, &schemas()).unwrap();
        assert_eq!(call.name, "edit");
        assert_eq!(
            call.arguments,
            r#"{"path": "/a b", "count": 3, "text": "3"}"#
        );
    }

    #[test]
    fn without_a_declared_type_a_value_is_json_when_it_is_not_a_string() {
        let body = "<function=g>\n<parameter=a>\n3\n</parameter>\n<parameter=b>\nhello\n</parameter>\n<parameter=c>\n\"q\"\n</parameter>\n<parameter=d>\n[1, 2]\n</parameter>\n<parameter=e>\nx\n\n</parameter>\n</function>";
        let call = parse_call(body, &Schemas::default()).unwrap();
        assert_eq!(
            call.arguments,
            r#"{"a": 3, "b": "hello", "c": "\"q\"", "d": [1, 2], "e": "x\n"}"#
        );
        let none = parse_call("<function=h>\n</function>", &Schemas::default()).unwrap();
        assert_eq!(none.arguments, "{}");
        assert!(parse_call("no function here", &Schemas::default()).is_none());
    }

    fn run(parts: &[&str]) -> Vec<Piece> {
        let mut parser = ReplyParser::new(schemas());
        let mut pieces = Vec::new();
        for part in parts {
            pieces.extend(parser.push(part));
        }
        pieces.extend(parser.finish());
        pieces
    }

    fn text(pieces: &[Piece]) -> String {
        pieces
            .iter()
            .filter_map(|piece| match piece {
                Piece::Text(text) => Some(text.as_str()),
                Piece::Call(_) => None,
            })
            .collect()
    }

    #[test]
    fn content_loses_the_whitespace_at_both_ends() {
        let pieces = run(&["\n\n  Hello", " wor", "ld \n", "\n"]);
        assert_eq!(text(&pieces), "Hello world");
    }

    #[test]
    fn a_call_is_found_when_its_tag_arrives_in_pieces() {
        let pieces = run(&[
            "I will look. ",
            "<tool",
            "_call>\n<function=edit>\n<parameter=path>\nf.rs\n</parameter>\n</function>\n</tool_",
            "call>\n",
        ]);
        assert_eq!(text(&pieces), "I will look.");
        let calls: Vec<&ToolCall> = pieces
            .iter()
            .filter_map(|piece| match piece {
                Piece::Call(call) => Some(call),
                Piece::Text(_) => None,
            })
            .collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, r#"{"path": "f.rs"}"#);
    }

    #[test]
    fn two_calls_come_out_in_order_with_no_text_between() {
        let one = "<tool_call>\n<function=a>\n</function>\n</tool_call>";
        let two = "<tool_call>\n<function=b>\n</function>\n</tool_call>";
        let pieces = run(&[one, "\n", two]);
        let names: Vec<&str> = pieces
            .iter()
            .filter_map(|piece| match piece {
                Piece::Call(call) => Some(call.name.as_str()),
                Piece::Text(_) => None,
            })
            .collect();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(text(&pieces), "");
    }

    #[test]
    fn a_tag_that_is_only_nearly_a_call_is_text() {
        let pieces = run(&["a <tool", "s> b"]);
        assert_eq!(text(&pieces), "a <tools> b");
    }

    #[test]
    fn a_call_that_cannot_be_read_or_that_never_ends_stays_visible() {
        let bad = run(&["<tool_call>\nnot a call\n</tool_call>"]);
        assert_eq!(text(&bad), "<tool_call>\nnot a call\n</tool_call>");
        let open = run(&["x <tool_call>\n<function=f>"]);
        assert_eq!(text(&open), "x<tool_call>\n<function=f>");
    }

    #[test]
    fn a_call_the_model_wrote_is_rendered_back_to_the_same_text() {
        // The next prompt must hold the tokens of the reply, or the model
        // state cannot be reused: parse the reply, send it back as a client
        // would, and render it.
        let reply = "<tool_call>\n<function=edit>\n<parameter=text>\nline1\nline2\n</parameter>\n<parameter=count>\n3\n</parameter>\n<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>";
        let pieces = run(&[reply]);
        let [Piece::Call(call)] = &pieces[..] else {
            panic!("{pieces:?}");
        };
        let message = serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": call.name, "arguments": call.arguments}}],
        });
        let messages: Vec<Json> = vec![serde_json::from_value(message).unwrap()];
        let rendered = render(&messages, &[]).unwrap();
        assert!(
            rendered.contains(&format!("{OPEN}{reply}<|im_end|>\n")),
            "{rendered}"
        );
    }
}
