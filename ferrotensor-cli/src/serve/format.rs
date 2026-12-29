//! How a model writes a conversation: its chat template makes the prompt, and a
//! [`ReplyReader`] splits what it answers into text, reasoning and tool calls.

use super::{ApiError, ApiResult};
use ferrotensor_loader::chat_template::{ChatTemplate, JsonStyle, Value};
use ferrotensor_loader::Tokenizer;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

/// How the replies of a model mark what is not plain text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Style {
    /// Nothing but text.
    Plain,
    /// `<think>` around the reasoning and `<tool_call>` around a call, as JSON or as
    /// `<function=NAME>` with `<parameter=KEY>` blocks.
    Tagged,
    /// Muse Glimmer: a reply is several messages, each to a recipient that its
    /// header names, `self` for the reasoning and a tool's name for a call.
    Muse(Control),
}

/// The token ids that structure the messages of Muse Glimmer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Control {
    start: u32,
    message: u32,
    /// Ends a message of a turn that goes on.
    eom: u32,
    /// Ends the turn.
    eot: u32,
}

/// The chat format of a loaded model.
#[derive(Debug, Clone)]
pub(super) struct ChatFormat {
    template: ChatTemplate,
    /// Whether the template reads a `response_format`.
    response_format: bool,
    /// Whether the template reads `tools` or emits structured tool calls.
    tools: bool,
    style: Style,
}

/// The fields of a request body that the template sees, with their keys in order.
#[derive(Deserialize)]
struct Body {
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    /// More variables for the template, as other servers take them.
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

/// The prompt of a request and what is needed to read the reply.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Prompted {
    pub(super) text: String,
    pub(super) schemas: Schemas,
}

/// The parts of `message` as a template expects them: its text in one string, and the
/// arguments of its tool calls as an object, where the API has a string of JSON.
fn normal(message: &Value, index: usize, knows_developer: bool) -> ApiResult<Value> {
    let Value::Dict(pairs) = message else {
        return Err(ApiError::invalid(format!(
            "messages[{index}] must be an object"
        )));
    };
    let role = message.get("role").and_then(Value::as_str);
    if role.is_none() {
        return Err(ApiError::invalid(format!(
            "messages[{index}].role must be a string"
        )));
    }
    let mut out: Vec<(Arc<str>, Value)> = Vec::with_capacity(pairs.len() + 1);
    let mut content = Value::str("");
    for (key, value) in pairs.iter() {
        match (&**key, value) {
            ("role", Value::Str(r)) if !knows_developer && &**r == "developer" => {
                out.push((key.clone(), Value::str("system")));
            }
            ("content", Value::None | Value::Str(_)) => {
                if let Value::Str(_) = value {
                    content = value.clone();
                }
            }
            ("content", Value::List(parts)) => {
                let mut text = String::new();
                for part in parts.iter() {
                    let kind = part.get("type").and_then(Value::as_str);
                    let piece = part.get("text").and_then(Value::as_str);
                    let (Some("text" | "input_text" | "output_text"), Some(piece)) = (kind, piece)
                    else {
                        return Err(ApiError::invalid(format!(
                            "messages[{index}].content has a part that is not text; only text parts are supported"
                        )));
                    };
                    text.push_str(piece);
                }
                content = Value::str(text);
            }
            ("content", _) => {
                return Err(ApiError::invalid(format!(
                    "messages[{index}].content must be a string or an array of text parts"
                )))
            }
            ("tool_calls", Value::List(calls)) => {
                let calls = calls
                    .iter()
                    .map(|call| normal_call(call, index))
                    .collect::<ApiResult<Vec<_>>>()?;
                // An empty list means the same as none, and some templates look for
                // the key alone.
                if !calls.is_empty() {
                    out.push((key.clone(), Value::list(calls)));
                }
            }
            (_, Value::None) => {}
            _ => out.push((key.clone(), value.clone())),
        }
    }
    let at = out
        .iter()
        .position(|(k, _)| &**k == "role")
        .map_or(0, |i| i + 1);
    out.insert(at, (Arc::from("content"), content));
    Ok(Value::dict(out))
}

fn normal_call(call: &Value, index: usize) -> ApiResult<Value> {
    let wrong = || {
        ApiError::invalid(format!(
            "messages[{index}].tool_calls must hold functions with a name and arguments"
        ))
    };
    let (Value::Dict(fields), Some(Value::Dict(function))) = (call, call.get("function")) else {
        return Err(wrong());
    };
    let mut parsed = Vec::with_capacity(function.len());
    for (key, value) in function.iter() {
        let value = match (&**key, value) {
            ("arguments", Value::Str(text)) if text.trim().is_empty() => Value::dict::<&str>([]),
            ("arguments", Value::Str(text)) => serde_json::from_str(text).map_err(|e| {
                ApiError::invalid(format!(
                    "messages[{index}] has a tool call whose arguments are not valid JSON: {e}"
                ))
            })?,
            _ => value.clone(),
        };
        parsed.push((key.clone(), value));
    }
    let function = Value::dict(parsed);
    if function.get("name").and_then(Value::as_str).is_none() {
        return Err(wrong());
    }
    Ok(Value::dict(fields.iter().map(|(key, value)| {
        let value = if &**key == "function" {
            function.clone()
        } else {
            value.clone()
        };
        (key.clone(), value)
    })))
}

impl ChatFormat {
    /// The format of the model whose template is `template` with the text `source`.
    pub(super) fn new(template: ChatTemplate, source: &str, tokenizer: &Tokenizer) -> Self {
        let id = |token: &str| {
            let known = tokenizer.hf_tokenizer.as_ref();
            known.and_then(|t| t.token_to_id(token))
        };
        let control = || {
            Some(Control {
                start: id("<|start|>")?,
                message: id("<|message|>")?,
                eom: id("<|eom|>")?,
                eot: id("<|eot|>")?,
            })
        };
        let style = match control() {
            Some(control) if source.contains("<atem:function_calls>") => Style::Muse(control),
            _ if [THINK.0, CALL.0].iter().any(|tag| source.contains(tag)) => Style::Tagged,
            _ => Style::Plain,
        };
        let tools =
            source.contains("tools") || matches!(style, Style::Muse(_)) || source.contains(CALL.0);
        Self {
            template,
            response_format: source.contains("response_format"),
            tools,
            style,
        }
    }

    /// The prompt of a request body.
    pub(super) fn prompt(&self, body: &[u8]) -> ApiResult<Prompted> {
        let body: Body = serde_json::from_slice(body)
            .map_err(|e| ApiError::invalid(format!("the messages or tools are not valid: {e}")))?;
        let knows_developer = self.template.handles_developer_role();
        let messages = body
            .messages
            .iter()
            .enumerate()
            .map(|(i, m)| normal(m, i, knows_developer))
            .collect::<ApiResult<Vec<_>>>()?;
        let last = messages.last().and_then(|m| m.get("role"));
        if last.and_then(Value::as_str) == Some("assistant") {
            return Err(ApiError::invalid(
                "the last message must not have the role assistant",
            ));
        }
        if !self.tools {
            if body.tools.as_ref().is_some_and(|tools| !tools.is_empty()) {
                return Err(ApiError::invalid("tools is not supported by this model"));
            }
            if body
                .tool_choice
                .as_ref()
                .filter(|v| !matches!(v, Value::None))
                .is_some_and(|choice| choice.as_str() != Some("none"))
            {
                return Err(ApiError::invalid(
                    "tool_choice is not supported by this model",
                ));
            }
        }
        let choice = match &body.tool_choice {
            None | Some(Value::None) => "auto",
            Some(Value::Str(choice)) => choice,
            Some(_) => "a function",
        };
        let tools = match choice {
            "none" => Vec::new(),
            "auto" => body.tools.unwrap_or_default(),
            other => {
                return Err(ApiError::invalid(format!(
                    "tool_choice {other:?} is not supported: the model cannot be held to a call; use \"auto\" or \"none\""
                )))
            }
        };
        let schemas = Schemas::from_tools(&tools);
        let mut extra = match body.chat_template_kwargs {
            None | Some(Value::None) => Vec::new(),
            Some(Value::Dict(pairs)) => pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
            Some(_) => {
                return Err(ApiError::invalid("chat_template_kwargs must be an object"));
            }
        };
        if let Some(effort) = body.reasoning_effort.filter(|e| !matches!(e, Value::None)) {
            extra.push(("reasoning_effort".into(), effort));
        }
        if let Some(format) = body.response_format.filter(|f| !matches!(f, Value::None)) {
            let kind = format.get("type").and_then(Value::as_str).unwrap_or("");
            let shown = self.response_format && kind == "json_schema";
            if !shown && kind != "text" {
                return Err(ApiError::invalid(format!(
                    "response_format {kind:?} is not supported by this model"
                )));
            }
            if shown {
                extra.push(("response_format".into(), format));
            }
        }
        let tools = (!tools.is_empty()).then(|| Value::list(tools));
        let text = self
            .template
            .render(Value::list(messages), tools, extra)
            .map_err(|e| ApiError::invalid(format!("the chat template of the model: {e}")))?;
        Ok(Prompted { text, schemas })
    }

    /// A reader for the reply to `prompt`.
    pub(super) fn reader(&self, prompt: &Prompted, tokenizer: &Arc<Tokenizer>) -> ReplyReader {
        // A template that opens the thinking block itself leaves the model inside it.
        let thinking = prompt.text.trim_end().ends_with(THINK.0);
        ReplyReader {
            schemas: prompt.schemas.clone(),
            state: match self.style {
                Style::Plain => State::Plain,
                Style::Tagged => State::Tagged(Tagged {
                    inside: if thinking {
                        Inside::Think
                    } else {
                        Inside::Text
                    },
                    held: String::new(),
                    trim: true,
                }),
                Style::Muse(control) => State::Muse(Messages {
                    control,
                    at: At::Header(String::new()),
                    said: false,
                }),
            },
            ..ReplyReader::plain(tokenizer)
        }
    }
}

// ---------------------------------------------------------------------------
// The types of a request's tools

/// The JSON type each parameter of each tool declares, by the tool's name.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Schemas(HashMap<String, HashMap<String, String>>);

impl Schemas {
    pub(super) fn from_map(map: HashMap<String, HashMap<String, String>>) -> Self {
        Self(map)
    }

    fn from_tools(tools: &[Value]) -> Self {
        let mut functions = HashMap::new();
        for tool in tools {
            let function = tool.get("function").unwrap_or(tool);
            let Some(name) = function.get("name").and_then(Value::as_str) else {
                continue;
            };
            let properties = function.get("parameters").and_then(|p| p.get("properties"));
            let mut types = HashMap::new();
            if let Some(Value::Dict(properties)) = properties {
                for (key, schema) in properties.iter() {
                    let kind = match schema.get("type") {
                        Some(Value::Str(kind)) => Some(kind.to_string()),
                        // `["string", "null"]` is a string here.
                        Some(Value::List(kinds)) => {
                            let mut kinds = kinds.iter().filter_map(Value::as_str);
                            kinds.find(|kind| *kind != "null").map(str::to_owned)
                        }
                        _ => None,
                    };
                    types.extend(kind.map(|kind| (key.to_string(), kind)));
                }
            }
            functions.insert(name.to_owned(), types);
        }
        Self(functions)
    }

    /// The value of a parameter from its text: a string when the tool says so, else the
    /// JSON the text holds, else the text itself.
    fn value(&self, function: &str, parameter: &str, text: &str) -> Value {
        let types = self.0.get(function);
        let declared = types.and_then(|types| types.get(parameter));
        if declared.map(String::as_str) == Some("string") {
            return Value::str(text);
        }
        match serde_json::from_str::<Value>(text) {
            Ok(Value::Str(_)) | Err(_) => Value::str(text),
            Ok(value) => value,
        }
    }
}

/// The text of `arguments` as OpenAI clients expect it, a JSON object.
fn arguments(entries: Vec<(String, Value)>) -> String {
    let object = Value::dict(entries);
    object.to_json(&JsonStyle::default()).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Reading a reply

/// A piece of a reply, in the order the model wrote it.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Piece {
    /// Text for the user.
    Text(String),
    /// What the model thinks before it answers.
    Reasoning(String),
    /// A call of a tool, with its arguments as the text of a JSON object.
    Call { name: String, arguments: String },
}

/// Turns token ids into text as they come.
#[derive(Debug, Default)]
struct Detokenizer {
    /// The ids since the text was last cut.
    ids: Vec<u32>,
    /// How many of them are there for their effect on the ones after them, and their
    /// text is out already.
    before: usize,
}

impl Detokenizer {
    /// The text that `id` adds, held back while a character is incomplete.
    // The ids before are decoded again with it: some decoders put a space between two
    // tokens and drop the one in front of the first.
    fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> Result<String, String> {
        self.ids.push(id);
        let old = tokenizer.decode(&self.ids[..self.before])?;
        let new = tokenizer.decode(&self.ids)?;
        if new.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        let added = new.get(old.len()..).unwrap_or_default().to_owned();
        self.ids.drain(..self.before);
        self.before = self.ids.len();
        Ok(added)
    }

    /// Text that never became a whole character.
    fn finish(&mut self, tokenizer: &Tokenizer) -> Result<String, String> {
        let old = tokenizer.decode(&self.ids[..self.before])?;
        let new = tokenizer.decode(&self.ids)?;
        (self.ids, self.before) = (Vec::new(), 0);
        let stable = new.trim_end_matches('\u{FFFD}');
        let mut tail = stable.get(old.len()..).unwrap_or_default().to_owned();
        if new.len() > stable.len() {
            tail.push('\u{FFFD}');
        }
        Ok(tail)
    }
}

/// Special tag token re-inserted verbatim when the tokenizer omits it during decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SpecialTag {
    pub(super) id: u32,
    pub(super) text: &'static str,
}

/// Splits the tokens of a reply into [`Piece`]s.
pub(super) struct ReplyReader {
    tokenizer: Arc<Tokenizer>,
    text: Detokenizer,
    schemas: Schemas,
    special: Vec<SpecialTag>,
    state: State,
}

enum State {
    Plain,
    Tagged(Tagged),
    Muse(Messages),
}

impl ReplyReader {
    /// A reader that takes the whole reply for text.
    pub(super) fn plain(tokenizer: &Arc<Tokenizer>) -> Self {
        Self {
            tokenizer: Arc::clone(tokenizer),
            text: Detokenizer::default(),
            schemas: Schemas::default(),
            special: Vec::new(),
            state: State::Plain,
        }
    }

    /// A reader that parses `<think>` reasoning and `<tool_call>` blocks while
    /// preserving any token IDs in `special` that the tokenizer drops on decode.
    pub(super) fn tagged(
        tokenizer: &Arc<Tokenizer>,
        schemas: Schemas,
        special: Vec<SpecialTag>,
    ) -> Self {
        Self {
            tokenizer: Arc::clone(tokenizer),
            text: Detokenizer::default(),
            schemas,
            special,
            state: State::Tagged(Tagged {
                inside: Inside::Text,
                held: String::new(),
                trim: true,
            }),
        }
    }

    /// Takes the next token of the reply and returns what is ready.
    pub(super) fn push(&mut self, id: u32) -> Result<Vec<Piece>, String> {
        match &mut self.state {
            State::Plain => {
                let text = self.text.push(&self.tokenizer, id)?;
                Ok(plain(text))
            }
            State::Tagged(tagged) => {
                if let Some(tag) = self.special.iter().find(|tag| tag.id == id) {
                    let rest = self.text.finish(&self.tokenizer)?;
                    let mut pieces = tagged.push(&rest, &self.schemas);
                    pieces.extend(tagged.push(tag.text, &self.schemas));
                    return Ok(pieces);
                }
                let text = self.text.push(&self.tokenizer, id)?;
                Ok(tagged.push(&text, &self.schemas))
            }
            State::Muse(messages) => {
                let c = messages.control;
                if ![c.start, c.message, c.eom, c.eot].contains(&id) {
                    let text = self.text.push(&self.tokenizer, id)?;
                    return Ok(messages.push(&text));
                }
                let rest = self.text.finish(&self.tokenizer)?;
                let mut pieces = messages.push(&rest);
                pieces.extend(messages.control(id, &self.schemas));
                Ok(pieces)
            }
        }
    }

    /// Ends the reply and returns what was held back.
    pub(super) fn finish(&mut self) -> Result<Vec<Piece>, String> {
        let rest = self.text.finish(&self.tokenizer)?;
        Ok(match &mut self.state {
            State::Plain => plain(rest),
            State::Tagged(tagged) => {
                let mut pieces = tagged.push(&rest, &self.schemas);
                pieces.extend(tagged.finish());
                pieces
            }
            State::Muse(messages) => {
                let mut pieces = messages.push(&rest);
                pieces.extend(messages.end(&self.schemas));
                pieces
            }
        })
    }
}

fn plain(text: String) -> Vec<Piece> {
    if text.is_empty() {
        Vec::new()
    } else {
        vec![Piece::Text(text)]
    }
}

const THINK: (&str, &str) = ("<think>", "</think>");
const CALL: (&str, &str) = ("<tool_call>", "</tool_call>");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Inside {
    Text,
    Think,
    Call,
}

/// A reply with `<think>` and `<tool_call>` blocks.
#[derive(Debug)]
struct Tagged {
    inside: Inside,
    held: String,
    /// Whitespace at the start of a block or after one is dropped.
    trim: bool,
}

impl Tagged {
    fn push(&mut self, text: &str, schemas: &Schemas) -> Vec<Piece> {
        self.held.push_str(text);
        let mut pieces = Vec::new();
        loop {
            if self.trim && self.inside != Inside::Call {
                let kept = self.held.trim_start().len();
                self.held.drain(..self.held.len() - kept);
                if self.held.is_empty() {
                    return pieces;
                }
            }
            let ends: &[&str] = match self.inside {
                Inside::Text => &[THINK.0, CALL.0],
                Inside::Think => &[THINK.1],
                Inside::Call => &[CALL.1],
            };
            let found = ends
                .iter()
                .filter_map(|tag| self.held.find(tag).map(|at| (at, *tag)))
                .min();
            let Some((at, tag)) = found else {
                if self.inside == Inside::Call {
                    return pieces;
                }
                // Whitespace waits too: it is dropped when a tag or the end follows.
                let mut open = 0;
                for tag in ends {
                    for (end, _) in tag.char_indices().skip(1) {
                        if self.held.ends_with(&tag[..end]) {
                            open = open.max(end);
                        }
                    }
                }
                let ready = self.held[..self.held.len() - open].trim_end().len();
                // The start of a tag alone may still be the first text.
                if ready > 0 {
                    self.trim = false;
                    let text = self.held.drain(..ready).collect();
                    pieces.push(self.piece(text));
                }
                return pieces;
            };
            let before: String = self.held.drain(..at).collect();
            self.held.drain(..tag.len());
            if self.inside == Inside::Call {
                pieces.push(parse_call(&before, schemas).unwrap_or_else(|| {
                    // A call that cannot be read stays visible.
                    Piece::Text(format!("{}{before}{}", CALL.0, CALL.1))
                }));
            } else if !before.trim_end().is_empty() {
                let text = before.trim_end().to_owned();
                pieces.push(self.piece(text));
            }
            self.trim = true;
            self.inside = match tag {
                t if t == THINK.0 => Inside::Think,
                t if t == CALL.0 => Inside::Call,
                _ => Inside::Text,
            };
        }
    }

    fn piece(&self, text: String) -> Piece {
        match self.inside {
            Inside::Think => Piece::Reasoning(text),
            _ => Piece::Text(text),
        }
    }

    fn finish(&mut self) -> Vec<Piece> {
        let mut rest = std::mem::take(&mut self.held);
        if self.inside == Inside::Call {
            // The reply ended inside a call: its text stays visible.
            rest.insert_str(0, CALL.0);
        } else {
            rest.truncate(rest.trim_end().len());
        }
        if rest.is_empty() {
            return Vec::new();
        }
        vec![self.piece(rest)]
    }
}

/// The call between `<tool_call>` and `</tool_call>`: JSON with a name and arguments,
/// or `<function=NAME>` with a `<parameter=KEY>` block for each argument.
fn parse_call(body: &str, schemas: &Schemas) -> Option<Piece> {
    let body = body.trim();
    if body.starts_with('{') {
        let call: Value = serde_json::from_str(body).ok()?;
        let given = call.get("arguments").or_else(|| call.get("parameters"));
        let arguments = match given {
            Some(Value::Str(text)) => text.to_string(),
            Some(object @ Value::Dict(_)) => object.to_json(&JsonStyle::default()).ok()?,
            None => "{}".to_owned(),
            Some(_) => return None,
        };
        let name = call.get("name")?.as_str()?.to_owned();
        return Some(Piece::Call { name, arguments });
    }
    let (name, mut rest) = body.strip_prefix("<function=")?.split_once('>')?;
    let mut entries = Vec::new();
    while let Some(start) = rest.find("<parameter=") {
        let after = &rest[start + "<parameter=".len()..];
        let (key, after) = after.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        // The template writes a line end after the opening tag and before the closing.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        entries.push((key.to_owned(), schemas.value(name, key, value)));
        rest = after;
    }
    Some(Piece::Call {
        name: name.to_owned(),
        arguments: arguments(entries),
    })
}

/// Where a reply of Muse Glimmer stands.
#[derive(Debug, PartialEq)]
enum At {
    /// In a header, ` to=NAME`, before `<|message|>`.
    Header(String),
    /// In a message of reasoning.
    Reasoning,
    /// In a message for the user.
    Text,
    /// In a call of a tool, with the text so far.
    Call(String, String),
    /// Between two messages.
    Between,
}

/// A reply of Muse Glimmer, which is one message or several.
#[derive(Debug)]
struct Messages {
    control: Control,
    at: At,
    /// Whether an earlier message was for the user.
    said: bool,
}

impl Messages {
    fn push(&mut self, text: &str) -> Vec<Piece> {
        if text.is_empty() {
            return Vec::new();
        }
        match &mut self.at {
            At::Header(header) => {
                header.push_str(text);
                let header = std::mem::take(header);
                if let Some((to, text)) = begun(&header) {
                    let mut pieces = self.open(to);
                    pieces.extend(self.push(text));
                    return pieces;
                }
                self.at = At::Header(header);
            }
            At::Call(_, body) => body.push_str(text),
            At::Reasoning => return vec![Piece::Reasoning(text.to_owned())],
            At::Text => return vec![Piece::Text(text.to_owned())],
            At::Between => {}
        }
        Vec::new()
    }

    /// A control token.
    fn control(&mut self, id: u32, schemas: &Schemas) -> Vec<Piece> {
        if id == self.control.start {
            let pieces = self.end(schemas);
            self.at = At::Header(String::new());
            return pieces;
        }
        if id != self.control.message {
            return self.end(schemas);
        }
        let At::Header(header) = &mut self.at else {
            return Vec::new();
        };
        let header = std::mem::take(header);
        let to = header.split_once("to=").map_or("user", |(_, to)| to.trim());
        self.open(to)
    }

    /// The start of a message to `to`.
    fn open(&mut self, to: &str) -> Vec<Piece> {
        let mut pieces = Vec::new();
        self.at = match to {
            "self" => At::Reasoning,
            // An update while the model goes on is for the user as well.
            "user" | "commentary" | "" => {
                if self.said {
                    pieces.push(Piece::Text("\n\n".into()));
                }
                self.said = true;
                At::Text
            }
            tool => At::Call(tool.to_owned(), String::new()),
        };
        pieces
    }

    /// The end of a message.
    fn end(&mut self, schemas: &Schemas) -> Vec<Piece> {
        match std::mem::replace(&mut self.at, At::Between) {
            At::Call(tool, body) => {
                vec![parse_invoke(&tool, &body, schemas).unwrap_or(Piece::Text(body))]
            }
            _ => Vec::new(),
        }
    }
}

/// The recipient and the first text of a message whose `<|message|>` the model left out,
/// as it does once in a hundred replies or so (` to=self; we need to ...`), when `header`
/// has come to that text.
fn begun(header: &str) -> Option<(&str, &str)> {
    let header = header.trim_start();
    let after = header.strip_prefix("assistant").unwrap_or(header);
    let after = after.trim_start();
    if "assistant".starts_with(header) || "to=".starts_with(after) {
        return None;
    }
    let Some(to) = after.strip_prefix("to=") else {
        return Some(("user", after));
    };
    let ends = |c: char| c.is_whitespace() || ";,:()[]{}<>\"'".contains(c);
    let (to, text) = to.split_at(to.find(ends)?);
    let text = text.trim_start_matches(|c: char| c.is_whitespace() || ";,:".contains(c));
    (!text.is_empty()).then_some((to, text))
}

/// The call in a message of Muse Glimmer to `tool`: an `<atem:invoke name="NAME">` with
/// an `<atem:parameter name="KEY">` for each argument.
fn parse_invoke(tool: &str, body: &str, schemas: &Schemas) -> Option<Piece> {
    let after = body.split_once("<atem:invoke")?.1;
    let (head, mut rest) = after.split_once('>')?;
    let named = |head: &str| {
        let value = head.split_once("name=\"")?.1.split_once('"')?.0;
        Some(unescape(value))
    };
    let name = named(head).unwrap_or_else(|| tool.to_owned());
    let mut entries = Vec::new();
    while let Some((_, after)) = rest.split_once("<atem:parameter") {
        let (head, after) = after.split_once('>')?;
        let (value, after) = after.split_once("</atem:parameter>")?;
        let key = named(head)?;
        let value = schemas.value(&name, &key, value);
        entries.push((key, value));
        rest = after;
    }
    Some(Piece::Call {
        name,
        arguments: arguments(entries),
    })
}

/// An attribute without the escapes the template puts into one.
fn unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use ferrotensor_loader::tokenizer::byte_level_tokenizer_json;

    /// A tokenizer of the 256 bytes and the control tokens of the formats.
    fn tokenizer() -> Arc<Tokenizer> {
        let mut json = byte_level_tokenizer_json();
        let first = 300;
        let control = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
        json["added_tokens"] = control
            .iter()
            .enumerate()
            .map(|(i, token)| {
                serde_json::json!({"id": first + i, "content": token, "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false, "special": true})
            })
            .collect();
        let path = std::path::Path::new("tokenizer.json");
        let read = Tokenizer::from_json_text(path, &json.to_string(), None);
        Arc::new(read.expect("a tokenizer"))
    }

    const MUSE: &str =
        "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}\
        {% if tools %}<atem:function_calls>{% endif %}<|start|>assistant";
    const TAGS: &str = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}\
        {% if tools %}<tool_call>{% endif %}{% if think %}<think>\n{% endif %}";

    fn format(source: &str) -> (ChatFormat, Arc<Tokenizer>) {
        let tokenizer = tokenizer();
        let template = ChatTemplate::parse(source).expect("a template");
        (ChatFormat::new(template, source, &tokenizer), tokenizer)
    }

    const TOOLS: &str = r#""tools": [{"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"place": {"type": "string"},
        "days": {"type": ["integer", "null"]}, "tags": {"type": "array"}}}}}]"#;

    /// What the reader makes of `reply`, token by token, with neighbours of a kind put
    /// together.
    fn read(source: &str, more: &str, reply: &str) -> Vec<Piece> {
        let (format, tokenizer) = format(source);
        let tools = if format.tools {
            format!(", {TOOLS}")
        } else {
            String::new()
        };
        let body = format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}]{tools}{more}}}"#);
        let prompt = format.prompt(body.as_bytes()).expect("a prompt");
        let mut reader = format.reader(&prompt, &tokenizer);
        let ids = tokenizer.encode_continuation(reply).expect("ids");
        let mut pieces = Vec::new();
        for id in ids {
            pieces.extend(reader.push(id).expect("a token"));
        }
        pieces.extend(reader.finish().expect("the end"));
        let mut joined: Vec<Piece> = Vec::new();
        for piece in pieces {
            match (joined.last_mut(), piece) {
                (Some(Piece::Text(a)), Piece::Text(b)) => a.push_str(&b),
                (Some(Piece::Reasoning(a)), Piece::Reasoning(b)) => a.push_str(&b),
                (_, piece) => joined.push(piece),
            }
        }
        joined
    }

    fn text(t: &str) -> Piece {
        Piece::Text(t.into())
    }

    fn reasoning(t: &str) -> Piece {
        Piece::Reasoning(t.into())
    }

    fn call(arguments: &str) -> Piece {
        Piece::Call {
            name: "get_weather".into(),
            arguments: arguments.into(),
        }
    }

    #[test]
    fn a_reply_of_muse_is_read_message_by_message() {
        let invoke = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
            <atem:parameter name=\"place\">K\u{f6}ln \u{1f326}</atem:parameter>\n\
            <atem:parameter name=\"days\">2</atem:parameter>\n\
            <atem:parameter name=\"tags\">[\"a\", {\"b\": 1}]</atem:parameter>\n\
            <atem:parameter name=\"other\">true</atem:parameter>\n\
            </atem:invoke>\n</atem:function_calls>";
        let arguments =
            "{\"place\": \"K\u{f6}ln \u{1f326}\", \"days\": 2, \"tags\": [\"a\", {\"b\": 1}], \"other\": true}";
        let reply = format!(
            " to=self<|message|> Look it\nup. <|eom|><|start|>assistant to=commentary<|message|>One moment \u{1f326}\
             <|eom|><|start|>assistant to=get_weather<|message|>{invoke}<|eom|>\
             <|start|>assistant to=get_weather<|message|>{invoke}"
        );
        assert_eq!(
            read(MUSE, "", &reply),
            [
                reasoning(" Look it\nup. "),
                text("One moment \u{1f326}"),
                call(arguments),
                call(arguments),
            ]
        );
        // The plain answer, an answer after an update, and a call without arguments.
        assert_eq!(read(MUSE, "", " to=user<|message|>Hi."), [text("Hi.")]);
        assert_eq!(
            read(
                MUSE,
                "",
                " to=commentary<|message|>One.<|eom|><|start|>assistant to=user<|message|>Two."
            ),
            [text("One.\n\nTwo.")]
        );
        let bare = " to=now<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>";
        let now = Piece::Call {
            name: "now".into(),
            arguments: "{}".into(),
        };
        assert_eq!(read(MUSE, "", bare), [now]);
        // A call that cannot be read stays visible.
        let broken = " to=now<|message|>now please";
        assert_eq!(read(MUSE, "", broken), [text("now please")]);
    }

    #[test]
    fn a_message_of_muse_without_its_mark_is_read_as_well() {
        // The released model wrote the first two.
        let went_on = " to=self; we need to be thorough.\nLook.<|eom|><|start|>assistant to=user<|message|>Fine.";
        assert_eq!(
            read(MUSE, "", went_on),
            [reasoning("we need to be thorough.\nLook."), text("Fine.")]
        );
        let cut = " to=self[REDACTED]<|eom|><|start|>assistant to=user<|message|># Review";
        assert_eq!(
            read(MUSE, "", cut),
            [reasoning("[REDACTED]"), text("# Review")]
        );
        assert_eq!(read(MUSE, "", " to=user Hi."), [text("Hi.")]);
        // No recipient, at the start and in a later message.
        assert_eq!(read(MUSE, "", "At once."), [text("At once.")]);
        assert_eq!(
            read(
                MUSE,
                "",
                " to=self<|message|>Hm.<|eom|><|start|>assistant\n\nHi."
            ),
            [reasoning("Hm."), text("Hi.")]
        );
    }

    #[test]
    fn thinking_and_calls_in_tags_are_told_from_the_text() {
        let json = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"place\": \"K\u{f6}ln\", \"days\": 2}}\n</tool_call>";
        let blocks = "<tool_call>\n<function=get_weather>\n<parameter=place>\n7\n</parameter>\n<parameter=days>\n7\n</parameter>\n</function>\n</tool_call>";
        let reply =
            format!("<think>\nHm < 3 </ think\n</think>\n\nI look <b>.\n{json}\n{blocks} Done. \n");
        assert_eq!(
            read(TAGS, "", &reply),
            [
                reasoning("Hm < 3 </ think"),
                text("I look <b>."),
                call("{\"place\": \"K\u{f6}ln\", \"days\": 2}"),
                call("{\"place\": \"7\", \"days\": 7}"),
                text("Done."),
            ]
        );
        // A template that opens the block leaves the model inside it.
        let more = r#", "chat_template_kwargs": {"think": true}"#;
        assert_eq!(
            read(TAGS, more, "Hm.\n</think>\n\n5 < 6"),
            [reasoning("Hm."), text("5 < 6")]
        );
        // A call that cannot be read or does not end stays visible.
        let broken = "<tool_call>get</tool_call>a<tool_call>{\"name\"";
        assert_eq!(read(TAGS, "", broken), [text(broken)]);
    }

    #[test]
    fn a_model_without_tags_only_writes_text() {
        let source = "{% for m in messages %}{{ m.content }}{% endfor %}";
        let reply = " <think> a </think>\n";
        assert_eq!(read(source, "", reply), [text(reply)]);
    }

    fn prompt(body: &str) -> ApiResult<String> {
        let source = "{% for m in messages %}<{{ m.role }}|{{ m.content }}{% if m.tool_calls is defined %}|\
            {% for c in m.tool_calls %}{{ c.function.name }}{{ c.function.arguments.items() | list }}{% endfor %}{% endif %}>\
            {% endfor %}{{ tools | length if tools else 'no tools' }}{{ reasoning_effort }}{{ enable_thinking }}";
        format(source).0.prompt(body.as_bytes()).map(|p| p.text)
    }

    #[test]
    fn messages_reach_the_template_in_the_form_it_expects() {
        let body = format!(
            r#"{{"messages": [{{"role": "system", "content": [{{"type": "text", "text": "a"}}, {{"type": "text", "text": "b"}}]}},
                {{"role": "assistant", "content": null, "tool_calls": [{{"id": "1", "type": "function",
                    "function": {{"name": "f", "arguments": "{{\"z\": 1, \"a\": [2.0]}}"}}}},
                    {{"id": "2", "type": "function", "function": {{"name": "g", "arguments": ""}}}}]}},
                {{"role": "tool", "tool_call_id": "1", "content": "7"}}],
                "reasoning_effort": "low", "chat_template_kwargs": {{"enable_thinking": false}}, {TOOLS}}}"#
        );
        let want = "<system|ab><assistant||f[('z', 1), ('a', [2.0])]g[]><tool|7>1lowFalse";
        assert_eq!(prompt(&body).as_deref(), Ok(want));
        let none = body.replace(
            "\"reasoning_effort\"",
            "\"tool_choice\": \"none\", \"reasoning_effort\"",
        );
        let want = want.replace(">1low", ">no toolslow");
        assert_eq!(prompt(&none).as_deref(), Ok(&*want));
    }

    #[test]
    fn what_the_template_cannot_show_is_refused_with_a_reason() {
        let user = r#""messages": [{"role": "user", "content": "x"}]"#;
        for (body, reason) in [
            (format!("{{{user}, \"tool_choice\": \"required\"}}"), "tool_choice"),
            (
                format!("{{{user}, \"response_format\": {{\"type\": \"json_schema\"}}}}"),
                "response_format",
            ),
            (r#"{"messages": [{"content": "x"}]}"#.into(), "role"),
            (r#"{"messages": [{"role": "user", "content": 5}]}"#.into(), "content"),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}"#.into(),
                "not text",
            ),
            (r#"{"messages": [{"role": "assistant", "content": "x"}]}"#.into(), "last message"),
            (
                r#"{"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{"}}]},
                    {"role": "user", "content": "x"}]}"#
                    .into(),
                "not valid JSON",
            ),
        ] {
            let error = prompt(&body).expect_err("refused");
            assert_eq!(error.status, 400);
            assert!(error.message.contains(reason), "{}", error.message);
        }
        let refuses = "{{ raise_exception('roles must alternate') }}";
        let body = format!("{{{user}}}");
        let error = format(refuses)
            .0
            .prompt(body.as_bytes())
            .expect_err("refused");
        assert!(error.message.contains("roles must alternate"));
    }

    #[test]
    fn plain_template_without_tools_rejects_tools_and_tool_choice() {
        let chatml = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n";
        let think_only = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n<think>\n";
        let user = r#""messages": [{"role": "user", "content": "Hi"}]"#;
        for src in [chatml, think_only] {
            let fmt = format(src).0;
            let err_tools = fmt
                .prompt(format!(r#"{{{user}, {TOOLS}}}"#).as_bytes())
                .expect_err("tools must be rejected");
            assert_eq!(err_tools.status, 400);
            assert!(err_tools.message.contains("tools"), "{}", err_tools.message);

            let err_choice = fmt
                .prompt(format!(r#"{{{user}, "tool_choice": "auto"}}"#).as_bytes())
                .expect_err("tool_choice must be rejected");
            assert_eq!(err_choice.status, 400);
            assert!(
                err_choice.message.contains("tool_choice"),
                "{}",
                err_choice.message
            );

            let ok = fmt
                .prompt(format!(r#"{{{user}, "tools": [], "tool_choice": "none"}}"#).as_bytes())
                .expect("empty tools and tool_choice none must be allowed");
            assert!(ok.text.contains("Hi"));
        }
    }

    #[test]
    fn incomplete_utf8_bytes_wait_and_end_with_one_replacement_char() {
        use ferrotensor_loader::tokenizer::BYTE_LEVEL_FIRST_BYTE_ID;

        let tok = tokenizer();

        let mut whole = ReplyReader::plain(&tok);
        let ids = tok.encode_continuation("a😊b").expect("encode emoji");
        let mut joined = String::new();
        for id in ids {
            for piece in whole.push(id).expect("push") {
                let Piece::Text(text) = piece else {
                    panic!("expected plain text piece");
                };
                assert!(
                    !text.contains('\u{FFFD}'),
                    "unexpected replacement char mid-stream: {text:?}"
                );
                joined.push_str(&text);
            }
        }
        assert!(whole.finish().expect("finish").is_empty());
        assert_eq!(joined, "a😊b");

        let mut cut = ReplyReader::plain(&tok);
        let a_id = (b'a' as u32) + BYTE_LEVEL_FIRST_BYTE_ID;
        let lead = 0xF0 + BYTE_LEVEL_FIRST_BYTE_ID;
        let cont = 0x9F + BYTE_LEVEL_FIRST_BYTE_ID;
        assert_eq!(cut.push(a_id).expect("a"), [text("a")]);
        assert!(cut.push(lead).expect("lead").is_empty());
        assert!(cut.push(cont).expect("cont").is_empty());
        assert_eq!(cut.finish().expect("finish cut"), [text("\u{FFFD}")]);

        let mut looping = ReplyReader::plain(&tok);
        for _ in 0..64 {
            assert!(looping.push(lead).expect("lead").is_empty());
            assert!(looping.push(cont).expect("cont").is_empty());
        }
        assert_eq!(looping.finish().expect("finish loop"), [text("\u{FFFD}")]);
    }
}
