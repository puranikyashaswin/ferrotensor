//! The reading of a reply that may hold tool calls, while it arrives.

use super::tools::{CallSyntax, ToolForm};
use serde::de::IgnoredAny;
use serde_json::{Deserializer, Value};
use std::collections::HashMap;

/// The tag before a call, for a model that writes its calls in tags.
pub const CALL_OPEN: &str = "<tool_call>";
/// The tag after a call.
pub const CALL_CLOSE: &str = "</tool_call>";
const THOUGHT_OPEN: &str = "<think>";
const THOUGHT_CLOSE: &str = "</think>";
const FENCE: &str = "```";
/// The token with which Llama 3 begins a call. Most tokenizers leave it out of
/// the text.
const PYTHON_TAG: &str = "<|python_tag|>";

/// The longest language name after the backticks of a code block in which a
/// call is looked for.
const MAX_FENCE_LABEL: usize = 16;

/// The functions that a request offers, with the JSON type that each declares
/// for its parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OfferedTools(HashMap<String, HashMap<String, String>>);

impl OfferedTools {
    /// Reads the `tools` of a request, each in the form of the chat completions
    /// API or as a bare function schema. Entries without a name are left out.
    #[must_use]
    pub fn new(tools: &Value) -> Self {
        let mut functions = HashMap::new();
        for tool in tools.as_array().into_iter().flatten() {
            let function = tool.get("function").unwrap_or(tool);
            let Some(name) = function.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut types = HashMap::new();
            let properties = function.get("parameters").and_then(|p| p.get("properties"));
            if let Some(Value::Object(properties)) = properties {
                for (key, schema) in properties {
                    let kind = match schema.get("type") {
                        Some(Value::String(kind)) => Some(kind.clone()),
                        // `["string", "null"]` is a string for our purpose.
                        Some(Value::Array(kinds)) => kinds
                            .iter()
                            .filter_map(Value::as_str)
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

    fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// The JSON text of a parameter that the model wrote without quotes: a
    /// string when the tool says so, else the JSON that the text is, else a
    /// string.
    fn json_of(&self, function: &str, parameter: &str, text: &str) -> String {
        let declared = self.0.get(function).and_then(|types| types.get(parameter));
        let is_json = declared.is_none_or(|kind| kind != "string")
            && !text.trim_start().starts_with('"')
            && serde_json::from_str::<IgnoredAny>(text).is_ok();
        if is_json {
            text.trim().to_owned()
        } else {
            json_string(text)
        }
    }
}

/// `text` as a JSON string.
fn json_string(text: &str) -> String {
    Value::from(text).to_string()
}

/// One tool call of a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// The name of the function.
    pub name: String,
    /// The arguments as the text of a JSON object, the form that clients
    /// expect.
    pub arguments: String,
}

/// A piece of a reply: text for the reader, or a tool call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplyPiece {
    /// Text of the answer, as the model wrote it.
    Text(String),
    /// The white space before a call that follows at once. The templates write
    /// it themselves, so it is no part of the answer, but a stop string may
    /// stand in it.
    Space(String),
    /// A whole call.
    Call(ToolCall),
}

/// Splits the text of a reply, as it arrives, into content and tool calls.
///
/// Text goes out as soon as it cannot be the start of a call. A call comes out
/// whole, once its JSON is known to be good: what turns out to be no call comes
/// back as the text that it was, byte for byte, and a part of the arguments
/// could not be taken back.
///
/// Tagged calls are taken with any name. JSON without tags is a call only when
/// it stands on a line of its own or in a code block, names a function that the
/// request offers and has nothing but the parts of a call, in any order. A list
/// of such objects is as many calls.
///
/// Some models open a thought and call a tool without closing it. Tagged calls
/// in an open thought are calls when the reply ends with them, and the thought
/// is closed before them, as the templates do. When anything else follows, the
/// model only thought of them.
#[derive(Debug)]
pub struct ReplyReader {
    syntax: CallSyntax,
    one_call: bool,
    tools: OfferedTools,
    /// Text that has not gone out yet, from the start of what `place` names.
    buffer: String,
    place: Place,
    /// The white space before what `place` names, unless that is text. It is
    /// text again when no call comes of it.
    space: String,
    /// Nothing but white space came since the last call.
    after_call: bool,
    /// The tagged calls that were read in an open thought, while nothing else
    /// has followed them.
    in_thought: Option<ThoughtCalls>,
    /// A thought can only open the reply.
    may_think: bool,
    /// Only white space stands before the buffer on its line.
    line_start: bool,
    block: CodeBlock,
    ended: bool,
}

/// What the buffer holds.
#[derive(Debug)]
enum Place {
    Text,
    Thought,
    /// The body of a call, after `<tool_call>`.
    Tagged(ObjectScan),
    /// What follows a tagged call in an open thought.
    AfterThoughtCall,
    /// JSON that has begun like a call; `before` is the line that opened its
    /// code block, or the tag before it.
    Untagged {
        scan: ObjectScan,
        before: String,
    },
}

/// Tagged calls in an open thought, and the text that they are if they are none.
#[derive(Debug, Default)]
struct ThoughtCalls {
    calls: Vec<ToolCall>,
    text: String,
}

/// The code block that the text is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodeBlock {
    None,
    /// Its opening line went out as text.
    Shown,
    /// It holds calls, so its closing line is dropped as the opening one was.
    Calls,
}

/// What comes next in the buffer while it is text.
enum Next {
    /// Nothing yet: the text can go out up to here.
    Text(usize),
    /// `<tool_call>` at this place.
    Tag(usize),
    /// JSON that begins like a call. The text before it ends at `text`, the
    /// object begins at `object`.
    Object { text: usize, object: usize },
    /// The line that closes a code block of calls.
    BlockEnd(usize),
}

impl ReplyReader {
    /// A reader for the reply to `prompt`, in which `tools` were offered.
    ///
    /// The prompt tells whether the reply is inside a thought already, may open
    /// one or cannot.
    #[must_use]
    pub fn new(form: ToolForm, tools: OfferedTools, prompt: &str) -> Self {
        let turn = prompt.trim_end();
        let starts_in_thought = turn.ends_with(THOUGHT_OPEN);
        Self {
            syntax: form.syntax,
            one_call: form.one_call,
            tools,
            buffer: String::new(),
            place: if starts_in_thought {
                Place::Thought
            } else {
                Place::Text
            },
            space: String::new(),
            after_call: false,
            in_thought: None,
            may_think: !starts_in_thought && !turn.ends_with(THOUGHT_CLOSE),
            line_start: true,
            block: CodeBlock::None,
            ended: false,
        }
    }

    /// Whether the reply had its one call, where only one is allowed. The rest
    /// of the reply is not read, so the model can stop.
    #[must_use]
    pub fn ended(&self) -> bool {
        self.ended
    }

    /// Takes the next text of the reply and returns what is ready.
    pub fn push(&mut self, text: &str) -> Vec<ReplyPiece> {
        let mut pieces = Vec::new();
        if !self.ended {
            self.buffer.push_str(text);
            while self.step(&mut pieces) {}
        }
        pieces
    }

    /// Ends the reply and returns what was held back. `cut_off` says that a
    /// limit ended it and not the model: then a call without its closing tag is
    /// not whole.
    pub fn finish(&mut self, cut_off: bool) -> Vec<ReplyPiece> {
        let mut pieces = Vec::new();
        while !self.buffer.is_empty() || !matches!(self.place, Place::Text | Place::Thought) {
            let rest = std::mem::take(&mut self.buffer);
            match std::mem::replace(&mut self.place, Place::Text) {
                Place::Text if self.after_call && rest.trim_start().is_empty() => {}
                Place::Text | Place::Thought => add_text(&mut pieces, &rest),
                Place::Untagged { before, .. } => {
                    self.not_a_call(&mut pieces, &format!("{before}{rest}"));
                }
                Place::AfterThoughtCall => {
                    let ThoughtCalls { calls, text } = self.in_thought.take().unwrap_or_default();
                    if !cut_off && rest.trim_start().is_empty() {
                        self.close_thought(&mut pieces);
                        self.add_calls(&mut pieces, calls, 0);
                    } else {
                        self.not_a_call(&mut pieces, &format!("{text}{rest}"));
                    }
                }
                Place::Tagged(scan) => {
                    let thought = self.in_thought.take();
                    let is_thought = thought.is_some();
                    let ThoughtCalls { mut calls, text } = thought.unwrap_or_default();
                    if let Scan::End(end) = scan.found {
                        if !cut_off && CALL_CLOSE.starts_with(rest[end..].trim()) {
                            if let Some(last) = json_calls(&rest[..end]) {
                                calls.extend(last);
                                if is_thought {
                                    self.close_thought(&mut pieces);
                                }
                                self.add_calls(&mut pieces, calls, 0);
                                continue;
                            }
                        }
                    }
                    let end = rest.find(CALL_CLOSE).map_or(rest.len(), |at| {
                        // More calls may follow the one that is broken.
                        at + CALL_CLOSE.len()
                    });
                    self.not_a_call(&mut pieces, &format!("{text}{CALL_OPEN}{}", &rest[..end]));
                    self.buffer = rest[end..].to_owned();
                    if is_thought {
                        self.place = Place::Thought;
                    }
                    while self.step(&mut pieces) {}
                }
            }
        }
        pieces
    }

    /// Reads on in the buffer; `false` when it needs more text.
    fn step(&mut self, pieces: &mut Vec<ReplyPiece>) -> bool {
        match self.place {
            Place::Text => self.step_text(pieces),
            Place::Thought => self.step_thought(pieces),
            Place::Tagged(_) => self.step_tagged(pieces),
            Place::AfterThoughtCall => self.step_after_thought_call(pieces),
            Place::Untagged { .. } => self.step_untagged(pieces),
        }
    }

    fn step_text(&mut self, pieces: &mut Vec<ReplyPiece>) -> bool {
        if self.may_think {
            let start = self.buffer.trim_start();
            if start.starts_with(THOUGHT_OPEN) {
                self.may_think = false;
                self.place = Place::Thought;
                return true;
            }
            if THOUGHT_OPEN.starts_with(start) {
                return false;
            }
            self.may_think = false;
        }
        match self.next_in_text() {
            Next::Text(end) => {
                self.release(pieces, end);
                false
            }
            Next::Tag(at) => {
                self.hold_space(pieces, at);
                self.buffer.drain(..CALL_OPEN.len());
                self.place = Place::Tagged(ObjectScan::default());
                true
            }
            Next::Object { text, object } => {
                self.hold_space(pieces, text);
                self.place = Place::Untagged {
                    scan: ObjectScan::default(),
                    before: self.buffer.drain(..object - text).collect(),
                };
                true
            }
            Next::BlockEnd(at) => {
                if self.after_call && self.buffer[..at].trim_start().is_empty() {
                    self.buffer.drain(..at);
                } else {
                    self.release(pieces, at);
                }
                self.buffer.drain(..FENCE.len());
                true
            }
        }
    }

    /// Gives out the first `end` bytes of the buffer as text.
    fn release(&mut self, pieces: &mut Vec<ReplyPiece>, end: usize) {
        if end > 0 {
            self.after_call = false;
            add_text(pieces, &self.buffer[..end]);
            self.buffer.drain(..end);
        }
    }

    /// Gives out the text of the first `end` bytes of the buffer and keeps the
    /// white space at its end, until it is known whether a call follows.
    fn hold_space(&mut self, pieces: &mut Vec<ReplyPiece>, end: usize) {
        let text = self.buffer[..end].trim_end().len();
        self.release(pieces, text);
        self.space = self.buffer.drain(..end - text).collect();
    }

    /// Ends the thought before its calls. An open one would stay in the prompt
    /// for good: the templates leave out earlier thoughts by their closing tag.
    fn close_thought(&mut self, pieces: &mut Vec<ReplyPiece>) {
        let space = std::mem::take(&mut self.space);
        let space = if space.is_empty() { "\n" } else { &space };
        add_text(pieces, &format!("{space}{THOUGHT_CLOSE}"));
    }

    /// Gives back what was held, since it is no call.
    fn not_a_call(&mut self, pieces: &mut Vec<ReplyPiece>, held: &str) {
        self.after_call = false;
        let space = std::mem::take(&mut self.space);
        add_text(pieces, &format!("{space}{held}"));
    }

    /// Looks for the start of a call. `line_start` and `block` are left as they
    /// are at the end of the text that can go out.
    fn next_in_text(&mut self) -> Next {
        let tags = self.syntax != CallSyntax::BareJson;
        let untagged = self.syntax != CallSyntax::TaggedFunction;
        let (mut line_start, mut block) = (self.line_start, self.block);
        let (mut at, mut ready) = (0, 0);
        while let Some(c) = self.buffer[at..].chars().next() {
            let rest = &self.buffer[at..];
            if tags && c == '<' {
                if rest.starts_with(CALL_OPEN) {
                    return Next::Tag(at);
                }
                if CALL_OPEN.starts_with(rest) {
                    break;
                }
            }
            if untagged && line_start && c == '<' {
                if let Some(after) = rest.strip_prefix(PYTHON_TAG) {
                    let object = after.trim_start();
                    match self.object_head(object) {
                        Head::Open => break,
                        Head::Call => {
                            return Next::Object {
                                text: at,
                                object: self.buffer.len() - object.len(),
                            }
                        }
                        Head::Other => {}
                    }
                } else if PYTHON_TAG.starts_with(rest) {
                    break;
                }
            }
            let mut width = c.len_utf8();
            if untagged && line_start && c == '`' {
                if rest.starts_with(FENCE) {
                    width = FENCE.len();
                    block = match block {
                        CodeBlock::Shown => CodeBlock::None,
                        CodeBlock::Calls => {
                            self.block = CodeBlock::None;
                            return Next::BlockEnd(at);
                        }
                        CodeBlock::None => {
                            let Some(object) = block_body(rest) else {
                                break;
                            };
                            match self.object_head(object) {
                                Head::Open => break,
                                Head::Call => {
                                    return Next::Object {
                                        text: at,
                                        object: self.buffer.len() - object.len(),
                                    }
                                }
                                Head::Other => CodeBlock::Shown,
                            }
                        }
                    };
                } else if FENCE.starts_with(rest) {
                    break;
                }
            }
            if untagged && line_start && matches!(c, '{' | '[') && block != CodeBlock::Shown {
                match self.object_head(rest) {
                    Head::Open => break,
                    Head::Call => {
                        return Next::Object {
                            text: at,
                            object: at,
                        }
                    }
                    Head::Other => {}
                }
            }
            at += width;
            if c == '\n' {
                line_start = true;
            } else if !c.is_whitespace() {
                line_start = false;
            }
            if !c.is_whitespace() {
                ready = at;
                (self.line_start, self.block) = (line_start, block);
            }
        }
        Next::Text(ready)
    }

    /// Whether `text` starts with an object, or a list of objects, whose first
    /// keys are those of a call, up to its arguments or the name of a function
    /// that is offered.
    fn object_head(&self, text: &str) -> Head {
        let text = text.strip_prefix('[').map_or(text, str::trim_start);
        if text.is_empty() {
            return Head::Open;
        }
        let Some(mut rest) = text.strip_prefix('{') else {
            return Head::Other;
        };
        loop {
            let (key, after) = match short_string(rest) {
                Short::Whole(key, after) => (key, after.trim_start()),
                Short::Open(_) => return Head::Open,
                Short::Other => return Head::Other,
            };
            if after.is_empty() {
                return Head::Open;
            }
            let Some(value) = after.strip_prefix(':') else {
                return Head::Other;
            };
            rest = match (key, short_string(value)) {
                ("name" | "function", Short::Whole(name, _)) if self.tools.has(name) => {
                    return Head::Call
                }
                ("name" | "function", Short::Open(start)) => {
                    let possible = self.tools.0.keys().any(|name| name.starts_with(start));
                    return if possible { Head::Open } else { Head::Other };
                }
                ("type" | "id", Short::Whole(_, after)) => after.trim_start(),
                ("type" | "id", Short::Open(_)) => return Head::Open,
                // The name may stand last. It is looked at when the object is whole.
                ("arguments" | "parameters", _) => return Head::Call,
                _ => return Head::Other,
            };
            if rest.is_empty() {
                return Head::Open;
            }
            let Some(next) = rest.strip_prefix(',') else {
                return Head::Other;
            };
            rest = next;
        }
    }

    fn step_thought(&mut self, pieces: &mut Vec<ReplyPiece>) -> bool {
        let tags = self.syntax != CallSyntax::BareJson;
        let close = self.buffer.find(THOUGHT_CLOSE);
        let call = self.buffer.find(CALL_OPEN).filter(|_| tags);
        if let Some(at) = call.filter(|at| close.is_none_or(|close| *at < close)) {
            self.hold_space(pieces, at);
            self.buffer.drain(..CALL_OPEN.len());
            self.in_thought = Some(ThoughtCalls::default());
            self.place = Place::Tagged(ObjectScan::default());
            return true;
        }
        if let Some(at) = close {
            let end = at + THOUGHT_CLOSE.len();
            add_text(pieces, &self.buffer[..end]);
            self.buffer.drain(..end);
            self.place = Place::Text;
            self.line_start = true;
            return true;
        }
        let mut end = self.buffer.len() - started(&self.buffer, THOUGHT_CLOSE);
        if tags {
            end = end.min(self.buffer.len() - started(&self.buffer, CALL_OPEN));
            end = self.buffer[..end].trim_end().len();
        }
        self.release(pieces, end);
        false
    }

    /// Looks whether the thought goes on after a call in it.
    fn step_after_thought_call(&mut self, pieces: &mut Vec<ReplyPiece>) -> bool {
        let next = self.buffer.trim_start();
        let space = self.buffer.len() - next.len();
        if !next.starts_with(CALL_OPEN) && CALL_OPEN.starts_with(next) {
            return false;
        }
        let mut thought = self.in_thought.take().unwrap_or_default();
        if next.starts_with(CALL_OPEN) {
            thought.text.push_str(&self.buffer[..space]);
            self.buffer.drain(..space + CALL_OPEN.len());
            self.in_thought = Some(thought);
            self.place = Place::Tagged(ObjectScan::default());
        } else {
            self.not_a_call(pieces, &thought.text);
            self.place = Place::Thought;
        }
        true
    }

    fn step_tagged(&mut self, pieces: &mut Vec<ReplyPiece>) -> bool {
        let whole = self.tagged_calls();
        let thought = self.in_thought.as_ref();
        let close = thought.and_then(|_| self.buffer.find(THOUGHT_CLOSE));
        if let Some(close) = close {
            // The thought was closed in the middle of a call.
            if whole.as_ref().is_none_or(|(_, end)| close < *end) {
                let thought = self.in_thought.take().unwrap_or_default();
                self.not_a_call(pieces, &format!("{}{CALL_OPEN}", thought.text));
                self.place = Place::Thought;
                return true;
            }
        }
        let Some((calls, end)) = whole else {
            return false;
        };
        let end = end + CALL_CLOSE.len();
        match (calls, self.in_thought.take()) {
            (Some(calls), None) => self.add_calls(pieces, calls, end),
            (Some(calls), Some(mut thought)) => {
                thought.calls.extend(calls);
                thought.text.push_str(CALL_OPEN);
                thought.text.extend(self.buffer.drain(..end));
                self.in_thought = Some(thought);
                self.place = Place::AfterThoughtCall;
            }
            // A call that cannot be read stays visible as text.
            (None, thought) => {
                self.place = match thought {
                    Some(_) => Place::Thought,
                    None => Place::Text,
                };
                let before = thought.map_or_else(String::new, |thought| thought.text);
                let body: String = self.buffer.drain(..end).collect();
                self.not_a_call(pieces, &format!("{before}{CALL_OPEN}{body}"));
                self.line_start = true;
            }
        }
        true
    }

    /// The calls of the body in the buffer, `None` when it cannot be read, and
    /// where its closing tag begins. Nothing while that tag may still come.
    fn tagged_calls(&mut self) -> Option<(Option<Vec<ToolCall>>, usize)> {
        let Place::Tagged(scan) = &mut self.place else {
            return None;
        };
        if self.syntax == CallSyntax::TaggedFunction {
            let at = scan.find_after(&self.buffer, CALL_CLOSE)?;
            let call = function_call(&self.buffer[..at], &self.tools);
            return Some((call.map(|call| vec![call]), at));
        }
        if let Scan::End(end) = scan.object(&self.buffer) {
            let after = self.buffer[end..].trim_start();
            if after.starts_with(CALL_CLOSE) {
                let at = self.buffer.len() - after.len();
                return Some((json_calls(&self.buffer[..end]), at));
            }
            if CALL_CLOSE.starts_with(after) {
                return None;
            }
            scan.found = Scan::Broken(end);
        }
        match scan.found {
            Scan::Broken(_) => {
                let at = scan.find_after(&self.buffer, CALL_CLOSE)?;
                Some((None, at))
            }
            _ => None,
        }
    }

    fn step_untagged(&mut self, pieces: &mut Vec<ReplyPiece>) -> bool {
        let Place::Untagged { scan, before } = &mut self.place else {
            return false;
        };
        let end = match scan.object(&self.buffer) {
            Scan::Open => return false,
            Scan::End(end) | Scan::Broken(end) => end,
        };
        let in_block = before.starts_with(FENCE);
        let json = &self.buffer[..end];
        let calls = json_calls(json).filter(|calls| {
            only_call_keys(json) && calls.iter().all(|call| self.tools.has(&call.name))
        });
        if let Some(calls) = calls {
            if in_block {
                self.block = CodeBlock::Calls;
            }
            self.add_calls(pieces, calls, end);
        } else {
            let held = format!("{before}{json}");
            self.not_a_call(pieces, &held);
            if in_block {
                self.block = CodeBlock::Shown;
            }
            self.buffer.drain(..end);
            self.place = Place::Text;
            self.line_start = false;
        }
        true
    }

    /// Gives out the calls that end at `end` in the buffer.
    fn add_calls(&mut self, pieces: &mut Vec<ReplyPiece>, calls: Vec<ToolCall>, end: usize) {
        let most = if self.one_call { 1 } else { calls.len() };
        let space = std::mem::take(&mut self.space);
        if !space.is_empty() {
            pieces.push(ReplyPiece::Space(space));
        }
        pieces.extend(calls.into_iter().take(most).map(ReplyPiece::Call));
        self.buffer.drain(..end);
        self.place = Place::Text;
        self.after_call = true;
        self.line_start = true;
        if self.one_call {
            self.ended = true;
            self.buffer.clear();
        }
    }
}

fn add_text(pieces: &mut Vec<ReplyPiece>, text: &str) {
    if !text.is_empty() {
        pieces.push(ReplyPiece::Text(text.to_owned()));
    }
}

/// The length of the end of `text` that is the start of `tag`.
fn started(text: &str, tag: &str) -> usize {
    (1..tag.len().min(text.len() + 1))
        .rev()
        .find(|&len| text.ends_with(&tag[..len]))
        .unwrap_or(0)
}

/// What stands in the code block that `text` opens, after the name of its
/// language; `None` while that name may go on.
fn block_body(text: &str) -> Option<&str> {
    let after = &text[FENCE.len()..];
    let label = after.split('\n').next().unwrap_or_default();
    let is_label = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-' | ' ' | '\r');
    if label.len() > MAX_FENCE_LABEL || !label.chars().all(is_label) {
        return Some(after);
    }
    let body = after[label.len()..].trim_start();
    (!body.is_empty()).then_some(body)
}

/// Whether text begins like a call.
enum Head {
    /// It ends too early to tell.
    Open,
    Call,
    Other,
}

/// A quoted text without escapes at the start of a text.
enum Short<'a> {
    /// The text between the quotes, and what follows.
    Whole(&'a str, &'a str),
    /// The text ends before the closing quote.
    Open(&'a str),
    Other,
}

fn short_string(text: &str) -> Short<'_> {
    let text = text.trim_start();
    if text.is_empty() {
        return Short::Open("");
    }
    let Some(inner) = text.strip_prefix('"') else {
        return Short::Other;
    };
    match inner.split_once('"') {
        Some((value, _)) if value.contains('\\') => Short::Other,
        Some((value, after)) => Short::Whole(value, after),
        None if inner.contains(['\\', '\n']) => Short::Other,
        None => Short::Open(inner),
    }
}

/// Where the JSON object or list at the start of a text that grows ends. Text
/// that was looked at is not looked at again.
#[derive(Debug, Default)]
struct ObjectScan {
    at: usize,
    depth: usize,
    in_string: bool,
    escaped: bool,
    found: Scan,
}

#[derive(Clone, Copy, Debug, Default)]
enum Scan {
    #[default]
    Open,
    /// The object or list ends before this place.
    End(usize),
    /// What stands at this place cannot be in it.
    Broken(usize),
}

impl ObjectScan {
    fn object(&mut self, text: &str) -> Scan {
        while let (Scan::Open, Some(&byte)) = (self.found, text.as_bytes().get(self.at)) {
            if self.in_string {
                match byte {
                    _ if self.escaped => self.escaped = false,
                    b'\\' => self.escaped = true,
                    b'"' => self.in_string = false,
                    _ => {}
                }
            } else {
                match byte {
                    b'{' | b'[' => self.depth += 1,
                    b' ' | b'\t' | b'\r' | b'\n' => {}
                    b'<' => self.found = Scan::Broken(self.at),
                    _ if self.depth == 0 => self.found = Scan::Broken(self.at),
                    b'}' | b']' => {
                        self.depth -= 1;
                        if self.depth == 0 {
                            self.found = Scan::End(self.at + 1);
                        }
                    }
                    b'"' => self.in_string = true,
                    _ => {}
                }
            }
            self.at += 1;
        }
        self.found
    }

    /// The place of `tag` in `text`.
    fn find_after(&mut self, text: &str, tag: &str) -> Option<usize> {
        let mut from = self.at.saturating_sub(tag.len());
        while !text.is_char_boundary(from) {
            from -= 1;
        }
        self.at = text.len();
        text[from..].find(tag).map(|at| from + at)
    }
}

/// The JSON value at the start of a text, and what follows it.
///
/// The text of the arguments goes to the client as the model wrote it. Read and
/// written again, a number beyond 64 bits would change.
fn first_value(text: &str) -> Option<(&str, &str)> {
    let mut values = Deserializer::from_str(text).into_iter::<IgnoredAny>();
    match values.next() {
        Some(Ok(_)) => Some(text.split_at(values.byte_offset())),
        _ => None,
    }
}

/// The keys of a JSON object with the text of their values; `None` when the
/// text is not one whole object.
fn members(text: &str) -> Option<Vec<(String, &str)>> {
    let mut rest = text.trim().strip_prefix('{')?.trim_start();
    let mut out = Vec::new();
    if rest == "}" {
        return Some(out);
    }
    loop {
        let (key, after) = first_value(rest)?;
        let Ok(key) = serde_json::from_str(key) else {
            return None;
        };
        let value = after.trim_start().strip_prefix(':')?.trim_start();
        let (value, after) = first_value(value)?;
        out.push((key, value));
        let after = after.trim_start();
        if after == "}" {
            return Some(out);
        }
        rest = after.strip_prefix(',')?.trim_start();
    }
}

/// The text of each object of a JSON list, or of the one object that the text
/// is; `None` when it is neither.
fn objects(text: &str) -> Option<Vec<&str>> {
    let text = text.trim();
    let Some(list) = text.strip_prefix('[') else {
        return Some(vec![text]);
    };
    let (mut rest, mut out) = (list, Vec::new());
    loop {
        let (value, after) = first_value(rest.trim_start())?;
        out.push(value);
        let after = after.trim_start();
        if after == "]" {
            return Some(out);
        }
        rest = after.strip_prefix(',')?;
    }
}

/// The calls that a JSON object or a list of objects holds, `None` when a part
/// of it is no call.
fn json_calls(text: &str) -> Option<Vec<ToolCall>> {
    objects(text)?.into_iter().map(json_call).collect()
}

/// Reads `{"name": NAME, "arguments": {...}}`. The arguments may be called
/// `parameters`, or be left out, and Llama 3 also calls the name `function`.
fn json_call(text: &str) -> Option<ToolCall> {
    let parts = members(text)?;
    let value = |wanted: &str| parts.iter().rev().find(|(key, _)| key == wanted);
    let (_, name) = value("name").or_else(|| value("function"))?;
    let Ok(name) = serde_json::from_str::<String>(name) else {
        return None;
    };
    let arguments = value("arguments").or_else(|| value("parameters"));
    let arguments = arguments.map_or("{}", |(_, text)| *text);
    // Some models write the arguments as a string, as the API gives them out.
    let arguments =
        serde_json::from_str::<String>(arguments).unwrap_or_else(|_| arguments.to_owned());
    let is_object = members(&arguments).is_some();
    (!name.is_empty() && is_object).then_some(ToolCall { name, arguments })
}

/// Whether every object has its arguments and no key that a call does not have.
fn only_call_keys(text: &str) -> bool {
    let is_arguments = |key: &str| matches!(key, "arguments" | "parameters");
    let is_call = |object: &str| {
        let members = members(object).unwrap_or_default();
        members.iter().any(|(key, _)| is_arguments(key))
            && members.iter().all(|(key, _)| {
                is_arguments(key) || matches!(&**key, "name" | "function" | "type" | "id")
            })
    };
    objects(text).is_some_and(|objects| objects.into_iter().all(is_call))
}

/// Reads `<function=NAME>` and a `<parameter=KEY>` block for each argument.
fn function_call(body: &str, tools: &OfferedTools) -> Option<ToolCall> {
    let rest = body.trim_start().strip_prefix("<function=")?;
    let (name, mut rest) = rest.split_once('>')?;
    let mut entries = Vec::new();
    while let Some((_, after)) = rest.split_once("<parameter=") {
        let (key, after) = after.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        // The template writes a newline after the opening tag and before
        // the closing one.
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let value = tools.json_of(name, key, value);
        entries.push(format!("{}: {value}", json_string(key)));
        rest = after;
    }
    Some(ToolCall {
        name: name.to_owned(),
        arguments: format!("{{{}}}", entries.join(", ")),
    })
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    const QWEN: ToolForm = form(CallSyntax::TaggedJson);
    const LLAMA: ToolForm = form(CallSyntax::BareJson);
    const FUNCTION: ToolForm = form(CallSyntax::TaggedFunction);

    const fn form(syntax: CallSyntax) -> ToolForm {
        ToolForm {
            syntax,
            one_call: false,
        }
    }

    fn tools() -> OfferedTools {
        let tools: Value = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"properties":{"city":{"type":"string"}}}}},
                {"type":"function","function":{"name":"get_time"}},
                {"type":"function","function":{"name":"edit","parameters":{"properties":{
                    "path":{"type":"string"},"count":{"type":"integer"},"text":{"type":["string","null"]}}}}}]"#,
        )
        .expect("the tools");
        OfferedTools::new(&tools)
    }

    /// The text and the calls of `parts`, which arrive one after another.
    fn read_parts<'a>(
        form: ToolForm,
        prompt: &str,
        parts: impl IntoIterator<Item = &'a str>,
    ) -> (String, Vec<(String, String)>) {
        let mut reader = ReplyReader::new(form, tools(), prompt);
        let mut pieces: Vec<ReplyPiece> = parts.into_iter().flat_map(|p| reader.push(p)).collect();
        pieces.extend(reader.finish(false));
        let (mut text, mut calls) = (String::new(), Vec::new());
        for piece in pieces {
            match piece {
                ReplyPiece::Text(piece) => text.push_str(&piece),
                ReplyPiece::Space(space) => assert_eq!(space.trim(), ""),
                ReplyPiece::Call(call) => calls.push((call.name, call.arguments)),
            }
        }
        (text, calls)
    }

    /// Checks what `reply` is read as, whole and when it arrives by the
    /// character.
    fn check(form: ToolForm, reply: &str, text: &str, calls: &[(&str, &str)]) {
        let whole = read_parts(form, "", [reply]);
        let calls: Vec<_> = calls
            .iter()
            .map(|(name, arguments)| ((*name).to_owned(), (*arguments).to_owned()))
            .collect();
        assert_eq!(whole, (text.to_owned(), calls), "{reply}");
        let letters = reply
            .char_indices()
            .map(|(i, c)| &reply[i..][..c.len_utf8()]);
        assert_eq!(read_parts(form, "", letters), whole, "by letters: {reply}");
    }

    #[test]
    fn a_tagged_call_is_read_with_the_text_before_it() {
        let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Köln\"}}\n</tool_call>";
        let arguments = r#"{"city": "Köln"}"#;
        check(QWEN, call, "", &[("get_weather", arguments)]);
        let after_text = format!("\nI look it up.\n\n{call}\n");
        check(
            QWEN,
            &after_text,
            "\nI look it up.",
            &[("get_weather", arguments)],
        );
        let two = format!(
            "{call}\n<tool_call>\n{{\"name\": \"get_time\", \"arguments\": {{}}}}\n</tool_call>"
        );
        check(
            QWEN,
            &two,
            "",
            &[("get_weather", arguments), ("get_time", "{}")],
        );
        // The model ended its turn without the closing tag.
        let open = call.trim_end_matches("\n</tool_call>");
        check(QWEN, open, "", &[("get_weather", arguments)]);
    }

    #[test]
    fn arguments_are_the_text_that_the_model_wrote() {
        // A number beyond 64 bits, a closing tag and braces inside a string.
        let arguments =
            r#"{"id": 123456789012345678901, "x": 1.0,"text": "a } \" </tool_call> {\n"}"#;
        let call =
            format!("<tool_call>{{\"name\":\"edit\",\"arguments\":{arguments}}}</tool_call> Done.");
        check(QWEN, &call, " Done.", &[("edit", arguments)]);
        // A tagged call may name a function that is not there: the client says so.
        let unknown = "<tool_call>{\"name\": \"nothing\"}</tool_call>";
        check(QWEN, unknown, "", &[("nothing", "{}")]);
    }

    #[test]
    fn a_broken_call_comes_back_as_text_and_the_next_one_is_read() {
        let good = "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>";
        for bad in [
            "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"path\": \"a\"}\n</tool_call>",
            "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"path\": \"a\"}}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"edit\", \"arguments\": {'path': 'a'}}\n</tool_call>",
            "<tool_call>\n{\"name\": \"edit\", \"arguments\": \"a\"}\n</tool_call>",
            "<tool_call>\n{\"arguments\": {}}\n</tool_call>",
            // A quote is missing, so the closing tag seems to be in a string.
            "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"path\": \"a}}\n</tool_call>",
            "<tool_call>\nnot a call\n</tool_call>",
            "<tool_call></tool_call>",
            "<tool_call>[]</tool_call>",
        ] {
            check(QWEN, &format!("{bad}\n{good}"), bad, &[("get_time", "{}")]);
        }
        // Cut off by the limit of tokens.
        let cut = "<tool_call>\n{\"name\": \"edit\", \"arguments\": {\"path\": \"a";
        check(QWEN, cut, cut, &[]);
        check(QWEN, "<tool_call>", "<tool_call>", &[]);
    }

    /// A reply in which a call breaks off is its text, byte for byte.
    fn check_broken_off(form: ToolForm, replies: &[&str]) {
        for reply in replies {
            check(form, reply, reply, &[]);
        }
    }

    #[test]
    fn a_call_in_tags_that_breaks_off_leaves_the_reply_as_it_was() {
        check_broken_off(
            QWEN,
            &[
                " Look:\n\n<tool_call>\n{\"name\": \"edit\", \"argu",
                "a <tool_call> b\n",
                "Look:\n <tool_call>\n{\"name\": \"edit\", 1}\n</tool_call> \n\n",
                "\n\t\n",
            ],
        );
    }

    #[test]
    fn a_reply_that_ends_with_a_call_in_an_open_thought_makes_the_call() {
        // Qwen3-8B, later turns of an agent.
        let call = "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>";
        let time = ("get_time", "{}");
        check(
            QWEN,
            &format!("<think>\n{call}"),
            "<think>\n</think>",
            &[time],
        );
        check(
            QWEN,
            &format!("<think>\nI look.\n\n{call}\n{call}\n"),
            "<think>\nI look.\n\n</think>",
            &[time; 2],
        );
        let open = call.trim_end_matches("\n</tool_call>");
        check(
            QWEN,
            &format!("<think>\n{call}\n{open}"),
            "<think>\n</think>",
            &[time; 2],
        );
        let edit = "<tool_call>\n<function=edit>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>";
        check(
            FUNCTION,
            &format!("<think>\n{edit}"),
            "<think>\n</think>",
            &[("edit", r#"{"path": "a"}"#)],
        );

        // The prompt opened the thought.
        let parts = ["Now.\n", call];
        let calls = vec![("get_time".to_owned(), "{}".to_owned())];
        assert_eq!(
            read_parts(QWEN, "<go><think>\n", parts),
            ("Now.\n</think>".to_owned(), calls)
        );

        // Two calls, where one is allowed.
        let one = ToolForm {
            one_call: true,
            ..QWEN
        };
        check(
            one,
            &format!("<think>\n{call}\n{call}"),
            "<think>\n</think>",
            &[time],
        );
    }

    #[test]
    fn a_call_that_the_model_only_thinks_of_is_text() {
        let call = "<tool_call>{\"name\": \"get_time\", \"arguments\": {}}</tool_call>";
        check_broken_off(
            QWEN,
            &[
                &format!("<think>\n{call}\n</think>\n"),
                &format!("<think>\n {call}\n{call} or not?"),
                &format!("<think>\n{call} <tool"),
                &format!("<think>\n{call} <tool_call>{{\"name\": 1}}</tool_call>\n"),
                &format!("<think>\n{call} <tool_call>\n{{\"name\": \"get"),
            ],
        );
        // Drafts that break off, and the call after the thought.
        let get_time = [("get_time", "{}")];
        for draft in [
            "<tool_call>{\"name\": \"get",
            "<tool_call>\n{\"name\": \"edit\", \"arguments\": {",
        ] {
            let thought = format!("<think>\n{call}\n{draft}\n</think>");
            check(QWEN, &format!("{thought}\n\n{call}"), &thought, &get_time);
        }
        let thought = "<think>\n<tool_call>\n<function=edit>\n</think>";
        let function = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>";
        check(
            FUNCTION,
            &format!("{thought}{function}"),
            thought,
            &get_time,
        );

        let thought = format!("<think>\n{call} is it.\n</think>");
        check(
            QWEN,
            &format!("{thought}\n\n{call}"),
            &thought,
            &[("get_time", "{}")],
        );
        // A limit ended the reply, so the thought may have gone on.
        let reply = format!("<think>\n{call}");
        let mut reader = ReplyReader::new(QWEN, tools(), "");
        let mut pieces = reader.push(&reply);
        pieces.extend(reader.finish(true));
        let text: String = pieces
            .iter()
            .map(|piece| match piece {
                ReplyPiece::Text(text) => text.as_str(),
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(text, reply);
    }

    #[test]
    fn json_that_breaks_off_leaves_the_reply_as_it_was() {
        for form in [QWEN, LLAMA] {
            check_broken_off(
                form,
                &[
                    "Look:\n{\"name\": \"get_time\", \"age\": 3}\n",
                    "Look: \n\n  {\"name\": \"get_time\", \"argu",
                    "Look:\n\n```json\n{\"name\": \"get_time\", \"arguments\": {\n",
                    "\n<|python_tag|> {\"name\": \"get_time\"} \n",
                    "{\"parameters\": {\"type\": \"object\"}, \"strict\": true}\n",
                ],
            );
        }
    }

    #[test]
    fn a_function_that_breaks_off_leaves_the_reply_as_it_was() {
        check_broken_off(
            FUNCTION,
            &[
                "Look:\n\n<tool_call>\n<function=edit>\n<parameter=path>\na",
                " x \n<tool_call>\nno function\n</tool_call>\n\n",
            ],
        );
    }

    #[test]
    fn a_call_without_its_closing_tag_is_taken_only_from_a_model_that_ended() {
        let object = "{\"name\": \"get_time\", \"arguments\": {}}";
        for end in ["", "\n", "\n</tool"] {
            let reply = format!("\n<tool_call>{object}{end}");
            let read = |cut_off| {
                let mut reader = ReplyReader::new(QWEN, tools(), "");
                assert_eq!(reader.push(&reply), []);
                reader.finish(cut_off)
            };
            assert_eq!(read(true), [ReplyPiece::Text(reply.clone())]);
            let ended = read(false);
            assert!(matches!(
                &ended[..],
                [ReplyPiece::Space(_), ReplyPiece::Call(_)]
            ));
        }
    }

    #[test]
    fn the_keys_of_a_call_may_stand_in_any_order() {
        let arguments = r#"{"city": "a } \" b"}"#;
        let call =
            format!(r#"{{"parameters": {arguments}, "type": "function", "name": "get_weather"}}"#);
        for form in [QWEN, LLAMA] {
            check(form, &call, "", &[("get_weather", arguments)]);
            check(
                form,
                &format!("```\n[{call}]\n```"),
                "",
                &[("get_weather", arguments)],
            );
        }
        let other = call.replace("get_weather", "nothing");
        check(QWEN, &other, &other, &[]);
    }

    #[test]
    fn arguments_may_be_a_string_that_holds_an_object() {
        let call = r#"{"name": "edit", "arguments": "{\"path\": \"a\"}"}"#;
        check(QWEN, call, "", &[("edit", r#"{"path": "a"}"#)]);
        let tagged = format!("<tool_call>{call}</tool_call>");
        check(QWEN, &tagged, "", &[("edit", r#"{"path": "a"}"#)]);
        let text = r#"{"name": "edit", "arguments": "path a"}"#;
        check(QWEN, text, text, &[]);
    }

    #[test]
    fn json_without_tags_is_read_in_the_forms_that_models_write() {
        // Greedy replies of Qwen2.5-Coder-1.5B-Instruct, whose template asks for tags.
        let bare = r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#;
        let block = "```json\n{\n  \"name\": \"edit\",\n  \"arguments\": {\n    \"path\": \"app.py\"\n  }\n}\n```";
        let path = "{\n    \"path\": \"app.py\"\n  }";
        let city = r#"{"city": "Paris"}"#;
        for form in [QWEN, LLAMA] {
            check(form, bare, "", &[("get_weather", city)]);
            check(form, block, "", &[("edit", path)]);
            let mixed =
                format!("First the file.\n\n{block}\nThen the weather:\n{bare}\nThat is all.");
            let text = "First the file.\nThen the weather:\nThat is all.";
            check(form, &mixed, text, &[("edit", path), ("get_weather", city)]);
            let note = format!("```\n{bare}\nThe weather.\n```\n");
            check(form, &note, "\nThe weather.\n\n", &[("get_weather", city)]);
            let two_in_a_block = format!("```\n{bare}\n{bare}\n```\n");
            check(form, &two_in_a_block, "", &[("get_weather", city); 2]);
        }
        // Two calls at once by Qwen2.5-Coder-7B-Instruct.
        let one = |name: &str, city: &str| {
            format!("{{\n        \"name\": \"{name}\",\n        \"arguments\": {city}\n    }}")
        };
        let list = format!(
            "[\n    {},\n    {}\n]",
            one("get_weather", city),
            one("edit", "{}")
        );
        let calls = [("get_weather", city), ("edit", "{}")];
        for form in [QWEN, LLAMA] {
            check(form, &format!("```json\n{list}\n```"), "", &calls);
            check(form, &list, "", &calls);
        }
        check(
            QWEN,
            &format!("<tool_call>\n{list}\n</tool_call>"),
            "",
            &calls,
        );
        // Llama-3.2-1B-Instruct, with the tag that most tokenizers leave out.
        let llama =
            r#"{"type": "function", "function": "get_weather", "parameters": {"city": "Paris"}}"#;
        check(LLAMA, llama, "", &[("get_weather", city)]);
        let with_tag = format!("<|python_tag|>{llama}");
        check(LLAMA, &with_tag, "", &[("get_weather", city)]);
    }

    #[test]
    fn json_and_code_that_are_no_calls_stay_text() {
        for text in [
            // The answer of the same model to "a JSON object for a person".
            "```json\n{\n  \"name\": \"John Doe\",\n  \"age\": 30\n}\n```",
            "```json\n{\n  \"name\": \"add_numbers\",\n  \"arguments\": {\n    \"a\": 5\n  }\n}\n```",
            "{\"name\": \"get_weather\", \"age\": 3, \"arguments\": {}}",
            "{\"name\": \"get_weather\"}",
            "{\"name\": \"get_weather\", \"arguments\": [1]}",
            "{\"name\": \"get_weather\", \"arguments\": {\"city\": ",
            "A call is {\"name\": \"get_time\", \"arguments\": {}} on one line.",
            // One part of a list is no call: a function that is not offered,
            // another key, no object at all.
            "```json\n[\n  {\"name\": \"get_time\", \"arguments\": {}},\n  {\"name\": \"add\", \"arguments\": {}}\n]\n```",
            "[{\"name\": \"get_time\", \"arguments\": {}}, {\"name\": \"get_time\", \"arguments\": {}, \"why\": 1}]",
            "[{\"name\": \"get_time\", \"arguments\": {}}, 3]",
            "[{\"name\": \"get_time\", \"arguments\": {}}",
            "[get_time](x) and [] and\n[\"get_time\"]\n[1, 2]",
            "```rust\nfn main() {\n    {\n        println!(\"{}\", 1);\n    }\n}\n```\nIt prints 1.",
            "{\"get_time\"}",
            "``",
            "a <tool",
            "a <tools> b",
            "<|python_tag|>print(1)",
        ] {
            check(QWEN, text, text, &[]);
            check(LLAMA, text, text, &[]);
        }
        let tagged = "<tool_call>\nx\n</tool_call>";
        check(LLAMA, tagged, tagged, &[]);
    }

    #[test]
    fn text_goes_out_as_soon_as_it_cannot_be_a_call() {
        let mut reader = ReplyReader::new(QWEN, tools(), "");
        let mut sent = |text: &str| -> String {
            let pieces = reader.push(text);
            let texts = pieces.iter().map(|piece| match piece {
                ReplyPiece::Text(text) => text.as_str(),
                ReplyPiece::Space(_) => "SPACE ",
                ReplyPiece::Call(_) => "CALL",
            });
            texts.collect()
        };
        assert_eq!(sent("Hello"), "Hello");
        assert_eq!(sent(" <"), "");
        assert_eq!(sent("b> x\n"), " <b> x");
        assert_eq!(sent("```json\n"), "");
        assert_eq!(sent("{\"name\": \"g"), "");
        assert_eq!(sent("o"), "\n```json\n{\"name\": \"go");
        assert_eq!(sent("\"}\n```\n{\"na"), "\"}\n```");
        assert_eq!(sent("me\": \"get_time\", \"arguments\": {"), "");
        assert_eq!(sent("}}"), "SPACE CALL");
        assert_eq!(sent("\n"), "");
        assert_eq!(sent("bye"), "\nbye");
    }

    #[test]
    fn a_thought_is_text_and_no_call_is_read_in_it() {
        let call = "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {}}\n</tool_call>";
        let thought = format!("<think>\nMaybe {call}?\n</think>");
        check(
            QWEN,
            &format!("{thought}\n\n{call}"),
            &thought,
            &[("get_time", "{}")],
        );
        // The prompt has opened the thought.
        let rest = format!("Maybe {call}?\n</think>");
        let read = |prompt: &str, reply: &str| read_parts(QWEN, prompt, [reply]);
        let time = vec![("get_time".to_owned(), "{}".to_owned())];
        let open = "<|im_start|>assistant\n<think>\n";
        assert_eq!(
            read(open, &format!("{rest}\n\n{call}")),
            (rest, time.clone())
        );
        // The prompt has closed it, so the tag is text like any other.
        let closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(
            read(closed, &format!("<think>\n{call}")),
            ("<think>".to_owned(), time)
        );
    }

    #[test]
    fn a_reply_ends_with_its_call_when_only_one_is_allowed() {
        let one_call = ToolForm {
            one_call: true,
            ..LLAMA
        };
        let call = r#"{"name": "get_time", "parameters": {}}"#;
        let mut reader = ReplyReader::new(one_call, tools(), "");
        assert!(reader.push("One moment.\n").len() == 1 && !reader.ended());
        let pieces = reader.push(&format!("{call}\n{call}\nmore"));
        let time = ToolCall {
            name: "get_time".to_owned(),
            arguments: "{}".to_owned(),
        };
        let space = ReplyPiece::Space("\n".to_owned());
        assert_eq!(pieces, [space, ReplyPiece::Call(time)]);
        assert!(reader.ended());
        assert_eq!(reader.push(call), []);
        assert_eq!(reader.finish(false), []);
        // Also when the calls come as a list.
        let mut reader = ReplyReader::new(one_call, tools(), "");
        let time = ToolCall {
            name: "get_time".to_owned(),
            arguments: "{}".to_owned(),
        };
        let pieces = reader.push(&format!("[{call}, {call}]"));
        assert_eq!(pieces, [ReplyPiece::Call(time)]);
        assert!(reader.ended());
    }

    #[test]
    fn a_call_in_function_tags_takes_the_types_of_the_tool() {
        let body = "<function=edit>\n<parameter=path>\n/a b\n</parameter>\n<parameter=count>\n3\n</parameter>\n<parameter=text>\n3\n</parameter>\n</function>";
        let call = format!("x\n<tool_call>\n{body}\n</tool_call>\n");
        let arguments = r#"{"path": "/a b", "count": 3, "text": "3"}"#;
        check(FUNCTION, &call, "x", &[("edit", arguments)]);
        // Without a declared type a value is JSON when it is not a string.
        let body = "<function=g>\n<parameter=a>\n3\n</parameter>\n<parameter=b>\nhello\n</parameter>\n<parameter=c>\n\"q\"\n</parameter>\n<parameter=d>\n[1, 2]\n</parameter>\n<parameter=e>\nx\n\n</parameter>\n</function>";
        let call = format!("<tool_call>\n{body}\n</tool_call>");
        let arguments = r#"{"a": 3, "b": "hello", "c": "\"q\"", "d": [1, 2], "e": "x\n"}"#;
        check(FUNCTION, &call, "", &[("g", arguments)]);
        let bad = "<tool_call>\nno function\n</tool_call>";
        check(FUNCTION, bad, bad, &[]);
        let json = r#"{"name": "get_time", "arguments": {}}"#;
        check(FUNCTION, json, json, &[]);
    }

    #[test]
    fn long_arguments_are_looked_at_once() {
        // Looked at again for each piece, this reply would not come to its end.
        let text = "a{<b ".repeat(800_000);
        let reply = format!("<tool_call>{{\"name\": \"edit\", \"arguments\": {{\"text\": \"{text}\"}}}}</tool_call>");
        let pieces = (0..reply.len()).step_by(4);
        let pieces = pieces.map(|at| &reply[at..reply.len().min(at + 4)]);
        let (text, calls) = read_parts(QWEN, "", pieces);
        assert_eq!((text.as_str(), calls.len()), ("", 1));
    }
}
