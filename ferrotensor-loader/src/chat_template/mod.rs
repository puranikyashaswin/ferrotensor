//! Chat templates: the Jinja text a model is released with, which turns a
//! conversation into the prompt the model was trained on.
//!
//! [`ChatTemplate::from_dir`] reads the template of a model directory and
//! [`ChatTemplate::render`] runs it as `apply_chat_template` of Hugging Face
//! Transformers does: with `trim_blocks` and `lstrip_blocks`, a `tojson` that
//! writes what `json.dumps` writes, and the functions `raise_exception` and
//! `strftime_now` (in UTC). The interpreter is written for these templates. It has the
//! statements, filters, tests and string methods they use, and answers anything
//! else with an error instead of a prompt that is silently wrong.
//!
//! ```
//! use ferrotensor_loader::chat_template::{ChatTemplate, Value};
//!
//! let template = ChatTemplate::parse(
//!     "{% for m in messages %}<{{ m.role }}>{{ m.content | trim }}\n{% endfor %}<assistant>",
//! )?;
//! let messages = Value::list(vec![Value::dict([
//!     ("role", Value::str("user")),
//!     ("content", Value::str(" Name a fruit. ")),
//! ])]);
//! assert_eq!(
//!     template.render(messages, None, Vec::new())?,
//!     "<user>Name a fruit.\n<assistant>"
//! );
//! # Ok::<(), ferrotensor_loader::chat_template::TemplateError>(())
//! ```

mod builtins;
mod eval;
mod parse;
mod value;

pub use value::{JsonStyle, Value};

use crate::LoaderError;
use parse::Stmt;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Why a template could not be read or run: a message for whoever wrote the
/// template or the conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateError(String);

impl TemplateError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for TemplateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TemplateError {}

/// The chat template of a model, ready to run.
#[derive(Clone, Debug)]
pub struct ChatTemplate {
    /// The template of a conversation, and the one for a conversation with tools
    /// where a model has two.
    body: Arc<Vec<Stmt>>,
    with_tools: Option<Arc<Vec<Stmt>>>,
    /// The special tokens the template can name, such as `bos_token`.
    tokens: Vec<(String, Value)>,
}

impl ChatTemplate {
    /// Reads the text of a template.
    ///
    /// # Errors
    /// A [`TemplateError`] with the line of what is not understood.
    pub fn parse(source: &str) -> Result<Self, TemplateError> {
        Ok(Self {
            body: Arc::new(parse::parse(source)?),
            with_tools: None,
            tokens: Vec::new(),
        })
    }

    /// Adds the special tokens the template can name.
    #[must_use]
    pub fn with_tokens(mut self, tokens: Vec<(String, Value)>) -> Self {
        self.tokens = tokens;
        self
    }

    /// The template of the model in `dir`: `chat_template.jinja`, else the
    /// `chat_template` of `tokenizer_config.json`, with the special tokens that
    /// file names. `None` when the model has none.
    ///
    /// # Errors
    /// A [`LoaderError`] for a file that cannot be read, and for a template that
    /// cannot be parsed.
    pub fn from_dir(dir: &Path) -> Result<Option<Self>, LoaderError> {
        let read = |name: &str| match std::fs::read_to_string(dir.join(name)) {
            Ok(text) => Ok(Some(text)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(LoaderError::Io(e)),
        };
        let config: Value = match read("tokenizer_config.json")? {
            Some(text) => serde_json::from_str(&text)?,
            None => Value::None,
        };
        let named = config.get("chat_template");
        // A list holds a template by name for each use.
        let by_name = |wanted: &str| {
            let list = named.and_then(Value::as_list).unwrap_or_default();
            list.iter()
                .find(|entry| entry.get("name").and_then(Value::as_str) == Some(wanted))
                .and_then(|entry| entry.get("template"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let whole = match read("chat_template.jinja")? {
            Some(text) => Some(text),
            None => named
                .and_then(Value::as_str)
                .map(str::to_owned)
                .or_else(|| by_name("default")),
        };
        let Some(source) = whole else {
            return Ok(None);
        };
        let mut template = Self::parse(&source)?.with_tokens(special_tokens(&config));
        if let Some(source) = by_name("tool_use") {
            template.with_tools = Some(Arc::new(parse::parse(&source)?));
        }
        Ok(Some(template))
    }

    /// The prompt for `messages`, a list of objects with a `role` and a
    /// `content`, up to the start of the assistant's next turn. `tools` is the
    /// list of function specifications, and `extra` holds more variables for the
    /// template, such as `enable_thinking`.
    ///
    /// # Errors
    /// A [`TemplateError`] when the template refuses the conversation or uses
    /// something the interpreter does not have.
    pub fn render(
        &self,
        messages: Value,
        tools: Option<Value>,
        extra: Vec<(String, Value)>,
    ) -> Result<String, TemplateError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        self.render_at(now, messages, tools, extra)
    }

    /// [`render`](Self::render) at a given time, in seconds since 1970.
    ///
    /// # Errors
    /// As [`render`](Self::render).
    pub fn render_at(
        &self,
        now: u64,
        messages: Value,
        tools: Option<Value>,
        extra: Vec<(String, Value)>,
    ) -> Result<String, TemplateError> {
        let body = match (&self.with_tools, &tools) {
            (Some(body), Some(_)) => body,
            _ => &self.body,
        };
        // A later variable of a name is not seen, so the caller's come first.
        let mut variables = extra;
        variables.extend([
            ("messages".to_string(), messages),
            ("tools".to_string(), tools.unwrap_or(Value::None)),
            ("documents".to_string(), Value::None),
            ("add_generation_prompt".to_string(), Value::Bool(true)),
        ]);
        variables.extend(self.tokens.iter().cloned());
        run(body, &variables, now)
    }
}

/// Runs a template with nothing but `variables`.
fn run(body: &[Stmt], variables: &[(String, Value)], now: u64) -> Result<String, TemplateError> {
    eval::Machine::new(variables, now).run(body)
}

/// The special tokens of a `tokenizer_config.json`: every `..._token` that is a
/// text or an object with one.
fn special_tokens(config: &Value) -> Vec<(String, Value)> {
    let Value::Dict(pairs) = config else {
        return Vec::new();
    };
    pairs
        .iter()
        .filter(|(name, _)| name.ends_with("_token"))
        .filter_map(|(name, value)| {
            let text = value.as_str().or_else(|| value.get("content")?.as_str())?;
            Some((name.to_string(), Value::str(text)))
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
