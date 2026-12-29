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
use parse::{Args, Expr, Stmt};
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

/// The stack of the thread a template runs on. The interpreter's limits bound
/// its recursion, but to more than the 2 or 8 MiB a thread usually has. The
/// deepest template found (40 macro calls, each inside 58 blocks around an
/// expression 256 deep) needs 119 MiB in a debug build and 15 MiB in release.
const RENDER_STACK_BYTES: usize = 256 << 20;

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

/// Byte spans printed to the top-level output for each input message dict.
///
/// `turns[i]` is the `(start, end)` byte range printed while iterating message
/// `i` in a `{% for %}` loop, or `None` if that message was not iterated
/// directly or was rendered more than once. `generations[i]` is the `(start,
/// end)` byte range printed inside an explicit `{% generation %}` block during
/// that iteration, when unambiguous.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MessageSpans {
    /// Full rendered turn byte span for each input message.
    pub turns: Vec<Option<(usize, usize)>>,
    /// Explicit `{% generation %}...{% endgeneration %}` byte span for each input message.
    pub generations: Vec<Option<(usize, usize)>>,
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

    fn primary_source_and_config(
        jinja_file: Option<&str>,
        tokenizer_config: Option<&str>,
    ) -> Result<(Option<String>, Value), LoaderError> {
        let config: Value = tokenizer_config.map_or(Ok(Value::None), serde_json::from_str)?;
        let source = jinja_file
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| primary_source_from_config(&config));
        Ok((source, config))
    }

    /// Extracts the primary chat template text from optional
    /// `chat_template.jinja` and `tokenizer_config.json` contents using the
    /// loader's exact precedence: non-blank `chat_template.jinja` (a blank file
    /// counts as no file), else the `"chat_template"` string or `"default"`
    /// list entry of `tokenizer_config.json`.
    ///
    /// # Errors
    /// A [`LoaderError`] for invalid JSON in `tokenizer_config`.
    pub fn primary_source_from_texts(
        jinja_file: Option<&str>,
        tokenizer_config: Option<&str>,
    ) -> Result<Option<String>, LoaderError> {
        Ok(Self::primary_source_and_config(jinja_file, tokenizer_config)?.0)
    }

    /// Reads a model's chat template from optional text sources:
    /// non-blank `chat_template.jinja`, else `tokenizer_config.json`, else a
    /// fallback template string (such as GGUF `tokenizer.chat_template`),
    /// returning both the compiled template and its primary source text.
    ///
    /// # Errors
    /// A [`LoaderError`] for invalid JSON or a template that cannot be parsed.
    pub fn from_texts(
        jinja_file: Option<&str>,
        tokenizer_config: Option<&str>,
        fallback_template: Option<&str>,
    ) -> Result<Option<(Self, String)>, LoaderError> {
        let (primary, config) = Self::primary_source_and_config(jinja_file, tokenizer_config)?;
        let Some(source) = primary.or_else(|| fallback_template.map(str::to_owned)) else {
            return Ok(None);
        };
        let mut template = Self::parse(&source)?.with_tokens(special_tokens(&config));
        if jinja_file.is_none_or(|s| s.trim().is_empty()) {
            if let Some(tool_source) = named_template(&config, "tool_use") {
                match parse::parse(&tool_source) {
                    Ok(stmts) => template.with_tools = Some(Arc::new(stmts)),
                    Err(e) => eprintln!("warning: cannot parse tool_use chat template: {e}"),
                }
            }
        }
        Ok(Some((template, source)))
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
        let jinja_file = read("chat_template.jinja")?;
        let tokenizer_config = read("tokenizer_config.json")?;
        Ok(
            Self::from_texts(jinja_file.as_deref(), tokenizer_config.as_deref(), None)?
                .map(|(t, _)| t),
        )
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

    fn prepare_render(
        &self,
        messages: Value,
        tools: Option<Value>,
        extra: Vec<(String, Value)>,
    ) -> (&[Stmt], Vec<(String, Value)>) {
        let body = match (&self.with_tools, &tools) {
            (Some(body), Some(_)) => body.as_slice(),
            _ => self.body.as_slice(),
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
        (body, variables)
    }

    fn on_render_thread<T: Send>(
        work: impl FnOnce() -> Result<T, TemplateError> + Send,
    ) -> Result<T, TemplateError> {
        thread::scope(|scope| {
            let worker = thread::Builder::new()
                .name("chat-template".to_string())
                .stack_size(RENDER_STACK_BYTES)
                .spawn_scoped(scope, work)
                .map_err(|e| {
                    TemplateError::new(format!("cannot start the template thread: {e}"))
                })?;
            worker
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        })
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
        let (body, variables) = self.prepare_render(messages, tools, extra);
        Self::on_render_thread(|| run(body, &variables, now))
    }

    /// Like [`render`](Self::render), also returning the byte span `(start, end)`
    /// printed to the top-level output by each input message dict when iterated in a
    /// `{% for %}` loop, plus any explicit `{% generation %}` span.
    ///
    /// # Errors
    /// As [`render`](Self::render).
    pub fn render_with_message_spans(
        &self,
        messages: Value,
        tools: Option<Value>,
        extra: Vec<(String, Value)>,
    ) -> Result<(String, MessageSpans), TemplateError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let msg_ptrs = match &messages {
            Value::List(items) => items
                .iter()
                .map(|v| match v {
                    Value::Dict(arc) => Some(Arc::as_ptr(arc) as usize),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let (body, variables) = self.prepare_render(messages, tools, extra);
        Self::on_render_thread(|| {
            let mut machine = eval::Machine::new_with_spans(&variables, now, msg_ptrs);
            let out = machine.run(body)?;
            Ok((out, machine.take_spans()))
        })
    }

    /// Whether any expression in the compiled template names the exact role
    /// literal `"developer"` (ignoring plain text and comments).
    pub(crate) fn handles_developer_role(&self) -> bool {
        let matches =
            |expr: &Expr| matches!(expr, Expr::Const(Value::Str(s)) if &**s == "developer");
        any_expr_in_stmts(&self.body, &matches)
            || self
                .with_tools
                .as_deref()
                .is_some_and(|body| any_expr_in_stmts(body, &matches))
    }

    /// Whether any expression in the compiled template references `eos_token`.
    pub(crate) fn uses_eos_token(&self) -> bool {
        let matches = |expr: &Expr| matches!(expr, Expr::Name(n) if &**n == "eos_token");
        any_expr_in_stmts(&self.body, &matches)
            || self
                .with_tools
                .as_deref()
                .is_some_and(|body| any_expr_in_stmts(body, &matches))
    }

    /// The string value of a special token loaded from `tokenizer_config.json`,
    /// such as `"eos_token"`.
    pub(crate) fn token_value(&self, name: &str) -> Option<&str> {
        self.tokens
            .iter()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| v.as_str())
    }
}

fn any_expr_in_stmts(stmts: &[Stmt], pred: &impl Fn(&Expr) -> bool) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Stmt::Text(_) | Stmt::Break | Stmt::Continue => false,
        Stmt::Print(expr) | Stmt::Set(_, expr) => any_expr(expr, pred),
        Stmt::If(branches, otherwise) => {
            branches
                .iter()
                .any(|(test, body)| any_expr(test, pred) || any_expr_in_stmts(body, pred))
                || any_expr_in_stmts(otherwise, pred)
        }
        Stmt::For {
            items,
            filter,
            body,
            otherwise,
            ..
        } => {
            any_expr(items, pred)
                || filter.as_ref().is_some_and(|f| any_expr(f, pred))
                || any_expr_in_stmts(body, pred)
                || any_expr_in_stmts(otherwise, pred)
        }
        Stmt::SetBlock(_, filter, body) => {
            filter.as_ref().is_some_and(|f| any_expr(f, pred)) || any_expr_in_stmts(body, pred)
        }
        Stmt::FilterBlock(filter, body) => any_expr(filter, pred) || any_expr_in_stmts(body, pred),
        Stmt::With(sets, body) => {
            sets.iter().any(|(_, expr)| any_expr(expr, pred)) || any_expr_in_stmts(body, pred)
        }
        Stmt::Generation(body) => any_expr_in_stmts(body, pred),
        Stmt::Macro(m) => {
            m.params
                .iter()
                .any(|(_, default)| default.as_ref().is_some_and(|e| any_expr(e, pred)))
                || any_expr_in_stmts(&m.body, pred)
        }
    })
}

fn any_expr_in_args(args: &Args, pred: &impl Fn(&Expr) -> bool) -> bool {
    args.positional.iter().any(|e| any_expr(e, pred))
        || args.named.iter().any(|(_, e)| any_expr(e, pred))
}

fn any_expr(expr: &Expr, pred: &impl Fn(&Expr) -> bool) -> bool {
    if pred(expr) {
        return true;
    }
    match expr {
        Expr::Const(_) | Expr::Name(_) => false,
        Expr::List(items) | Expr::Tuple(items) => items.iter().any(|e| any_expr(e, pred)),
        Expr::Dict(pairs) => pairs
            .iter()
            .any(|(k, v)| any_expr(k, pred) || any_expr(v, pred)),
        Expr::Attr(base, _) | Expr::Not(base) | Expr::Neg(base) | Expr::Plus(base) => {
            any_expr(base, pred)
        }
        Expr::Item(a, b) | Expr::Binary(_, a, b) | Expr::And(a, b) | Expr::Or(a, b) => {
            any_expr(a, pred) || any_expr(b, pred)
        }
        Expr::Slice(base, parts) => {
            any_expr(base, pred)
                || parts
                    .iter()
                    .any(|p| p.as_deref().is_some_and(|e| any_expr(e, pred)))
        }
        Expr::Call(callee, args) => any_expr(callee, pred) || any_expr_in_args(args, pred),
        Expr::Filter(inner, _, args) => {
            inner.as_deref().is_some_and(|e| any_expr(e, pred)) || any_expr_in_args(args, pred)
        }
        Expr::Test(value, _, args) => {
            any_expr(value, pred) || args.iter().any(|e| any_expr(e, pred))
        }
        Expr::If(then, test, otherwise) => {
            any_expr(then, pred)
                || any_expr(test, pred)
                || otherwise.as_deref().is_some_and(|e| any_expr(e, pred))
        }
        Expr::Compare(first, rest) => {
            any_expr(first, pred) || rest.iter().any(|(_, e)| any_expr(e, pred))
        }
    }
}

/// Runs a template with nothing but `variables`.
fn run(body: &[Stmt], variables: &[(String, Value)], now: u64) -> Result<String, TemplateError> {
    eval::Machine::new(variables, now).run(body)
}

fn named_template(config: &Value, wanted: &str) -> Option<String> {
    config
        .get("chat_template")
        .and_then(Value::as_list)?
        .iter()
        .find(|entry| entry.get("name").and_then(Value::as_str) == Some(wanted))
        .and_then(|entry| entry.get("template"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn primary_source_from_config(config: &Value) -> Option<String> {
    config
        .get("chat_template")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| named_template(config, "default"))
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
