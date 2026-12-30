//! The tools of a request: whether the model may call them, the prompt that
//! offers them, and what the reader of the reply has to know.

use super::{field, ApiError, ApiResult};
use ferrotensor_loader::chat_template::{
    CallSyntax, OfferedTools, ReplyReader, ToolForm, Value as TemplateValue, CALL_CLOSE, CALL_OPEN,
};
use ferrotensor_loader::Tokenizer;
use serde::Deserialize;
use serde_json::{Map, Value};

/// A model's own chat template, held by its tokenizer, and the form it has for
/// tools, or why they cannot be used with it.
#[derive(Debug)]
pub(super) struct ModelTemplate {
    pub(super) tokenizer: Tokenizer,
    form: Result<ToolForm, String>,
}

impl ModelTemplate {
    pub(super) fn new(tokenizer: Tokenizer) -> Self {
        let form = match tokenizer.released_template() {
            Some(template) => template.tool_form().map_err(|e| e.to_string()),
            None => Err("this model has no chat template of its own".to_owned()),
        };
        let form = form.and_then(|form| readable(&tokenizer, form));
        Self { tokenizer, form }
    }

    /// The line about tools that the server prints at its start.
    pub(super) fn tools_line(&self) -> String {
        match &self.form {
            Ok(_) => "tools: taken in the form of the chat template".to_owned(),
            Err(reason) => format!("tools: refused, {reason}"),
        }
    }
}

/// `form`, when the calls of a reply can be seen in its decoded text.
fn readable(tokenizer: &Tokenizer, form: ToolForm) -> Result<ToolForm, String> {
    if form.syntax == CallSyntax::BareJson {
        return Ok(form);
    }
    for tag in [CALL_OPEN, CALL_CLOSE] {
        let text = tokenizer.decode(&tokenizer.encode_continuation(tag)?)?;
        if !text.contains(tag) {
            return Err(format!("its tokenizer leaves {tag} out of a reply"));
        }
    }
    Ok(form)
}

/// What a request with tools leaves for the reading of its reply.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ReplyTools {
    pub(super) form: ToolForm,
    pub(super) offered: OfferedTools,
}

impl ReplyTools {
    /// `form` for a request, which may ask for one call at most.
    ///
    /// # Errors
    /// A 400 for `parallel_tool_calls` that is not true or false.
    pub(super) fn new(
        obj: &Map<String, Value>,
        form: ToolForm,
        offered: OfferedTools,
    ) -> ApiResult<Self> {
        let parallel = match field(obj, "parallel_tool_calls") {
            None => true,
            Some(value) => value
                .as_bool()
                .ok_or_else(|| ApiError::invalid("parallel_tool_calls must be true or false"))?,
        };
        let one_call = form.one_call || !parallel;
        let form = ToolForm { one_call, ..form };
        Ok(Self { form, offered })
    }

    /// The reader for the reply to `prompt`.
    pub(super) fn reader(&self, prompt: &str) -> ReplyReader {
        ReplyReader::new(self.form, self.offered.clone(), prompt)
    }
}

/// Whether the model may call the tools of a request: `tool_choice` "auto",
/// which is the default, or "none".
///
/// # Errors
/// A 400 for a choice that promises a call, since the model cannot be held to
/// one.
pub(super) fn may_call(obj: &Map<String, Value>) -> ApiResult<bool> {
    let refused = |choice: &str| {
        Err(ApiError::invalid(format!(
            "tool_choice {choice} is not supported: the model cannot be held to a call; use \"auto\" or \"none\""
        )))
    };
    match field(obj, "tool_choice") {
        None => Ok(true),
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => Ok(true),
            "none" => Ok(false),
            other => refused(&format!("{other:?}")),
        },
        Some(Value::Object(_)) => refused("with the name of a function"),
        Some(_) => Err(ApiError::invalid(
            "tool_choice must be \"auto\" or \"none\"",
        )),
    }
}

/// The fields of a body that the template prints, with the keys of their
/// objects in the order of the text.
#[derive(Deserialize)]
struct Body {
    messages: TemplateValue,
    #[serde(default)]
    tools: Option<TemplateValue>,
}

/// The prompt of a request that offers tools or has calls in its messages, and
/// what reads the reply to it. `None` for a request without either.
///
/// # Errors
/// A 400 that names the field, or the reason why this model takes no tools.
pub(super) fn prompt(
    model: &ModelTemplate,
    obj: &Map<String, Value>,
    messages: &[Value],
    body: &[u8],
) -> ApiResult<Option<(String, Option<ReplyTools>)>> {
    let offered = match field(obj, "tools") {
        None => false,
        Some(Value::Array(tools)) => !tools.is_empty(),
        Some(_) => return Err(ApiError::invalid("tools must be an array")),
    };
    let may_call = may_call(obj)?;
    let is_part_of_a_call = |message: &Value| {
        let calls = message.get("tool_calls").and_then(Value::as_array);
        message.get("role").and_then(Value::as_str) == Some("tool")
            || calls.is_some_and(|calls| !calls.is_empty())
    };
    let called = messages.iter().any(is_part_of_a_call);
    let form = match &model.form {
        Ok(form) => *form,
        Err(reason) => {
            let used = [
                (offered, "tools"),
                (called, "a message with a tool call or its answer"),
                (may_call && obj.contains_key("tool_choice"), "tool_choice"),
            ];
            return match used.into_iter().find(|(is_used, _)| *is_used) {
                Some((_, what)) => Err(ApiError::invalid(format!(
                    "{what} is not supported by this model: {reason}"
                ))),
                None => Ok(None),
            };
        }
    };
    let offered = offered && may_call;
    if !offered && !called {
        return Ok(None);
    }
    let parsed: Body = serde_json::from_slice(body)
        .map_err(|e| ApiError::invalid(format!("the messages or tools are not valid: {e}")))?;
    let tools = parsed.tools.filter(|_| offered);
    let template = model
        .tokenizer
        .released_template()
        .ok_or_else(|| ApiError::new(500, "model has no released chat template"))?;
    let prompt = template
        .render_chat(&parsed.messages, tools.as_ref())
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let reply = match &tools {
        Some(tools) => Some(ReplyTools::new(obj, form, OfferedTools::new(tools))?),
        None => None,
    };
    Ok(Some((prompt, reply)))
}
