//! Tools in a chat template: the prompt of a conversation in the form of the
//! chat completions API, and the form in which the model writes its calls.

use super::reply::{OfferedTools, ReplyPiece, ReplyReader};
use super::{ChatTemplate, TemplateError, Value};

/// How a model writes a tool call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallSyntax {
    /// A JSON object with `name` and `arguments` between `<tool_call>` and
    /// `</tool_call>`.
    TaggedJson,
    /// `<function=NAME>` with a `<parameter=KEY>` block for each argument,
    /// between the same two tags.
    TaggedFunction,
    /// A JSON object with `name` and `parameters`, without tags.
    BareJson,
}

/// The form a chat template has for tools.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolForm {
    /// How the model writes a call.
    pub syntax: CallSyntax,
    /// The template refuses a turn with more than one call, so a reply that
    /// had two could not be sent back.
    pub one_call: bool,
}

/// The function that [`ChatTemplate::tool_form`] offers and calls.
const PROBE: &str = "probe_function";

impl ChatTemplate {
    /// The prompt for `messages` in the form of the chat completions API, up to the
    /// start of the assistant's next turn, with `tools` where a request offers
    /// some.
    ///
    /// The template gets what `apply_chat_template` of Transformers gives it:
    /// no key that is null, and the arguments of a call as an object. A list
    /// of text parts becomes one text.
    ///
    /// # Errors
    /// A [`TemplateError`] that names the field for a message or a tool that is
    /// not in that form, and as [`render`](Self::render).
    pub fn render_chat(
        &self,
        messages: &Value,
        tools: Option<&Value>,
    ) -> Result<String, TemplateError> {
        let (messages, tools) = self.chat_variables(messages, tools)?;
        self.render(messages, tools, Vec::new())
    }

    /// `messages` and `tools` of a request as the template takes them.
    pub(super) fn chat_variables(
        &self,
        messages: &Value,
        tools: Option<&Value>,
    ) -> Result<(Value, Option<Value>), TemplateError> {
        let messages = template_messages(messages, self.handles_developer_role())?;
        let tools = match tools {
            Some(tools) => checked_tools(tools)?,
            None => None,
        };
        Ok((messages, tools))
    }

    /// The form this template has for tools.
    ///
    /// It is found by running the template: a tool that is offered must show in
    /// the prompt, and the form of a call is the one whose reader gives back
    /// the call that the template wrote. A template that leaves the calls of
    /// earlier turns out is judged by the example in its instructions.
    ///
    /// # Errors
    /// A [`TemplateError`] that says why tools cannot be used with this
    /// template.
    pub fn tool_form(&self) -> Result<ToolForm, TemplateError> {
        let tools = probe_tools();
        let prompt = |reply: Option<Value>| {
            let mut messages = vec![text_message("user", "Hi")];
            messages.extend(reply);
            self.render(Value::list(messages), Some(tools.clone()), Vec::new())
        };
        let refused = |e| {
            TemplateError::new(format!(
                "the chat template of this model refuses tools: {e}"
            ))
        };
        let offered = prompt(None).map_err(refused)?;
        if !offered.contains(PROBE) {
            return Err(TemplateError::new(
                "the chat template of this model has no form for tools",
            ));
        }
        let answered = prompt(Some(text_message("assistant", "Yes"))).map_err(refused)?;
        let called = prompt(Some(probe_calls(1))).map_err(refused)?;
        let call = difference(&called, &answered);
        let syntax = if call.contains(PROBE) {
            // JSON without tags comes first: its reader leaves tags as text,
            // while the reader of tagged JSON takes a call without them too.
            [
                CallSyntax::BareJson,
                CallSyntax::TaggedJson,
                CallSyntax::TaggedFunction,
            ]
            .into_iter()
            .find(|syntax| reads_probe(*syntax, call))
        } else {
            syntax_of_example(&offered)
        };
        let syntax = syntax.ok_or_else(|| {
            TemplateError::new(
                "the chat template of this model writes tool calls in a form that is not supported",
            )
        })?;
        Ok(ToolForm {
            syntax,
            one_call: prompt(Some(probe_calls(2))).is_err(),
        })
    }
}

fn text_message(role: &str, text: &str) -> Value {
    Value::dict([("role", Value::str(role)), ("content", Value::str(text))])
}

fn probe_tools() -> Value {
    let text = Value::dict([("type", Value::str("string"))]);
    let parameters = Value::dict([
        ("type", Value::str("object")),
        ("properties", Value::dict([("word", text)])),
    ]);
    let function = Value::dict([
        ("name", Value::str(PROBE)),
        ("description", Value::str("A probe.")),
        ("parameters", parameters),
    ]);
    Value::list(vec![Value::dict([
        ("type", Value::str("function")),
        ("function", function),
    ])])
}

/// An assistant message with `count` calls of the probe.
fn probe_calls(count: usize) -> Value {
    let calls = (0..count).map(|number| {
        let function = Value::dict([
            ("name", Value::str(PROBE)),
            ("arguments", Value::dict([("word", Value::str("one two"))])),
        ]);
        Value::dict([
            // Nine letters and digits, the only ids some templates take.
            ("id", Value::str(format!("probe000{number}"))),
            ("type", Value::str("function")),
            ("function", function),
        ])
    });
    Value::dict([
        ("role", Value::str("assistant")),
        ("tool_calls", Value::list(calls.collect())),
    ])
}

/// The part of `text` between what it shares with `other` at its start and at
/// its end.
fn difference<'a>(text: &'a str, other: &str) -> &'a str {
    let same = |(a, b): &(char, char)| a == b;
    let start: usize = text
        .chars()
        .zip(other.chars())
        .take_while(same)
        .map(|(c, _)| c.len_utf8())
        .sum();
    let (text, other) = (&text[start..], &other[start..]);
    let end: usize = text
        .chars()
        .rev()
        .zip(other.chars().rev())
        .take_while(same)
        .map(|(c, _)| c.len_utf8())
        .sum();
    &text[..text.len() - end]
}

/// Whether a reader of `syntax` finds in `call` the one call of the probe and
/// nothing else.
fn reads_probe(syntax: CallSyntax, call: &str) -> bool {
    let form = ToolForm {
        syntax,
        one_call: false,
    };
    let offered = OfferedTools::new(&serde_json::json!([{ "name": PROBE }]));
    let mut reader = ReplyReader::new(form, offered, "");
    let mut pieces = reader.push(call);
    pieces.extend(reader.finish(false));
    let [ReplyPiece::Call(call)] = &pieces[..] else {
        return false;
    };
    let word = |arguments: &Value| arguments.get("word").and_then(Value::as_str) == Some("one two");
    call.name == PROBE && serde_json::from_str(&call.arguments).is_ok_and(|a: Value| word(&a))
}

/// The syntax of the example call in the instructions of a prompt.
fn syntax_of_example(prompt: &str) -> Option<CallSyntax> {
    prompt.split("<tool_call>").skip(1).find_map(|example| {
        let example = example.trim_start();
        if example.starts_with("{\"name\"") {
            Some(CallSyntax::TaggedJson)
        } else if example.starts_with("<function=") {
            Some(CallSyntax::TaggedFunction)
        } else {
            None
        }
    })
}

/// The messages of a request as `apply_chat_template` hands them to a template.
fn template_messages(messages: &Value, knows_developer: bool) -> Result<Value, TemplateError> {
    let Some(messages) = messages.as_list().filter(|list| !list.is_empty()) else {
        return Err(TemplateError::new("messages must be a non-empty array"));
    };
    let mut out = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        out.push(template_message(
            message,
            &format!("messages[{index}]"),
            knows_developer,
        )?);
    }
    let last = messages.last().and_then(|message| message.get("role"));
    if !matches!(last.and_then(Value::as_str), Some("user" | "tool")) {
        return Err(TemplateError::new(
            "the last message must have the role user or tool",
        ));
    }
    Ok(Value::list(out))
}

fn template_message(
    message: &Value,
    at: &str,
    knows_developer: bool,
) -> Result<Value, TemplateError> {
    let Value::Dict(pairs) = message else {
        return Err(TemplateError::new(format!("{at} must be an object")));
    };
    let role = match message.get("role").and_then(Value::as_str) {
        Some("developer") if !knows_developer => "system",
        Some(role @ ("system" | "developer" | "user" | "assistant" | "tool")) => role,
        Some(other) => {
            return Err(TemplateError::new(format!(
            "{at}.role {other:?} is not supported; use system, developer, user, assistant or tool"
        )))
        }
        None => return Err(TemplateError::new(format!("{at}.role must be a string"))),
    };
    let mut fields: Vec<(&str, Value)> = Vec::with_capacity(pairs.len() + 1);
    let mut has_calls = false;
    for (key, value) in pairs.iter() {
        let value = match (&**key, value) {
            (_, Value::None) => continue,
            ("role", _) => Value::str(role),
            ("content", _) => content_text(value, at)?,
            ("tool_calls", _) => {
                let Some(calls) = value.as_list() else {
                    return Err(TemplateError::new(format!(
                        "{at}.tool_calls must be an array"
                    )));
                };
                // Templates ask whether the key is there, not whether it is empty.
                if calls.is_empty() {
                    continue;
                }
                if role != "assistant" {
                    return Err(TemplateError::new(format!(
                        "{at}.tool_calls is for the role assistant only"
                    )));
                }
                has_calls = true;
                let calls = calls.iter().enumerate();
                let calls =
                    calls.map(|(n, call)| template_call(call, &format!("{at}.tool_calls[{n}]")));
                Value::list(calls.collect::<Result<_, _>>()?)
            }
            _ => value.clone(),
        };
        fields.push((key, value));
    }
    if !has_calls && !fields.iter().any(|(key, _)| *key == "content") {
        return Err(TemplateError::new(format!(
            "{at}.content must be a string or an array of text parts"
        )));
    }
    // Clients have three names for the thought of a reply, templates read this one.
    let thought = ["reasoning_content", "thinking", "reasoning"]
        .iter()
        .find_map(|name| message.get(name).filter(|v| !matches!(v, Value::None)));
    if let Some(thought) = thought {
        fields.push(("reasoning_content", thought.clone()));
    }
    Ok(Value::dict(fields))
}

/// The text of a message: a string, or an array of text parts.
fn content_text(content: &Value, at: &str) -> Result<Value, TemplateError> {
    if content.as_str().is_some() {
        return Ok(content.clone());
    }
    let Some(parts) = content.as_list() else {
        return Err(TemplateError::new(format!(
            "{at}.content must be a string or an array of text parts"
        )));
    };
    let mut text = String::new();
    for part in parts {
        let kind = part.get("type").and_then(Value::as_str);
        match (kind, part.get("text").and_then(Value::as_str)) {
            (Some("text"), Some(piece)) => text.push_str(piece),
            _ => {
                return Err(TemplateError::new(format!(
                    "{at}.content has a part that is not text; only text parts are supported"
                )))
            }
        }
    }
    Ok(Value::str(text))
}

/// A call of an earlier turn, with its arguments as an object.
fn template_call(call: &Value, at: &str) -> Result<Value, TemplateError> {
    let (Value::Dict(fields), Some(function @ Value::Dict(parts))) = (call, call.get("function"))
    else {
        return Err(TemplateError::new(format!(
            "{at} must be an object with a function"
        )));
    };
    function_name(function, at)?;
    let arguments = match function.get("arguments") {
        // Some servers send an empty text for a call without arguments.
        None | Some(Value::None) => Value::dict::<&str>([]),
        Some(Value::Str(text)) if text.trim().is_empty() => Value::dict::<&str>([]),
        Some(Value::Str(text)) => serde_json::from_str(text).map_err(|e| {
            TemplateError::new(format!("{at}.function.arguments is not valid JSON: {e}"))
        })?,
        Some(other) => other.clone(),
    };
    if !matches!(arguments, Value::Dict(_)) {
        return Err(TemplateError::new(format!(
            "{at}.function.arguments must be a JSON object"
        )));
    }
    let function = parts.iter().map(|(k, v)| (&**k, v.clone()));
    let function = Value::dict(function.chain([("arguments", arguments)]));
    let fields = fields.iter().map(|(k, v)| (&**k, v.clone()));
    Ok(Value::dict(fields.chain([("function", function)])))
}

/// The name of a function, which must be there.
fn function_name<'a>(function: &'a Value, at: &str) -> Result<&'a str, TemplateError> {
    function
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| TemplateError::new(format!("{at}.function.name must be a string")))
}

/// The tools of a request, `None` for an empty list: a template that asks
/// whether tools are there would write a heading with nothing below it.
fn checked_tools(tools: &Value) -> Result<Option<Value>, TemplateError> {
    let Some(list) = tools.as_list() else {
        return Err(TemplateError::new("tools must be an array"));
    };
    for (index, tool) in list.iter().enumerate() {
        let at = format!("tools[{index}]");
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err(TemplateError::new(format!(
                "{at}.type must be \"function\"; no other tools are supported"
            )));
        }
        let Some(function) = tool.get("function") else {
            return Err(TemplateError::new(format!("{at}.function is missing")));
        };
        function_name(function, &at)?;
    }
    Ok((!list.is_empty()).then(|| tools.clone()))
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::collections::BTreeMap;
    use std::path::Path;

    /// Prompts of `apply_chat_template` (see `scripts/gen_tool_prompts.py`).
    #[derive(Deserialize)]
    struct Cases {
        requests: BTreeMap<String, Request>,
        models: Vec<Model>,
    }

    #[derive(Deserialize)]
    struct Request {
        messages: Value,
        tools: Value,
        #[serde(default)]
        tool_choice: Option<String>,
    }

    #[derive(Deserialize)]
    struct Model {
        model: String,
        template: String,
        tokens: BTreeMap<String, Value>,
        /// The answer of the template to each request.
        prompts: BTreeMap<String, Answer>,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    #[serde(untagged)]
    enum Answer {
        Prompt(String),
        Refusal { refused: String },
    }

    /// 22 December 2026, 13:45:07 UTC, the time of the script.
    const NOW: u64 = 1_797_947_107;

    fn cases(path: &Path) -> Cases {
        let text = std::fs::read_to_string(path).expect("the cases");
        serde_json::from_str(&text).expect("the cases are JSON")
    }

    fn released() -> Cases {
        cases(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tool_prompts.json"))
    }

    impl Model {
        fn template(&self) -> ChatTemplate {
            let tokens = self.tokens.iter().map(|(k, v)| (k.clone(), v.clone()));
            ChatTemplate::parse(&self.template)
                .expect("the template")
                .with_tokens(tokens.collect())
        }
    }

    fn compare(cases: &Cases) {
        let mut wrong = Vec::new();
        for model in &cases.models {
            let template = model.template();
            assert_eq!(model.prompts.len(), cases.requests.len());
            for (name, want) in &model.prompts {
                let request = &cases.requests[name];
                let offered = request.tool_choice.as_deref() != Some("none");
                let got = template
                    .chat_variables(&request.messages, offered.then_some(&request.tools))
                    .and_then(|(messages, tools)| {
                        template.render_at(NOW, messages, tools, Vec::new())
                    });
                let got = match got {
                    Ok(prompt) => Answer::Prompt(prompt),
                    Err(e) => Answer::Refusal {
                        refused: e.to_string(),
                    },
                };
                if *want != got {
                    let model = &model.model;
                    wrong.push(format!("{model}: {name}\n  want {want:?}\n  got  {got:?}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn prompts_with_tools_are_those_of_apply_chat_template() {
        compare(&released());
    }

    /// Compares the form that is found in each template with the one its model uses.
    fn check_forms(cases: &Cases) {
        for model in &cases.models {
            let (syntax, one_call) = match &*model.model {
                "Qwen/Qwen2.5-7B-Instruct"
                | "Qwen/Qwen2.5-Coder-1.5B-Instruct"
                | "Qwen/Qwen3-0.6B"
                | "ibm-granite/granite-4.1-3b"
                // It leaves earlier calls out, so its instructions decide.
                | "HuggingFaceTB/SmolLM3-3B" => (CallSyntax::TaggedJson, false),
                "meta-llama/Llama-3.2-1B-Instruct"
                | "a small template with JSON calls without tags" => (CallSyntax::BareJson, true),
                other => panic!("the form of {other} is not known here"),
            };
            let found = model.template().tool_form();
            assert_eq!(found, Ok(ToolForm { syntax, one_call }), "{}", model.model);
        }
    }

    #[test]
    fn the_form_of_a_call_is_found_from_the_template() {
        let cases = released();
        assert_eq!(cases.models.len(), 5);
        check_forms(&cases);
    }

    /// The next prompt starts with the prompt and the reply before it, so a server that keeps
    /// them runs only what is new.
    #[test]
    fn the_prompt_after_a_call_goes_on_from_the_reply() {
        let cases = released();
        let request = &cases.requests["one tool"];
        let tools = Some(&request.tools);
        for model in &cases.models {
            let template = model.template();
            let form = template.tool_form().expect("a form");
            let reply = match form.syntax {
                CallSyntax::BareJson => r#"{"name": "get_weather", "parameters": {"city": "Köln"}}"#,
                _ => "I look it up.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Köln\"}}\n</tool_call>",
            };
            let prompt = template.render_chat(&request.messages, tools);
            let prompt = prompt.expect("a prompt");
            let offered = OfferedTools::new(&serde_json::json!([{ "name": "get_weather" }]));
            let mut reader = ReplyReader::new(form, offered, &prompt);
            let mut pieces = reader.push(reply);
            pieces.extend(reader.finish(false));
            let (mut content, mut calls) = (String::new(), Vec::new());
            for piece in pieces {
                match piece {
                    ReplyPiece::Text(text) => content.push_str(&text),
                    ReplyPiece::Space(_) => {}
                    ReplyPiece::Call(call) => calls.push(serde_json::json!({"id": "c",
                        "function": {"name": call.name, "arguments": call.arguments}})),
                }
            }
            assert_eq!(calls.len(), 1, "{}", model.model);
            let turns = serde_json::json!([
                {"role": "assistant", "content": content, "tool_calls": calls},
                {"role": "tool", "tool_call_id": "c", "content": "rain"}]);
            let turns: Value = serde_json::from_value(turns).expect("messages");
            let lists = [&request.messages, &turns].map(|list| list.as_list().expect("a list"));
            let next = template.render_chat(&Value::list(lists.concat()), tools);
            let goes_on = next
                .expect("a prompt")
                .starts_with(&format!("{prompt}{reply}"));
            // The template of SmolLM3 leaves the calls out.
            let keeps_calls = model.model != "HuggingFaceTB/SmolLM3-3B";
            assert_eq!(goes_on, keeps_calls, "{}", model.model);
        }
    }

    /// Both for models whose templates cannot be in the repository.
    #[test]
    #[ignore = "needs FERROTENSOR_TOOL_PROMPT_CASES, a file of scripts/gen_tool_prompts.py"]
    fn templates_outside_the_repository_give_the_same_prompts() {
        let Ok(path) = std::env::var("FERROTENSOR_TOOL_PROMPT_CASES") else {
            println!("skipped: FERROTENSOR_TOOL_PROMPT_CASES is not set");
            return;
        };
        let cases = cases(Path::new(&path));
        compare(&cases);
        check_forms(&cases);
    }

    fn form_of(template: &str) -> Result<ToolForm, String> {
        let template = ChatTemplate::parse(template).expect("the template");
        template.tool_form().map_err(|e| e.to_string())
    }

    /// A template that lists its tools and writes a call as `call` says.
    fn with_call(call: &str) -> String {
        format!(
            "{{% if tools %}}{{{{ tools | tojson }}}}{{% endif %}}{{% for m in messages %}}<{{{{ m.role }}}}>\
             {{% if m.tool_calls %}}{{% for c in m.tool_calls %}}{{% set f = c.function %}}{call}{{% endfor %}}\
             {{% else %}}{{{{ m.content }}}}{{% endif %}}<end>{{% endfor %}}<assistant>"
        )
    }

    #[test]
    fn a_call_in_function_tags_is_recognised() {
        let call = "<tool_call>\n<function={{ f.name }}>\n{% for k, v in f.arguments.items() %}\
                    <parameter={{ k }}>\n{{ v }}\n</parameter>\n{% endfor %}</function>\n</tool_call>";
        let form = form_of(&with_call(call)).expect("a form");
        assert_eq!(form.syntax, CallSyntax::TaggedFunction);
    }

    #[test]
    fn a_template_without_a_form_that_can_be_read_is_refused_with_the_reason() {
        let plain =
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}<end>{% endfor %}<assistant>";
        assert_eq!(
            form_of(plain).expect_err("no tools"),
            "the chat template of this model has no form for tools"
        );
        let other = "[TOOL_CALLS] {{ [{'name': f.name, 'arguments': f.arguments}] | tojson }}";
        assert_eq!(
            form_of(&with_call(other)).expect_err("another form"),
            "the chat template of this model writes tool calls in a form that is not supported"
        );
        let refuses = "{% if tools %}{{ raise_exception('no tools here') }}{% endif %}";
        let error = form_of(refuses).expect_err("refused");
        assert!(error.contains("refuses tools: no tools here"), "{error}");
    }

    fn json(text: &str) -> Value {
        serde_json::from_str(text).expect("JSON")
    }

    /// The messages and tools as a template gets them, as JSON.
    fn given(messages: &str, tools: Option<&str>) -> Result<(String, Option<String>), String> {
        let template = ChatTemplate::parse("").expect("a template");
        let tools = tools.map(json);
        let (messages, tools) = template
            .chat_variables(&json(messages), tools.as_ref())
            .map_err(|e| e.to_string())?;
        let text = |v: &Value| v.to_json(&Default::default()).expect("JSON");
        Ok((text(&messages), tools.as_ref().map(text)))
    }

    #[test]
    fn text_parts_and_empty_fields_reach_the_template_as_plain_messages() {
        let messages = r#"[{"role":"developer","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
            {"role":"assistant","content":"c","tool_calls":[],"refusal":null},
            {"role":"user","content":"d"}]"#;
        let (messages, tools) = given(messages, Some("[]")).expect("a request");
        assert_eq!(
            messages,
            r#"[{"role": "system", "content": "ab"}, {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}]"#
        );
        assert_eq!(tools, None);
    }

    #[test]
    fn a_field_that_is_wrong_is_named() {
        let user = r#"{"role":"user","content":"x"}"#;
        let calls = |calls: &str| {
            format!(r#"[{user},{{"role":"assistant","content":null,"tool_calls":{calls}}},{user}]"#)
        };
        let function = |fields: &str| calls(&format!(r#"[{{"id":"a","function":{{{fields}}}}}]"#));
        for (messages, field) in [
            ("[]".to_owned(), "messages"),
            (
                r#"[{"role":"bot","content":"x"}]"#.to_owned(),
                "messages[0].role",
            ),
            (
                r#"[{"role":"user","content":null}]"#.to_owned(),
                "messages[0].content",
            ),
            (
                r#"[{"role":"user","content":[{"type":"image_url"}]}]"#.to_owned(),
                "messages[0].content",
            ),
            (
                r#"[{"role":"assistant","content":"x"}]"#.to_owned(),
                "the last message",
            ),
            (calls("{}"), "messages[1].tool_calls must"),
            (calls("[1]"), "messages[1].tool_calls[0]"),
            (
                function(r#""arguments":"{}""#),
                "messages[1].tool_calls[0].function.name",
            ),
            (
                function(r#""name":"f","arguments":"{""#),
                "messages[1].tool_calls[0].function.arguments",
            ),
            (
                function(r#""name":"f","arguments":"[1]""#),
                "messages[1].tool_calls[0].function.arguments",
            ),
        ] {
            let error = given(&messages, None).expect_err(field);
            assert!(error.starts_with(field), "{field}: {error}");
        }
        for (tools, field) in [
            (r#"{}"#, "tools must"),
            (r#"[{"type":"web_search"}]"#, "tools[0].type"),
            (r#"[{"type":"function"}]"#, "tools[0].function"),
            (
                r#"[{"type":"function","function":{"description":"x"}}]"#,
                "tools[0].function.name",
            ),
        ] {
            let error = given(&format!("[{user}]"), Some(tools)).expect_err(field);
            assert!(error.starts_with(field), "{field}: {error}");
        }
    }
}
