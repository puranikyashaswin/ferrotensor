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
    /// `form` and the tools of a request, which may ask for one call at most.
    ///
    /// # Errors
    /// As [`parallel_calls`].
    pub(super) fn new(obj: &Map<String, Value>, form: ToolForm) -> ApiResult<Self> {
        let one_call = form.one_call || !parallel_calls(obj)?;
        Ok(Self {
            form: ToolForm { one_call, ..form },
            offered: OfferedTools::new(field(obj, "tools").unwrap_or(&Value::Null)),
        })
    }

    /// The reader for the reply to `prompt`.
    pub(super) fn reader(&self, prompt: &str) -> ReplyReader {
        ReplyReader::new(self.form, self.offered.clone(), prompt)
    }
}

/// Whether a reply may hold more than one call: `parallel_tool_calls`, by
/// default true.
///
/// # Errors
/// A 400 for a value that is not true or false.
pub(super) fn parallel_calls(obj: &Map<String, Value>) -> ApiResult<bool> {
    let given = field(obj, "parallel_tool_calls").map(Value::as_bool);
    given
        .unwrap_or(Some(true))
        .ok_or_else(|| ApiError::invalid("parallel_tool_calls must be true or false"))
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
                (
                    may_call && field(obj, "tool_choice").is_some(),
                    "tool_choice",
                ),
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
    let reply = offered.then(|| ReplyTools::new(obj, form)).transpose()?;
    Ok(Some((prompt, reply)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::tests::{connected_pair, defaults, ids};
    use super::super::{ChatRequest, ReplyTransport, Template};
    use super::*;
    use ferrotensor_loader::tokenizer::byte_level_tokenizer_json;
    use std::io::Read;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    const PLAIN: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}<go>";
    const WITH_TOOLS: &str = "{% for t in tools or [] %}[{{ t | tojson }}]{% endfor %}\
        {% for m in messages %}<{{ m.role }}>{{ m.content or '' }}{% for c in m.tool_calls or [] %}\
        <tool_call>{\"name\": \"{{ c.function.name }}\", \"arguments\": {{ c.function.arguments | tojson }}}</tool_call>\
        {% endfor %}{% endfor %}<go>";
    const USER: &str = r#"{"role":"user","content":"x"}"#;
    const TOOL: &str = r#"{"type":"function","function":{"name":"f","strict":true,"description":"d","parameters":{"type":"object","properties":{}}}}"#;

    fn parse(template: &str, fields: &str) -> ApiResult<ChatRequest> {
        parse_with(byte_level_tokenizer_json(), template, fields)
    }

    fn parse_with(tokenizer: Value, template: &str, fields: &str) -> ApiResult<ChatRequest> {
        let json = tokenizer.to_string();
        let tokenizer = Tokenizer::from_json_text_with_config_and_templates(
            Path::new("test"),
            &json,
            None,
            None,
            Some(template),
            None,
            None,
        );
        let mut defaults = defaults();
        defaults.template = Template::Model(Arc::new(ModelTemplate::new(tokenizer.unwrap())));
        ChatRequest::parse(format!("{{{fields}}}").as_bytes(), &defaults)
    }

    fn accepted(fields: &str) -> ChatRequest {
        parse(WITH_TOOLS, fields).expect(fields)
    }

    #[test]
    fn a_request_without_tools_has_the_prompt_it_had() {
        let user = format!(r#""messages":[{USER}]"#);
        for more in [
            "",
            r#","tools":[]"#,
            r#","tool_choice":"auto""#,
            r#","tool_choice":null,"tools":null,"parallel_tool_calls":null"#,
            &format!(r#","tools":[{TOOL}],"tool_choice":"none""#),
        ] {
            let request = accepted(&format!("{user}{more}"));
            assert_eq!(
                (&*request.prompt, request.tools),
                ("<user>x<go>", None),
                "{more}"
            );
        }
    }

    #[test]
    fn tools_reach_the_prompt_in_the_order_of_the_request() {
        let request = accepted(&format!(r#""messages":[{USER}],"tools":[{TOOL}]"#));
        let tool = r#"{"type": "function", "function": {"name": "f", "strict": true, "description": "d", "parameters": {"type": "object", "properties": {}}}}"#;
        assert_eq!(request.prompt, format!("[{tool}]<user>x<go>"));
        let form = request.tools.expect("a reader").form;
        assert_eq!(
            (form.syntax, form.one_call),
            (CallSyntax::TaggedJson, false)
        );
    }

    #[test]
    fn a_call_and_its_answer_reach_the_prompt_also_without_tools() {
        let call = r#"{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{\"b\":1,\"a\":2}"}}]}"#;
        let answer = r#"{"role":"tool","tool_call_id":"a","content":"y"}"#;
        let request = accepted(&format!(r#""messages":[{USER},{call},{answer}]"#));
        let want = r#"<user>x<assistant><tool_call>{"name": "f", "arguments": {"b": 1, "a": 2}}</tool_call><tool>y<go>"#;
        assert_eq!((&*request.prompt, request.tools), (want, None));
    }

    #[test]
    fn no_parallel_calls_means_one_call_at_most() {
        let with = |value: &str| {
            format!(r#""messages":[{USER}],"tools":[{TOOL}],"parallel_tool_calls":{value}"#)
        };
        for (value, one_call) in [("false", true), ("true", false), ("null", false)] {
            let tools = accepted(&with(value)).tools.expect("a reader");
            assert_eq!(tools.form.one_call, one_call, "{value}");
        }
        let plain = format!(r#""messages":[{USER}],"parallel_tool_calls":1"#);
        for (template, fields) in [
            (WITH_TOOLS, with("1")),
            (WITH_TOOLS, plain.clone()),
            (PLAIN, plain),
        ] {
            let error = parse(template, &fields).expect_err("1");
            assert!(error.status == 400 && error.message.contains("parallel_tool_calls"));
        }
    }

    #[test]
    fn what_cannot_be_promised_or_read_is_a_400_with_the_field() {
        for (fields, reason) in [
            (
                r#""tool_choice":"required""#,
                "tool_choice \"required\" is not",
            ),
            (
                r#""tool_choice":{"type":"function","function":{"name":"f"}}"#,
                "tool_choice with the name",
            ),
            (r#""tool_choice":1"#, "tool_choice must be"),
            (r#""tools":"f""#, "tools must be an array"),
            (r#""tools":[{"type":"web_search"}]"#, "tools[0].type"),
        ] {
            let error = parse(WITH_TOOLS, &format!(r#""messages":[{USER}],{fields}"#));
            let error = error.expect_err(fields);
            assert!(
                error.status == 400 && error.message.contains(reason),
                "{}",
                error.message
            );
        }
    }

    #[test]
    fn a_template_without_a_form_for_tools_is_named_as_the_reason() {
        let answer = r#"{"role":"tool","tool_call_id":"a","content":"y"}"#;
        for fields in [
            format!(r#""messages":[{USER}],"tools":[{TOOL}]"#),
            format!(r#""messages":[{USER},{answer}]"#),
            format!(r#""messages":[{USER}],"tool_choice":"auto""#),
        ] {
            let error = parse(PLAIN, &fields).expect_err(&fields);
            let reason = "the chat template of this model has no form for tools";
            assert!(
                error.status == 400 && error.message.ends_with(reason),
                "{}",
                error.message
            );
        }
        for more in ["", r#","tool_choice":null"#, r#","tool_choice":"none""#] {
            let plain = parse(PLAIN, &format!(r#""messages":[{USER}]{more}"#)).expect(more);
            assert_eq!((&*plain.prompt, plain.tools), ("<user>x<go>", None));
        }
    }

    #[test]
    fn a_tokenizer_that_drops_the_tags_of_a_call_is_named_as_the_reason() {
        let mut tokenizer = byte_level_tokenizer_json();
        let tag = |id: usize, tag: &str| {
            serde_json::json!({"id": id, "content": tag, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true})
        };
        tokenizer["added_tokens"] = serde_json::json!([tag(259, CALL_OPEN), tag(260, CALL_CLOSE)]);
        let fields = format!(r#""messages":[{USER}],"tools":[{TOOL}]"#);
        let error = parse_with(tokenizer, WITH_TOOLS, &fields).expect_err("a special token");
        assert!(error
            .message
            .ends_with("its tokenizer leaves <tool_call> out of a reply"));
    }

    /// What a client gets when the model writes `parts` in `tokens` of 9 tokens at most.
    fn sent(more: &str, parts: &[&str], tokens: usize, keep_alive: Duration) -> (String, bool) {
        let request = accepted(&format!(r#""messages":[{USER}],"tools":[{TOOL}]{more}"#));
        let (mut server, mut client) = connected_pair();
        let mut transport = ReplyTransport::open(&mut server, &request, ids()).unwrap();
        transport.keep_alive_after = keep_alive;
        for part in parts {
            assert!(!transport.push_text(part));
        }
        let stopped = transport.stopped();
        transport.finish(false, 5, tokens, 9).unwrap();
        drop(server);
        let mut text = String::new();
        client.read_to_string(&mut text).unwrap();
        (
            text.split_once("\r\n\r\n").expect("a head").1.to_owned(),
            stopped,
        )
    }

    fn whole(more: &str, parts: &[&str], tokens: usize) -> (Value, bool) {
        let (body, stopped) = sent(more, parts, tokens, Duration::MAX);
        let body: Value = serde_json::from_str(&body).expect("one JSON object");
        (body["choices"][0].clone(), stopped)
    }

    const CALL: &str = r#"<tool_call>{"name": "f", "arguments": {"a": "END"}}</tool_call>"#;

    #[test]
    fn a_stream_gives_the_name_of_a_call_before_its_arguments() {
        let (open, close) = CALL.split_at(30);
        let parts = ["Look: ", open, close];
        let (body, _) = sent(r#","stream":true"#, &parts, 4, Duration::MAX);
        let chunks = body.lines().filter_map(|line| line.strip_prefix("data: {"));
        let choices: Vec<Value> = chunks
            .map(|chunk| serde_json::from_str::<Value>(&format!("{{{chunk}")).unwrap())
            .map(|chunk| chunk["choices"][0].clone())
            .collect();
        let deltas: Vec<&Value> = choices.iter().map(|choice| &choice["delta"]).collect();
        assert_eq!(deltas[1]["content"], "Look:");
        let begun = &deltas[2]["tool_calls"][0];
        assert!(begun["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("call_")));
        assert_eq!(
            (&begun["index"], &begun["type"]),
            (&0.into(), &"function".into())
        );
        assert_eq!(
            begun["function"],
            serde_json::json!({"name": "f", "arguments": ""})
        );
        let filled = serde_json::json!({"index": 0, "function": {"arguments": "{\"a\": \"END\"}"}});
        assert_eq!(deltas[3]["tool_calls"][0], filled);
        assert_eq!(choices.last().unwrap()["finish_reason"], "tool_calls");
        assert!(!body.contains("tool_call>") && body.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn a_stream_shows_life_while_a_call_is_held_back() {
        let parts = CALL.split_at(30);
        let send = |after| sent(r#","stream":true"#, &[parts.0, parts.1], 4, after).0;
        let comment = ": running the prompt\n\n";
        let silent = send(Duration::MAX);
        assert_eq!(silent.matches(comment).count(), 0);
        let alive = send(Duration::ZERO);
        let at = |text: &str| alive.find(text).expect(text);
        assert!(at(comment) < at("\"name\":\"f\""), "{alive}");
        assert_eq!(alive.replace(comment, ""), silent);
    }

    #[test]
    fn a_call_at_the_end_of_an_open_thought_goes_out_with_the_thought_closed() {
        let parts = ["<think>", "\n", CALL];
        let (choice, _) = whole("", &parts, 4);
        assert_eq!(choice["message"]["content"], "<think>\n</think>");
        assert_eq!(choice["message"]["tool_calls"][0]["function"]["name"], "f");
        assert_eq!(choice["finish_reason"], "tool_calls");
        let (stream, _) = sent(r#","stream":true"#, &parts, 4, Duration::MAX);
        let place = |text: &str| stream.find(text).expect(text);
        assert!(place("</think>") < place(r#""name":"f""#));
        assert!(place(r#""name":"f""#) < place(r#""finish_reason":"tool_calls""#));
        // A limit ended the reply, so the thought may have gone on.
        let (choice, _) = whole("", &parts, 9);
        assert_eq!(choice["message"]["content"], parts.concat());
        assert_eq!(choice["finish_reason"], "length");
    }

    #[test]
    fn a_call_that_is_cut_off_is_text_with_the_reason_length() {
        let cut = r#"<tool_call>{"name": "f", "argu"#;
        let (choice, _) = whole("", &["a ", cut], 9);
        assert_eq!(choice["message"]["content"], format!("a {cut}"));
        assert_eq!(choice["finish_reason"], "length");
        let in_the_tag = CALL.strip_suffix("ol_call>").unwrap();
        let (choice, _) = whole("", &[in_the_tag], 9);
        assert_eq!(choice["message"]["content"], in_the_tag);
        assert_eq!(choice["finish_reason"], "length");
        // Also after a call that is whole.
        let (choice, _) = whole("", &[CALL, cut], 9);
        assert_eq!(
            choice["message"]["tool_calls"].as_array().map(Vec::len),
            Some(1)
        );
        assert_eq!(choice["finish_reason"], "length");
        assert_eq!(whole("", &[CALL, " and"], 9).0["finish_reason"], "length");
        // The model ended by itself.
        let (choice, _) = whole("", &[in_the_tag], 8);
        assert_eq!(choice["finish_reason"], "tool_calls");
        // The reply was over with its one call.
        let one = r#","parallel_tool_calls":false"#;
        assert_eq!(whole(one, &[CALL], 9).0["finish_reason"], "tool_calls");
    }

    #[test]
    fn a_stop_string_counts_in_the_answer_and_not_in_a_call() {
        let stop = r#","stop":"END""#;
        let (choice, stopped) = whole(stop, &[CALL], 4);
        let call = &choice["message"]["tool_calls"][0];
        assert_eq!(call["function"]["arguments"], r#"{"a": "END"}"#);
        assert!(!stopped);
        let (choice, stopped) = whole(stop, &["one END", " two"], 4);
        assert_eq!(choice["message"]["content"], "one ");
        assert!(stopped && choice["finish_reason"] == "stop");
        // The space before a call is left out of the answer, but a stop string in it counts.
        let line_end = r#","stop":"\n""#;
        for parts in [&["one ", "\n\n", CALL][..], &["one ", "\n"], &["one \ntwo"]] {
            let (choice, _) = whole(line_end, parts, 4);
            assert_eq!(choice["message"]["content"], "one ", "{parts:?}");
            assert_eq!(choice["message"].get("tool_calls"), None);
            assert_eq!(choice["finish_reason"], "stop");
        }
        let (choice, _) = whole("", &["one ", "\n\n", CALL], 4);
        assert_eq!(choice["message"]["content"], "one");
    }

    #[test]
    fn a_reply_stops_after_its_one_call() {
        let (choice, stopped) = whole(r#","parallel_tool_calls":false"#, &[CALL, CALL], 4);
        assert!(stopped && choice["finish_reason"] == "tool_calls");
        assert_eq!(
            choice["message"]["tool_calls"].as_array().map(Vec::len),
            Some(1)
        );
        assert!(!whole("", &[CALL, CALL], 4).1);
    }
}
