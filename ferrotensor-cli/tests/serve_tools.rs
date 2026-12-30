//! Tools in `ferrotensor serve`, from the request to the reply, with a model of one layer
//! that writes fixed replies: every token of its vocabulary is followed by one other. The
//! last token of the prompt, which the chat template sets, picks the reply.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "tests"
)]

mod common;

use common::{http_post, json_body, stream_events, Server};
use serde_json::{json, Value};
use std::path::Path;
use std::thread;

/// The start of each reply, and the pieces it is made of, one token each.
const REPLIES: [(&str, &[&str]); 4] = [
    (
        "<|call|>",
        &[
            "I look",
            " it up.\n",
            "<tool_call>",
            "\n{\"name\"",
            ": \"get_weather\", \"argu",
            "ments\": {\"city\": \"Pa",
            "ris\"}}\n",
            "</tool_call>",
        ],
    ),
    (
        "<|two-calls|>",
        &[
            "```json\n",
            "{\"name\": \"get_weather\",",
            " \"arguments\": {\"city\": \"Rome\"}",
            "}\n{\"name\": \"get_",
            "weather\", \"arguments\": {\"city\": \"Oslo\"}}",
            "\n```",
        ],
    ),
    ("<|answer|>", &["It is", " sunny", " in the city."]),
    ("<|text|>", &["No tool", " was", " offered."]),
];

const TEMPLATE: &str = r#"
{%- for t in tools or [] %}{{ t | tojson }}{% endfor %}
{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content or '' }}{% for c in m.tool_calls or [] %}<tool_call>
{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}
</tool_call>{% endfor %}<|im_end|>{% endfor %}<|im_start|>
{%- if messages[-1].role == 'tool' %}<|answer|>
{%- elif not tools %}<|text|>
{%- elif 'two' in messages[-1].content %}<|two-calls|>
{%- else %}<|call|>{% endif %}"#;

/// Writes the model: each token has a direction of its own, attention and feed-forward add
/// nothing, and the head turns the direction of a token into the token that follows it.
fn write_model(dir: &Path) {
    let mut tokenizer = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
    let letters = tokenizer["model"]["vocab"].as_object().unwrap().len();
    let starts = REPLIES.iter().map(|(start, _)| *start);
    let special: Vec<&str> = ["<|im_start|>", "<|im_end|>"]
        .into_iter()
        .chain(starts)
        .collect();
    let pieces = REPLIES
        .iter()
        .flat_map(|(_, pieces)| pieces.iter().copied());
    let added: Vec<&str> = special.iter().copied().chain(pieces).collect();
    let id = |token: &str| letters + added.iter().position(|t| *t == token).unwrap();
    let entries = added.iter().map(|token| {
        json!({"id": id(token), "content": token, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": special.contains(token)})
    });
    tokenizer["added_tokens"] = entries.collect();
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), TEMPLATE).unwrap();

    let size = (letters + added.len()).next_multiple_of(32);
    let end = id("<|im_end|>");
    let config = json!({"model_type": "llama", "vocab_size": size, "hidden_size": size,
        "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4,
        "num_key_value_heads": 2, "max_position_embeddings": 2048, "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0, "tie_word_embeddings": false, "eos_token_id": end});
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    let mut follows = vec![end; size];
    for (start, pieces) in REPLIES {
        let mut last = id(start);
        for piece in pieces {
            follows[last] = id(piece);
            last = id(piece);
        }
    }
    let square = |at: &dyn Fn(usize) -> usize| {
        let mut values = vec![0f32; size * size];
        (0..size).for_each(|token| values[at(token)] = 1.0);
        values
    };
    let layer = "model.layers.0";
    let (half, few) = (size / 2, 32);
    let zeros = |rows: usize, columns: usize| (vec![rows, columns], vec![0f32; rows * columns]);
    let ones = || (vec![size], vec![1f32; size]);
    let tensors = [
        (
            "model.embed_tokens.weight".to_owned(),
            (vec![size, size], square(&|t| t * size + t)),
        ),
        (
            "lm_head.weight".to_owned(),
            (vec![size, size], square(&|t| follows[t] * size + t)),
        ),
        ("model.norm.weight".to_owned(), ones()),
        (format!("{layer}.input_layernorm.weight"), ones()),
        (format!("{layer}.post_attention_layernorm.weight"), ones()),
        (
            format!("{layer}.self_attn.q_proj.weight"),
            zeros(size, size),
        ),
        (
            format!("{layer}.self_attn.k_proj.weight"),
            zeros(half, size),
        ),
        (
            format!("{layer}.self_attn.v_proj.weight"),
            zeros(half, size),
        ),
        (
            format!("{layer}.self_attn.o_proj.weight"),
            zeros(size, size),
        ),
        (format!("{layer}.mlp.gate_proj.weight"), zeros(few, size)),
        (format!("{layer}.mlp.up_proj.weight"), zeros(few, size)),
        (format!("{layer}.mlp.down_proj.weight"), zeros(size, few)),
    ];
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(name, (shape, values))| {
            (
                name,
                shape,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
        })
        .collect();
    let views = bytes.iter().map(|(name, shape, data)| {
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), data);
        (name.as_str(), view.unwrap())
    });
    let file = safetensors::tensor::serialize(views, &None).unwrap();
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

/// Sends a request that offers two tools; returns the status and the body.
fn ask(addr: &str, messages: &Value, more: &Value) -> (u16, String) {
    let tool = |name: &str| {
        json!({"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}}}})
    };
    let mut body = json!({"messages": messages, "temperature": 0, "max_tokens": 50,
        "tools": [tool("get_weather"), tool("get_time")]});
    for (key, value) in more.as_object().unwrap() {
        body[key] = value.clone();
    }
    http_post(addr, "/v1/chat/completions", &body.to_string())
}

/// The content, the calls as name and arguments, and the finish reason of a whole reply.
type Reply = (Value, Vec<(String, String)>, String);

fn whole((status, body): (u16, String)) -> (Reply, Value) {
    assert_eq!(status, 200, "{body}");
    let body = json_body(&body);
    let choice = &body["choices"][0];
    let message = choice["message"].clone();
    let calls = message["tool_calls"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let text = |value: &Value| value.as_str().expect("a text").to_owned();
    let pair = |call: &Value| {
        let function = &call["function"];
        (text(&function["name"]), text(&function["arguments"]))
    };
    let calls = calls.iter().map(pair).collect();
    (
        (
            message["content"].clone(),
            calls,
            text(&choice["finish_reason"]),
        ),
        message,
    )
}

/// The same from a stream, whose pieces are put together as a client does.
fn streamed((status, body): (u16, String)) -> Reply {
    assert_eq!(status, 200, "{body}");
    let (mut content, mut calls, mut finish) = (String::new(), Vec::new(), None);
    for chunk in stream_events(&body) {
        let choice = &chunk["choices"][0];
        content += choice["delta"]["content"].as_str().unwrap_or_default();
        for piece in choice["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let index = piece["index"].as_u64().unwrap() as usize;
            if let Some(name) = piece["function"]["name"].as_str() {
                assert!(index == calls.len() && piece["id"].is_string(), "{piece}");
                calls.push((name.to_owned(), String::new()));
            }
            calls[index].1 += piece["function"]["arguments"].as_str().unwrap();
        }
        finish = choice["finish_reason"]
            .as_str()
            .map(str::to_owned)
            .or(finish);
    }
    let content = if content.is_empty() {
        Value::Null
    } else {
        content.into()
    };
    (content, calls, finish.expect("a finish reason"))
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn weather(city: &str) -> (String, String) {
    (
        "get_weather".to_owned(),
        format!("{{\"city\": \"{city}\"}}"),
    )
}

fn first_call() -> Reply {
    (
        "I look it up.".into(),
        vec![weather("Paris")],
        "tool_calls".to_owned(),
    )
}

/// A call, its answer and the final text, whole and streamed.
fn check_loop(server: &Server) {
    let question = user("one");
    let (reply, message) = whole(ask(&server.addr, &question, &json!({})));
    assert_eq!(reply, first_call());
    assert_eq!(
        streamed(ask(&server.addr, &question, &json!({"stream": true}))),
        first_call()
    );
    let id = &message["tool_calls"][0]["id"];
    let answer = json!({"role": "tool", "tool_call_id": id, "content": "sunny"});
    let history = json!([question[0], message, answer]);
    let last = (
        "It is sunny in the city.".into(),
        Vec::new(),
        "stop".to_owned(),
    );
    assert_eq!(whole(ask(&server.addr, &history, &json!({}))).0, last);
    assert_eq!(
        streamed(ask(&server.addr, &history, &json!({"stream": true}))),
        last
    );
}

fn model(tag: &str) -> common::TempDir {
    let dir = common::TempDir::new(tag);
    write_model(dir.path());
    dir
}

#[test]
#[ignore = "needs a GPU"]
fn a_client_gets_a_call_and_then_the_answer() {
    let model = model("tools-loop");
    let server = Server::start(model.path(), &[]);
    assert!(
        !server.log.contains("one request at a time"),
        "{}",
        server.log
    );
    check_loop(&server);
}

#[test]
#[ignore = "needs a GPU"]
fn the_server_for_one_request_at_a_time_takes_tools_too() {
    let model = model("tools-one");
    // Too little for a page of the batched server.
    let server = Server::start(model.path(), &["--cache-gb", "0.000001"]);
    assert!(
        server.log.contains("one request at a time"),
        "{}",
        server.log
    );
    check_loop(&server);
    let with_stop = ask(&server.addr, &user("one"), &json!({"stop": "city"}));
    assert_eq!(whole(with_stop).0, first_call(), "a stop string cut a call");
}

/// The model writes on after its call, so the token count shows where it stopped.
#[test]
#[ignore = "needs a GPU"]
fn the_model_stops_after_the_one_call_that_is_allowed() {
    let model = model("tools-single");
    let want = (Value::Null, vec![weather("Rome")], "tool_calls".to_owned());
    for flags in [&[][..], &["--cache-gb", "0.000001"]] {
        let server = Server::start(model.path(), flags);
        let more = json!({"parallel_tool_calls": false});
        let (status, body) = ask(&server.addr, &user("two"), &more);
        // The fourth of the six pieces ends the first call.
        assert_eq!(
            json_body(&body)["usage"]["completion_tokens"],
            4,
            "{flags:?}"
        );
        assert_eq!(whole((status, body)).0, want, "{flags:?}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn many_clients_at_once_get_their_own_calls() {
    let model = model("tools-many");
    let server = Server::start(model.path(), &[]);
    let two = (
        Value::Null,
        vec![weather("Rome"), weather("Oslo")],
        "tool_calls".to_owned(),
    );
    let none = ("No tool was offered.".into(), Vec::new(), "stop".to_owned());
    let kinds = [
        (user("one"), json!({}), first_call()),
        (user("two"), json!({}), two),
        (user("one"), json!({"tool_choice": "none"}), none),
    ];
    let clients = (0..12).map(|client| {
        let (messages, mut more, want) = kinds[client % kinds.len()].clone();
        let stream = client % 2 == 0;
        more["stream"] = stream.into();
        let addr = server.addr.clone();
        thread::spawn(move || {
            let answer = ask(&addr, &messages, &more);
            let got = if stream {
                streamed(answer)
            } else {
                whole(answer).0
            };
            assert_eq!(got, want, "client {client}");
        })
    });
    let clients: Vec<_> = clients.collect();
    clients
        .into_iter()
        .for_each(|client| client.join().expect("a client"));
}
