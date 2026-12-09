//! The Qwen4 chat template of `ferrotensor_graph::qwen4` against the output
//! of `apply_chat_template` in transformers 5.26.0 (tokenizer only, no
//! model): the rendered text and the token ids of 8 conversations.
//!
//! The reference is `tests/data/qwen4_chat_reference.json`, made by
//! `scripts/gen_qwen4_chat_reference.py` with transformers 5.26.0 on a CPU.
//! The ids need the real `tokenizer-compat` directory:
//! set `FERROTENSOR_QWEN4_COMPAT_DIR` to it (`tokenizer.json`, `tokenizer_config.json`
//! and, to check the template hash, `chat_template.jinja`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_graph::qwen4::{
    check_plain_text, fnv1a, special_token_strings, ChatOptions, ChatTemplate, Effort, Json,
    FNV_OFFSET, TEMPLATE_FNV,
};
use ferrotensor_loader::Tokenizer;
use std::path::PathBuf;

fn reference() -> Json {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/qwen4_chat_reference.json"
    ))
    .expect("reference file");
    Json::parse(&text).expect("reference json")
}

fn items(value: Option<&Json>) -> Vec<Json> {
    match value {
        Some(Json::Array(items)) => items.clone(),
        _ => Vec::new(),
    }
}

fn options(value: Option<&Json>) -> ChatOptions {
    let mut out = ChatOptions::default();
    let Some(Json::Object(pairs)) = value else {
        return out;
    };
    for (key, value) in pairs {
        match (key.as_str(), value) {
            ("reasoning_effort", Json::String(word)) => {
                out.reasoning_effort = Some(match word.as_str() {
                    "xhigh" => Effort::Xhigh,
                    "high" => Effort::High,
                    "low" => Effort::Low,
                    "off" => Effort::Off,
                    other => panic!("effort {other}"),
                });
            }
            ("enable_thinking", Json::Bool(b)) => out.enable_thinking = Some(*b),
            ("preserve_thinking", Json::Bool(b)) => out.preserve_thinking = *b,
            other => panic!("option {other:?}"),
        }
    }
    out
}

fn ids(value: Option<&Json>) -> Vec<u32> {
    items(value)
        .iter()
        .map(|n| match n {
            Json::Number(text) => text.parse().expect("id"),
            other => panic!("id {other:?}"),
        })
        .collect()
}

#[test]
fn rendered_text_equals_apply_chat_template() {
    let reference = reference();
    let cases = items(reference.get("cases"));
    assert!(cases.len() >= 8);
    for case in &cases {
        let name = case.get("name").and_then(Json::as_str).unwrap();
        let template = ChatTemplate::new(options(case.get("options"))).unwrap();
        let generation = !matches!(case.get("add_generation_prompt"), Some(Json::Bool(false)));
        let text = template
            .render(
                &items(case.get("messages")),
                &items(case.get("tools")),
                generation,
            )
            .unwrap();
        assert_eq!(
            text,
            case.get("text").and_then(Json::as_str).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn rendered_token_ids_equal_apply_chat_template_with_the_real_tokenizer() {
    let Ok(dir) = std::env::var("FERROTENSOR_QWEN4_COMPAT_DIR") else {
        eprintln!("skipping: set FERROTENSOR_QWEN4_COMPAT_DIR");
        return;
    };
    let dir = PathBuf::from(dir);
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
    if let Ok(jinja) = std::fs::read(dir.join("chat_template.jinja")) {
        assert_eq!(
            fnv1a(FNV_OFFSET, &jinja),
            TEMPLATE_FNV,
            "the checkpoint has another chat template than the port"
        );
    }
    let specials = special_token_strings(&tokenizer);
    for token in [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
    ] {
        assert!(specials.iter().any(|s| s == token), "{token}");
    }
    let reference = reference();
    for case in items(reference.get("cases")) {
        let name = case.get("name").and_then(Json::as_str).unwrap();
        let messages = items(case.get("messages"));
        let tools = items(case.get("tools"));
        // The conversations hold no control token as plain text.
        check_plain_text(&messages, &specials).unwrap();
        check_plain_text(&tools, &specials).unwrap();
        let template = ChatTemplate::new(options(case.get("options"))).unwrap();
        let generation = !matches!(case.get("add_generation_prompt"), Some(Json::Bool(false)));
        let text = template.render(&messages, &tools, generation).unwrap();
        let got = tokenizer.encode_continuation(&text).unwrap();
        let want = ids(case.get("ids"));
        assert_eq!(got, want, "{name}");
        assert_eq!(want, ids(case.get("ids_from_text")), "{name}");
    }
}

#[test]
fn the_template_raises_where_the_reference_raises() {
    let reference = reference();
    let errors = items(reference.get("errors"));
    assert_eq!(errors.len(), 3);
    for case in &errors {
        assert_eq!(case.get("raised"), Some(&Json::Bool(true)));
    }
    let message = |name: &str| {
        errors
            .iter()
            .find(|e| e.get("name").and_then(Json::as_str) == Some(name))
            .and_then(|e| e.get("message"))
            .and_then(Json::as_str)
            .unwrap()
            .to_string()
    };
    let conflict = ChatTemplate::new(ChatOptions {
        enable_thinking: Some(true),
        reasoning_effort: Some(Effort::Off),
        ..ChatOptions::default()
    })
    .unwrap_err();
    assert_eq!(conflict.0, message("conflict_true_off"));
    let conflict = ChatTemplate::new(ChatOptions {
        enable_thinking: Some(false),
        reasoning_effort: Some(Effort::Low),
        ..ChatOptions::default()
    })
    .unwrap_err();
    assert_eq!(conflict.0, message("conflict_false_low"));
    let role = ChatTemplate::new(ChatOptions::default())
        .unwrap()
        .body(&[Json::message("robot", "x")])
        .unwrap_err();
    assert_eq!(role.0, message("bad_role"));
}
