//! Qwen3.5 and Qwen3 with experts in `ferrotensor serve`, against what `transformers` writes
//! with a reduced model of each kind (`scripts/qwen35_reference.py`).
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 FERROTENSOR_QWEN35_TINY_FIXTURE=qwen3_5:qwen3_5_moe:qwen3_moe \
//!   cargo test -p ferrotensor-cli --test serve_qwen35 -- --include-ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "common/qwen35.rs"]
mod qwen35;

use common::{http_post, json_body, Server, TempDir};
use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;
use std::thread;

/// The reduced model in `from` with a tokenizer whose token `n` is the word `wn`, and a
/// template that prints the last message as it is.
fn with_tokenizer(from: &Path) -> TempDir {
    let to = TempDir::new("qwen35");
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(from.join(file), to.path().join(file)).unwrap();
    }
    let vocab: serde_json::Map<String, Value> =
        (0..300).map(|id| (format!("w{id}"), json!(id))).collect();
    let tokenizer = json!({"version": "1.0", "added_tokens": [],
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}});
    std::fs::write(to.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let template = "{{ messages[-1].content }}";
    std::fs::write(to.path().join("chat_template.jinja"), template).unwrap();
    to
}

fn words(ids: &[u32]) -> String {
    let words: Vec<String> = ids.iter().map(|id| format!("w{id}")).collect();
    words.join(" ")
}

/// The status and the body of a greedy reply of up to `max_tokens` tokens to the prompt `ids`.
fn ask(addr: &str, ids: &[u32], max_tokens: usize) -> (u16, Value) {
    let messages = json!([{"role": "user", "content": words(ids)}]);
    let body = json!({"messages": messages, "temperature": 0, "max_tokens": max_tokens});
    let (status, body) = http_post(addr, "/v1/chat/completions", &body.to_string());
    (status, json_body(&body))
}

/// Sends the prompts of `wanted` at once, and holds the replies to those there.
fn check(server: &Server, wanted: &[qwen35::Reply], what: &str) {
    thread::scope(|scope| {
        let client = |(prompt, reply): &'_ qwen35::Reply| {
            let (prompt, reply) = (prompt.clone(), words(reply));
            scope.spawn(move || {
                let (status, body) = ask(&server.addr, &prompt, 4);
                let got = &body["choices"][0]["message"]["content"];
                let asked = prompt.len();
                assert_eq!(
                    (status, got),
                    (200, &json!(reply)),
                    "{what}, {asked} tokens"
                );
            })
        };
        wanted.iter().map(client).for_each(drop);
    });
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_answers_eight_clients_as_the_reference_does() {
    for dir in qwen35::models().unwrap_or_default() {
        let (model, wanted) = (with_tokenizer(&dir), qwen35::replies(&dir, "greedy"));
        let server = Server::start(model.path(), &[]);
        assert!(server.log.contains("cache:") && !server.log.contains("solo cache"));
        assert!(wanted.len() >= 8, "{} replies", wanted.len());
        // The later prompts go on from texts that were asked before.
        wanted
            .chunks(8)
            .for_each(|some| check(&server, some, &dir.display().to_string()));
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_in_4_bits_answers_as_the_reference_with_the_decoded_weights() {
    for dir in qwen35::models().unwrap_or_default() {
        let (model, wanted) = (with_tokenizer(&dir), qwen35::replies(&dir, "greedy_q4"));
        let server = Server::start(model.path(), &["--q4-weights"]);
        assert!(server.log.contains("weights: 4-bit"), "{}", server.log);
        check(&server, &wanted, &format!("{} in 4 bits", dir.display()));
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_refuses_a_conversation_longer_than_its_pages() {
    let Some(dirs) = qwen35::models() else {
        return;
    };
    let model = with_tokenizer(&dirs[0]);
    let server = Server::start(model.path(), &["--cache-gb", "0.002"]);
    let refused = "longer conversations are refused";
    assert!(server.log.contains(refused), "{}", server.log);
    // The checkpoint was made for 4,096 tokens.
    for (tokens, helps) in [(4000, true), (4096, false)] {
        let (status, body) = ask(&server.addr, &vec![7; tokens], 1);
        let error = &body["error"];
        let code = error["code"].as_str();
        assert_eq!((status, code), (400, Some("context_length_exceeded")));
        let message = error["message"].as_str().unwrap();
        assert_eq!(message.contains("a larger --cache-gb"), helps, "{message}");
        assert_eq!(message.contains("holds 4096"), !helps, "{message}");
    }
    assert_eq!(ask(&server.addr, &[7; 300], 1).0, 200);
}

#[test]
fn qwen35_takes_no_adapter() {
    let model = TempDir::new("qwen35-lora");
    std::fs::write(
        model.path().join("config.json"),
        r#"{"model_type": "qwen3_5"}"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(["serve", "--port", "0", "--lora", "a.safetensors", "--model"])
        .arg(model.path())
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.code() == Some(2) && error.contains("--lora is not supported"),
        "{error}"
    );
}
