//! Qwen3.5 and Qwen3 with experts in `ferrotensor serve`, against what `transformers` computes
//! for a reduced model of each kind (`scripts/qwen35_reference.py`).
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 FERROTENSOR_QWEN35_TINY_FIXTURE=qwen3_5:qwen3_5_moe:qwen3_moe \
//!   cargo test -p ferrotensor-cli --test serve_qwen35 -- --include-ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use common::{http_post, json_body, Server, TempDir};
use safetensors::SafeTensors;
use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;
use std::thread;

const VOCAB: usize = 300;
const TOKENS: usize = 300;

/// The texts of the reference and the token that is most likely behind each place, where it
/// leads the second by more than the rounding of any kernel.
struct Reference {
    ids: Vec<Vec<u32>>,
    next: Vec<Vec<Option<u32>>>,
}

fn reference(dir: &Path) -> Reference {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let words = |name: &str| {
        file.tensor(name)
            .unwrap()
            .data()
            .as_chunks::<8>()
            .0
            .to_vec()
    };
    let ids: Vec<u32> = words("ids")
        .into_iter()
        .map(|id| i64::from_le_bytes(id) as u32)
        .collect();
    let logits: Vec<f64> = words("logits")
        .into_iter()
        .map(f64::from_le_bytes)
        .collect();
    let most_likely = |row: &[f64]| {
        let mut order: Vec<usize> = (0..VOCAB).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let lead = row[order[0]] - row[order[1]];
        // Token 2 ends a reply, so it is not seen in the text.
        (lead > 0.02 * row[order[0]].abs() && order[0] != 2).then_some(order[0] as u32)
    };
    let next: Vec<_> = logits.chunks(VOCAB).map(most_likely).collect();
    Reference {
        ids: ids.chunks(TOKENS).map(<[u32]>::to_vec).collect(),
        next: next.chunks(TOKENS).map(<[_]>::to_vec).collect(),
    }
}

/// The reduced model in `from` with a tokenizer whose token `n` is the word `wn`, and a
/// template that prints the last message as it is.
fn with_tokenizer(from: &Path, to: &Path) {
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(from.join(file), to.join(file)).unwrap();
    }
    let vocab: serde_json::Map<String, Value> =
        (0..VOCAB).map(|id| (format!("w{id}"), json!(id))).collect();
    let tokenizer = json!({"version": "1.0", "added_tokens": [],
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}});
    std::fs::write(to.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let template = "{{ messages[-1].content }}";
    std::fs::write(to.join("chat_template.jinja"), template).unwrap();
}

/// The status and the body of a greedy reply of up to `max_tokens` tokens to the prompt `ids`.
fn ask(addr: &str, ids: &[u32], max_tokens: usize) -> (u16, Value) {
    let words: Vec<String> = ids.iter().map(|id| format!("w{id}")).collect();
    let messages = json!([{"role": "user", "content": words.join(" ")}]);
    let body = json!({"messages": messages, "temperature": 0, "max_tokens": max_tokens});
    let (status, body) = http_post(addr, "/v1/chat/completions", &body.to_string());
    (status, json_body(&body))
}

fn content((status, body): (u16, Value)) -> String {
    assert_eq!(status, 200, "{body}");
    body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_answers_eight_clients_at_once_as_the_reference_does() {
    let Some(dirs) = support::fixture_dirs("FERROTENSOR_QWEN35_TINY_FIXTURE") else {
        return;
    };
    for dir in dirs {
        let (model, want) = (TempDir::new("qwen35"), reference(&dir));
        with_tokenizer(&dir, model.path());
        let server = Server::start(model.path(), &[]);
        assert!(server.log.contains("cache:") && !server.log.contains("solo cache"));
        // Prompts of up to three pages; the later ones go on from a text that was asked before.
        let sure = |text: usize, from: usize| {
            let place = (from..TOKENS).find(|&at| want.next[text][at].is_some());
            (text, place.unwrap())
        };
        for from in [[20, 130, 200], [90, 170, 280]] {
            let mut asks: Vec<_> = (0..3)
                .flat_map(|text| from.map(|at| sure(text, at)))
                .collect();
            asks.truncate(8);
            let replies: Vec<String> = thread::scope(|scope| {
                let (addr, want) = (&server.addr, &want);
                let client = |&(text, at): &(usize, usize)| {
                    scope.spawn(move || content(ask(addr, &want.ids[text][..=at], 1)))
                };
                let clients: Vec<_> = asks.iter().map(client).collect();
                clients.into_iter().map(|c| c.join().unwrap()).collect()
            });
            for ((text, at), reply) in asks.into_iter().zip(replies) {
                let next = want.next[text][at].unwrap();
                assert_eq!(
                    reply,
                    format!("w{next}"),
                    "{}, text {text}, {at}",
                    dir.display()
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_refuses_a_conversation_longer_than_its_pages() {
    let Some(dirs) = support::fixture_dirs("FERROTENSOR_QWEN35_TINY_FIXTURE") else {
        return;
    };
    let model = TempDir::new("qwen35-long");
    with_tokenizer(&dirs[0], model.path());
    let server = Server::start(model.path(), &["--cache-gb", "0.002"]);
    assert!(
        server.log.contains("longer conversations are refused"),
        "{}",
        server.log
    );
    let (status, body) = ask(&server.addr, &[7; 4000], 1);
    let error = &body["error"];
    assert_eq!(
        (status, error["code"].as_str()),
        (400, Some("context_length_exceeded"))
    );
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("a larger --cache-gb"),
        "{error}"
    );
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
