//! Qwen4 in `ferrotensor serve`, against what `transformers` computes for a reduced model
//! (`scripts/qwen4_reference.py`).
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 FERROTENSOR_QWEN4_PAGED_FIXTURE=qwen4 \
//!   cargo test -p ferrotensor-cli --test serve_qwen4 -- --ignored --test-threads=1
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

/// Holds the first words of eight replies that are asked for at once, twice, to the reference.
fn eight_at_once(server: &Server, want: &Reference, dir: &Path) {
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
            let addr = &server.addr;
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

/// The reduced Qwen4 in `from` with a tokenizer whose token `n` is the word `wn` and which takes
/// away what the chat template puts around the message of the user.
fn with_tokenizer(from: &Path, to: &Path) {
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(from.join(file), to.join(file)).unwrap();
    }
    let marks = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "\n",
    ];
    let words = (0..VOCAB).map(|id| (format!("w{id}"), json!(id)));
    let marks = marks.into_iter().zip(VOCAB..);
    let marks = marks.map(|(mark, id)| (mark.to_owned(), json!(id)));
    let vocab: serde_json::Map<String, Value> = words.chain(marks).collect();
    let without =
        |pattern: &str| json!({"type": "Replace", "pattern": {"Regex": pattern}, "content": ""});
    let tokenizer = json!({"version": "1.0", "added_tokens": [],
        "normalizer": {"type": "Sequence", "normalizers": [
            without(r"^<\|im_start\|>system[^<]*<\|im_end\|>\n<\|im_start\|>user\n"),
            without(r"<\|im_end\|>\n<\|im_start\|>assistant\n<think></think>$")]},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
            "behavior": "Removed", "invert": false},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}});
    std::fs::write(to.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn qwen4_answers_eight_clients_at_once_as_the_reference_does() {
    let Some(dir) = support::fixture_dir("FERROTENSOR_QWEN4_PAGED_FIXTURE") else {
        return;
    };
    let (model, want) = (TempDir::new("qwen4"), reference(&dir));
    with_tokenizer(&dir, model.path());
    let server = Server::start_with(model.path(), &["--context", "512"]);
    assert!(
        server.log.contains("cache:") && !server.log.contains("serving one request at a time"),
        "{}",
        server.log
    );
    eight_at_once(&server, &want, &dir);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn qwen4_runs_one_request_at_a_time_where_a_flag_or_the_memory_asks_for_it() {
    let Some(dir) = support::fixture_dir("FERROTENSOR_QWEN4_PAGED_FIXTURE") else {
        return;
    };
    let (model, want) = (TempDir::new("qwen4-one"), reference(&dir));
    with_tokenizer(&dir, model.path());
    let server = Server::start_with(model.path(), &["--context", "512", "--prefill-chunk", "8"]);
    assert!(
        server
            .log
            .contains("one request at a time: --prefill-chunk is given"),
        "{}",
        server.log
    );
    let at = (20..TOKENS).find(|&at| want.next[0][at].is_some()).unwrap();
    let reply = content(ask(&server.addr, &want.ids[0][..=at], 1));
    assert_eq!(reply, format!("w{}", want.next[0][at].unwrap()));

    // So little holds no pool of experts either, and that server says so in its own words.
    let refusal = |flags: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
            .args(["serve", "--port", "0", "--vram-mib", "3", "--model"])
            .arg(model.path())
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    let told = refusal(&[]);
    assert!(
        told.contains("one request at a time: all weights take 0.0 GB"),
        "{told}"
    );
    let told = refusal(&["--cache-gb", "1"]);
    assert!(
        told.contains("--cache-gb is for many clients at once: all weights"),
        "{told}"
    );
}
