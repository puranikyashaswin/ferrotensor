//! `ferrotensor generate` on a tiny random `qwen4_moe` model.
//!
//! The tests are `#[ignore]`d and need `QWEN4_TINY_MODEL` to name a
//! checkpoint directory (`config.json`, `model.safetensors`, a byte-level
//! `tokenizer.json`). Run them with `FERROTENSOR_RUN_GPU_TESTS=1 cargo test
//! -p ferrotensor-cli --test qwen4_generate -- --ignored`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::process::{Command, Output};

fn model() -> Option<String> {
    std::env::var("QWEN4_TINY_MODEL").ok()
}

fn generate(model: &str, new_tokens: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(["generate", "--model", model, "--prompt", "hello world"])
        .args([
            "--max-new-tokens",
            new_tokens,
            "--temperature",
            "0",
            "--json",
        ])
        .args(extra)
        .output()
        .expect("run the ferrotensor binary")
}

fn token_ids(out: &Output) -> Vec<u64> {
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("one JSON object");
    json["token_ids"]
        .as_array()
        .expect("token_ids")
        .iter()
        .map(|v| v.as_u64().expect("id"))
        .collect()
}

#[test]
#[ignore = "needs a GPU and QWEN4_TINY_MODEL"]
fn a_pool_smaller_than_the_experts_gives_the_same_tokens() {
    let Some(model) = model() else { return };
    let all = token_ids(&generate(&model, "6", &["--raw", "--expert-slots", "8"]));
    let few = token_ids(&generate(&model, "6", &["--raw", "--expert-slots", "3"]));
    assert_eq!(all.len(), 6);
    assert_eq!(all, few);
}

#[test]
#[ignore = "needs QWEN4_TINY_MODEL"]
fn what_is_not_built_exits_with_2() {
    let Some(model) = model() else { return };
    let chat = generate(&model, "6", &["--expert-slots", "8"]);
    assert_eq!(chat.status.code(), Some(2));
    let long = generate(&model, "3000", &["--raw", "--expert-slots", "8"]);
    assert_eq!(long.status.code(), Some(2));
    let pool = generate(&model, "6", &["--raw", "--expert-slots", "1"]);
    assert_eq!(pool.status.code(), Some(2));
}
