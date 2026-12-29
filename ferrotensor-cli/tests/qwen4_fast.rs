//! `ferrotensor generate --fast` on a tiny random `qwen4_moe` model.
//!
//! The tests are `#[ignore]`d and need `FERROTENSOR_QWEN4_DRAFT_FIXTURE` to name
//! an output directory of `scripts/gen_qwen4_draft_fixture.py` with its pack
//! `model.ft.gguf`. Run them with `FERROTENSOR_RUN_GPU_TESTS=1 cargo test
//! -p ferrotensor-cli --test qwen4_fast -- --ignored`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use serde_json::Value;
use std::process::{Command, Output};

/// The checkpoint directory and its pack.
fn fixture() -> Option<(String, String)> {
    let required = std::env::var("FERROTENSOR_CI_QWEN4_SUITE").as_deref() == Ok("fast");
    let dir = match std::env::var("FERROTENSOR_QWEN4_DRAFT_FIXTURE") {
        Ok(val) => {
            let trimmed = val.trim().to_owned();
            assert!(
                !trimmed.is_empty() && std::path::Path::new(&trimmed).exists(),
                "FERROTENSOR_QWEN4_DRAFT_FIXTURE points to missing path {trimmed}"
            );
            trimmed
        }
        Err(_) if required => {
            panic!("CI requires FERROTENSOR_QWEN4_DRAFT_FIXTURE to be set, but it is missing")
        }
        Err(_) => {
            eprintln!("skipping: set FERROTENSOR_QWEN4_DRAFT_FIXTURE");
            return None;
        }
    };
    let pack = format!("{dir}/model.ft.gguf");
    assert!(
        std::path::Path::new(&pack).exists(),
        "missing draft pack {pack}"
    );
    Some((dir, pack))
}

fn generate(model: &str, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(["generate", "--raw", "--model", model])
        .args(["--prompt", "hello world, hello world, hello"])
        .args(["--max-new-tokens", "40", "--temperature", "0", "--json"])
        .args(extra)
        .output()
        .expect("run the ferrotensor binary")
}

/// What a refused run says: a JSON object on stdout with `--json`, except for
/// flags that do not parse.
fn refusal(out: &Output) -> String {
    [&out.stdout[..], &out.stderr[..]]
        .map(String::from_utf8_lossy)
        .concat()
}

fn json(out: &Output) -> Value {
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    serde_json::from_slice(&out.stdout).expect("one JSON object")
}

/// With a slot for every expert nothing is late or left out, so the passes
/// write what the exact model writes token by token.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_fast_reply_with_every_expert_in_memory_is_the_exact_one() {
    let Some((_, pack)) = fixture() else { return };
    let slots = ["--expert-slots", "8"];
    let exact = json(&generate(
        &pack,
        &[&slots[..], &["--hyper-q4", "--no-q8-sidecar"]].concat(),
    ));
    assert!(exact["fast"].is_null());
    let fast = json(&generate(&pack, &[&slots[..], &["--fast"]].concat()));
    assert_eq!(fast["token_ids"], exact["token_ids"]);
    assert_eq!(fast["text"], exact["text"]);
    assert_eq!(fast["prefill_chunk"], 256);
    let report = &fast["fast"];
    assert_eq!(report["weight_left_out"], 0.0);
    assert_eq!(report["weight_late"], 0.0);
    // The smallest chunk leaves one token alone at the end of a prompt.
    let small = ["--fast", "--prefill-chunk", "2"];
    let small = json(&generate(&pack, &[&slots[..], &small].concat()));
    assert_eq!(small["prefill_chunk"], 2);
    assert_eq!(small["new_tokens"], exact["new_tokens"]);
}

/// From a pool of 3 of 8 experts a reply repeats itself, whenever its reads
/// land, and a floor of 1 leaves out more than a floor of 0.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn a_fast_reply_from_a_small_pool_repeats_itself() {
    let Some((_, pack)) = fixture() else { return };
    let run = |floor: &str| {
        let slots = ["--fast", "--expert-slots", "3", "--fast-floor", floor];
        json(&generate(&pack, &slots))
    };
    let first = run("0.12");
    assert_eq!(run("0.12")["token_ids"], first["token_ids"]);
    let left_out = |json: &Value| json["fast"]["weight_left_out"].as_f64().expect("share");
    let (all, none) = (left_out(&run("0")), left_out(&run("1")));
    assert!(all < 1e-6 && none > 0.05, "{all} {none}");
    assert!(all <= left_out(&first) && left_out(&first) <= none);

    let passes = &first["fast"]["passes"];
    let count = |key: &str| passes[key].as_u64().expect("count");
    assert_eq!(count("rows"), 4);
    // The last token of a cut reply does not run.
    let new = first["new_tokens"].as_u64().expect("tokens");
    assert_eq!(count("tokens"), new - 1);
    assert!(count("passes") <= count("tokens"));
}

#[test]
#[ignore = "needs FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn what_fast_does_not_run_with_exits_with_2() {
    let Some((checkpoint, pack)) = fixture() else {
        return;
    };
    for (model, extra) in [
        (&checkpoint, &[][..]),
        (&pack, &["--speculate", "mtp"]),
        (&pack, &["--speculate", "ngram"]),
        (&pack, &["--trace", "unused"]),
        (&pack, &["--dump-layers", "unused"]),
        (&pack, &["--experts-per-token", "1"]),
        (&pack, &["--fast-floor", "2"]),
        (&pack, &["--read-ahead", "off"]),
        (&pack, &["--prefill-chunk", "1"]),
    ] {
        let out = generate(model, &[&["--fast"], extra].concat());
        let said = refusal(&out);
        assert_eq!(out.status.code(), Some(2), "{extra:?}: {said}");
        assert!(said.contains("--fast"), "{extra:?}: {said}");
    }
    // The tiny pack of the other tests has no draft head.
    if let Ok(plain) = std::env::var("FERROTENSOR_QWEN4_TINY_PACK") {
        let out = generate(&plain, &["--fast"]);
        assert_eq!(out.status.code(), Some(2));
        assert!(refusal(&out).contains("draft head"));
    }
    let serve = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(["serve", "--model", &pack, "--fast", "--port", "0"])
        .output()
        .expect("run the ferrotensor binary");
    assert_eq!(serve.status.code(), Some(2));
    assert!(refusal(&serve).contains("--fast"));
}
