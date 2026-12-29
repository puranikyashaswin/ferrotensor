//! `ferrotensor generate` on a tiny random `qwen4_moe` model.
//!
//! The tests are `#[ignore]`d and need `FERROTENSOR_QWEN4_TINY_MODEL` to name a
//! checkpoint directory (`config.json`, `model.safetensors`, a byte-level
//! `tokenizer.json`). Run them with `FERROTENSOR_RUN_GPU_TESTS=1 cargo test
//! -p ferrotensor-cli --test qwen4_generate -- --ignored`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::process::{Command, Output};

fn require_env(var: &str) -> Option<String> {
    let required = matches!(
        std::env::var("FERROTENSOR_CI_QWEN4_SUITE").as_deref(),
        Ok("parity" | "fast")
    );
    match std::env::var(var) {
        Ok(val) => {
            let trimmed = val.trim().to_owned();
            assert!(
                !trimmed.is_empty() && std::path::Path::new(&trimmed).exists(),
                "{var} points to missing path {trimmed}"
            );
            Some(trimmed)
        }
        Err(_) if required => panic!("CI requires {var} to be set, but it is missing"),
        Err(_) => None,
    }
}

fn model() -> Option<String> {
    require_env("FERROTENSOR_QWEN4_TINY_MODEL")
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
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn a_pool_smaller_than_the_experts_gives_the_same_tokens() {
    let Some(model) = model() else { return };
    let all = token_ids(&generate(&model, "6", &["--raw", "--expert-slots", "8"]));
    let few = token_ids(&generate(&model, "6", &["--raw", "--expert-slots", "3"]));
    assert_eq!(all.len(), 6);
    assert_eq!(all, few);
}

#[test]
#[ignore = "needs FERROTENSOR_QWEN4_TINY_MODEL"]
fn what_is_not_built_exits_with_2() {
    let Some(model) = model() else { return };
    let chat = generate(&model, "6", &["--expert-slots", "8"]);
    assert_eq!(chat.status.code(), Some(2));
    let pool = generate(&model, "6", &["--raw", "--expert-slots", "1"]);
    assert_eq!(pool.status.code(), Some(2));
}

fn stdout_json(out: &Output) -> serde_json::Value {
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("one JSON object")
}

/// Without `--expert-slots`, and with `auto`, the memory of the machine
/// sizes the pool: the 8 experts of the tiny model all fit, the floor of 8
/// slots is the ceiling too, and the tokens are those of a fixed pool.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn expert_slots_auto_is_the_default_and_a_number_fixes_the_pool() {
    let Some(model) = model() else { return };
    let fixed = stdout_json(&generate(&model, "6", &["--raw", "--expert-slots", "3"]));
    assert_eq!(fixed["expert_slots"], 3);
    assert_eq!(fixed["slot_resizes"], 0);
    assert_eq!(fixed["slot_sizes"], serde_json::json!([3]));
    for flags in [&["--raw"][..], &["--raw", "--expert-slots", "auto"]] {
        let auto = stdout_json(&generate(&model, "6", flags));
        assert_eq!(auto["expert_slots"], 8);
        assert_eq!(auto["slot_resizes"], 0);
        assert_eq!(auto["slot_sizes"], serde_json::json!([8]));
        assert_eq!(auto["token_ids"], fixed["token_ids"]);
    }
    let bad = generate(&model, "6", &["--raw", "--expert-slots", "many"]);
    assert_eq!(bad.status.code(), Some(2));
    assert!(bad.stdout.is_empty());
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ft-qwen4-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn the_trace_object_agrees_with_the_expert_counters() {
    let Some(model) = model() else { return };
    let json = stdout_json(&generate(&model, "6", &["--raw", "--expert-slots", "3"]));
    let trace = &json["trace"];
    let hits = json["expert_hits"].as_u64().expect("hits");
    let misses = json["expert_misses"].as_u64().expect("misses");
    assert!(misses > 0, "a pool of 3 must miss");
    let rate = trace["hit_rate"].as_f64().expect("hit_rate");
    let want = hits as f64 / (hits + misses) as f64;
    assert!((rate - want).abs() < 1e-9, "{rate} vs {want}");
    assert_eq!(trace["ssd_reads"].as_u64(), Some(misses));
    assert_eq!(trace["dropped_records"].as_u64(), Some(0));
    let ms = &trace["ms_per_token"];
    let total = ms["total"].as_f64().expect("total");
    let parts = ms["gpu_wait"].as_f64().expect("gpu")
        + ms["ssd_wait"].as_f64().expect("ssd")
        + ms["other"].as_f64().expect("other");
    assert!(
        (total - parts).abs() < 1e-6 * total.max(1.0),
        "{total} vs {parts}"
    );
    assert!(trace["prefetch"].is_null() && trace["draft"].is_null());
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn skipping_reports_the_experts_per_token_and_refuses_a_bad_threshold() {
    let Some(model) = model() else { return };
    let run = |beta: &str| {
        stdout_json(&generate(
            &model,
            "8",
            &["--raw", "--expert-slots", "3", "--skip-experts", beta],
        ))
    };
    // The tiny model routes 2 experts per token; no flag and 0 are the same run.
    let plain = stdout_json(&generate(&model, "8", &["--raw", "--expert-slots", "3"]));
    let zero = run("0");
    assert_eq!(plain["experts_per_token"].as_f64(), Some(2.0));
    assert_eq!(plain["token_ids"], zero["token_ids"]);
    assert_eq!(plain["text"], zero["text"]);
    let skipped = run("0.9");
    let per_token = skipped["experts_per_token"].as_f64().expect("experts");
    assert!((1.0..2.0).contains(&per_token), "{per_token}");
    let reads = |j: &serde_json::Value| j["trace"]["ssd_reads"].as_u64().expect("reads");
    assert!(reads(&skipped) < reads(&zero));
    for bad in ["1", "-0.1", "2"] {
        let out = generate(
            &model,
            "2",
            &["--raw", "--expert-slots", "3", "--skip-experts", bad],
        );
        assert_eq!(out.status.code(), Some(2), "beta {bad}");
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn fewer_experts_per_token_are_reported_and_a_bad_count_is_refused() {
    let Some(model) = model() else { return };
    let run = |k: &str| {
        stdout_json(&generate(
            &model,
            "8",
            &["--raw", "--expert-slots", "3", "--experts-per-token", k],
        ))
    };
    // The tiny model routes 2 experts per token: K 2 is the plain run.
    let plain = stdout_json(&generate(&model, "8", &["--raw", "--expert-slots", "3"]));
    let full = run("2");
    assert_eq!(plain["token_ids"], full["token_ids"]);
    assert_eq!(plain["text"], full["text"]);
    assert_eq!(plain["expert_hits"], full["expert_hits"]);
    assert_eq!(plain["expert_misses"], full["expert_misses"]);
    let one = run("1");
    assert_eq!(one["experts_per_token"].as_f64(), Some(1.0));
    let reads = |j: &serde_json::Value| j["trace"]["ssd_reads"].as_u64().expect("reads");
    assert!(reads(&one) < reads(&full));
    for bad in ["0", "3"] {
        let out = generate(
            &model,
            "2",
            &["--raw", "--expert-slots", "3", "--experts-per-token", bad],
        );
        assert_eq!(out.status.code(), Some(2), "K {bad}");
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn a_trace_file_has_a_header_and_per_layer_records() {
    let Some(model) = model() else { return };
    let dir = scratch("trace");
    let file = dir.join("run.ftrace");
    let json = stdout_json(&generate(
        &model,
        "4",
        &[
            "--raw",
            "--expert-slots",
            "3",
            "--trace",
            file.to_str().expect("utf8"),
        ],
    ));
    let bytes = std::fs::read(&file).expect("trace file");
    assert_eq!(&bytes[..8], b"FTRACE01");
    let len = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")) as usize;
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[12..12 + len]).expect("header JSON");
    assert_eq!(header["run"]["layer_taps"], true);
    assert!(header["commit"].as_str().is_some_and(|c| !c.is_empty()));
    assert!(header["model"]["config_hash"].as_str().is_some());
    let record = header["records"]["record_bytes"]
        .as_u64()
        .expect("record_bytes") as usize;
    let body = &bytes[12 + len..];
    assert_eq!(body.len() % record, 0);
    let mut kinds = [0usize; 4];
    for r in body.chunks(record) {
        kinds[usize::from(r[0]).min(3)] += 1;
    }
    let layers = header["config"]["layers"].as_u64().expect("layers") as usize;
    let tokens = json["trace"]["tokens"].as_u64().expect("tokens") as usize;
    assert_eq!(kinds[1], tokens, "one token record per token");
    assert_eq!(
        kinds[2],
        tokens * layers,
        "one layer record per layer per token"
    );
    assert!(kinds[3] >= 2, "a sample at the start and at the close");
    assert_eq!(json["trace"]["file"].as_str(), file.to_str());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn dump_layers_writes_one_file_per_layer_of_the_right_size() {
    let Some(model) = model() else { return };
    let dir = scratch("dump");
    let out = dir.join("dump");
    let json = stdout_json(&generate(
        &model,
        "2",
        &[
            "--raw",
            "--expert-slots",
            "8",
            "--dump-layers",
            out.to_str().expect("utf8"),
        ],
    ));
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.join("manifest.json")).expect("manifest"))
            .expect("manifest JSON");
    let layers = manifest["layers"].as_u64().expect("layers") as usize;
    let streams = manifest["hc_streams"].as_u64().expect("streams") as usize;
    let hidden = manifest["hidden"].as_u64().expect("hidden") as usize;
    let tokens = manifest["tokens"].as_array().expect("tokens").len();
    assert_eq!(Some(tokens as u64), json["prompt_tokens"].as_u64());
    for l in 0..layers {
        let len = std::fs::metadata(out.join(format!("layer_{l:02}.f32")))
            .expect("layer file")
            .len() as usize;
        assert_eq!(len, tokens * streams * hidden * 4, "layer {l}");
    }
    let logits = std::fs::read(out.join("logits_last.f32")).expect("logits");
    assert!(!logits.is_empty() && logits.len().is_multiple_of(4));
    let _ = std::fs::remove_dir_all(&dir);
}

fn pack() -> Option<String> {
    require_env("FERROTENSOR_QWEN4_TINY_PACK")
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_PACK"]
fn read_ahead_gives_the_same_tokens_and_reports_the_prefetch() {
    let Some(pack) = pack() else { return };
    let base = ["--raw", "--expert-slots", "3"];
    let off = stdout_json(&generate(&pack, "8", &base));
    let want = off["token_ids"].clone();
    assert!(off["trace"]["prefetch"].is_null());
    for mode in ["layer", "predict"] {
        let json = stdout_json(&generate(
            &pack,
            "8",
            &[
                base.as_slice(),
                &["--read-ahead", mode, "--read-threads", "4"],
            ]
            .concat(),
        ));
        assert_eq!(json["token_ids"], want, "{mode}");
        assert_eq!(json["expert_misses"], off["expert_misses"], "{mode}");
        let prefetch = &json["trace"]["prefetch"];
        if mode == "predict" {
            let issued = prefetch["issued"].as_u64().expect("issued");
            let used = prefetch["used"].as_u64().expect("used");
            assert!(used <= issued && issued > 0, "{issued} {used}");
        } else {
            assert!(prefetch.is_null());
        }
    }
}

/// `--prefill-chunk N` runs the prompt in chunks of N tokens (16 without it),
/// and 1 runs it token by token. Every size gives the same greedy tokens on
/// the tiny pack, a chunk loads fewer experts, and a chunk of 0 is refused.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_chunked_prompt_gives_the_tokens_of_the_token_loop() {
    let Some(pack) = pack() else { return };
    let base = ["--raw", "--expert-slots", "3", "--read-ahead", "predict"];
    let with = |extra: &[&str]| stdout_json(&generate(&pack, "8", &[&base, extra].concat()));
    let steps = with(&["--prefill-chunk", "1"]);
    assert_eq!(steps["prefill_chunk"], 1);
    assert_eq!(steps["token_ids"].as_array().expect("token_ids").len(), 8);
    let default = with(&[]);
    assert_eq!(default["prefill_chunk"], 16);
    assert_eq!(default["token_ids"], steps["token_ids"]);
    for size in ["32", "4"] {
        let chunked = with(&["--prefill-chunk", size]);
        assert_eq!(chunked["prefill_chunk"].to_string(), size);
        assert_eq!(chunked["prompt_tokens"], steps["prompt_tokens"], "{size}");
        assert_eq!(chunked["token_ids"], steps["token_ids"], "{size}");
        assert_eq!(chunked["text"], steps["text"], "{size}");
        let misses = |json: &serde_json::Value| json["expert_misses"].as_u64().expect("misses");
        assert!(misses(&chunked) < misses(&steps), "{size}");
    }
    let none = generate(&pack, "8", &[&base[..], &["--prefill-chunk", "0"]].concat());
    assert_eq!(none.status.code(), Some(2));
}

#[test]
#[ignore = "needs FERROTENSOR_QWEN4_TINY_MODEL"]
fn read_ahead_without_a_pack_exits_with_2() {
    let Some(model) = model() else { return };
    let out = generate(
        &model,
        "3",
        &["--raw", "--expert-slots", "3", "--read-ahead", "layer"],
    );
    assert_eq!(out.status.code(), Some(2));
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
fn generate_raw_explains_unused_ngram_speculation_on_stderr() {
    let Some(model) = model() else {
        assert!(
            std::env::var_os("FERROTENSOR_QWEN4_TINY_FIXTURE").is_none(),
            "FERROTENSOR_QWEN4_TINY_MODEL must be set in Qwen4 CI"
        );
        return;
    };
    let out = generate(
        &model,
        "2",
        &["--raw", "--expert-slots", "3", "--speculate", "ngram"],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    assert!(stderr.contains("--speculate ngram"), "stderr: {stderr}");
}
