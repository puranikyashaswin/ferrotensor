//! End-to-end tests: run the `ferrotensor` binary on a tiny random model and
//! check exit codes and the files it writes.

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn ferrotensor(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(args)
        .output()
        .expect("run the ferrotensor binary")
}

/// Run the binary with `input` piped to its stdin.
fn ferrotensor_with_input(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run the ferrotensor binary");
    child
        .stdin
        .take()
        .expect("piped stdin")
        .write_all(input.as_bytes())
        .expect("write stdin");
    child
        .wait_with_output()
        .expect("wait for the ferrotensor binary")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

/// A temp directory holding a tiny model: config, weights and tokenizer.
fn model_dir(tag: &str) -> common::TempDir {
    let dir = common::TempDir::new(tag);
    common::write_tiny_llama(dir.path());
    common::write_tiny_tokenizer(dir.path());
    dir
}

fn assert_success(out: &Output) {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        text(&out.stdout),
        text(&out.stderr)
    );
}

/// Run `train --task pretrain` on `data` with `--max-steps steps`, writing
/// into `out`; `extra` is appended to the arguments.
fn train(model: &Path, data: &Path, out: &Path, steps: usize, extra: &[&str]) -> Output {
    let steps = steps.to_string();
    let mut args = vec![
        "train",
        "--model",
        s(model),
        "--data",
        s(data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--out",
        s(out),
        "--max-steps",
        steps.as_str(),
        "--grad-accum",
        "1",
        "--log-every",
        "1",
        "--lora-rank",
        "4",
    ];
    args.extend_from_slice(extra);
    ferrotensor(&args)
}

/// Files a LoRA training run writes into its output directory.
const RUN_FILES: [&str; 4] = [
    "lora_adapters.safetensors",
    "lora_adapters.safetensors.state.json",
    "training_state.json",
    "metrics.jsonl",
];

fn read_json(path: &Path) -> serde_json::Value {
    let content = std::fs::read_to_string(path).expect("read json file");
    serde_json::from_str(&content).expect("parse json file")
}

#[test]
fn missing_model_directory_is_an_error_not_a_panic() {
    let tmp = common::TempDir::new("missing");
    let missing = tmp.path().join("does-not-exist");
    let out = ferrotensor(&["train", "--model", s(&missing), "--data", s(&missing)]);
    let stderr = text(&out.stderr);
    // 2: invalid input, which the caller fixes by changing the request.
    assert_eq!(
        out.status.code(),
        Some(2),
        "stdout: {}\nstderr: {stderr}",
        text(&out.stdout)
    );
    assert!(stderr.contains("error:"), "stderr: {stderr}");
    assert!(stderr.contains("does not exist"), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
}

#[test]
fn json_errors_are_one_object_on_stdout() {
    let tmp = common::TempDir::new("missing-json");
    let missing = tmp.path().join("does-not-exist");
    let missing = s(&missing);
    let model_and_data = ["--model", missing, "--data", missing, "--json"];
    for (command, extra) in [
        ("train", &[][..]),
        ("eval", &[][..]),
        ("finetune", &["--memory-mib", "4096"][..]),
    ] {
        let mut args = vec![command];
        args.extend_from_slice(&model_and_data);
        args.extend_from_slice(extra);
        let out = ferrotensor(&args);
        let stdout = text(&out.stdout);
        let json: serde_json::Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{command}: {e}\nstdout: {stdout}"));
        assert_eq!(out.status.code(), Some(2), "{command}: {json}");
        let error = json["error"].as_str().expect("error string");
        assert!(error.contains(missing), "{command}: {error}");
    }
}

/// `info --check` exits with 2 and status `software_adapter` when the adapter
/// it would use is a software rasteriser, and runs the check with
/// `--allow-software`; on a hardware GPU it passes with status `ok`. Under
/// lavapipe, as in CI, the first case holds.
#[test]
#[ignore = "needs a GPU"]
fn info_check_refuses_a_software_adapter_unless_allowed() {
    let out = ferrotensor(&["info", "--check", "--json"]);
    let stdout = text(&out.stdout);
    let info: serde_json::Value =
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}\nstdout: {stdout}"));
    let selected = info["adapters"]
        .as_array()
        .expect("adapters")
        .iter()
        .find(|a| a["selected"] == true)
        .expect("a selected adapter");
    assert!(info["hidden_adapters"].is_array(), "{info}");
    assert!(info["warnings"].is_array(), "{info}");
    if selected["device_type"] != "Cpu" {
        assert_eq!(out.status.code(), Some(0), "{info}");
        assert_eq!(info["status"], "ok", "{info}");
        return;
    }
    assert_eq!(out.status.code(), Some(2), "{info}");
    assert_eq!(info["status"], "software_adapter", "{info}");
    let error = info["error"].as_str().expect("an error");
    assert!(error.contains("--allow-software"), "{error}");
    let allowed = ferrotensor(&["info", "--check", "--json", "--allow-software"]);
    let again: serde_json::Value =
        serde_json::from_str(&text(&allowed.stdout)).expect("the JSON report");
    assert_eq!(allowed.status.code(), Some(0), "{again}");
    assert_eq!(again["status"], "software_adapter", "{again}");
    let checks = again["checks"].as_array().expect("checks");
    assert!(
        !checks.is_empty() && checks.iter().all(|c| c["passed"] == true),
        "{again}"
    );
}

/// A Vulkan driver file that does not exist is named in `info`'s warnings:
/// the loader skips it without a word.
#[test]
fn info_warns_about_a_driver_file_that_does_not_exist() {
    let tmp = common::TempDir::new("missing-icd");
    let missing = tmp.path().join("radeon_icd.x86_64.json");
    let out = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(["info", "--json"])
        .env("VK_DRIVER_FILES", &missing)
        .output()
        .expect("run the ferrotensor binary");
    let stdout = text(&out.stdout);
    let info: serde_json::Value =
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}\nstdout: {stdout}"));
    let warnings = info["warnings"].as_array().expect("warnings");
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().is_some_and(|w| w.contains(s(&missing)))),
        "{info}"
    );
}

/// `export-adapter` reads only `config.json`, and refuses a config the model
/// builder refuses with exit code 2, naming the file and the field.
#[test]
fn export_adapter_refuses_an_unsupported_config_with_2() {
    let model = model_dir("unsupported-act-export");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["hidden_act"] = serde_json::json!("quick_gelu");
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let out = model.path().join("peft");
    let run = ferrotensor(&[
        "export-adapter",
        "--lora",
        s(&model.path().join("lora_adapters.safetensors")),
        "--model",
        s(model.path()),
        "--output",
        s(&out),
    ]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("config.json"), "{stderr}");
    assert!(
        stderr.contains("hidden_act \"quick_gelu\" is not supported"),
        "{stderr}"
    );
    assert!(!out.exists(), "nothing is written");
}

/// A config feature the forward pass lacks is refused before the GPU is
/// touched, with exit code 2 and the field named, for every model command.
#[test]
fn unsupported_config_feature_exits_with_2() {
    let model = model_dir("unsupported-act");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["hidden_act"] = serde_json::json!("quick_gelu");
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let dir = s(model.path());
    for args in [
        &[
            "generate", "--model", dir, "--raw", "--prompt", "w5", "--json",
        ][..],
        &["eval", "--model", dir, "--data", dir, "--json"][..],
        &["train", "--model", dir, "--data", dir, "--json"][..],
    ] {
        let out = ferrotensor(args);
        let stdout = text(&out.stdout);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {stdout}");
        let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
        let error = json["error"].as_str().expect("error string");
        assert!(
            error.contains("hidden_act \"quick_gelu\" is not supported"),
            "{args:?}: {error}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn train_writes_adapter_state_and_metrics() {
    let model = model_dir("train-model");
    let out = common::TempDir::new("train-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);

    let run = train(model.path(), &data, out.path(), 4, &["--profile"]);
    assert_success(&run);

    let profile = read_json(&out.path().join("profile.json"));
    assert_eq!(profile["steps_profiled"], 4);
    let dispatches = profile["dispatches_per_step"]
        .as_u64()
        .expect("dispatches_per_step is a count");
    assert!(dispatches > 0, "profile: {profile}");
    let passes = profile["compute_passes_per_step"]
        .as_u64()
        .expect("compute_passes_per_step is a count");
    if profile["kernel_timing"] == "pass_boundaries" {
        assert_eq!(passes, dispatches, "one dispatch per timed pass: {profile}");
    } else {
        assert!(
            passes > 0 && passes * 4 <= dispatches,
            "up to 128 dispatches share a compute pass: {profile}"
        );
    }
    assert!(
        profile["device_polls_per_step"].as_u64() > Some(0),
        "each step waits for the GPU at least once: {profile}"
    );
    assert_kernels(&profile, "_per_step");

    for name in RUN_FILES {
        let path = out.path().join(name);
        let meta = std::fs::metadata(&path)
            .unwrap_or_else(|e| panic!("{} is missing: {e}", path.display()));
        assert!(meta.len() > 0, "{} is empty", path.display());
    }

    let metrics = std::fs::read_to_string(out.path().join("metrics.jsonl")).expect("metrics");
    for line in metrics.lines().filter(|l| !l.trim().is_empty()) {
        serde_json::from_str::<serde_json::Value>(line)
            .unwrap_or_else(|e| panic!("metrics line {line:?} is not JSON: {e}"));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn eval_reports_a_finite_loss_with_the_adapter() {
    let model = model_dir("eval-model");
    let out = common::TempDir::new("eval-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);

    assert_success(&train(model.path(), &data, out.path(), 4, &[]));

    let adapter = out.path().join("lora_adapters.safetensors");
    let run = ferrotensor(&[
        "eval",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--lora",
        s(&adapter),
    ]);
    assert_success(&run);

    let stdout = text(&run.stdout);
    let line = stdout
        .lines()
        .find(|l| l.starts_with("eval: "))
        .unwrap_or_else(|| panic!("no `eval: ` line in stdout: {stdout}"));
    let loss_text = line
        .split_once("loss ")
        .and_then(|(_, rest)| rest.split_once(','))
        .map(|(loss, _)| loss.trim())
        .unwrap_or_else(|| panic!("no loss in line: {line}"));
    let loss: f32 = loss_text
        .parse()
        .unwrap_or_else(|e| panic!("loss {loss_text:?} is not a number: {e}"));
    assert!(
        loss.is_finite() && loss > 0.0,
        "loss {loss} in line: {line}"
    );

    let run = ferrotensor(&[
        "eval",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--lora",
        s(&adapter),
        "--json",
    ]);
    assert_success(&run);
    let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("eval json");
    let json_loss = json["loss"].as_f64().expect("loss");
    assert!(
        (json_loss - f64::from(loss)).abs() < 1e-4,
        "{json} vs {line}"
    );
    let perplexity = json["perplexity"].as_f64().expect("perplexity");
    assert!((perplexity - json_loss.exp()).abs() < 1e-3, "{json}");
}

#[test]
#[ignore = "needs a GPU"]
fn resume_continues_from_a_saved_adapter() {
    let model = model_dir("resume-model");
    let out = common::TempDir::new("resume-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);
    let state = out.path().join("training_state.json");

    assert_success(&train(model.path(), &data, out.path(), 2, &[]));
    assert_eq!(read_json(&state)["step"], serde_json::json!(2));

    let adapter = out.path().join("lora_adapters.safetensors");
    assert_success(&train(
        model.path(),
        &data,
        out.path(),
        4,
        &["--resume", s(&adapter)],
    ));
    assert_eq!(read_json(&state)["step"], serde_json::json!(4));
}

/// `--train-modules embed` trains the token embedding: `eval --lora` on the
/// saved weights gives the held-out loss the trained model gave at the end
/// of `train`, and `--resume` continues from the file.
#[test]
#[ignore = "needs a GPU"]
fn a_trained_embedding_saves_loads_and_resumes() {
    let model = model_dir("embed-model");
    let out = common::TempDir::new("embed-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);
    let embed = [
        "--train-modules",
        "embed",
        "--lr",
        "1e-2",
        "--warmup-steps",
        "0",
    ];

    let mut extra = embed.to_vec();
    extra.extend_from_slice(&["--eval-data", s(&data), "--json"]);
    let run = train(model.path(), &data, out.path(), 3, &extra);
    assert_success(&run);
    let summary: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("train json");
    let before = summary["eval_loss_before"]
        .as_f64()
        .expect("eval_loss_before");
    let after = summary["eval_loss_after"]
        .as_f64()
        .expect("eval_loss_after");
    assert!(
        (before - after).abs() > 1e-3,
        "training the embedding did not change the loss: {summary}"
    );

    let weights = out.path().join("trained_weights.safetensors");
    let run = ferrotensor(&[
        "eval",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--lora",
        s(&weights),
        "--json",
    ]);
    assert_success(&run);
    let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("eval json");
    let loss = json["loss"].as_f64().expect("loss");
    // Both runs evaluate the same f32 weights through the same code; a stale
    // host copy of the table would give `before` instead.
    assert!(
        (loss - after).abs() < 1e-4,
        "eval {loss} vs end of train {after} (before training {before})"
    );

    let mut extra = embed.to_vec();
    extra.extend_from_slice(&["--resume", s(&weights)]);
    assert_success(&train(model.path(), &data, out.path(), 5, &extra));
    let state = out.path().join("training_state.json");
    assert_eq!(read_json(&state)["step"], serde_json::json!(5));
}

#[test]
#[ignore = "needs a GPU"]
fn generate_emits_tokens() {
    let model = model_dir("generate-model");
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--prompt",
        "w5 w6 w7",
        "--raw",
        "--max-new-tokens",
        "4",
        "--seed",
        "1",
    ]);
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(stderr.contains("[3 prompt + "), "stderr: {stderr}");
    assert!(stderr.contains("new tokens"), "stderr: {stderr}");

    // With --json the text streams to stderr and stdout holds only the object.
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--prompt",
        "w5 w6 w7",
        "--raw",
        "--max-new-tokens",
        "4",
        "--seed",
        "1",
        "--json",
    ]);
    assert_success(&run);
    let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("generate json");
    assert_eq!(json["prompt_tokens"], 3, "{json}");
    assert_eq!(json["kv_cache"], true, "{json}");
    assert!(
        json["new_tokens"].as_u64().is_some_and(|n| n <= 4),
        "{json}"
    );
    let generated = json["text"].as_str().expect("text");
    let stderr = text(&run.stderr);
    assert!(stderr.contains(generated), "{json}\nstderr: {stderr}");
}

/// Checks the kernel table under `report`: none when the adapter has no
/// timestamp queries (`kernel_timing` null), else named rows, longest first,
/// that sum to `kernel_gpu_seconds{suffix}`.
fn assert_kernels(report: &serde_json::Value, suffix: &str) {
    let kernels = report["kernels"].as_array().expect("kernels is an array");
    let Some(mode) = report["kernel_timing"].as_str() else {
        assert!(kernels.is_empty(), "{report}");
        return;
    };
    assert!(
        ["inside_passes", "pass_boundaries"].contains(&mode),
        "{report}"
    );
    assert!(!kernels.is_empty(), "{report}");
    let seconds: Vec<f64> = kernels
        .iter()
        .map(|k| {
            assert!(k["name"].as_str().is_some_and(|n| !n.is_empty()), "{k}");
            assert!(k[format!("dispatches{suffix}")].as_f64() > Some(0.0), "{k}");
            k[format!("gpu_seconds{suffix}")]
                .as_f64()
                .expect("gpu_seconds is a number")
        })
        .collect();
    assert!(seconds.windows(2).all(|w| w[0] >= w[1]), "{report}");
    let total = report[format!("kernel_gpu_seconds{suffix}")]
        .as_f64()
        .expect("kernel_gpu_seconds is a number");
    assert!(
        (seconds.iter().sum::<f64>() - total).abs() < 1e-9,
        "{report}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn generate_profile_times_the_prefill_and_each_decode_token() {
    let model = model_dir("generate-profile");
    let json = greedy_generate(model.path(), "w5 w6 w7", "4", &["--raw", "--profile"]);
    let profile = &json["profile"];
    let with_mode = |section: &serde_json::Value| {
        let mut section = section.clone();
        section["kernel_timing"] = profile["kernel_timing"].clone();
        section
    };
    let prefill = with_mode(&profile["prefill"]);
    let decode = with_mode(&profile["decode"]);
    assert_kernels(&prefill, "");
    // A forward pass follows each new token but the last one before
    // --max-new-tokens.
    let new_tokens = json["new_tokens"].as_u64().expect("new_tokens");
    let decode_tokens = decode["tokens"].as_u64().expect("decode tokens");
    assert!(
        decode_tokens + 1 == new_tokens || decode_tokens == new_tokens,
        "{json}"
    );
    if decode_tokens > 0 {
        assert_kernels(&decode, "_per_token");
    }
    if profile["kernel_timing"].is_string() {
        let names = |section: &serde_json::Value| -> Vec<String> {
            section["kernels"]
                .as_array()
                .expect("kernels")
                .iter()
                .map(|k| k["name"].as_str().expect("name").to_owned())
                .collect()
        };
        let has = |names: &[String], name: &str| names.iter().any(|n| n == name);
        // The prompt runs as one multi-row pass; greedy picks run on the GPU.
        let prefill_names = names(&prefill);
        assert!(has(&prefill_names, "flash_attention_v2_metal"), "{prefill}");
        assert!(has(&prefill_names, "argmax_rows"), "{prefill}");
        assert!(
            !prefill_names
                .iter()
                .any(|n| n.starts_with("flash_attention_decode")),
            "{prefill}"
        );
        // Each decode token is one row: matrix-vector products and the
        // one-query attention kernels, each under its own name.
        if decode_tokens > 0 {
            let decode_names = names(&decode);
            // f16 base weights by default: matvec_h.
            assert!(
                decode_names.iter().any(|n| n.starts_with("matvec")),
                "{decode}"
            );
            // The tiny model (head size 8, two query heads per KV head, f32
            // cache) is a shape the split kernels take, and a prompt this
            // short fits one chunk, so there is no reduce pass. The earlier
            // one-query kernel must not run.
            assert!(
                has(&decode_names, "flash_attention_decode_split"),
                "{decode}"
            );
            assert!(!has(&decode_names, "flash_attention_decode"), "{decode}");
            assert!(
                !has(&decode_names, "flash_attention_decode_reduce"),
                "{decode}"
            );
            assert!(has(&decode_names, "argmax_rows"), "{decode}");
            assert!(!has(&decode_names, "flash_attention_v2_metal"), "{decode}");
        }
    }
    assert!(prefill["gpu_wait_seconds"].as_f64() >= Some(0.0), "{json}");
    assert!(
        decode["gpu_wait_seconds_per_token"].as_f64() >= Some(0.0),
        "{json}"
    );
    let plain = greedy_generate(model.path(), "w5 w6 w7", "4", &["--raw"]);
    assert_eq!(plain.get("profile"), None, "{plain}");
    assert_eq!(
        plain["text"], json["text"],
        "timestamps do not change tokens"
    );
}

/// Greedy `generate --json` of up to `max_new` tokens after `prompt`.
fn greedy_generate(model: &Path, prompt: &str, max_new: &str, extra: &[&str]) -> serde_json::Value {
    let mut args = vec![
        "generate",
        "--model",
        s(model),
        "--prompt",
        prompt,
        "--max-new-tokens",
        max_new,
        "--temperature",
        "0",
        "--json",
    ];
    args.extend_from_slice(extra);
    let run = ferrotensor(&args);
    assert_success(&run);
    serde_json::from_str(&text(&run.stdout)).expect("generate json")
}

fn words(json: &serde_json::Value) -> Vec<String> {
    let text = json["text"].as_str().expect("text");
    text.split_whitespace().map(str::to_owned).collect()
}

#[test]
#[ignore = "needs a GPU"]
fn greedy_tokens_do_not_depend_on_where_generation_stops() {
    let model = model_dir("generate-prefix");
    // The f32 cache, so that the words match the pass without a cache exactly.
    let short = greedy_generate(model.path(), "w5 w6 w7", "3", &["--raw", "--f32-kv-cache"]);
    let long = greedy_generate(model.path(), "w5 w6 w7", "6", &["--raw", "--f32-kv-cache"]);
    let uncached = greedy_generate(model.path(), "w5 w6 w7", "6", &["--raw", "--no-kv-cache"]);
    // Each id of the word-level vocabulary decodes to its own word.
    assert_eq!(words(&long), words(&uncached), "{long}\n{uncached}");
    assert!(words(&long).starts_with(&words(&short)), "{short}\n{long}");
    assert_eq!(
        as_count(&short["new_tokens"]),
        as_count(&long["new_tokens"]).min(3),
        "{short}\n{long}"
    );
    for json in [&short, &long, &uncached] {
        let speed = &json["tokens_per_second"];
        assert!(speed.is_number() || speed.is_null(), "{json}");
        assert!(
            json["prefill_seconds"].as_f64().is_some_and(|s| s >= 0.0),
            "{json}"
        );
    }
}

/// The default cache decodes the same way twice, and `--f32-kv-cache` keeps
/// the cache on and decodes tokens. The JSON does not show the cache type
/// (the unit test of the CLI checks that it is f16), and the words of the two
/// caches are not compared: rounding the keys and values may change a near tie.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn generate_with_the_default_cache_is_repeatable_and_the_flag_decodes() {
    let model = model_dir("generate-kv-f16");
    let first = greedy_generate(model.path(), "w5 w6 w7", "6", &["--raw"]);
    let second = greedy_generate(model.path(), "w5 w6 w7", "6", &["--raw"]);
    let wide = greedy_generate(model.path(), "w5 w6 w7", "6", &["--raw", "--f32-kv-cache"]);
    assert_eq!(first["text"], second["text"], "{first}\n{second}");
    for json in [&first, &wide] {
        assert_eq!(json["kv_cache"], true, "{json}");
        assert!(as_count(&json["new_tokens"]) > 0, "{json}");
    }
}

/// Zeroes the final norm weight of the tiny model in `dir`, so every logit
/// is 0 and greedy decoding picks the last id, 63.
fn zero_final_norm(dir: &Path) {
    let path = dir.join("model.safetensors");
    let bytes = std::fs::read(&path).expect("read weights");
    let weights = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let name = "model.norm.weight";
    let len = weights.tensor(name).expect("final norm").data().len();
    let zeros = vec![0u8; len];
    let tensors: Vec<_> = weights
        .tensors()
        .into_iter()
        .map(|(n, view)| {
            if n == name {
                let shape = vec![len / 4];
                let zero =
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape, &zeros)
                        .expect("zero view");
                (n, zero)
            } else {
                (n, view)
            }
        })
        .collect();
    let out = safetensors::tensor::serialize(tensors, &None).expect("serialize");
    std::fs::write(&path, out).expect("write weights");
}

#[test]
#[ignore = "needs a GPU"]
fn a_chatml_prompt_stops_at_im_end_when_the_config_names_another_eos() {
    // Without the ChatML tokens id 63 is the word w63, and nothing stops it.
    let plain = model_dir("stop-plain");
    zero_final_norm(plain.path());
    let run = greedy_generate(plain.path(), "w5 w6", "4", &[]);
    assert_eq!(words(&run), ["w63"; 4], "{run}");

    let model = chatml_model_dir("stop-chatml");
    zero_final_norm(model.path());
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["eos_token_id"] = serde_json::json!([2, 0]);
    std::fs::write(&config_path, config.to_string()).expect("write config");

    let templated = greedy_generate(model.path(), "w5 w6", "4", &[]);
    assert_eq!(templated["new_tokens"], 0, "{templated}");
    assert_eq!(templated["text"], "", "{templated}");
    // The only sampled token came from the prefill: no decode step ran.
    assert!(templated["tokens_per_second"].is_null(), "{templated}");
    assert!(
        templated["prefill_seconds"]
            .as_f64()
            .is_some_and(|s| s >= 0.0),
        "{templated}"
    );

    let replies = chat_replies(&chat(
        model.path(),
        &["--json", "--temperature", "0"],
        "w5 w6\nw7\n",
    ));
    assert_eq!(replies.len(), 2);
    for reply in &replies {
        assert_eq!(reply["new_tokens"], 0, "{reply}");
        assert_eq!(reply["reply"], "", "{reply}");
    }

    // --raw keeps its stop set, whose tokenizer EOS the loader takes to be
    // <|im_end|> whenever the vocabulary has it.
    let raw = greedy_generate(model.path(), "w5 w6", "4", &["--raw"]);
    assert_eq!(raw["new_tokens"], 0, "{raw}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_tokenizer_that_cannot_encode_the_prompt_exits_with_1_and_names_the_error() {
    let model = model_dir("generate-encoder-fails");
    // An `unk_token` missing from the vocabulary makes the word-level model
    // fail on any word it does not know.
    let path = model.path().join("tokenizer.json");
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read tokenizer"))
            .expect("parse tokenizer");
    json["model"]["unk_token"] = serde_json::json!("<missing>");
    std::fs::write(&path, json.to_string()).expect("write tokenizer");

    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--prompt",
        "not-a-word",
        "--raw",
        "--json",
    ]);
    let stdout = text(&run.stdout);
    assert_eq!(run.status.code(), Some(1), "stdout: {stdout}");
    let error: serde_json::Value = serde_json::from_str(&stdout).expect("one JSON object");
    let message = error["error"].as_str().expect("error message");
    assert!(
        message.contains("tokenizer cannot encode the text") && message.contains("[UNK]"),
        "{message}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn generate_refuses_a_prompt_that_encodes_to_no_tokens() {
    let model = model_dir("generate-empty-prompt");
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--prompt",
        "",
        "--raw",
    ]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(
        stderr.contains("the prompt encodes to no tokens"),
        "stderr: {stderr}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn generate_clips_new_tokens_to_the_context_and_refuses_a_longer_prompt() {
    let model = model_dir("generate-context");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = serde_json::json!(10);
    std::fs::write(&config_path, config.to_string()).expect("write config");

    // 3 prompt tokens leave room for 7 of the 20 requested.
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--prompt",
        "w5 w6 w7",
        "--raw",
        "--max-new-tokens",
        "20",
        "--seed",
        "1",
        "--json",
    ]);
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("lowered --max-new-tokens from 20 to 7 to fit the model's 10 positions"),
        "stderr: {stderr}"
    );
    let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("generate json");
    assert!(
        json["new_tokens"].as_u64().is_some_and(|n| n <= 7),
        "{json}"
    );

    let long = ["w9"; 11].join(" ");
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--prompt",
        &long,
        "--raw",
    ]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(
        stderr.contains("the prompt is 11 tokens, longer than the model's 10 positions"),
        "stderr: {stderr}"
    );
}

/// With 4-bit base weights the checkpoint is unmapped once the model is
/// built; training (with block recomputation) and generation run on what
/// the model holds.
#[test]
#[ignore = "needs a GPU"]
fn q4_weights_train_and_generate_without_the_checkpoint() {
    let model = model_dir("q4-model");
    let out = common::TempDir::new("q4-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);

    let run = train(
        model.path(),
        &data,
        out.path(),
        2,
        &["--q4-weights", "--checkpoint-blocks"],
    );
    assert_success(&run);
    let metrics = std::fs::read_to_string(out.path().join("metrics.jsonl")).expect("metrics");
    let losses: Vec<f64> = metrics
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["loss"].as_f64())
        .collect();
    assert!(!losses.is_empty(), "no loss in metrics: {metrics}");
    assert!(
        losses.iter().all(|l| l.is_finite() && *l > 0.0),
        "losses {losses:?}"
    );

    let adapter = out.path().join("lora_adapters.safetensors");
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--lora",
        s(&adapter),
        "--q4-weights",
        "--prompt",
        "w5 w6 w7",
        "--raw",
        "--max-new-tokens",
        "4",
        "--seed",
        "1",
    ]);
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(stderr.contains("new tokens"), "stderr: {stderr}");
}

/// LoRA trains on 8-bit base weights: the loss is finite, the JSON summary
/// counts the 8-bit tensors, the adapter generates with the same flag, and
/// a trainable base with 8-bit weights is refused.
#[test]
#[ignore = "needs a GPU"]
fn q8_weights_train_lora_and_generate() {
    let model = model_dir("q8-model");
    let out = common::TempDir::new("q8-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);

    let run = train(
        model.path(),
        &data,
        out.path(),
        2,
        &["--q8-weights", "--json"],
    );
    assert_success(&run);
    let summary: serde_json::Value =
        serde_json::from_str(&text(&run.stdout)).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        summary["q8_weights"]["tensors"]
            .as_u64()
            .is_some_and(|n| n > 0),
        "{summary}"
    );
    assert!(summary.get("q4_weights").is_none(), "{summary}");
    assert!(summary["final_loss"].as_f64().is_some_and(f64::is_finite));

    let adapter = out.path().join("lora_adapters.safetensors");
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--lora",
        s(&adapter),
        "--q8-weights",
        "--prompt",
        "w5 w6 w7",
        "--raw",
        "--max-new-tokens",
        "4",
        "--seed",
        "1",
    ]);
    assert_success(&run);

    let other = common::TempDir::new("q8-base-out");
    let run = train(
        model.path(),
        &data,
        other.path(),
        1,
        &["--q8-weights", "--train-modules", "attn"],
    );
    assert!(!run.status.success(), "a trainable 8-bit base must fail");
    let stderr = text(&run.stderr);
    assert!(stderr.contains("cannot train"), "stderr: {stderr}");
}

/// Run `plan` and parse its JSON; returns the exit code too.
fn plan_json(args: &[&str]) -> (Option<i32>, serde_json::Value) {
    let out = ferrotensor(args);
    let stdout = text(&out.stdout);
    let json = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("{e}\nstdout: {stdout}\nstderr: {}", text(&out.stderr)));
    (out.status.code(), json)
}

#[test]
fn plan_picks_the_largest_batch_that_fits_a_given_budget() {
    let model = model_dir("plan-fits");
    let (code, plan) = plan_json(&[
        "plan",
        "--model",
        s(model.path()),
        "--json",
        "--memory-mib",
        "100000",
    ]);
    assert_eq!(code, Some(0), "{plan}");
    assert_eq!(plan["budget_mib"], 100000);
    assert_eq!(plan["budget_source"], "user");
    // Tiny model: 2 layers, hidden 32, FFN 64, 4 heads (2 KV), vocab 64, tied.
    assert_eq!(plan["parameters"], 20640);
    assert_eq!(plan["fits"], true);
    assert_eq!(plan["margin"], 0.15);
    assert_eq!(
        plan["chosen"],
        serde_json::json!({
            "batch_size": 8,
            "seq_len": 256,
            "rank": 8,
            "precision": "f16",
            "checkpoint_blocks": false,
        })
    );
    // weights 1 + adapters 1 + activations 15 + logits 1 + overhead 1600.
    assert_eq!(plan["estimated_peak_mib"], 1618);
    let command = plan["train_command"].as_str().expect("train_command");
    assert!(
        command.ends_with("--batch-size 8 --grad-accum 1 --seq-len 256 --lora-rank 8"),
        "{command}"
    );
}

#[test]
fn plan_exits_with_2_when_nothing_fits() {
    let model = model_dir("plan-too-small");
    let (code, plan) = plan_json(&[
        "plan",
        "--model",
        s(model.path()),
        "--json",
        "--memory-mib",
        "1000",
    ]);
    assert_eq!(code, Some(2), "{plan}");
    assert_eq!(plan["fits"], false);
    assert_eq!(plan["chosen"]["checkpoint_blocks"], true);
    assert_eq!(plan["chosen"]["batch_size"], 1);
    assert_eq!(plan["chosen"]["seq_len"], 128);
    // weights 1 + adapters 1 + activations 1 + logits 1 + overhead 1600.
    assert_eq!(plan["estimated_peak_mib"], 1604);
    let notes = plan["notes"].as_array().expect("notes array");
    assert!(
        notes
            .iter()
            .filter_map(|n| n.as_str())
            .any(|n| n
                .contains("seq 128 cuts every example longer than 128 tokens; pass --seq-len N")),
        "{notes:?}"
    );
}

#[test]
fn plan_without_a_model_lists_the_documented_sizes() {
    let (code, plan) = plan_json(&["plan", "--json", "--memory-mib", "8000"]);
    assert_eq!(code, Some(0), "{plan}");
    let models = plan["models"].as_array().expect("models array");
    let names: Vec<&str> = models.iter().filter_map(|m| m["model"].as_str()).collect();
    assert_eq!(names, ["SmolLM2-135M", "SmolLM2-360M", "SmolLM2-1.7B"]);
    assert_eq!(models[0]["chosen"]["batch_size"], 8);
    assert_eq!(models[0]["chosen"]["seq_len"], 256);
    assert_eq!(models[0]["estimated_peak_mib"], 6462);
    assert_eq!(models[2]["chosen"]["batch_size"], 4);
    assert_eq!(models[2]["chosen"]["seq_len"], 256);
    assert_eq!(models[2]["chosen"]["checkpoint_blocks"], true);
    assert_eq!(models[2]["estimated_peak_mib"], 6133);
    assert_eq!(models[2]["fits"], true);
}

/// Run the binary with `HF_HUB_CACHE` set to `cache` and `dir` as the working
/// directory.
fn ferrotensor_with_cache(args: &[&str], cache: &Path, dir: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(args)
        .env("HF_HUB_CACHE", cache)
        .current_dir(dir)
        .output()
        .expect("run the ferrotensor binary")
}

/// Run `plan --model model` against the cache `cache`.
fn plan_model_in(model: &str, cache: &Path) -> Output {
    let args = ["plan", "--model", model, "--memory-mib", "100000", "--json"];
    ferrotensor_with_cache(&args, cache, cache)
}

/// A snapshot of `org/name` in the cache `cache`, pinned by `refs/main`, with a
/// model in it unless `complete` is false.
fn cached_snapshot(cache: &Path, complete: bool) -> std::path::PathBuf {
    let folder = cache.join("models--org--name");
    let snapshot = folder.join("snapshots/0123abcd");
    std::fs::create_dir_all(&snapshot).expect("create snapshot");
    std::fs::create_dir_all(folder.join("refs")).expect("create refs");
    std::fs::write(folder.join("refs/main"), "0123abcd\n").expect("write refs/main");
    if complete {
        common::write_tiny_llama(&snapshot);
        common::write_tiny_tokenizer(&snapshot);
    }
    snapshot
}

#[test]
fn a_cached_model_id_resolves_to_its_snapshot() {
    let cache = common::TempDir::new("hf-cache");
    let snapshot = cached_snapshot(cache.path(), true);
    let run = plan_model_in("org/name", cache.path());
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains(&format!("model: org/name ({})\n", snapshot.display())),
        "stderr: {stderr}"
    );
    let plan: serde_json::Value = serde_json::from_slice(&run.stdout).expect("plan json");
    assert_eq!(plan["model"], "org/name");
    assert_eq!(plan["parameters"], 20640);
}

#[test]
fn an_existing_directory_wins_over_the_cache() {
    let cache = common::TempDir::new("hf-cache-dir-wins");
    cached_snapshot(cache.path(), true);
    let local = cache.path().join("org/name");
    std::fs::create_dir_all(&local).expect("create model dir");
    common::write_tiny_llama(&local);
    let run = plan_model_in("org/name", cache.path());
    assert_success(&run);
    assert!(!text(&run.stderr).contains("model: org/name"));
}

#[test]
fn an_uncached_model_id_exits_with_2_and_says_how_to_fetch_it() {
    let cache = common::TempDir::new("hf-cache-empty");
    let run = plan_model_in("org/name", cache.path());
    let stdout = text(&run.stdout);
    assert_eq!(run.status.code(), Some(2), "stdout: {stdout}");
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
    let error = json["error"].as_str().expect("error string");
    assert!(error.contains("hf download org/name"), "{error}");
    assert!(error.contains(s(cache.path())), "{error}");
}

#[test]
fn a_cached_snapshot_without_config_json_exits_with_2() {
    let cache = common::TempDir::new("hf-cache-incomplete");
    let snapshot = cached_snapshot(cache.path(), false);
    let run = plan_model_in("org/name", cache.path());
    let stdout = text(&run.stdout);
    assert_eq!(run.status.code(), Some(2), "stdout: {stdout}");
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
    let error = json["error"].as_str().expect("error string");
    assert!(error.contains(s(&snapshot)), "{error}");
    assert!(error.contains("download looks incomplete"), "{error}");
}

#[test]
#[ignore = "needs a GPU"]
fn finetune_on_a_model_id_announces_it_once_and_prints_the_next_commands() {
    let cache = common::TempDir::new("hf-cache-finetune");
    cached_snapshot(cache.path(), true);
    let out = common::TempDir::new("hf-finetune-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);
    let run = ferrotensor_with_cache(
        &[
            "finetune",
            "--model",
            "org/name",
            "--data",
            s(&data),
            "--task",
            "pretrain",
            "--seq-len",
            "16",
            "--out",
            s(out.path()),
            "--max-steps",
            "2",
            "--lora-rank",
            "4",
            "--memory-mib",
            "100000",
        ],
        cache.path(),
        out.path(),
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert_eq!(stderr.matches("model: org/name (").count(), 1, "{stderr}");
    let adapter = out.path().join("lora_adapters.safetensors");
    let next = format!(
        "next:\n  ferrotensor chat --model org/name --lora {adapter}\n  \
         ferrotensor merge --model org/name --lora {adapter} --out {out}-merged\n",
        adapter = adapter.display(),
        out = out.path().display()
    );
    assert!(stderr.contains(&next), "stderr: {stderr}");
}

/// Run `finetune --task pretrain --seq-len 16 --max-steps 2` on `data`,
/// writing into `out`; `extra` is appended to the arguments.
fn finetune(model: &Path, data: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "finetune",
        "--model",
        s(model),
        "--data",
        s(data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--out",
        s(out),
        "--max-steps",
        "2",
        "--log-every",
        "1",
        "--lora-rank",
        "4",
    ];
    args.extend_from_slice(extra);
    ferrotensor(&args)
}

#[test]
#[ignore = "needs a GPU"]
fn finetune_trains_with_the_plan_and_writes_the_train_files() {
    let model = model_dir("finetune-model");
    let out = common::TempDir::new("finetune-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);

    let run = finetune(
        model.path(),
        &data,
        out.path(),
        &["--memory-mib", "100000", "--json"],
    );
    assert_success(&run);
    let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("finetune json");
    assert_eq!(json["steps"], 2, "{json}");
    assert_eq!(json["fits"], true, "{json}");
    assert_eq!(json["budget_mib"], 100000, "{json}");
    assert_eq!(json["grad_accum"], 1, "{json}");
    assert_eq!(json["chosen"]["batch_size"], 8, "{json}");
    assert_eq!(json["chosen"]["seq_len"], 16, "{json}");
    assert_eq!(json["out_dir"], s(out.path()), "{json}");
    assert!(
        json["final_loss"].as_f64().is_some_and(f64::is_finite),
        "{json}"
    );
    assert!(
        json["measured_peak_mib"]
            .as_u64()
            .is_some_and(|mib| mib > 0),
        "{json}"
    );
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains(
            "finetune: --batch-size 8 (plan), --grad-accum 1 (plan), --seq-len 16 (user), \
             --checkpoint-blocks off (plan), f16 weights (default)"
        ),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("memory: estimated peak "),
        "stderr: {stderr}"
    );
    for name in RUN_FILES {
        let path = out.path().join(name);
        let meta = std::fs::metadata(&path)
            .unwrap_or_else(|e| panic!("{} is missing: {e}", path.display()));
        assert!(meta.len() > 0, "{} is empty", path.display());
    }
    let state = read_json(&out.path().join("training_state.json"));
    assert_eq!(
        (
            &state["step"],
            &state["batch_size"],
            &state["grad_accum_steps"],
            &state["sequence_length"]
        ),
        (
            &serde_json::json!(2),
            &serde_json::json!(8),
            &serde_json::json!(1),
            &serde_json::json!(16)
        )
    );
}

#[test]
fn finetune_exits_with_2_and_does_not_train_when_nothing_fits() {
    let model = model_dir("finetune-too-small");
    let out = common::TempDir::new("finetune-too-small-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);

    let run = finetune(model.path(), &data, out.path(), &["--memory-mib", "1"]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    // weights 1 + adapters 1 + activations 1 + logits 1 + overhead 1600;
    // 1604 / 0.85 rounds up to 1888.
    assert!(
        stderr.contains(
            "error: no configuration fits the 1 MiB budget; the smallest needs 1604 MiB, \
             which fits a budget of 1888 MiB or more; pass --force to train anyway"
        ),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("plan      batch 1, seq 16"),
        "stderr: {stderr}"
    );
    assert!(
        !out.path().join("lora_adapters.safetensors").exists(),
        "an adapter was written"
    );

    let run = finetune(
        model.path(),
        &data,
        out.path(),
        &["--memory-mib", "1", "--json"],
    );
    let stdout = text(&run.stdout);
    let json: serde_json::Value =
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}\nstdout: {stdout}"));
    assert_eq!(run.status.code(), Some(2), "{json}");
    assert!(
        json["error"]
            .as_str()
            .is_some_and(|e| e.starts_with("no configuration fits the 1 MiB budget")),
        "{json}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn finetune_force_trains_the_smallest_configuration() {
    let model = model_dir("finetune-force");
    let out = common::TempDir::new("finetune-force-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);

    let run = finetune(
        model.path(),
        &data,
        out.path(),
        &["--memory-mib", "1", "--force"],
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("training anyway (--force)"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("--batch-size 1 (plan), --grad-accum 8 (plan)"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("block checkpointing: on"),
        "stderr: {stderr}"
    );
    let state = read_json(&out.path().join("training_state.json"));
    assert_eq!(
        (&state["step"], &state["batch_size"]),
        (&serde_json::json!(2), &serde_json::json!(1))
    );
}

#[test]
fn merge_writes_a_model_directory_and_refuses_a_non_empty_output() {
    let model = model_dir("merge-model");
    let tmp = common::TempDir::new("merge-out");
    // A rank-2 adapter on q_proj of both layers, with the metadata `train`
    // writes.
    let a = vec![0u8; common::HIDDEN * 2 * 4];
    let b = vec![0u8; 2 * common::HIDDEN * 4];
    let mut views = std::collections::HashMap::new();
    for l in 0..common::LAYERS {
        let p = format!("model.layers.{l}.self_attn.q_proj");
        for (suffix, shape, bytes) in [
            ("lora_A", vec![common::HIDDEN, 2], &a),
            ("lora_B", vec![2, common::HIDDEN], &b),
        ] {
            let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape, bytes)
                .expect("tensor view");
            views.insert(format!("{p}.{suffix}.weight"), view);
        }
    }
    let metadata = std::collections::HashMap::from([
        ("format".to_string(), "ferrotensor-lora".to_string()),
        ("rank".to_string(), "2".to_string()),
        ("alpha".to_string(), "4".to_string()),
        ("target_modules".to_string(), "q_proj".to_string()),
    ]);
    let adapter = tmp.path().join("adapter.safetensors");
    std::fs::write(
        &adapter,
        safetensors::tensor::serialize(views, &Some(metadata)).expect("serialize"),
    )
    .expect("write adapter");

    let merged = tmp.path().join("merged");
    let merge = |out: &Path| {
        ferrotensor(&[
            "merge",
            "--model",
            s(model.path()),
            "--lora",
            s(&adapter),
            "--out",
            s(out),
        ])
    };
    let run = merge(&merged);
    assert_success(&run);
    assert!(
        text(&run.stdout).contains("(2 tensors merged, 18 copied)"),
        "stdout: {}",
        text(&run.stdout)
    );
    for name in ["model.safetensors", "config.json", "tokenizer.json"] {
        assert!(merged.join(name).is_file(), "{name} is missing");
    }

    for out in [merged.as_path(), model.path()] {
        let run = merge(out);
        assert_eq!(run.status.code(), Some(2), "invalid input exits with 2");
        let stderr = text(&run.stderr);
        assert!(stderr.contains("is not empty"), "stderr: {stderr}");
    }

    let json_out = tmp.path().join("merged-json");
    let run = ferrotensor(&[
        "merge",
        "--model",
        s(model.path()),
        "--lora",
        s(&adapter),
        "--out",
        s(&json_out),
        "--json",
    ]);
    assert_success(&run);
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("one JSON object");
    assert_eq!(
        report,
        serde_json::json!({ "out_dir": s(&json_out), "merged": 2, "copied": 18 })
    );
}

#[test]
fn export_gguf_refuses_a_word_level_tokenizer_and_an_existing_file_with_2() {
    let model = model_dir("gguf-model");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = 64.into();
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let out = model.path().join("model.gguf");
    let run = ferrotensor(&[
        "export-gguf",
        "--model",
        s(model.path()),
        "--out",
        s(&out),
        "--json",
    ]);
    assert_eq!(run.status.code(), Some(2), "stderr: {}", text(&run.stderr));
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("one JSON object");
    assert_eq!(
        report["error"],
        "tokenizer.json has a \"WordLevel\" model; export-gguf writes only BPE tokenizers, \
         byte-level or SentencePiece BPE with byte fallback such as TinyLlama's"
    );
    assert!(!out.exists());

    std::fs::write(&out, b"keep").expect("write file");
    let run = ferrotensor(&["export-gguf", "--model", s(model.path()), "--out", s(&out)]);
    assert_eq!(run.status.code(), Some(2));
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("model.gguf exists; export-gguf writes a new file"),
        "stderr: {stderr}"
    );
    assert_eq!(std::fs::read(&out).expect("read file"), b"keep");
}

#[test]
fn pack_refuses_a_word_level_tokenizer_and_an_existing_file_with_2() {
    let model = model_dir("pack-refuse");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = 64.into();
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let out = model.path().join("model.ft.gguf");
    let run = ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--out",
        s(&out),
        "--json",
    ]);
    assert_eq!(run.status.code(), Some(2), "stderr: {}", text(&run.stderr));
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("one JSON object");
    assert_eq!(
        report["error"],
        "tokenizer.json has a \"WordLevel\" model; export-gguf writes only BPE tokenizers, \
         byte-level or SentencePiece BPE with byte fallback such as TinyLlama's"
    );
    assert!(!out.exists());

    std::fs::write(&out, b"keep").expect("write file");
    let run = ferrotensor(&["pack", "--model", s(model.path()), "--out", s(&out)]);
    assert_eq!(run.status.code(), Some(2));
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("model.ft.gguf exists; pack writes a new file"),
        "stderr: {stderr}"
    );
    assert_eq!(std::fs::read(&out).expect("read file"), b"keep");
}

#[test]
fn pack_writes_a_file_with_a_ferropack_tail_and_reports_its_sizes() {
    let model = model_dir("pack-ok");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = 64.into();
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let vocab: serde_json::Map<String, serde_json::Value> = (0..64)
        .map(|id| (format!("t{id}"), serde_json::json!(id)))
        .collect();
    let tokenizer = serde_json::json!({
        "added_tokens": [],
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": true },
        "model": { "type": "BPE", "vocab": vocab, "merges": [] }
    });
    std::fs::write(model.path().join("tokenizer.json"), tokenizer.to_string())
        .expect("write tokenizer");
    let out = model.path().join("model.ft.gguf");
    let run = ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--out",
        s(&out),
        "--json",
    ]);
    assert_success(&run);
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("one JSON object");
    let bytes = std::fs::read(&out).expect("read pack");
    assert_eq!(report["out_file"], s(&out));
    assert_eq!(report["file_bytes"], bytes.len());
    assert_eq!(&bytes[..4], b"GGUF");
    let tail_start = bytes.len() - report["tail_bytes"].as_u64().expect("tail_bytes") as usize;
    assert_eq!(&bytes[tail_start..tail_start + 4], b"FTPK");
    // 2 layers x 7 linears, and the tied head has no copy of its own.
    assert_eq!(report["tail_tensors"], 14);
    assert!(report["gguf_tensors"].as_u64().expect("gguf_tensors") > 14);
}

/// A Qwen4 checkpoint of one layer with four split experts (hidden 64,
/// intermediate 32), written as bf16 safetensors.
fn qwen4_model(tag: &str) -> common::TempDir {
    let dir = common::TempDir::new(tag);
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["Qwen4MoeForCausalLM"],"model_type":"qwen4_moe_text"}"#,
    )
    .expect("write config");
    // The names are those of the real checkpoint: the text model under
    // `model.language_model.` with fused experts, a vision stub that the pack
    // leaves out, and a tensor of the draft head that it keeps.
    let shapes: Vec<(String, Vec<usize>)> = [
        ("model.language_model.embed_tokens.weight", vec![8, 64]),
        ("lm_head.weight", vec![8, 64]),
        ("model.language_model.layers.0.mlp.gate.weight", vec![4, 64]),
        (
            "model.language_model.layers.0.input_layernorm.weight",
            vec![64],
        ),
        (
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            vec![4, 64, 64],
        ),
        (
            "model.language_model.layers.0.mlp.experts.down_proj",
            vec![4, 64, 32],
        ),
        ("model.visual.patch_embed.proj.weight", vec![6, 3, 2]),
        ("mtp.fc_hidden.weight", vec![64, 64]),
    ]
    .into_iter()
    .map(|(n, d)| (n.to_string(), d))
    .collect();
    let bytes: Vec<Vec<u8>> = shapes
        .iter()
        .map(|(_, shape)| {
            (0..shape.iter().product::<usize>())
                .flat_map(|i| {
                    (((i * 7919) % 200) as f32 / 100.0 - 1.0)
                        .to_bits()
                        .to_le_bytes()[2..]
                        .to_vec()
                })
                .collect()
        })
        .collect();
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = shapes
        .iter()
        .zip(&bytes)
        .map(|((name, shape), b)| {
            (
                name.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, shape.clone(), b)
                    .expect("view"),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, &None, &dir.path().join("model.safetensors"))
        .expect("write weights");
    dir
}

#[test]
fn pack_writes_a_qwen4_model_with_a_hot_map_and_refuses_what_it_cannot_do_with_2() {
    let model = qwen4_model("pack-qwen4");
    let map = model.path().join("hot.json");
    std::fs::write(&map, r#"{"layers": [[3, 1]]}"#).expect("write map");
    let out = model.path().join("qwen4.ft.gguf");
    let run = ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--out",
        s(&out),
        "--hot-map",
        s(&map),
        "--json",
    ]);
    assert_success(&run);
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("one JSON object");
    assert_eq!(report["out_file"], s(&out));
    assert_eq!(report["layers"], 1);
    assert_eq!(report["experts"], 4);
    assert_eq!(report["expert_layout"], "q4_g32_expert");
    assert_eq!(report["hot_ordered"], true);
    assert_eq!(report["skipped"], 1);
    assert_eq!(report["mtp_tensors"], 1);
    assert_eq!(
        report["file_bytes"],
        std::fs::metadata(&out).expect("pack").len()
    );
    assert_eq!(&std::fs::read(&out).expect("read pack")[..4], b"GGUF");

    // A bad hot map, a second run over the same output and `--lora` exit with 2.
    std::fs::write(&map, r#"{"layers": [[9]]}"#).expect("write map");
    let other = model.path().join("other.ft.gguf");
    let run = ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--out",
        s(&other),
        "--hot-map",
        s(&map),
    ]);
    assert_eq!(run.status.code(), Some(2), "stderr: {}", text(&run.stderr));
    assert!(!other.exists());
    let run = ferrotensor(&["pack", "--model", s(model.path()), "--out", s(&out)]);
    assert_eq!(run.status.code(), Some(2), "stderr: {}", text(&run.stderr));
    let run = ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--out",
        s(&other),
        "--lora",
        s(&map),
    ]);
    assert_eq!(run.status.code(), Some(2), "stderr: {}", text(&run.stderr));
    // A model with no experts has nothing for a hot map to order.
    let llama = packable_model("pack-hot-map-llama");
    let run = ferrotensor(&[
        "pack",
        "--model",
        s(llama.path()),
        "--out",
        s(&llama.path().join("x.ft.gguf")),
        "--hot-map",
        s(&map),
    ]);
    assert_eq!(run.status.code(), Some(2), "stderr: {}", text(&run.stderr));
    assert!(text(&run.stderr).contains("no experts to order"));
}

#[test]
fn chat_on_a_missing_model_exits_with_2() {
    let tmp = common::TempDir::new("chat-missing");
    let missing = tmp.path().join("does-not-exist");
    let out = ferrotensor(&["chat", "--model", s(&missing)]);
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("does not exist"), "stderr: {stderr}");

    // One compact line, like the reply objects.
    let out = ferrotensor(&["chat", "--model", s(&missing), "--json"]);
    assert_eq!(out.status.code(), Some(2));
    let stdout = text(&out.stdout);
    assert_eq!(stdout.lines().count(), 1, "stdout: {stdout}");
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
    let error = json["error"].as_str().expect("error string");
    assert!(error.contains(s(&missing)), "{error}");
}

/// A temp directory holding a tiny model whose tokenizer has the ChatML
/// tokens.
fn chatml_model_dir(tag: &str) -> common::TempDir {
    let dir = common::TempDir::new(tag);
    common::write_tiny_llama(dir.path());
    common::write_tiny_chatml_tokenizer(dir.path());
    dir
}

/// Run `chat` with up to 4 new tokens per reply on the lines of `input`.
fn chat(model: &Path, extra: &[&str], input: &str) -> Output {
    let mut args = vec![
        "chat",
        "--model",
        s(model),
        "--max-new-tokens",
        "4",
        "--seed",
        "1",
    ];
    args.extend_from_slice(extra);
    ferrotensor_with_input(&args, input)
}

#[test]
#[ignore = "needs a GPU"]
fn chat_answers_each_line_until_exit() {
    let model = chatml_model_dir("chat-model");
    // The line after /exit is never read.
    let run = chat(model.path(), &[], "w5 w6\nw7\n/exit\nw8\n");
    assert_success(&run);
    let stderr = text(&run.stderr);
    // <|im_start|> user w5 w6 <|im_end|> <|im_start|> assistant, where the
    // tiny vocabulary reads "user" and "assistant" as <unk>.
    assert!(stderr.contains("[7 prompt + "), "stderr: {stderr}");
    assert_eq!(
        stderr.matches(" new tokens, ").count(),
        2,
        "stderr: {stderr}"
    );

    // After /reset the same line gives the same prompt again.
    let run = chat(model.path(), &["--json"], "w5 w6\n/reset\nw5 w6\n");
    assert_success(&run);
    let stdout = text(&run.stdout);
    let replies: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("one JSON object per line"))
        .collect();
    assert_eq!(replies.len(), 2, "stdout: {stdout}");
    let stderr = text(&run.stderr);
    for reply in &replies {
        let mut keys: Vec<&str> = reply
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "cached_tokens",
                "draft_tokens_accepted",
                "draft_tokens_proposed",
                "f16_overflows",
                "new_tokens",
                "prefill_seconds",
                "prompt_tokens",
                "reply",
                "tokens_per_second"
            ]
        );
        assert_eq!(reply["prompt_tokens"], 7, "{reply}");
        assert!(
            reply["new_tokens"].as_u64().is_some_and(|n| n <= 4),
            "{reply}"
        );
        let streamed = reply["reply"].as_str().expect("reply text");
        assert!(stderr.contains(streamed), "{reply}\nstderr: {stderr}");
    }
    // The cache still holds the first prompt; only its last token runs again.
    assert_eq!(replies[0]["cached_tokens"], 0);
    assert_eq!(replies[1]["cached_tokens"], 6);
}

/// The reply objects a `chat --json` run printed, one per stdout line.
fn chat_replies(run: &Output) -> Vec<serde_json::Value> {
    assert_success(run);
    text(&run.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).expect("one JSON object per line"))
        .collect()
}

/// Greedy replies of `chat` on `input` with the KV cache kept across turns,
/// after checking them against a run of the whole conversation every turn.
fn kept_cache_replies(model: &Path, input: &str) -> Vec<serde_json::Value> {
    // The f32 cache: the kept run and the rerun build the keys of a reply
    // token with different kernels, and an f16 rounding edge could split them.
    let greedy = ["--json", "--temperature", "0", "--f32-kv-cache"];
    let kept = chat_replies(&chat(model, &greedy, input));
    let rerun_flags = [&greedy[..], &["--rerun-conversation"][..]].concat();
    let rerun = chat_replies(&chat(model, &rerun_flags, input));
    assert_eq!(kept.len(), rerun.len());
    // Each id of the word-level vocabulary decodes to its own word, so equal
    // replies are equal token ids.
    for (turn, (k, r)) in kept.iter().zip(&rerun).enumerate() {
        for key in ["reply", "new_tokens", "prompt_tokens"] {
            assert_eq!(k[key], r[key], "turn {turn}: {k} vs {r}");
        }
        assert_eq!(r["cached_tokens"], 0, "turn {turn}: {r}");
    }
    kept
}

/// A token count from a reply object.
fn as_count(value: &serde_json::Value) -> u64 {
    value.as_u64().expect("a token count")
}

#[test]
#[ignore = "needs a GPU"]
fn chat_with_the_kept_kv_cache_replies_like_a_full_rerun() {
    let model = chatml_model_dir("chat-cache");
    let kept = kept_cache_replies(model.path(), "w5 w6\nw7\nw8 w9 w10\nw11\n");
    assert_eq!(kept.len(), 4);
    assert!(
        kept.iter().any(|r| as_count(&r["new_tokens"]) > 0),
        "every reply is empty: {kept:?}"
    );
    assert_eq!(kept[0]["cached_tokens"], 0);
    // The cache holds the previous prompt and every reply token run after
    // it; a reply that reached --max-new-tokens 4 never ran its last token.
    for pair in kept.windows(2) {
        let prompt = as_count(&pair[0]["prompt_tokens"]);
        let new = as_count(&pair[0]["new_tokens"]);
        let held = prompt + new - u64::from(new == 4);
        let cached = as_count(&pair[1]["cached_tokens"]);
        assert!(
            (prompt..=held).contains(&cached),
            "{cached} cached tokens after {pair:?}"
        );
    }
}

/// `--speculate ngram` keeps the tokens of greedy decoding for `generate` and
/// for `chat` with the cache kept across turns, and reports the draft counts.
#[test]
#[ignore = "needs a GPU"]
fn speculation_decodes_like_plain_greedy_decoding() {
    // The f32 cache, so that no f16 rounding edge splits the runs.
    let model = model_dir("generate-speculate");
    let flags = ["--raw", "--f32-kv-cache"];
    let plain = greedy_generate(model.path(), "w5 w6 w7 w5 w6 w7 w5 w6", "6", &flags);
    let speculative = [&flags[..], &["--speculate", "ngram"][..]].concat();
    let spec = greedy_generate(model.path(), "w5 w6 w7 w5 w6 w7 w5 w6", "6", &speculative);
    assert_eq!(spec["text"], plain["text"], "{spec}\n{plain}");
    assert_eq!(spec["new_tokens"], plain["new_tokens"], "{spec}\n{plain}");
    assert_eq!(plain["draft_tokens_proposed"], 0, "{plain}");
    assert_eq!(plain["draft_tokens_accepted"], 0, "{plain}");
    assert!(
        as_count(&spec["draft_tokens_accepted"]) <= as_count(&spec["draft_tokens_proposed"]),
        "{spec}"
    );

    let model = chatml_model_dir("chat-speculate");
    let input = "w5 w6\nw7\nw8 w9 w10\nw11\n";
    let greedy = ["--json", "--temperature", "0", "--f32-kv-cache"];
    let plain = chat_replies(&chat(model.path(), &greedy, input));
    let speculative = [&greedy[..], &["--speculate", "ngram"][..]].concat();
    let spec = chat_replies(&chat(model.path(), &speculative, input));
    assert_eq!(spec.len(), plain.len());
    for (turn, (sp, p)) in spec.iter().zip(&plain).enumerate() {
        for key in ["reply", "new_tokens", "prompt_tokens", "cached_tokens"] {
            assert_eq!(sp[key], p[key], "turn {turn}: {sp} vs {p}");
        }
        assert_eq!(p["draft_tokens_proposed"], 0, "turn {turn}: {p}");
        assert!(
            as_count(&sp["draft_tokens_accepted"]) <= as_count(&sp["draft_tokens_proposed"]),
            "turn {turn}: {sp}"
        );
    }
}

/// Greedy `generate` with `FERROTENSOR_FUSE_DECODE` set to `fuse` when given.
fn greedy_generate_fused(
    model: &Path,
    prompt: &str,
    extra: &[&str],
    fuse: Option<&str>,
) -> serde_json::Value {
    let mut args = vec![
        "generate",
        "--model",
        s(model),
        "--prompt",
        prompt,
        "--max-new-tokens",
        "12",
        "--temperature",
        "0",
        "--json",
        "--raw",
        "--f32-kv-cache",
    ];
    args.extend_from_slice(extra);
    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
    command.args(&args);
    match fuse {
        Some(value) => command.env("FERROTENSOR_FUSE_DECODE", value),
        None => command.env_remove("FERROTENSOR_FUSE_DECODE"),
    };
    let run = command.output().expect("run the ferrotensor binary");
    assert_success(&run);
    serde_json::from_str(&text(&run.stdout)).expect("generate json")
}

/// The verify pass of `--speculate ngram` is a multi-row pass, which the fused
/// decode group serves and whose keys and values the split kernel writes into
/// the cache. With the fused projections on (the default) and off, on a prompt
/// that repeats and on one that does not, the tokens equal plain greedy.
#[test]
#[ignore = "needs a GPU"]
fn speculation_decodes_like_plain_greedy_with_fused_decode_on_and_off() {
    let model = model_dir("generate-speculate-fused");
    for fuse in [None, Some("off")] {
        for (prompt, repeats) in [
            ("w5 w6 w7 w5 w6 w7 w5 w6 w7 w5 w6", true),
            ("w1 w9 w3 w12 w2", false),
        ] {
            let plain = greedy_generate_fused(model.path(), prompt, &[], fuse);
            let spec = greedy_generate_fused(
                model.path(),
                prompt,
                &["--speculate", "ngram", "--draft-tokens", "4"],
                fuse,
            );
            let tag = format!("fuse {fuse:?}, prompt {prompt:?}");
            assert_eq!(spec["text"], plain["text"], "{tag}: {spec}\n{plain}");
            assert_eq!(
                spec["new_tokens"], plain["new_tokens"],
                "{tag}: {spec}\n{plain}"
            );
            if repeats {
                assert!(
                    as_count(&spec["draft_tokens_proposed"]) > 0,
                    "{tag}: no guess was made, so no verify pass ran: {spec}"
                );
            }
        }
    }
}

/// Sampling and a run without the cache keep the normal loop: the flag
/// changes nothing and the draft counts are 0.
#[test]
#[ignore = "needs a GPU"]
fn speculation_is_ignored_without_greedy_decoding_or_a_cache() {
    let model = model_dir("generate-speculate-off");
    for extra in [&["--no-kv-cache"][..], &["--temperature", "0.8"][..]] {
        let mut args = vec![
            "generate",
            "--model",
            s(model.path()),
            "--prompt",
            "w5 w6 w7",
            "--raw",
            "--speculate",
            "ngram",
            "--max-new-tokens",
            "4",
            "--seed",
            "1",
            "--json",
        ];
        args.extend_from_slice(extra);
        let run = ferrotensor(&args);
        assert_success(&run);
        let json: serde_json::Value =
            serde_json::from_str(&text(&run.stdout)).expect("generate json");
        assert_eq!(json["draft_tokens_proposed"], 0, "{json}");
        assert!(text(&run.stderr).contains("--speculate needs"), "{extra:?}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn chat_rebuilds_the_kv_cache_after_dropping_turns() {
    let model = chatml_model_dir("chat-cache-trim");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = serde_json::json!(18);
    std::fs::write(&config_path, config.to_string()).expect("write config");
    // 14 prompt positions: turns 2 and 3 each drop the exchange before them.
    let kept = kept_cache_replies(model.path(), "w5 w6\nw7 w8 w9\nw10\n");
    let counts = |key: &str| kept.iter().map(|r| as_count(&r[key])).collect::<Vec<_>>();
    assert_eq!(counts("prompt_tokens"), [7, 8, 6], "{kept:?}");
    // After a drop only `<|im_start|>user` still starts the conversation.
    assert_eq!(counts("cached_tokens"), [0, 2, 2], "{kept:?}");
}

#[test]
#[ignore = "needs a GPU"]
fn chat_drops_the_oldest_turns_and_refuses_a_message_that_cannot_fit() {
    let model = chatml_model_dir("chat-trim");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = serde_json::json!(18);
    std::fs::write(&config_path, config.to_string()).expect("write config");
    // 18 positions less 4 new tokens leave 14 for the prompt. The second
    // message alone is 8 tokens; the third alone is 20.
    let long = vec!["w9"; 15].join(" ");
    let run = chat(model.path(), &[], &format!("w5 w6\nw7 w8 w9\n{long}\n"));
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("[7 prompt + "), "stderr: {stderr}");
    assert!(stderr.contains("[8 prompt + "), "stderr: {stderr}");
    assert_eq!(
        stderr.matches("dropped the oldest turns").count(),
        1,
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("does not fit the model's 18 positions"),
        "stderr: {stderr}"
    );
}

/// Run `chat` with the default reply length (no `--max-new-tokens`).
fn chat_default_length(model: &Path, extra: &[&str], input: &str) -> Output {
    let mut args = vec!["chat", "--model", s(model), "--seed", "1"];
    args.extend_from_slice(extra);
    ferrotensor_with_input(&args, input)
}

/// A tiny ChatML model whose context is `positions` long.
fn chatml_model_with_positions(tag: &str, positions: usize) -> common::TempDir {
    let model = chatml_model_dir(tag);
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = serde_json::json!(positions);
    std::fs::write(&config_path, config.to_string()).expect("write config");
    model
}

#[test]
#[ignore = "needs a GPU"]
fn chat_without_max_new_tokens_fits_a_128_position_model_in_every_mode() {
    let model = chatml_model_with_positions("chat-default-128", 128);
    // The default reply length is half of the positions here, so a short
    // question fits next to it, in line mode and with --json.
    let run = chat_default_length(model.path(), &[], "w5 w6\n");
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(stderr.contains("[7 prompt + "), "stderr: {stderr}");
    let run = chat_default_length(model.path(), &["--json"], "w5 w6\n");
    assert_success(&run);
    let replies = chat_replies(&run);
    assert_eq!(replies.len(), 1, "stdout: {}", text(&run.stdout));
    assert!(as_count(&replies[0]["new_tokens"]) <= 64, "{replies:?}");
}

#[test]
#[ignore = "needs a GPU"]
fn chat_with_max_new_tokens_that_cannot_fit_a_128_position_model_exits_with_2() {
    let model = chatml_model_with_positions("chat-given-128", 128);
    let run = chat_default_length(model.path(), &["--max-new-tokens", "128"], "w5 w6\n");
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(
        stderr.contains("does not fit the model's 128 positions with --max-new-tokens 128"),
        "stderr: {stderr}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn chat_refuses_a_tokenizer_without_chatml_tokens() {
    let model = model_dir("chat-no-chatml");
    let run = ferrotensor_with_input(&["chat", "--model", s(model.path())], "");
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("ChatML models only"), "stderr: {stderr}");
    assert!(stderr.contains("generate --raw"), "stderr: {stderr}");
}

// ---------------------------------------------------------------------------
// serve

/// A running `ferrotensor serve` on a free port, killed when dropped.
struct Server {
    child: std::process::Child,
    /// Where to connect: the loopback address and the port it listens on.
    addr: String,
    /// What the server printed to stderr before it listened.
    log: String,
}

impl Server {
    /// Starts `serve` on the tiny model with greedy sampling and an f32 KV
    /// cache, as the `chat` runs it is compared with.
    fn start(model: &Path, extra: &[&str]) -> Self {
        let mut flags = vec![
            "--temperature",
            "0",
            "--f32-kv-cache",
            "--max-new-tokens",
            "4",
        ];
        flags.extend_from_slice(extra);
        Self::start_with(model, &flags)
    }

    /// Starts `serve` on `model` with `extra` as its only flags besides the
    /// port, which is the way to run an encoder (the chat flags above are for
    /// decoders).
    fn start_with(model: &Path, extra: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
            .args(["serve", "--model", s(model), "--port", "0"])
            .args(extra)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("run the ferrotensor binary");
        let stderr = child.stderr.take().expect("piped stderr");
        let (sender, receiver) = std::sync::mpsc::channel::<Result<(String, String), String>>();
        std::thread::spawn(move || {
            use std::io::BufRead as _;
            let mut log = String::new();
            let mut sent = false;
            for line in std::io::BufReader::new(stderr).lines() {
                let Ok(line) = line else { break };
                if !sent {
                    if let Some(addr) = line.strip_prefix("listening on http://") {
                        sent = true;
                        if sender.send(Ok((addr.to_owned(), log.clone()))).is_err() {
                            return;
                        }
                    }
                    log.push_str(&line);
                    log.push('\n');
                }
                // After it listens, the lines are read and dropped so that a
                // full pipe never blocks the server.
            }
            if !sent && sender.send(Err(log)).is_err() {
                // Nobody waits any more: the test ended first.
                eprintln!("the server log has no reader");
            }
        });
        let listening = receiver
            .recv_timeout(std::time::Duration::from_secs(300))
            .expect("the server printed neither `listening` nor ended");
        let (addr, log) = listening.unwrap_or_else(|log| panic!("the server ended: {log}"));
        let port = addr.rsplit(':').next().expect("a port").to_owned();
        Self {
            child,
            addr: format!("127.0.0.1:{port}"),
            log,
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Err(e) = self.child.kill() {
            eprintln!("cannot stop the server: {e}");
        }
        if let Err(e) = self.child.wait() {
            eprintln!("cannot wait for the server: {e}");
        }
    }
}

/// Sends one HTTP request and reads the reply to the end of the connection;
/// returns the status code and the body.
fn http(addr: &str, request: &str) -> (u16, String) {
    use std::io::Read as _;
    let mut stream = std::net::TcpStream::connect(addr).expect("connect to the server");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(120)))
        .expect("set a read timeout");
    stream
        .write_all(request.as_bytes())
        .expect("send the request");
    let mut bytes = Vec::new();
    stream.read_to_end(&mut bytes).expect("read the reply");
    let reply = String::from_utf8(bytes).expect("a UTF-8 reply");
    let (head, body) = reply.split_once("\r\n\r\n").expect("a response head");
    let status = head
        .split(' ')
        .nth(1)
        .expect("a status")
        .parse()
        .expect("a status number");
    (status, body.to_owned())
}

fn http_get(addr: &str, path: &str) -> (u16, String) {
    http(
        addr,
        &format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\n\r\n"),
    )
}

fn http_post(addr: &str, path: &str, body: &str) -> (u16, String) {
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    http(addr, &request)
}

/// A chat completions body for `messages` (role and text pairs).
fn chat_body(messages: &[(&str, &str)], extra: serde_json::Value) -> String {
    let messages: Vec<serde_json::Value> = messages
        .iter()
        .map(|(role, content)| serde_json::json!({"role": role, "content": content}))
        .collect();
    let mut body = serde_json::json!({"messages": messages, "max_tokens": 4});
    for (key, value) in extra.as_object().expect("extra fields are an object") {
        body[key] = value.clone();
    }
    body.to_string()
}

fn json_body(body: &str) -> serde_json::Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("not JSON ({e}): {body}"))
}

/// The events of a stream: the JSON of each `data:` line, without the final
/// `[DONE]`, which must be the last line.
fn stream_events(body: &str) -> Vec<serde_json::Value> {
    assert!(body.ends_with("data: [DONE]\n\n"), "no [DONE]: {body}");
    body.split("\n\n")
        .filter(|event| !event.is_empty() && *event != "data: [DONE]")
        .map(|event| json_body(event.strip_prefix("data: ").expect("a data line")))
        .collect()
}

/// The text of a stream and the finish reason of its last choice chunk.
fn stream_text_and_reason(body: &str) -> (String, String) {
    let events = stream_events(body);
    let first = &events[0]["choices"][0]["delta"];
    assert_eq!(first["role"], "assistant", "first chunk: {first}");
    let mut text = String::new();
    let mut reason = None;
    for event in &events {
        assert_eq!(event["object"], "chat.completion.chunk");
        if let Some(piece) = event["choices"][0]["delta"]["content"].as_str() {
            text.push_str(piece);
        }
        if let Some(r) = event["choices"][0]["finish_reason"].as_str() {
            reason = Some(r.to_owned());
        }
    }
    (text, reason.expect("a chunk with a finish reason"))
}

#[test]
#[ignore = "needs a GPU"]
fn serve_matches_chat_greedy_output_streamed_and_not() {
    let model = chatml_model_dir("serve-model");
    let flags = ["--json", "--temperature", "0", "--f32-kv-cache"];
    let mut chat_flags = flags.to_vec();
    chat_flags.extend(["--system", "be brief"]);
    let run = chat(model.path(), &chat_flags, "w5 w6\nw7\n");
    assert_success(&run);
    let replies: Vec<serde_json::Value> = text(&run.stdout).lines().map(json_body).collect();
    assert_eq!(replies.len(), 2);
    let reply = |i: usize| replies[i]["reply"].as_str().expect("a reply").to_owned();
    let (reply1, reply2) = (reply(0), reply(1));

    let server = Server::start(model.path(), &[]);
    let addr = server.addr.as_str();
    let path = "/v1/chat/completions";
    let first = [("system", "be brief"), ("user", "w5 w6")];
    let second = [
        ("system", "be brief"),
        ("user", "w5 w6"),
        ("assistant", reply1.as_str()),
        ("user", "w7"),
    ];

    // The one model, and the health check.
    let (status, body) = http_get(addr, "/v1/models");
    assert_eq!(status, 200, "{body}");
    let models = json_body(&body);
    let dir_name = model.path().file_name().expect("a directory name");
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"].as_array().expect("data").len(), 1);
    let dir_name = dir_name.to_string_lossy();
    assert_eq!(models["data"][0]["id"], &*dir_name);
    assert_eq!(models["data"][0]["object"], "model");
    let (status, body) = http_get(addr, "/health");
    assert_eq!(status, 200, "{body}");
    assert_eq!(json_body(&body)["status"], "ok");

    // Not streamed: the first turn, then the second on the kept cache.
    let (status, body) = http_post(addr, path, &chat_body(&first, serde_json::json!({})));
    assert_eq!(status, 200, "{body}");
    let completion = json_body(&body);
    assert_eq!(completion["object"], "chat.completion");
    assert_eq!(completion["choices"][0]["message"]["role"], "assistant");
    assert_eq!(
        completion["choices"][0]["message"]["content"],
        reply1.as_str()
    );
    assert_eq!(
        completion["usage"]["prompt_tokens"],
        replies[0]["prompt_tokens"]
    );
    assert_eq!(
        completion["usage"]["completion_tokens"],
        replies[0]["new_tokens"]
    );
    let new_tokens = replies[0]["new_tokens"].as_u64().expect("new_tokens");
    let reason = if new_tokens < 4 { "stop" } else { "length" };
    assert_eq!(completion["choices"][0]["finish_reason"], reason);
    let (status, body) = http_post(addr, path, &chat_body(&second, serde_json::json!({})));
    assert_eq!(status, 200, "{body}");
    let completion = json_body(&body);
    assert_eq!(
        completion["choices"][0]["message"]["content"],
        reply2.as_str()
    );
    assert_eq!(
        completion["usage"]["prompt_tokens"],
        replies[1]["prompt_tokens"]
    );

    // Streamed: the same second turn.
    let stream = serde_json::json!({"stream": true, "stream_options": {"include_usage": true}});
    let (status, body) = http_post(addr, path, &chat_body(&second, stream));
    assert_eq!(status, 200, "{body}");
    let (streamed, reason) = stream_text_and_reason(&body);
    assert_eq!(streamed, reply2);
    let new_tokens = replies[1]["new_tokens"].as_u64().expect("new_tokens");
    assert_eq!(reason, if new_tokens < 4 { "stop" } else { "length" });
    let events = stream_events(&body);
    let usage = events.last().expect("events");
    assert_eq!(usage["choices"], serde_json::json!([]));
    assert_eq!(usage["usage"]["prompt_tokens"], replies[1]["prompt_tokens"]);

    // A stop string ends the reply early, streamed or not.
    let (messages, full): (&[(&str, &str)], &str) = if reply2.split_whitespace().next().is_some() {
        (&second[..], reply2.as_str())
    } else {
        (&first[..], reply1.as_str())
    };
    let stop = full
        .split_whitespace()
        .next_back()
        .expect("a reply with a word");
    let want = &full[..full.find(stop).expect("the stop is in the reply")];
    let extra = serde_json::json!({"stop": [stop]});
    let (status, body) = http_post(addr, path, &chat_body(messages, extra.clone()));
    assert_eq!(status, 200, "{body}");
    let stopped = json_body(&body);
    assert_eq!(stopped["choices"][0]["message"]["content"], want);
    assert_eq!(stopped["choices"][0]["finish_reason"], "stop");
    let mut streaming = extra;
    streaming["stream"] = serde_json::json!(true);
    let (status, body) = http_post(addr, path, &chat_body(messages, streaming));
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        stream_text_and_reason(&body),
        (want.to_owned(), "stop".to_owned())
    );

    // The server still answers after a stopped reply.
    let (status, body) = http_post(addr, path, &chat_body(&second, serde_json::json!({})));
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        json_body(&body)["choices"][0]["message"]["content"],
        reply2.as_str()
    );

    // Errors are OpenAI-style.
    let (status, body) = http_get(addr, "/nope");
    assert_eq!(status, 404, "{body}");
    assert_eq!(json_body(&body)["error"]["type"], "not_found_error");
    let (status, body) = http_post(addr, path, r#"{"messages":[]}"#);
    assert_eq!(status, 400, "{body}");
    let error = json_body(&body);
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert!(error["error"]["message"].is_string());
    let (status, _) = http_post(addr, path, "not json");
    assert_eq!(status, 400);
    let (status, _) = http_get(addr, path);
    assert_eq!(status, 405);

    // A request from a web page is refused: a foreign Host (DNS rebinding),
    // a foreign Origin, and a body that is not JSON (a cross-site form).
    let (status, _) = http(addr, "GET /health HTTP/1.1\r\nHost: example.com\r\n\r\n");
    assert_eq!(status, 403);
    let origin =
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nOrigin: https://example.com\r\n\r\n");
    let (status, _) = http(addr, &origin);
    assert_eq!(status, 403);
    let form = format!("POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{{}}");
    let (status, _) = http(addr, &form);
    assert_eq!(status, 415);
    assert!(
        !server.log.contains("no authentication"),
        "the loopback default warns: {}",
        server.log
    );
}

#[test]
#[ignore = "needs a GPU"]
fn serve_caps_the_reply_length_whatever_the_request_asks_for() {
    let model = chatml_model_dir("serve-cap");
    let server = Server::start(model.path(), &["--max-tokens-cap", "2"]);
    let messages = [("user", "w5 w6")];
    let ask = serde_json::json!({"max_tokens": u32::MAX});
    let (status, body) = http_post(
        &server.addr,
        "/v1/chat/completions",
        &chat_body(&messages, ask),
    );
    assert_eq!(status, 200, "{body}");
    let completion = json_body(&body);
    let used = completion["usage"]["completion_tokens"]
        .as_u64()
        .expect("completion_tokens");
    assert!(used <= 2, "{completion}");
}

#[test]
#[ignore = "needs a GPU"]
fn serve_warns_when_it_listens_beyond_the_loopback_address() {
    let model = chatml_model_dir("serve-warn");
    let server = Server::start(model.path(), &["--host", "0.0.0.0"]);
    assert!(
        server.log.contains("no authentication"),
        "log: {}",
        server.log
    );
    let (status, _) = http_get(&server.addr, "/health");
    assert_eq!(status, 200);
}

#[test]
#[ignore = "needs a GPU"]
fn serve_refuses_a_tokenizer_without_chatml_tokens() {
    let model = model_dir("serve-no-chatml");
    let run = ferrotensor(&["serve", "--model", s(model.path()), "--port", "0"]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("ChatML models only"), "stderr: {stderr}");
}

#[test]
fn serve_with_a_port_in_use_exits_with_2_before_it_loads_the_model() {
    let taken = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a port");
    let port = taken
        .local_addr()
        .expect("the bound address")
        .port()
        .to_string();
    let tmp = common::TempDir::new("serve-port");
    let missing = tmp.path().join("does-not-exist");
    let run = ferrotensor(&["serve", "--model", s(&missing), "--port", &port]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(
        stderr.contains("cannot listen on 127.0.0.1"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains(&port), "stderr: {stderr}");
}

#[test]
fn serve_on_a_missing_model_exits_with_2() {
    let tmp = common::TempDir::new("serve-missing");
    let missing = tmp.path().join("does-not-exist");
    let run = ferrotensor(&["serve", "--model", s(&missing), "--port", "0"]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("does not exist"), "stderr: {stderr}");
}

/// Preference pairs over the words of the tiny tokenizer, written as JSONL.
fn write_preferences(path: &Path, pairs: usize) {
    let mut lines = String::new();
    for i in 0..pairs {
        let a = 4 + (i * 3) % 50;
        lines.push_str(&format!(
            "{{\"prompt\": \"w{a} w{}\", \"chosen\": \"w{} w{}\", \"rejected\": \"w{} w{}\"}}\n",
            a + 1,
            a + 2,
            a + 3,
            a + 5,
            a + 6
        ));
    }
    std::fs::write(path, lines).expect("write preferences");
}

fn dpo_train_args<'a>(model: &'a Path, data: &'a Path, out: &'a Path) -> Vec<&'a str> {
    vec![
        "train",
        "--model",
        s(model),
        "--data",
        s(data),
        "--task",
        "dpo",
        "--no-chat-template",
        "--seq-len",
        "16",
        "--out",
        s(out),
        "--lora-rank",
        "4",
    ]
}

/// A preference file with a line that lacks `rejected` is refused with exit
/// code 2, naming the line and the field, before the model loads.
#[test]
fn dpo_data_with_a_missing_field_exits_with_2() {
    let model = model_dir("dpo-missing-field");
    let tmp = common::TempDir::new("dpo-missing-field-data");
    let data = tmp.path().join("pairs.jsonl");
    std::fs::write(
        &data,
        "{\"prompt\": \"w5\", \"chosen\": \"w6\", \"rejected\": \"w7\"}\n\
         {\"prompt\": \"w5\", \"chosen\": \"w6\"}\n",
    )
    .expect("write data");
    let mut args = dpo_train_args(model.path(), &data, tmp.path());
    args.push("--json");
    let run = ferrotensor(&args);
    let stdout = text(&run.stdout);
    assert_eq!(run.status.code(), Some(2), "stdout: {stdout}");
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
    let error = json["error"].as_str().expect("error string");
    assert!(error.contains("line 2"), "{error}");
    assert!(error.contains("rejected"), "{error}");
    assert!(!text(&run.stderr).contains("panicked"));
}

/// The flags and files `--task dpo` does not support exit with 2.
#[test]
fn dpo_refuses_what_it_does_not_support_with_2() {
    let model = model_dir("dpo-refusals");
    let tmp = common::TempDir::new("dpo-refusals-data");
    let data = tmp.path().join("pairs.jsonl");
    write_preferences(&data, 4);
    let text_file = tmp.path().join("corpus.txt");
    std::fs::write(&text_file, "w5 w6 w7\n").expect("write text");
    let (m, d) = (s(model.path()), s(&data));
    let finetune = ["finetune", "--model", m, "--data", d, "--task", "dpo"];
    let full_weights = ["train", "--model", m, "--data", d, "--task", "dpo"];
    let ranks = ["--world-size", "2", "--rank", "0"];
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (finetune.to_vec(), "finetune does not plan --task dpo"),
        (
            [&full_weights[..], &["--train-modules", "mlp"]].concat(),
            "--train-modules lora",
        ),
        ([&full_weights[..], &ranks[..]].concat(), "--world-size"),
        (
            [&full_weights[..], &["--dpo-beta", "0"]].concat(),
            "--dpo-beta",
        ),
        (
            vec![
                "train",
                "--model",
                m,
                "--data",
                s(&text_file),
                "--task",
                "dpo",
            ],
            "{\"prompt\", \"chosen\", \"rejected\"}",
        ),
    ];
    for (args, message) in cases {
        let run = ferrotensor(&args);
        let stderr = text(&run.stderr);
        assert_eq!(run.status.code(), Some(2), "{args:?}\nstderr: {stderr}");
        assert!(stderr.contains(message), "{args:?}\nstderr: {stderr}");
    }
}

/// Training on preference pairs writes the adapter and the DPO keys, and
/// `eval --task dpo` reports the same keys on a held-out file.
#[test]
#[ignore = "needs a GPU"]
fn dpo_trains_and_evaluates_with_reward_keys() {
    let model = model_dir("dpo-train");
    let out = common::TempDir::new("dpo-train-out");
    let data = out.path().join("pairs.jsonl");
    write_preferences(&data, 8);
    let mut args = dpo_train_args(model.path(), &data, out.path());
    args.extend([
        "--max-steps",
        "4",
        "--batch-size",
        "2",
        "--grad-accum",
        "1",
        "--log-every",
        "1",
        "--lr",
        "0.01",
        "--dpo-beta",
        "0.5",
        "--eval-data",
        s(&data),
        "--json",
    ]);
    let run = ferrotensor(&args);
    assert_success(&run);
    let summary: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("summary");
    assert_eq!(summary["steps"], 4);
    assert_eq!(summary["dpo_beta"], 0.5);
    for key in ["rewards_chosen", "rewards_rejected", "reward_accuracy"] {
        assert!(summary[key].is_number(), "{key} in {summary}");
    }
    let accuracy = summary["reward_accuracy"].as_f64().expect("number");
    assert!((0.0..=1.0).contains(&accuracy), "{summary}");
    // The adapters start at zero, so the first loss is that of equal policies.
    let first = summary["first_loss"].as_f64().expect("first loss");
    assert!((first - std::f64::consts::LN_2).abs() < 0.2, "{summary}");
    assert!(summary["eval_loss_before"].is_number(), "{summary}");
    assert!(summary["eval_loss_after"].is_number(), "{summary}");
    let metrics = std::fs::read_to_string(out.path().join("metrics.jsonl")).expect("metrics");
    let logged = metrics
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|row| row.get("reward_accuracy").is_some())
        .count();
    assert_eq!(logged, 4, "one logged window per step: {metrics}");

    let adapter = out.path().join("lora_adapters.safetensors");
    let eval = ferrotensor(&[
        "eval",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "dpo",
        "--no-chat-template",
        "--seq-len",
        "16",
        "--dpo-beta",
        "0.5",
        "--lora",
        s(&adapter),
        "--json",
    ]);
    assert_success(&eval);
    let report: serde_json::Value = serde_json::from_str(&text(&eval.stdout)).expect("report");
    assert_eq!(report["examples"], 8);
    assert_eq!(report["dpo_beta"], 0.5);
    assert!(report["loss"].is_number() && report.get("perplexity").is_none());
    for key in ["rewards_chosen", "rewards_rejected", "reward_accuracy"] {
        assert!(report[key].is_number(), "{key} in {report}");
    }
    // Without an adapter the policy is the reference: zero rewards.
    let base = ferrotensor(&[
        "eval",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "dpo",
        "--no-chat-template",
        "--seq-len",
        "16",
        "--json",
    ]);
    assert_success(&base);
    let report: serde_json::Value = serde_json::from_str(&text(&base.stdout)).expect("report");
    assert!(report["rewards_chosen"].as_f64().expect("number").abs() < 1e-3);
    let loss = report["loss"].as_f64().expect("loss");
    assert!((loss - std::f64::consts::LN_2).abs() < 1e-3, "{report}");
}

/// Replace the final norm weight of the tiny model in `dir` with NaN, so
/// that the loss and every gradient are NaN from the first step.
fn poison_final_norm(dir: &Path) {
    let path = dir.join("model.safetensors");
    let bytes = std::fs::read(&path).expect("read weights");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let mut views = std::collections::HashMap::new();
    let nan = f32::NAN.to_le_bytes();
    let poisoned: Vec<u8> = nan.repeat(common::HIDDEN);
    for (name, view) in tensors.tensors() {
        let data = if name == "model.norm.weight" {
            poisoned.clone()
        } else {
            view.data().to_vec()
        };
        views.insert(name, (view.shape().to_vec(), data));
    }
    let views: std::collections::HashMap<String, safetensors::tensor::TensorView<'_>> = views
        .iter()
        .map(|(name, (shape, data))| {
            (
                name.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), data)
                    .expect("tensor view"),
            )
        })
        .collect();
    let out = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(&path, out).expect("write weights");
}

#[test]
#[ignore = "needs a GPU"]
fn a_run_whose_steps_are_all_skipped_stops_with_exit_code_1_and_names_the_cause() {
    let model = model_dir("stall-model");
    poison_final_norm(model.path());
    let out = common::TempDir::new("stall-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 4000);

    // 1000 steps would run for minutes if nothing stopped the run.
    let run = ferrotensor(&[
        "train",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--out",
        s(out.path()),
        "--max-steps",
        "1000",
        "--grad-accum",
        "1",
        "--log-every",
        "1",
        "--lora-rank",
        "4",
        "--json",
    ]);
    let stdout = text(&run.stdout);
    let stderr = text(&run.stderr);
    assert_eq!(
        run.status.code(),
        Some(1),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("one JSON object");
    let error = report["error"].as_str().expect("an error message");
    assert!(
        error.starts_with("training stopped: the loss was not finite"),
        "{error}"
    );
    assert!(error.contains("32 optimizer steps in a row"), "{error}");
    assert!(error.contains("Lower the learning rate"), "{error}");
    // The guard stops at 32; a few more would mean the count is wrong.
    let skipped = stderr.matches("skipping optimizer step").count();
    assert_eq!(skipped, 32, "stderr: {stderr}");
    assert!(
        !out.path().join("lora_adapters.safetensors").exists(),
        "a run that never trained must not leave an adapter"
    );
}

/// A tiny model that `pack` and `export-gguf` accept: a byte-level BPE
/// tokenizer of one token for each of 64 characters (a to z, A to Z, 0 to 9,
/// the byte-level space and `!`), and a context length.
fn packable_model(tag: &str) -> common::TempDir {
    let model = common::TempDir::new(tag);
    common::write_tiny_llama(model.path());
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = 64.into();
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let letters = ('a'..='z').chain('A'..='Z').chain('0'..='9');
    let vocab: serde_json::Map<String, serde_json::Value> = letters
        .map(String::from)
        .chain(["\u{120}".to_string(), "!".to_string()])
        .enumerate()
        .map(|(id, token)| (token, serde_json::json!(id)))
        .collect();
    assert_eq!(vocab.len(), 64);
    let tokenizer = serde_json::json!({
        "added_tokens": [],
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
        "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
        "model": { "type": "BPE", "vocab": vocab, "merges": [] }
    });
    std::fs::write(model.path().join("tokenizer.json"), tokenizer.to_string())
        .expect("write tokenizer");
    model
}

/// The pack of `model` and the byte where its tail starts.
fn pack_of(model: &common::TempDir) -> (std::path::PathBuf, usize) {
    let out = model.path().join("model.ft.gguf");
    let run = ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--out",
        s(&out),
        "--json",
    ]);
    assert_success(&run);
    let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("one JSON object");
    let size = std::fs::metadata(&out).expect("pack size").len();
    let tail = size - report["tail_bytes"].as_u64().expect("tail_bytes");
    (out, usize::try_from(tail).expect("tail offset"))
}

/// `bytes[from..]` with the first `old` replaced by `new`, which is as long.
fn patch_after(bytes: &mut [u8], from: usize, old: &[u8], new: &[u8]) {
    assert_eq!(old.len(), new.len());
    let at = bytes[from..]
        .windows(old.len())
        .position(|w| w == old)
        .expect("the bytes to patch are in the tail");
    bytes[from + at..from + at + new.len()].copy_from_slice(new);
}

#[test]
#[ignore = "needs a GPU"]
fn generate_from_a_pack_prints_what_the_directory_prints() {
    let model = packable_model("pack-generate");
    let (file, _) = pack_of(&model);
    let run = |path: &Path| {
        let out = ferrotensor(&[
            "generate",
            "--model",
            s(path),
            "--raw",
            "--prompt",
            "abc DEF 123",
            "--max-new-tokens",
            "8",
            "--seed",
            "1",
            "--json",
        ]);
        assert_success(&out);
        let json: serde_json::Value = serde_json::from_slice(&out.stdout).expect("one object");
        (
            json["text"].clone(),
            json["prompt_tokens"].clone(),
            json["new_tokens"].clone(),
        )
    };
    let from_dir = run(model.path());
    let from_pack = run(&file);
    assert_eq!(from_dir.1, 11);
    assert_eq!(from_dir.2, 8);
    assert_eq!(from_pack, from_dir);
}

#[test]
fn hostile_packs_exit_with_2_and_never_panic() {
    let model = packable_model("pack-hostile");
    let (file, tail) = pack_of(&model);
    let good = std::fs::read(&file).expect("read pack");

    let mut cases: Vec<(&str, Vec<u8>, &str)> = Vec::new();
    let mut hashed = good.clone();
    hashed[tail + 12] = 1;
    cases.push(("hash_alg", hashed, "hash_alg 1 is not known"));
    let mut layout = good.clone();
    patch_after(
        &mut layout,
        tail,
        b"\"layout\":\"f16_nk\"",
        b"\"layout\":\"f16_zz\"",
    );
    cases.push(("unknown required layout", layout, "does not know"));
    let mut own = good.clone();
    patch_after(
        &mut own,
        tail,
        b"\"layout\":\"f16_kn\"",
        b"\"layout\":\"f16_zz\"",
    );
    cases.push(("linear without an own copy", own, "has no f16_kn copy"));
    // config.json is the blob in the tail: 65 rows of the MLP do not match
    // the 64 the tensors have.
    let mut config = good.clone();
    patch_after(
        &mut config,
        tail,
        b"\"intermediate_size\":64",
        b"\"intermediate_size\":65",
    );
    cases.push(("config.json that disagrees", config, "config.json"));
    cases.push((
        "truncated",
        good[..good.len() - 100].to_vec(),
        "truncated or changed",
    ));

    let plain = model.path().join("plain.gguf");
    let export = ferrotensor(&[
        "export-gguf",
        "--model",
        s(model.path()),
        "--out",
        s(&plain),
        "--json",
    ]);
    assert_success(&export);
    cases.push((
        "a GGUF file without a tail",
        std::fs::read(&plain).expect("read gguf"),
        "without ferrotensor.format",
    ));

    for (what, bytes, message) in cases {
        let bad = model.path().join("hostile.ft.gguf");
        std::fs::write(&bad, bytes).expect("write hostile pack");
        let out = ferrotensor(&[
            "generate",
            "--model",
            s(&bad),
            "--raw",
            "--prompt",
            "abc",
            "--json",
        ]);
        let stdout = text(&out.stdout);
        let stderr = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{what}: {stdout} {stderr}");
        assert!(!stderr.contains("panicked"), "{what}: {stderr}");
        let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
        let error = json["error"].as_str().expect("error string");
        assert!(error.contains(message), "{what}: {error}");
    }

    // Commands that need a directory say so for a pack.
    let out = ferrotensor(&[
        "merge",
        "--model",
        s(&file),
        "--lora",
        s(&file),
        "--out",
        s(&model.path().join("merged")),
        "--json",
    ]);
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stdout).contains("is a GGUF file, and this command needs a model directory"));
}

/// Token files for a held-out loss that falls and then rises: the training text walks a cycle of 12
/// tokens one step at a time, the held-out text walks the same 12 tokens five steps at a time.
// A model first learns that the 12 tokens are the likely ones, then that each is followed by the
// next one of the training cycle, which the held-out text contradicts.
fn write_cycle_tokens(path: &Path, count: usize, stride: usize) {
    let bytes: Vec<u8> = (0..count)
        .flat_map(|i| ((4 + i * stride % 12) as u32).to_le_bytes())
        .collect();
    std::fs::write(path, bytes).expect("write tokens");
}

/// The held-out losses a run wrote to metrics.jsonl: `(step, loss)`, the
/// first row being the one before training.
fn eval_rows(out: &Path) -> Vec<(u64, f64)> {
    let metrics = std::fs::read_to_string(out.join("metrics.jsonl")).expect("metrics");
    metrics
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter_map(|row| Some((row["step"].as_u64()?, row["eval_loss"].as_f64()?)))
        .collect()
}

/// Flags for a run whose held-out loss rises after a few steps.
const OVERFIT: [&str; 6] = ["--lr", "2e-2", "--warmup-steps", "0", "--batch-size", "4"];

struct KeepBestRun {
    model: common::TempDir,
    out: common::TempDir,
    eval: std::path::PathBuf,
}

impl KeepBestRun {
    fn new(tag: &str) -> Self {
        Self::with_model(tag, model_dir(&format!("{tag}-model")))
    }

    fn with_model(tag: &str, model: common::TempDir) -> Self {
        let out = common::TempDir::new(&format!("{tag}-out"));
        write_cycle_tokens(&out.path().join("train.bin"), 512, 1);
        let eval = out.path().join("eval.bin");
        write_cycle_tokens(&eval, 320, 5);
        Self { model, out, eval }
    }

    fn train(&self, steps: usize, extra: &[&str]) -> Output {
        let mut args = OVERFIT.to_vec();
        args.extend_from_slice(&["--eval-data", s(&self.eval), "--json"]);
        args.extend_from_slice(extra);
        train(
            self.model.path(),
            &self.out.path().join("train.bin"),
            self.out.path(),
            steps,
            &args,
        )
    }

    /// The held-out loss `eval --lora` gives for an adapter file.
    fn eval_loss(&self, adapter: &Path) -> f64 {
        let run = ferrotensor(&[
            "eval",
            "--model",
            s(self.model.path()),
            "--data",
            s(&self.eval),
            "--task",
            "pretrain",
            "--seq-len",
            "16",
            "--lora",
            s(adapter),
            "--json",
        ]);
        assert_success(&run);
        let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("eval json");
        json["loss"].as_f64().expect("loss")
    }
}

fn summary_of(run: &Output) -> serde_json::Value {
    assert_success(run);
    serde_json::from_str(&text(&run.stdout)).expect("train json")
}

/// The step with the lowest held-out loss among the evaluations after a step ran, and that loss.
// The first of equal losses wins.
fn lowest_after_a_step(rows: &[(u64, f64)]) -> (u64, f64) {
    let mut best = (0, f64::INFINITY);
    for &(step, loss) in rows.iter().skip(1) {
        if loss < best.1 {
            best = (step, loss);
        }
    }
    best
}

/// `--keep-best` makes the saved adapter the one with the lowest held-out
/// loss: `eval --lora` on the file gives the lowest logged loss, which is
/// below the loss after the last step, and `best_step` names that step.
#[test]
#[ignore = "needs a GPU"]
fn keep_best_saves_the_adapter_of_the_lowest_held_out_loss() {
    let run = KeepBestRun::new("keep-best");
    let summary = summary_of(&run.train(24, &["--keep-best", "--eval-every", "2"]));
    let rows = eval_rows(run.out.path());
    let (best_step, best_loss) = lowest_after_a_step(&rows);
    let last_loss = rows.last().expect("eval rows").1;

    assert_eq!(summary["best_step"], best_step, "{summary} {rows:?}");
    assert!(
        (summary["best_eval_loss"].as_f64().expect("best loss") - best_loss).abs() < 1e-5,
        "{summary} {rows:?}"
    );
    assert_eq!(summary["stopped_early"], false, "{summary}");
    assert_eq!(summary["steps"], 24, "{summary}");
    assert!(
        best_step < 24 && best_loss < last_loss - 0.01,
        "the held-out loss must have its minimum before the end for this test: {rows:?}"
    );
    // `eval_loss_after` keeps its meaning: the loss after the last step.
    assert!(
        (summary["eval_loss_after"].as_f64().expect("after") - last_loss).abs() < 1e-5,
        "{summary} {rows:?}"
    );

    let adapter = run.out.path().join("lora_adapters.safetensors");
    let saved = run.eval_loss(&adapter);
    assert!(
        (saved - best_loss).abs() < 1e-3,
        "eval of the saved adapter {saved} vs the lowest logged loss {best_loss}: {rows:?}"
    );
    assert!(saved < last_loss - 0.01, "{saved} vs the last {last_loss}");
    // The adapter and its state files are one checkpoint of the best step.
    let state = read_json(&run.out.path().join("lora_adapters.safetensors.state.json"));
    assert_eq!(state["training_state"]["step"], best_step, "{state}");
    // `training_state.json` follows the run to its last step.
    let progress = read_json(&run.out.path().join("training_state.json"));
    assert_eq!(progress["step"], 24, "{progress}");
    assert!(!run
        .out
        .path()
        .join("lora_adapters.last.safetensors")
        .exists());
}

/// `--patience K` ends the run after K evaluations in a row without a new
/// best: at `best_step + K * eval_every`, with the adapter of `best_step`.
#[test]
#[ignore = "needs a GPU"]
fn patience_stops_after_that_many_evaluations_without_a_new_best() {
    let run = KeepBestRun::new("patience");
    let summary =
        summary_of(&run.train(40, &["--keep-best", "--eval-every", "2", "--patience", "2"]));
    let rows = eval_rows(run.out.path());
    let (best_step, best_loss) = lowest_after_a_step(&rows);
    let best_step_in_json = summary["best_step"].as_u64().expect("best_step");

    assert_eq!(summary["stopped_early"], true, "{summary} {rows:?}");
    assert_eq!(
        summary["steps"],
        best_step_in_json + 4,
        "{summary} {rows:?}"
    );
    assert_eq!(
        rows.last().expect("rows").0,
        best_step_in_json + 4,
        "{rows:?}"
    );
    // The best so far when the run stopped is the lowest of the rows written.
    assert_eq!(best_step_in_json, best_step, "{summary} {rows:?}");
    assert!(
        (summary["eval_loss_after"].as_f64().expect("after") - rows.last().expect("rows").1).abs()
            < 1e-5,
        "{summary} {rows:?}"
    );
    let adapter = run.out.path().join("lora_adapters.safetensors");
    assert!((run.eval_loss(&adapter) - best_loss).abs() < 1e-3);
    assert_eq!(
        read_json(&run.out.path().join("training_state.json"))["step"],
        summary["steps"]
    );
}

/// A resume continues from the adapter that was kept, with its optimizer
/// state; `--save-every` writes the last-step checkpoint next to it.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_after_keep_best_continues_from_the_kept_step() {
    let run = KeepBestRun::new("keep-best-resume");
    let first = summary_of(&run.train(
        24,
        &["--keep-best", "--eval-every", "2", "--save-every", "6"],
    ));
    let best_step = first["best_step"].as_u64().expect("best_step");
    let dir = run.out.path();
    for name in [
        "lora_adapters.last.safetensors",
        "lora_adapters.last.safetensors.state.json",
    ] {
        assert!(dir.join(name).is_file(), "{name} is missing");
    }
    let last = read_json(&dir.join("lora_adapters.last.safetensors.state.json"));
    assert_eq!(last["training_state"]["step"], 18, "{last}");

    let adapter = dir.join("lora_adapters.safetensors");
    let second = run.train(30, &["--resume", s(&adapter)]);
    let resumed = summary_of(&second);
    assert!(
        text(&second.stderr).contains(&format!("continuing at step {best_step}")),
        "stderr: {}",
        text(&second.stderr)
    );
    assert!(
        (resumed["eval_loss_before"].as_f64().expect("before")
            - first["best_eval_loss"].as_f64().expect("best"))
        .abs()
            < 1e-3,
        "{resumed} {first}"
    );
    assert_eq!(resumed["steps"], 30);
    assert!(resumed.get("best_step").is_none(), "{resumed}");
}

/// The evaluations a resumed run added to metrics.jsonl: the rows after its
/// own row for the step it resumed at.
fn rows_after_the_resume(out: &Path, resumed_at: u64) -> Vec<(u64, f64)> {
    let rows = eval_rows(out);
    let at = rows
        .iter()
        .rposition(|&(step, _)| step == resumed_at)
        .expect("the row before the resumed training");
    rows[at + 1..].to_vec()
}

/// Trains 40 steps with a second checkpoint at step 30 and returns the run,
/// the adapter bytes of the first run and the `.last` file.
fn keep_best_run_with_a_last_checkpoint(tag: &str) -> (KeepBestRun, Vec<u8>, std::path::PathBuf) {
    let run = KeepBestRun::new(tag);
    let first = summary_of(&run.train(
        40,
        &["--keep-best", "--eval-every", "2", "--save-every", "30"],
    ));
    let state = read_json(
        &run.out
            .path()
            .join("lora_adapters.last.safetensors.state.json"),
    );
    assert_eq!(
        first["best_step"], state["keep_best"]["best_step"],
        "the best step must come before step 30 for this test: {first} {state}"
    );
    let dir = run.out.path();
    let kept = std::fs::read(dir.join("lora_adapters.safetensors")).expect("adapter");
    let last = dir.join("lora_adapters.last.safetensors");
    assert_eq!(
        read_json(&dir.join("lora_adapters.last.safetensors.state.json"))["training_state"]["step"],
        30
    );
    (run, kept, last)
}

/// A run stopped after its best step and resumed from the `.last` file keeps
/// the best of the whole run: the evaluations after the resume are worse, so
/// the adapter file does not change and `best_step` and `best_eval_loss`
/// still name the step of the first part.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_from_the_last_checkpoint_keeps_the_best_of_the_whole_run() {
    let (run, kept, last) = keep_best_run_with_a_last_checkpoint("keep-best-whole");
    let dir = run.out.path();
    let state = read_json(&dir.join("lora_adapters.last.safetensors.state.json"));
    let stored = state["keep_best"].clone();
    let stored_step = stored["best_step"].as_u64().expect("stored best_step");
    let stored_loss = stored["best_eval_loss"].as_f64().expect("stored loss");
    assert!(stored_step < 30, "{stored}");

    let second = run.train(
        46,
        &["--keep-best", "--eval-every", "2", "--resume", s(&last)],
    );
    let resumed = summary_of(&second);
    let after = rows_after_the_resume(dir, 30);
    assert!(
        after.iter().all(|&(_, loss)| loss > stored_loss),
        "the evaluations after the resume must all be worse than the stored best {stored_loss} for this test: {after:?}"
    );
    assert_eq!(resumed["best_step"], stored_step, "{resumed}");
    assert!(
        (resumed["best_eval_loss"].as_f64().expect("best") - stored_loss).abs() < 1e-6,
        "{resumed} {stored}"
    );
    assert_eq!(
        std::fs::read(dir.join("lora_adapters.safetensors")).expect("adapter"),
        kept,
        "the adapter of the best step was overwritten by a worse step"
    );
    assert!(
        text(&second.stderr).contains(&format!("best so far: step {stored_step}")),
        "stderr: {}",
        text(&second.stderr)
    );
}

/// The `(step, eval loss)` that the adapter file at `path` carries in its
/// safetensors metadata, when it carries them.
fn kept_values(path: &Path) -> Option<(u64, f64)> {
    let bytes = std::fs::read(path).expect("adapter");
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("length")) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).expect("header");
    let meta = &header["__metadata__"];
    Some((
        meta["keep_best_step"].as_str()?.parse().ok()?,
        meta["keep_best_eval_loss"].as_str()?.parse().ok()?,
    ))
}

/// Rewrites the adapter file at `path` without the kept step and loss, as a build without
/// `--keep-best` wrote it.
// The tensors stay as they are.
fn strip_kept_values(path: &Path) {
    let bytes = std::fs::read(path).expect("adapter");
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("length")) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).expect("header");
    let meta = header["__metadata__"].as_object_mut().expect("metadata");
    assert!(meta.remove("keep_best_step").is_some(), "no kept step");
    assert!(meta.remove("keep_best_eval_loss").is_some(), "no kept loss");
    let mut text = header.to_string();
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(&bytes[8 + n..]);
    std::fs::write(path, out).expect("write adapter");
}

/// The adapter of the best step carries that step and its held-out loss in
/// its own file, next to the settings it always had.
#[test]
#[ignore = "needs a GPU"]
fn the_kept_adapter_carries_its_step_and_loss_in_its_file() {
    let (run, _, _) = keep_best_run_with_a_last_checkpoint("keep-best-meta");
    let dir = run.out.path();
    let state = read_json(&dir.join("lora_adapters.safetensors.state.json"));
    let (step, loss) = kept_values(&dir.join("lora_adapters.safetensors"))
        .expect("the adapter carries keep_best_step and keep_best_eval_loss");
    assert_eq!(state["keep_best"]["best_step"], step, "{state}");
    let stored = state["keep_best"]["best_eval_loss"].as_f64().expect("loss");
    assert!((loss - stored).abs() < 1e-6, "{loss} vs {stored}");
    // The last checkpoint is not the best step and carries no such values.
    assert_eq!(
        kept_values(&dir.join("lora_adapters.last.safetensors")),
        None
    );
}

/// The best step falls on a `--save-every` step: the state file of that save
/// carries the record of its own step, and a resume from it keeps the adapter
/// when every later evaluation is worse.
#[test]
#[ignore = "needs a GPU"]
fn a_best_on_a_save_step_is_in_the_last_checkpoint_and_survives_a_resume() {
    let probe = KeepBestRun::new("keep-best-save-probe");
    let first = summary_of(&probe.train(24, &["--keep-best", "--eval-every", "2"]));
    let best_step = first["best_step"].as_u64().expect("best_step");
    assert!(
        (4..24).contains(&best_step),
        "the best step must be a step to save at: {first}"
    );

    // Same run, saving at the best step; patience 1 ends it two steps after
    // the best, so the only save is the one at the best step.
    let run = KeepBestRun::new("keep-best-save-step");
    let save_every = best_step.to_string();
    let second = summary_of(&run.train(
        24,
        &[
            "--keep-best",
            "--eval-every",
            "2",
            "--save-every",
            &save_every,
            "--patience",
            "1",
        ],
    ));
    assert_eq!(second["best_step"], best_step, "{second} {first}");
    let dir = run.out.path();
    let last = dir.join("lora_adapters.last.safetensors");
    let state = read_json(&dir.join("lora_adapters.last.safetensors.state.json"));
    assert_eq!(state["training_state"]["step"], best_step, "{state}");
    assert_eq!(
        state["keep_best"]["best_step"], best_step,
        "the state file of step {best_step} must carry the best of step {best_step}: {state}"
    );
    let kept = std::fs::read(dir.join("lora_adapters.safetensors")).expect("adapter");

    let third = run.train(
        30,
        &["--keep-best", "--eval-every", "2", "--resume", s(&last)],
    );
    let resumed = summary_of(&third);
    let stored_loss = second["best_eval_loss"].as_f64().expect("loss");
    let after = rows_after_the_resume(dir, best_step);
    assert!(
        after.iter().all(|&(_, loss)| loss > stored_loss),
        "every evaluation after the resume must be worse than {stored_loss}: {after:?}"
    );
    assert_eq!(resumed["best_step"], best_step, "{resumed}");
    assert_eq!(
        std::fs::read(dir.join("lora_adapters.safetensors")).expect("adapter"),
        kept,
        "a worse step replaced the kept adapter"
    );
}

/// The state record names an older best than the adapter holds, as after a
/// crash between the adapter write and the state write: the adapter file is
/// the truth, so a worse step does not replace it.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_takes_the_best_from_the_adapter_when_the_state_record_is_older() {
    let (run, kept, last) = keep_best_run_with_a_last_checkpoint("keep-best-older-record");
    let dir = run.out.path();
    let (step, loss) = kept_values(&dir.join("lora_adapters.safetensors")).expect("kept values");
    let state_path = dir.join("lora_adapters.last.safetensors.state.json");
    let mut state = read_json(&state_path);
    state["keep_best"] = serde_json::json!({
        "best_step": 2, "best_eval_loss": 9.0, "evals_since_best": 0
    });
    std::fs::write(&state_path, state.to_string()).expect("write state");

    let second = run.train(
        34,
        &["--keep-best", "--eval-every", "2", "--resume", s(&last)],
    );
    let resumed = summary_of(&second);
    let stderr = text(&second.stderr);
    assert!(
        stderr.contains(&format!("holds the best step {step}")),
        "stderr: {stderr}"
    );
    assert_eq!(resumed["best_step"], step, "{resumed}");
    assert!((resumed["best_eval_loss"].as_f64().expect("loss") - loss).abs() < 1e-6);
    assert_eq!(
        std::fs::read(dir.join("lora_adapters.safetensors")).expect("adapter"),
        kept,
        "the adapter was overwritten by a step that is worse than the one it holds"
    );
}

/// A state file without the record (a crash before the first state write, or
/// an older build) takes the best from the adapter file.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_from_a_state_file_without_a_record_takes_the_best_from_the_adapter() {
    let (run, kept, last) = keep_best_run_with_a_last_checkpoint("keep-best-old-state");
    let dir = run.out.path();
    let (step, _) = kept_values(&dir.join("lora_adapters.safetensors")).expect("kept values");
    let state_path = dir.join("lora_adapters.last.safetensors.state.json");
    let mut state = read_json(&state_path);
    state
        .as_object_mut()
        .expect("object")
        .remove("keep_best")
        .expect("the record");
    std::fs::write(&state_path, state.to_string()).expect("write state");

    let second = run.train(
        34,
        &["--keep-best", "--eval-every", "2", "--resume", s(&last)],
    );
    let resumed = summary_of(&second);
    let stderr = text(&second.stderr);
    assert!(
        stderr.contains(&format!("holds the best step {step}")),
        "stderr: {stderr}"
    );
    assert_eq!(resumed["best_step"], step, "{resumed}");
    assert_eq!(
        std::fs::read(dir.join("lora_adapters.safetensors")).expect("adapter"),
        kept
    );
}

/// An adapter without the kept values (written without `--keep-best`, or by
/// an older build) starts the tracker empty and says so; then the first
/// evaluation counts as the best.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_with_an_adapter_without_the_kept_values_starts_the_best_empty() {
    let (run, _, last) = keep_best_run_with_a_last_checkpoint("keep-best-no-values");
    let dir = run.out.path();
    strip_kept_values(&dir.join("lora_adapters.safetensors"));

    let second = run.train(
        34,
        &["--keep-best", "--eval-every", "2", "--resume", s(&last)],
    );
    let resumed = summary_of(&second);
    let stderr = text(&second.stderr);
    assert!(stderr.contains("holds no kept step"), "stderr: {stderr}");
    let after = rows_after_the_resume(dir, 30);
    // The first of equal losses wins, as in the tracker.
    let best_step = after
        .iter()
        .fold((0, f64::INFINITY), |best, &(step, loss)| {
            if loss < best.1 {
                (step, loss)
            } else {
                best
            }
        })
        .0;
    assert_eq!(resumed["best_step"], best_step, "{resumed} {after:?}");
}

/// Runs `eval`, `generate`, `chat` and `merge` with `adapter` on the model
/// of `run`, and checks that every one succeeds.
fn adapter_loads_everywhere(run: &KeepBestRun, adapter: &Path) {
    run.eval_loss(adapter);
    let model = s(run.model.path());
    let generate = ferrotensor(&[
        "generate",
        "--model",
        model,
        "--lora",
        s(adapter),
        "--prompt",
        "w5 w6 w7",
        "--raw",
        "--max-new-tokens",
        "4",
        "--seed",
        "1",
    ]);
    assert_success(&generate);
    let reply = chat(run.model.path(), &["--lora", s(adapter)], "w5 w6\n/exit\n");
    assert_success(&reply);
    let merged = run.out.path().join(format!(
        "merged-{}",
        adapter.file_stem().and_then(|n| n.to_str()).unwrap_or("a")
    ));
    let merge = ferrotensor(&[
        "merge",
        "--model",
        model,
        "--lora",
        s(adapter),
        "--out",
        s(&merged),
    ]);
    assert_success(&merge);
}

/// An adapter with the kept values loads in every command, and so does one
/// without them, which is what a build without `--keep-best` writes.
#[test]
#[ignore = "needs a GPU"]
fn adapters_with_and_without_the_kept_values_load_in_every_command() {
    let run = KeepBestRun::with_model("keep-best-loads", chatml_model_dir("keep-best-loads-m"));
    summary_of(&run.train(12, &["--keep-best", "--eval-every", "2"]));
    let adapter = run.out.path().join("lora_adapters.safetensors");
    assert!(kept_values(&adapter).is_some(), "the new metadata is there");
    adapter_loads_everywhere(&run, &adapter);

    let old = run.out.path().join("old.safetensors");
    std::fs::copy(&adapter, &old).expect("copy");
    strip_kept_values(&old);
    assert_eq!(kept_values(&old), None);
    adapter_loads_everywhere(&run, &old);
}

/// Without the flags the JSON, the files and the metrics are what they were.
#[test]
#[ignore = "needs a GPU"]
fn without_keep_best_the_json_and_the_files_do_not_change() {
    let run = KeepBestRun::new("no-keep-best");
    let summary = summary_of(&run.train(6, &["--eval-every", "2"]));
    let mut keys: Vec<&str> = summary
        .as_object()
        .expect("object")
        .keys()
        .map(String::as_str)
        // Present on a GPU with cooperative matrices, whatever the flags.
        .filter(|key| *key != "loss_scaler")
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "adapter",
            "eval_loss_after",
            "eval_loss_before",
            "final_loss",
            "first_loss",
            "measured_peak_mib",
            "out_dir",
            "seconds",
            "steps"
        ]
    );
    assert_eq!(summary["steps"], 6);
    for name in RUN_FILES {
        assert!(run.out.path().join(name).is_file(), "{name} is missing");
    }
    assert!(!run
        .out
        .path()
        .join("lora_adapters.last.safetensors")
        .exists());
    // The adapter is the one of the last step: its loss is the last row's.
    let rows = eval_rows(run.out.path());
    let adapter = run.out.path().join("lora_adapters.safetensors");
    assert!((run.eval_loss(&adapter) - rows.last().expect("rows").1).abs() < 1e-3);
    // Held-out rows: before, steps 2 and 4, and after step 6.
    assert_eq!(
        rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        [0, 2, 4, 6],
        "{rows:?}"
    );
}

/// `finetune` takes the same flags and prints the same three keys.
#[test]
#[ignore = "needs a GPU"]
fn finetune_keeps_the_best_adapter_and_reports_it() {
    let run = KeepBestRun::new("finetune-keep-best");
    let train_file = run.out.path().join("train.bin");
    let mut args = vec![
        "finetune",
        "--model",
        s(run.model.path()),
        "--data",
        s(&train_file),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--out",
        s(run.out.path()),
        "--log-every",
        "1",
        "--lora-rank",
        "4",
        "--memory-mib",
        "100000",
        "--eval-data",
        s(&run.eval),
        "--eval-every",
        "2",
        "--keep-best",
        "--patience",
        "3",
        "--max-steps",
        "30",
        "--json",
    ];
    args.extend_from_slice(&OVERFIT);
    let out = ferrotensor(&args);
    let summary = summary_of(&out);
    let rows = eval_rows(run.out.path());
    let (best_step, best_loss) = lowest_after_a_step(&rows);
    assert_eq!(summary["best_step"], best_step, "{summary} {rows:?}");
    assert_eq!(summary["stopped_early"], true, "{summary} {rows:?}");
    assert_eq!(summary["steps"], best_step + 6, "{summary} {rows:?}");
    assert!(summary["chosen"].is_object(), "{summary}");
    let adapter = run.out.path().join("lora_adapters.safetensors");
    assert!((run.eval_loss(&adapter) - best_loss).abs() < 1e-3);
    assert!(
        text(&out.stderr).contains(&format!("kept:   step {best_step}")),
        "stderr: {}",
        text(&out.stderr)
    );
}

/// Wrong flag combinations exit with 2 before the model loads, for `train`
/// and for `finetune`, and say which flag is missing.
#[test]
fn keep_best_and_patience_flag_errors_exit_with_2() {
    let model = model_dir("keep-best-flags-model");
    let out = common::TempDir::new("keep-best-flags-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 400);
    let eval = s(&data);
    let cases: [(&[&str], &str); 5] = [
        (&["--keep-best"], "--keep-best needs --eval-data"),
        (
            &["--keep-best", "--eval-data", eval],
            "--keep-best needs --eval-every N",
        ),
        (
            &["--patience", "2"],
            "--patience works only with --keep-best",
        ),
        (
            &[
                "--keep-best",
                "--eval-data",
                eval,
                "--eval-every",
                "2",
                "--patience",
                "0",
            ],
            "--patience must be at least 1",
        ),
        (
            &["--keep-best", "--eval-data", eval, "--eval-every", "0"],
            "--keep-best needs --eval-every N",
        ),
    ];
    for command in ["train", "finetune"] {
        for (extra, message) in cases {
            let mut args = vec![
                command,
                "--model",
                s(model.path()),
                "--data",
                s(&data),
                "--task",
                "pretrain",
                "--seq-len",
                "16",
                "--out",
                s(out.path()),
                "--json",
            ];
            if command == "finetune" {
                args.extend_from_slice(&["--memory-mib", "100000"]);
            }
            args.extend_from_slice(extra);
            let run = ferrotensor(&args);
            let stdout = text(&run.stdout);
            assert_eq!(
                run.status.code(),
                Some(2),
                "{command} {extra:?}: {stdout} {}",
                text(&run.stderr)
            );
            let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
            let error = json["error"].as_str().expect("error string");
            assert!(error.contains(message), "{command} {extra:?}: {error}");
        }
    }
    assert!(
        !out.path().join("metrics.jsonl").exists(),
        "nothing trained or was created"
    );
}

/// An encoder checkpoint is turned away by `generate` with exit code 2 and the
/// encoder message, before any weight is read.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn generate_refuses_an_encoder_checkpoint() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(fixture),
        "--raw",
        "--prompt",
        "hello",
        "--json",
    ]);
    let stdout = text(&run.stdout);
    assert_eq!(run.status.code(), Some(2), "{stdout} {}", text(&run.stderr));
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
    let error = json["error"].as_str().expect("error string");
    assert!(
        error.contains("model_type xlm-roberta is an encoder"),
        "{error}"
    );
}

/// The texts of one cases file of the small encoder fixture with what Python gave for them:
/// token counts, the number of texts that were cut, and the normalised vectors.
struct EmbedCases {
    texts: Vec<String>,
    tokens: Vec<usize>,
    cut: usize,
    vectors: Vec<Vec<f32>>,
}

fn embed_cases(fixture: &Path) -> EmbedCases {
    embed_cases_from(fixture, "tokenizer_cases.json", "text_cls_normalized")
}

/// The cases of one file of the fixture and the tensor that holds their vectors.
fn embed_cases_from(fixture: &Path, cases_file: &str, tensor: &str) -> EmbedCases {
    let cases: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture.join(cases_file)).expect("cases file"),
    )
    .expect("cases json");
    let texts: Vec<String> = serde_json::from_value(cases["texts"].clone()).expect("texts");
    let ids: Vec<Vec<u32>> = serde_json::from_value(cases["ids"].clone()).expect("ids");
    let truncated: Vec<bool> = serde_json::from_value(cases["truncated"].clone()).expect("cut");
    let bytes = std::fs::read(fixture.join("reference.safetensors")).expect("reference");
    let file = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
    let view = file.tensor(tensor).expect("text vectors");
    let width = view.shape()[1];
    let values: Vec<f32> = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    EmbedCases {
        tokens: ids.iter().map(Vec::len).collect(),
        cut: truncated.iter().filter(|&&c| c).count(),
        vectors: values.chunks(width).map(<[f32]>::to_vec).collect(),
        texts,
    }
}

/// Runs `embed --json --f32-weights` with `max_length` 8 on the fixture and
/// returns the object it printed.
fn embed_json(fixture: &Path, extra: &[&str], input: &str) -> serde_json::Value {
    let mut args = vec![
        "embed",
        "--model",
        s(fixture),
        "--max-length",
        "8",
        // The weights are f16 by default; the 1e-5 comparison is in f32.
        "--f32-weights",
        "--json",
    ];
    args.extend_from_slice(extra);
    let run = ferrotensor_with_input(&args, input);
    let stdout = text(&run.stdout);
    assert_eq!(run.status.code(), Some(0), "{stdout} {}", text(&run.stderr));
    serde_json::from_str(&stdout).expect("one json object on stdout")
}

fn json_vectors(json: &serde_json::Value) -> Vec<Vec<f32>> {
    json["vectors"]
        .as_array()
        .expect("vectors")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("a vector")
                .iter()
                .map(|v| v.as_f64().expect("a float") as f32)
                .collect()
        })
        .collect()
}

fn max_abs_difference(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len(), "the number of vectors");
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| {
            assert_eq!(x.len(), y.len(), "the length of a vector");
            x.iter().zip(y).map(|(p, q)| (p - q).abs())
        })
        .fold(0.0, f32::max)
}

/// `embed` on the small XLM-RoBERTa model gives the vectors Python gave
/// for the same texts, with the token counts of the Python tokenizer, and a
/// text gets the same vector whatever batch it runs in.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn embed_matches_the_python_vectors_in_any_batch() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases(fixture);
    let input = format!("{}\n", cases.texts.join("\n"));
    let default = embed_json(fixture, &[], &input);
    assert_eq!(default["model"], s(fixture));
    assert_eq!(default["dimensions"], 32);
    assert_eq!(default["normalized"], true);
    assert_eq!(default["texts"], cases.texts.len());
    assert_eq!(default["truncated"], cases.cut);
    let tokens: Vec<usize> = serde_json::from_value(default["tokens"].clone()).expect("tokens");
    assert_eq!(tokens, cases.tokens);
    assert!(default["seconds"].as_f64().is_some());
    assert!(default["load_seconds"].as_f64().is_some());
    let vectors = json_vectors(&default);
    let against_python = max_abs_difference(&vectors, &cases.vectors);
    eprintln!("embed against Python: max abs error {against_python:e}");
    assert!(against_python <= 1e-5, "{against_python}");

    // One text per batch, and a batch size of two, which puts texts of
    // different lengths together (the lengths sort to 8 8 7 4 3).
    for batch_size in ["1", "2"] {
        let again = embed_json(fixture, &["--batch-size", batch_size], &input);
        let drift = max_abs_difference(&json_vectors(&again), &vectors);
        eprintln!("embed batch size {batch_size} against the default: max abs error {drift:e}");
        assert!(drift <= 1e-6, "batch size {batch_size}: {drift}");
        assert_eq!(again["tokens"], default["tokens"]);
    }
}

/// Texts of only whitespace and texts with whitespace at their ends, mixed
/// with plain texts, give the token counts and vectors that
/// `transformers.AutoTokenizer` and the model gave in Python. A text of only
/// whitespace is two tokens, the start and the end token, and the model runs
/// on that row.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn embed_matches_python_on_whitespace_texts() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases_from(
        fixture,
        "whitespace_cases.json",
        "whitespace_cls_normalized",
    );
    assert_eq!(cases.texts.len(), 7);
    // The cases hold what they were made to hold: " ", a tab and an ideographic
    // space are two tokens, and the plain texts are not.
    assert_eq!(cases.texts[1], " ");
    assert_eq!(cases.tokens[1], 2);
    assert_eq!(cases.tokens[4], 2);
    assert_eq!(cases.tokens[5], 2);
    assert!(cases.tokens[0] > 2 && cases.tokens[6] > 2);
    // One text per line, as written: `embed` keeps a line whole, spaces included.
    let input = format!("{}\n", cases.texts.join("\n"));
    let default = embed_json(fixture, &[], &input);
    assert_eq!(default["texts"], cases.texts.len());
    assert_eq!(default["truncated"], cases.cut);
    let tokens: Vec<usize> = serde_json::from_value(default["tokens"].clone()).expect("tokens");
    assert_eq!(tokens, cases.tokens);
    let vectors = json_vectors(&default);
    let against_python = max_abs_difference(&vectors, &cases.vectors);
    eprintln!("embed whitespace texts against Python: max abs error {against_python:e}");
    assert!(against_python <= 1e-5, "{against_python}");
    // The same rows in another batching give the same vectors.
    let again = embed_json(fixture, &["--batch-size", "2"], &input);
    let drift = max_abs_difference(&json_vectors(&again), &vectors);
    assert!(drift <= 1e-6, "batch size 2: {drift}");
    assert_eq!(again["tokens"], default["tokens"]);
}

/// A `.jsonl` file as `--input` and `--no-normalize`: the raw first-token
/// states, scaled to unit length by hand, are the Python vectors.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn embed_reads_jsonl_and_writes_raw_vectors() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases(fixture);
    let dir = common::TempDir::new("embed-jsonl");
    let file = dir.path().join("texts.jsonl");
    let lines: Vec<String> = cases
        .texts
        .iter()
        .enumerate()
        .map(|(i, t)| serde_json::json!({ "id": i, "text": t }).to_string())
        .collect();
    std::fs::write(&file, lines.join("\n")).expect("write the jsonl file");
    let json = embed_json(
        fixture,
        &["--input", s(&file), "--no-normalize", "--batch-size", "3"],
        "",
    );
    assert_eq!(json["normalized"], false);
    let raw = json_vectors(&json);
    let scaled: Vec<Vec<f32>> = raw
        .iter()
        .map(|v| {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(norm > 1.0 + 1e-3 || norm < 1.0 - 1e-3, "the vector is raw");
            v.iter().map(|x| x / norm).collect()
        })
        .collect();
    let error = max_abs_difference(&scaled, &cases.vectors);
    eprintln!("embed --no-normalize, scaled by hand, against Python: max abs error {error:e}");
    assert!(error <= 1e-5, "{error}");
}

/// What the fixture model cannot run, `embed` turns away with exit code 2.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn embed_refuses_what_an_encoder_cannot_run() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    // The fixture has 4 attention heads, so the largest batch is 1024.
    for (extra, message) in [
        (
            &["--batch-size", "2000"][..],
            "--batch-size 2000 is above 1024",
        ),
        (&["--max-length", "100"], "but the model takes at most"),
        (&["--q4-weights"], "not supported for encoders"),
        (&["--q8-weights"], "not supported for encoders"),
    ] {
        let mut args = vec!["embed", "--model", s(fixture), "--json"];
        args.extend_from_slice(extra);
        let run = ferrotensor_with_input(&args, "hello world\n");
        let stdout = text(&run.stdout);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{extra:?}: {stdout} {}",
            text(&run.stderr)
        );
        let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
        let error = json["error"].as_str().expect("error string");
        assert!(error.contains(message), "{extra:?}: {error}");
    }
}

/// A bad flag or input line, and a model that is not an encoder, are turned
/// away with exit code 2 before a GPU is opened.
#[test]
fn embed_turns_away_bad_requests_with_exit_2() {
    let model = model_dir("embed-refuse");
    let dir = common::TempDir::new("embed-refuse-files");
    let bad_jsonl = dir.path().join("bad.jsonl");
    std::fs::write(&bad_jsonl, "{\"text\": \"fine\"}\n{\"id\": 1}\n").expect("write");
    let csv = dir.path().join("texts.csv");
    std::fs::write(&csv, "a\n").expect("write");
    let cases: Vec<(Vec<&str>, &str, &str)> = vec![
        (
            vec!["--batch-size", "0"],
            "x\n",
            "--batch-size must be at least 1",
        ),
        (
            vec!["--max-length", "2"],
            "x\n",
            "--max-length 2 is below 3",
        ),
        (vec![], "a\n\nb\n", "stdin: line 2 holds an empty text"),
        (
            vec!["--input", s(&csv)],
            "",
            "must be a .txt or a .jsonl file",
        ),
        (
            vec!["--input", s(&bad_jsonl)],
            "",
            "line 2 has no string \"text\"",
        ),
        (vec![], "a text\n", "is not an encoder"),
    ];
    for (extra, input, message) in cases {
        let mut args = vec!["embed", "--model", s(model.path()), "--json"];
        args.extend_from_slice(&extra);
        let run = ferrotensor_with_input(&args, input);
        let stdout = text(&run.stdout);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{extra:?}: {stdout} {}",
            text(&run.stderr)
        );
        let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
        let error = json["error"].as_str().expect("error string");
        assert!(error.contains(message), "{extra:?}: {error}");
    }
}

/// `embed --stdio` loads the small XLM-RoBERTa model once and answers one
/// request per line: the vectors are the Python vectors, the ids come back as
/// sent, and a line that is not JSON gets an error line and no more.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn embed_stdio_matches_the_python_vectors_and_survives_a_bad_line() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases(fixture);
    let first = serde_json::json!({"id": "a", "texts": cases.texts}).to_string();
    let last = serde_json::json!({"id": 7, "texts": cases.texts}).to_string();
    let input = format!("{first}\nnot json\n{last}\n");
    let run = ferrotensor_with_input(
        &[
            "embed",
            "--model",
            s(fixture),
            "--stdio",
            "--max-length",
            "8",
            "--f32-weights",
        ],
        &input,
    );
    let stdout = text(&run.stdout);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(0), "{stdout} {stderr}");
    assert!(
        stderr.contains("ready: 32 dimensions, max length 8, model "),
        "{stderr}"
    );
    let lines: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("one json object per line"))
        .collect();
    assert_eq!(lines.len(), 3, "{stdout}");
    assert_eq!(lines[0]["id"], "a");
    assert_eq!(lines[2]["id"], 7);
    assert_eq!(lines[1]["id"], serde_json::Value::Null);
    assert!(lines[1]["error"].is_string(), "{}", lines[1]);
    assert!(lines[1].get("vectors").is_none());
    for line in [&lines[0], &lines[2]] {
        let tokens: Vec<usize> = serde_json::from_value(line["tokens"].clone()).expect("tokens");
        assert_eq!(tokens, cases.tokens);
        let indices: Vec<usize> =
            serde_json::from_value(line["truncated_indices"].clone()).expect("indices");
        assert_eq!(indices.len(), cases.cut);
        assert!(indices.iter().all(|&i| i < cases.texts.len()));
        assert!(line["seconds"].as_f64().is_some());
        let against_python = max_abs_difference(&json_vectors(line), &cases.vectors);
        eprintln!("embed --stdio against Python: max abs error {against_python:e}");
        assert!(against_python <= 1e-5, "{against_python}");
    }
}

/// A model that is not there is an exit-2 error, written as one line on stdout
/// like the error lines of the protocol.
#[test]
fn embed_stdio_on_a_missing_model_writes_one_error_line_and_exits_with_2() {
    let tmp = common::TempDir::new("embed-stdio-missing");
    let missing = tmp.path().join("does-not-exist");
    let run = ferrotensor_with_input(&["embed", "--model", s(&missing), "--stdio"], "");
    let stdout = text(&run.stdout);
    assert_eq!(run.status.code(), Some(2), "{stdout} {}", text(&run.stderr));
    assert_eq!(stdout.lines().count(), 1, "{stdout}");
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json");
    let error = json["error"].as_str().expect("error string");
    assert!(error.contains(s(&missing)), "{error}");

    // `--input` and `--stdio` together are a usage error, also exit 2.
    let run = ferrotensor_with_input(
        &[
            "embed",
            "--model",
            s(&missing),
            "--stdio",
            "--input",
            "x.txt",
        ],
        "",
    );
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
}

// ---------------------------------------------------------------------------
// serve: /v1/embeddings

/// Decodes standard base64, written here so that the check does not use the
/// encoder of the server. Panics on bad input, which fails the test.
fn decode_base64(text: &str) -> Vec<u8> {
    const ALPHABET: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let mut bits = 0_u32;
    let mut held = 0;
    for c in text.trim_end_matches('=').chars() {
        let value = ALPHABET.find(c).expect("a base64 character") as u32;
        bits = (bits << 6) | value;
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
            bits &= (1 << held) - 1;
        }
    }
    out
}

/// The vectors of an embeddings reply, from floats or from base64 text.
fn embedding_rows(reply: &serde_json::Value) -> Vec<Vec<f32>> {
    reply["data"]
        .as_array()
        .expect("data")
        .iter()
        .enumerate()
        .map(|(i, item)| {
            assert_eq!(item["index"], i);
            assert_eq!(item["object"], "embedding");
            match &item["embedding"] {
                serde_json::Value::String(text) => decode_base64(text)
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                serde_json::Value::Array(values) => values
                    .iter()
                    .map(|v| v.as_f64().expect("a float") as f32)
                    .collect(),
                other => panic!("an embedding is a string or an array: {other}"),
            }
        })
        .collect()
}

fn post_embeddings(server: &Server, body: &serde_json::Value) -> (u16, serde_json::Value) {
    let (status, text) = http_post(&server.addr, "/v1/embeddings", &body.to_string());
    (status, serde_json::from_str(&text).expect("a JSON reply"))
}

/// `serve` on the small XLM-RoBERTa model answers `/v1/embeddings` with the
/// Python vectors, as floats and as base64, and the base64 form is the float
/// form bit for bit.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn serve_embeds_like_the_python_reference() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases(fixture);
    let server = Server::start_with(fixture, &["--max-length", "8", "--f32-weights"]);
    let cut: Vec<usize> = {
        let all: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixture.join("tokenizer_cases.json")).expect("cases"),
        )
        .expect("cases json");
        let flags: Vec<bool> = serde_json::from_value(all["truncated"].clone()).expect("cut");
        flags
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| c.then_some(i))
            .collect()
    };

    let mut as_float = Vec::new();
    let mut as_base64 = Vec::new();
    for format in [Some("float"), Some("base64"), None] {
        let mut body = serde_json::json!({"model": "any", "input": cases.texts});
        if let Some(format) = format {
            body["encoding_format"] = format.into();
        }
        let (status, reply) = post_embeddings(&server, &body);
        assert_eq!(status, 200, "{format:?}: {reply}");
        assert_eq!(reply["object"], "list");
        let tokens: usize = cases.tokens.iter().sum();
        assert_eq!(reply["usage"]["prompt_tokens"], tokens);
        assert_eq!(reply["usage"]["total_tokens"], tokens);
        let indices: Vec<usize> =
            serde_json::from_value(reply["truncated_indices"].clone()).expect("indices");
        assert_eq!(indices, cut, "{format:?}");
        let rows = embedding_rows(&reply);
        let against_python = max_abs_difference(&rows, &cases.vectors);
        eprintln!("serve {format:?} against Python: max abs error {against_python:e}");
        assert!(against_python <= 1e-5, "{format:?}: {against_python}");
        match format {
            Some("base64") => as_base64 = rows,
            _ => as_float = rows,
        }
    }
    assert_eq!(as_float.len(), as_base64.len());
    for (float, encoded) in as_float.iter().zip(&as_base64) {
        let float: Vec<u32> = float.iter().map(|x| x.to_bits()).collect();
        let encoded: Vec<u32> = encoded.iter().map(|x| x.to_bits()).collect();
        assert_eq!(float, encoded, "base64 is not the float form bit for bit");
    }
}

/// The request the `openai` Python client sends for
/// `client.embeddings.create(model=..., input=[...])`: a JSON body with
/// `encoding_format` base64 added by the client, and its usual headers.
#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn serve_answers_the_request_the_openai_client_sends() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases(fixture);
    let server = Server::start_with(fixture, &["--max-length", "8", "--f32-weights"]);
    let body = serde_json::json!({
        "input": cases.texts,
        "model": "BAAI/bge-m3",
        "encoding_format": "base64",
    })
    .to_string();
    let request = format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: {}\r\nAccept-Encoding: gzip, deflate\r\nConnection: keep-alive\r\nAccept: application/json\r\nContent-Type: application/json\r\nUser-Agent: OpenAI/Python 1.0.0\r\nX-Stainless-Lang: python\r\nAuthorization: Bearer x\r\nContent-Length: {}\r\n\r\n{body}",
        server.addr,
        body.len()
    );
    let (status, text) = http(&server.addr, &request);
    assert_eq!(status, 200, "{text}");
    let reply: serde_json::Value = serde_json::from_str(&text).expect("a JSON reply");
    // What the client does: base64 to bytes, bytes to little-endian f32.
    let rows = embedding_rows(&reply);
    assert_eq!(rows.len(), cases.vectors.len());
    assert!(rows.iter().all(|row| row.len() == 32));
    let against_python = max_abs_difference(&rows, &cases.vectors);
    assert!(against_python <= 1e-5, "{against_python}");
}

#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn serve_embeds_a_single_string_and_refuses_token_ids() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases(fixture);
    let server = Server::start_with(fixture, &["--max-length", "8", "--f32-weights"]);
    let (status, reply) = post_embeddings(&server, &serde_json::json!({"input": cases.texts[0]}));
    assert_eq!(status, 200, "{reply}");
    let rows = embedding_rows(&reply);
    assert_eq!(rows.len(), 1);
    let against_python = max_abs_difference(&rows, &cases.vectors[..1]);
    assert!(against_python <= 1e-5, "{against_python}");

    let (status, reply) = post_embeddings(&server, &serde_json::json!({"input": [[0, 5, 2]]}));
    assert_eq!(status, 400, "{reply}");
    assert_eq!(reply["error"]["type"], "invalid_request_error");
    assert!(reply["error"]["message"]
        .as_str()
        .expect("a message")
        .contains("token ids"));
    // A request that fails leaves the server up.
    let (status, _) = http_get(&server.addr, "/health");
    assert_eq!(status, 200);
}

#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn serve_turns_chat_away_on_an_encoder_and_refuses_decoder_flags() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let server = Server::start_with(fixture, &["--max-length", "8"]);
    let (status, body) = http_post(
        &server.addr,
        "/v1/chat/completions",
        &chat_body(&[("user", "hi")], serde_json::json!({})),
    );
    assert_eq!(status, 400, "{body}");
    let reply: serde_json::Value = serde_json::from_str(&body).expect("a JSON reply");
    assert_eq!(reply["error"]["code"], "wrong_model_kind");
    let (status, body) = http_get(&server.addr, "/health");
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("health json"),
        serde_json::json!({"status": "ok"})
    );
    let (status, body) = http_get(&server.addr, "/v1/models");
    assert_eq!(status, 200);
    let models: serde_json::Value = serde_json::from_str(&body).expect("models json");
    let name = fixture
        .file_name()
        .and_then(|n| n.to_str())
        .expect("a name");
    assert_eq!(models["data"][0]["id"], name);

    // The decoder-only flags end the start with exit 2, before it listens.
    for extra in [
        &["--lora", "adapter.safetensors"][..],
        &["--prompt-cache", "cache"],
    ] {
        let mut args = vec!["serve", "--model", s(fixture), "--port", "0"];
        args.extend_from_slice(extra);
        let run = ferrotensor(&args);
        let stderr = text(&run.stderr);
        assert_eq!(run.status.code(), Some(2), "{extra:?}: {stderr}");
        assert!(!stderr.contains("listening on"), "{extra:?}: {stderr}");
        assert!(stderr.contains("only"), "{extra:?}: {stderr}");
    }
}

/// The flags of the encoder path are refused on a decoder, before any GPU work.
#[test]
fn serve_refuses_the_encoder_flags_on_a_decoder() {
    let model = model_dir("serve-encoder-flags");
    for extra in [&["--batch-size", "4"][..], &["--max-length", "8"]] {
        let mut args = vec!["serve", "--model", s(model.path()), "--port", "0"];
        args.extend_from_slice(extra);
        let run = ferrotensor(&args);
        let stderr = text(&run.stderr);
        assert_eq!(run.status.code(), Some(2), "{extra:?}: {stderr}");
        assert!(
            stderr.contains("are for encoder models only"),
            "{extra:?}: {stderr}"
        );
    }
}

#[test]
#[ignore = "needs a GPU and the small encoder fixture"]
fn serve_answers_a_request_of_2048_texts_in_order() {
    let Some(fixture) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_XLMR_FIXTURE is not set");
        return;
    };
    let fixture = Path::new(&fixture);
    let cases = embed_cases(fixture);
    let server = Server::start_with(fixture, &["--max-length", "8", "--f32-weights"]);
    let texts: Vec<&String> = cases.texts.iter().cycle().take(2048).collect();
    let (status, reply) = post_embeddings(&server, &serde_json::json!({"input": texts}));
    assert_eq!(status, 200, "{reply}");
    let rows = embedding_rows(&reply);
    assert_eq!(rows.len(), 2048);
    for (i, row) in rows.iter().enumerate() {
        let source = &cases.vectors[i % cases.texts.len()];
        let worst = row
            .iter()
            .zip(source)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(worst <= 1e-5, "row {i}: {worst}");
    }
    // The same text gives the same vector in any batch.
    let batch_drift = rows
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .zip(&rows[i % cases.texts.len()])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max)
        })
        .fold(0.0_f32, f32::max);
    assert!(batch_drift <= 1e-6, "{batch_drift}");
    let tokens: usize = cases.tokens.iter().cycle().take(2048).sum();
    assert_eq!(reply["usage"]["total_tokens"], tokens);
}
