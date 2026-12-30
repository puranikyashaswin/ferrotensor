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

/// Under WSL (`WSL_DISTRO_NAME` set) with no hardware GPU selected, `info`
/// says how to reach the GPU through Direct3D 12; with a hardware GPU it
/// gives no such hint.
#[test]
fn info_under_wsl_gives_the_d3d12_route_without_a_gpu() {
    let out = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(["info", "--json"])
        .env("WSL_DISTRO_NAME", "Test")
        .output()
        .expect("run the ferrotensor binary");
    let stdout = text(&out.stdout);
    let info: serde_json::Value =
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}\nstdout: {stdout}"));
    let hardware = info["adapters"]
        .as_array()
        .expect("adapters")
        .iter()
        .any(|a| a["selected"] == true && a["device_type"] != "Cpu");
    let hints = info["hints"].as_array().expect("hints");
    if hardware {
        assert!(hints.is_empty(), "{info}");
    } else {
        assert!(
            hints.iter().any(|h| h
                .as_str()
                .is_some_and(|h| h.contains("GALLIUM_DRIVER=d3d12"))),
            "{info}"
        );
    }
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

#[test]
fn export_adapter_refuses_a_non_empty_output_directory_with_2() {
    let model = model_dir("export-non-empty");
    let lora_path = model.path().join("lora_adapters.safetensors");
    let rank = 2usize;
    let a_bytes: Vec<u8> = vec![0.0f32; common::HIDDEN * rank]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let b_bytes: Vec<u8> = vec![0.0f32; rank * common::HIDDEN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut views = std::collections::HashMap::new();
    for l in 0..common::LAYERS {
        views.insert(
            format!("model.layers.{l}.self_attn.q_proj.lora_A.weight"),
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![common::HIDDEN, rank],
                &a_bytes,
            )
            .expect("lora_A"),
        );
        views.insert(
            format!("model.layers.{l}.self_attn.q_proj.lora_B.weight"),
            safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![rank, common::HIDDEN],
                &b_bytes,
            )
            .expect("lora_B"),
        );
    }
    let metadata = std::collections::HashMap::from([
        ("format".to_string(), "ferrotensor-lora".to_string()),
        ("rank".to_string(), rank.to_string()),
        ("alpha".to_string(), "8".to_string()),
        ("target_modules".to_string(), "q_proj".to_string()),
    ]);
    safetensors::tensor::serialize_to_file(views, &Some(metadata), &lora_path)
        .expect("write adapter");

    let out = model.path().join("peft");
    let first = ferrotensor(&[
        "export-adapter",
        "--lora",
        s(&lora_path),
        "--model",
        s(model.path()),
        "--output",
        s(&out),
    ]);
    assert_success(&first);
    let sentinel = out.join("adapter_config.json");
    let original = std::fs::read(&sentinel).expect("read first export");

    let second = ferrotensor(&[
        "export-adapter",
        "--lora",
        s(&lora_path),
        "--model",
        s(model.path()),
        "--output",
        s(&out),
    ]);
    let stderr = text(&second.stderr);
    assert_eq!(second.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("not empty"), "stderr: {stderr}");
    assert!(
        !stderr.contains("lora_adapters.safetensors"),
        "refusal should point to the output directory: {stderr}"
    );
    assert_eq!(
        std::fs::read(&sentinel).expect("read after refusal"),
        original,
        "existing files must stay untouched"
    );

    let file_out = model.path().join("existing-file");
    std::fs::write(&file_out, b"keep").expect("write existing file");
    let third = ferrotensor(&[
        "export-adapter",
        "--lora",
        s(&lora_path),
        "--model",
        s(model.path()),
        "--output",
        s(&file_out),
    ]);
    let third_err = text(&third.stderr);
    assert_eq!(third.status.code(), Some(2), "stderr: {third_err}");
    assert!(third_err.contains("not a directory"), "stderr: {third_err}");
    assert_eq!(std::fs::read(&file_out).expect("read file"), b"keep");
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

    // The bound changes how much of the logits is alive at once, not the loss.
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
        "--head-memory-mib",
        "1",
        "--json",
    ]);
    assert_success(&run);
    let bounded: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("eval json");
    let bounded = bounded["loss"].as_f64().expect("loss");
    assert!(
        (bounded - json_loss).abs() < 1e-4,
        "{bounded} vs {json_loss}"
    );
}

/// `eval` takes `--head-memory-mib` as the training commands do, and refuses
/// a bound of 0 before the model loads.
#[test]
fn eval_refuses_a_head_memory_bound_of_0() {
    let out = ferrotensor(&[
        "eval",
        "--model",
        "m",
        "--data",
        "d",
        "--head-memory-mib",
        "0",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let stderr = text(&out.stderr);
    assert!(stderr.contains("0 is not in 1.."), "{stderr}");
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
    assert_eq!(models[0]["estimated_peak_mib"], 5822);
    assert_eq!(models[2]["chosen"]["batch_size"], 8);
    assert_eq!(models[2]["chosen"]["seq_len"], 256);
    assert_eq!(models[2]["chosen"]["checkpoint_blocks"], true);
    assert_eq!(models[2]["estimated_peak_mib"], 6307);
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
            "--no-merge",
        ],
        cache.path(),
        out.path(),
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert_eq!(stderr.matches("model: org/name (").count(), 1, "{stderr}");
    let adapter = out.path().join("lora_adapters.safetensors");
    let next = format!(
        "next:\n  ferrotensor generate --model org/name --lora {adapter} --raw --prompt \"Hello\"\n  \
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
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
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
    assert!(
        stderr.contains("no supported chat template"),
        "stderr: {stderr}"
    );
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
        let mut child = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
            .args(["serve", "--model", s(model), "--port", "0"])
            .args([
                "--temperature",
                "0",
                "--f32-kv-cache",
                "--max-new-tokens",
                "4",
            ])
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

/// The tiny tokenizer with Mistral's `<s>` 1, `</s>` 2, `[INST]` 62 and
/// `[/INST]` 63 as added tokens and no post-processor.
fn write_tiny_mistral_tokenizer(dir: &Path) {
    common::write_tiny_tokenizer(dir);
    let path = dir.join("tokenizer.json");
    let mut json = read_json(&path);
    let mut added = Vec::new();
    for (id, token) in [(1, "<s>"), (2, "</s>"), (62, "[INST]"), (63, "[/INST]")] {
        let vocab = json["model"]["vocab"].as_object_mut().expect("vocab");
        vocab.remove(&format!("w{id}"));
        vocab.insert(token.to_string(), serde_json::json!(id));
        added.push(serde_json::json!({
            "id": id, "content": token, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true
        }));
    }
    json["added_tokens"] = serde_json::Value::Array(added);
    std::fs::write(path, json.to_string()).expect("write tokenizer");
}

#[test]
#[ignore = "needs a GPU"]
fn serve_gives_a_smollm3_model_the_reply_of_generate() {
    let model = chatml_model_dir("serve-smollm3");
    let config_path = model.path().join("config.json");
    let mut config = json_body(&std::fs::read_to_string(&config_path).expect("read config"));
    config["model_type"] = serde_json::json!("smollm3");
    // RoPE in the first layer, none in the second.
    assert_eq!(config["num_hidden_layers"], 2);
    config["no_rope_layers"] = serde_json::json!([1, 0]);
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let generated = greedy_generate(model.path(), "w5 w6", "4", &["--f32-kv-cache"]);

    let server = Server::start(model.path(), &[]);
    let body = chat_body(&[("user", "w5 w6")], serde_json::json!({}));
    let (status, reply) = http_post(&server.addr, "/v1/chat/completions", &body);
    assert_eq!(status, 200, "{reply}");
    let reply = json_body(&reply);
    assert_eq!(
        reply["choices"][0]["message"]["content"], generated["text"],
        "{reply} {generated}"
    );
    assert_eq!(
        reply["usage"]["prompt_tokens"], generated["prompt_tokens"],
        "{reply} {generated}"
    );
    assert_eq!(
        reply["usage"]["completion_tokens"], generated["new_tokens"],
        "{reply} {generated}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn serve_generate_and_chat_give_a_mistral_prompt_one_bos() {
    let model = model_dir("serve-mistral");
    write_tiny_mistral_tokenizer(model.path());
    // <s> [INST] w5 w6 [/INST]
    let generated = greedy_generate(model.path(), "w5 w6", "4", &[]);
    assert_eq!(generated["prompt_tokens"], 5, "{generated}");
    let replies = chat_replies(&chat(
        model.path(),
        &["--json", "--temperature", "0"],
        "w5 w6\n",
    ));
    assert_eq!(replies[0]["prompt_tokens"], 5, "{replies:?}");

    let server = Server::start(model.path(), &[]);
    assert!(
        server.log.contains("chat template: Mistral"),
        "{}",
        server.log
    );
    let body = chat_body(&[("user", "w5 w6")], serde_json::json!({}));
    let (status, reply) = http_post(&server.addr, "/v1/chat/completions", &body);
    assert_eq!(status, 200, "{reply}");
    let reply = json_body(&reply);
    assert_eq!(reply["usage"]["prompt_tokens"], 5, "{reply}");
}

#[test]
#[ignore = "needs a GPU"]
fn serve_gives_a_granite_model_the_reply_of_generate() {
    let model = chatml_model_dir("serve-granite");
    let config_path = model.path().join("config.json");
    let mut config = json_body(&std::fs::read_to_string(&config_path).expect("read config"));
    config["model_type"] = serde_json::json!("granite");
    config["embedding_multiplier"] = serde_json::json!(12.0);
    config["residual_multiplier"] = serde_json::json!(0.22);
    config["attention_multiplier"] = serde_json::json!(0.25);
    config["logits_scaling"] = serde_json::json!(2.0);
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let generated = greedy_generate(model.path(), "w5 w6", "4", &["--f32-kv-cache"]);

    let server = Server::start(model.path(), &[]);
    let body = chat_body(&[("user", "w5 w6")], serde_json::json!({}));
    let (status, reply) = http_post(&server.addr, "/v1/chat/completions", &body);
    assert_eq!(status, 200, "{reply}");
    let reply = json_body(&reply);
    assert_eq!(
        reply["choices"][0]["message"]["content"], generated["text"],
        "{reply} {generated}"
    );
    assert_eq!(
        reply["usage"]["prompt_tokens"], generated["prompt_tokens"],
        "{reply} {generated}"
    );
    assert_eq!(
        reply["usage"]["completion_tokens"], generated["new_tokens"],
        "{reply} {generated}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn serve_refuses_a_tokenizer_without_chatml_tokens() {
    let model = model_dir("serve-no-chatml");
    let run = ferrotensor(&["serve", "--model", s(model.path()), "--port", "0"]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(
        stderr.contains("no supported chat template"),
        "stderr: {stderr}"
    );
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

/// The line of a new best step is printed while its adapter is still being
/// written, so it must not call the adapter saved: here the write fails.
#[test]
#[ignore = "needs a GPU"]
fn a_best_step_that_cannot_be_written_is_not_called_saved() {
    let run = KeepBestRun::new("keep-best-blocked");
    // The state file is written under this name first; a directory of the name
    // makes that write fail.
    let blocked = "lora_adapters.safetensors.state.safetensors.tmp";
    std::fs::create_dir(run.out.path().join(blocked)).expect("a directory in the way");
    let failed = run.train(24, &["--keep-best", "--eval-every", "2"]);
    let stderr = text(&failed.stderr);
    assert_eq!(failed.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("best:   step 2, eval loss "), "{stderr}");
    assert!(!stderr.contains(", saved"), "{stderr}");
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

/// A window below the model's positions shortens the file and is told; one at
/// or above them, or none, does neither.
#[test]
fn export_gguf_says_that_a_sliding_window_shortens_the_file() {
    let model = packable_model("export-window");
    let path = model.path().join("config.json");
    let mut config = read_json(&path);
    config["model_type"] = "mistral".into();
    let positions = config["max_position_embeddings"]
        .as_u64()
        .expect("positions");
    for (window, handled) in [
        (serde_json::json!(positions - 1), positions - 1),
        (serde_json::json!(positions), positions),
        (serde_json::Value::Null, positions),
    ] {
        config["sliding_window"] = window;
        std::fs::write(&path, config.to_string()).expect("write config");
        let out = model
            .path()
            .join(format!("window-{}.gguf", config["sliding_window"]));
        let args = [
            "export-gguf",
            "--model",
            s(model.path()),
            "--out",
            s(&out),
            "--json",
        ];
        let run = ferrotensor(&args);
        assert_success(&run);
        let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("JSON");
        assert_eq!(report["context_length"], handled);
        let note = format!("handles {handled} tokens where the model handles {positions}");
        let stderr = text(&run.stderr);
        assert_eq!(
            stderr.contains(&note),
            handled < positions,
            "stderr: {stderr}"
        );
    }
}

/// Every kind that loads here and that llama.cpp cannot run is refused by name.
#[test]
fn export_gguf_refuses_lfm2_by_name_with_2() {
    let model = packable_model("export-lfm2");
    let path = model.path().join("config.json");
    let mut config = read_json(&path);
    config["model_type"] = "lfm2".into();
    std::fs::write(&path, config.to_string()).expect("write config");
    let out = model.path().join("lfm2.gguf");
    let run = ferrotensor(&["export-gguf", "--model", s(model.path()), "--out", s(&out)]);
    assert_eq!(run.status.code(), Some(2), "stderr: {}", text(&run.stderr));
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("has model_type lfm2: llama.cpp's lfm2 norms each query and key head"),
        "stderr: {stderr}"
    );
    assert!(!out.exists());
}

/// A window below the model's positions shortens the GGUF part of a pack and is
/// reported on stderr and in `--json`; one at or above them, or none, does neither.
#[test]
fn pack_says_that_a_sliding_window_shortens_the_gguf_part() {
    let model = packable_model("pack-window");
    let path = model.path().join("config.json");
    let mut config = read_json(&path);
    config["model_type"] = "mistral".into();
    let positions = config["max_position_embeddings"]
        .as_u64()
        .expect("positions");
    for (window, handled) in [
        (serde_json::json!(positions - 1), positions - 1),
        (serde_json::json!(positions), positions),
        (serde_json::Value::Null, positions),
    ] {
        config["sliding_window"] = window;
        std::fs::write(&path, config.to_string()).expect("write config");
        let out = model
            .path()
            .join(format!("window-{}.ft.gguf", config["sliding_window"]));
        let args = [
            "pack",
            "--model",
            s(model.path()),
            "--out",
            s(&out),
            "--json",
        ];
        let run = ferrotensor(&args);
        assert_success(&run);
        let report: serde_json::Value = serde_json::from_slice(&run.stdout).expect("JSON");
        assert_eq!(report["context_length"], handled);
        let note = format!("handles {handled} tokens where the model handles {positions}");
        let stderr = text(&run.stderr);
        assert_eq!(
            stderr.contains(&note),
            handled < positions,
            "stderr: {stderr}"
        );
    }
}

#[test]
fn pack_refuses_gpt2_and_phi3_by_name_with_2() {
    let fixture_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .join("ferrotensor-trainer/tests/fixtures/gguf");
    for kind in ["gpt2", "phi3"] {
        let dir = common::TempDir::new(&format!("pack-refuse-{kind}"));
        let out = dir.path().join(format!("{kind}.ft.gguf"));
        let model = fixture_root.join(kind);
        let run = ferrotensor(&["pack", "--model", s(&model), "--out", s(&out)]);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{kind} stderr: {}",
            text(&run.stderr)
        );
        let stderr = text(&run.stderr);
        assert!(
            stderr.contains(&format!("has model_type {kind}")),
            "{kind} stderr: {stderr}"
        );
        assert!(!out.exists());
    }
}

/// Concrete wrong-adapter regression: a Llama-3.2-3B adapter (kv_out=1024,
/// in_dim=3072) applied to a Phi-3-mini-4k base config (hidden=3072,
/// 32 Q/KV heads -> qkv_proj [9216, 3072]) must exit with code 2 in both
/// `merge` and `export-gguf --lora`, never silently land K into V rows.
#[test]
fn merge_and_export_refuse_llama3_3b_adapter_on_phi3_mini_4k_with_2() {
    use std::io::Write as _;

    let tmp = common::TempDir::new("llama3-on-phi3-refuse");
    let model = tmp.path().join("phi3");
    std::fs::create_dir_all(&model).expect("mkdir");
    let config = serde_json::json!({
        "model_type": "phi3",
        "hidden_size": 3072,
        "intermediate_size": 8192,
        "num_hidden_layers": 1,
        "num_attention_heads": 32,
        "num_key_value_heads": 32,
        "vocab_size": 32064,
        "max_position_embeddings": 4096,
        "hidden_act": "silu"
    });
    std::fs::write(model.join("config.json"), config.to_string()).expect("config");

    // Minimal valid byte-level BPE tokenizer so export would succeed if the
    // fused-projection adapter guard were removed.
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": true
        },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": {"a": 0},
            "merges": []
        }
    });
    std::fs::write(model.join("tokenizer.json"), tokenizer.to_string()).expect("tokenizer");

    // Complete sparse Phi-3-mini-4k checkpoint (embeddings, final norm, and
    // all layer-0 weights) so neither merge nor export-gguf can fail for a
    // missing tensor instead of the adapter mismatch.
    let specs: &[(&str, &[usize])] = &[
        ("model.embed_tokens.weight", &[32064, 3072]),
        ("model.norm.weight", &[3072]),
        ("model.layers.0.input_layernorm.weight", &[3072]),
        ("model.layers.0.self_attn.qkv_proj.weight", &[9216, 3072]),
        ("model.layers.0.self_attn.o_proj.weight", &[3072, 3072]),
        ("model.layers.0.post_attention_layernorm.weight", &[3072]),
        ("model.layers.0.mlp.gate_up_proj.weight", &[16384, 3072]),
        ("model.layers.0.mlp.down_proj.weight", &[3072, 8192]),
    ];
    let mut header_map = serde_json::Map::new();
    header_map.insert(
        "__metadata__".to_string(),
        serde_json::json!({"format": "pt"}),
    );
    let mut offset = 0u64;
    for &(name, shape) in specs {
        let bytes = shape.iter().product::<usize>() as u64 * 2;
        header_map.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F16",
                "shape": shape,
                "data_offsets": [offset, offset + bytes]
            }),
        );
        offset += bytes;
    }
    let mut header = serde_json::to_vec(&serde_json::Value::Object(header_map)).expect("header");
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut f = std::fs::File::create(model.join("model.safetensors")).expect("create weights");
    f.write_all(&(header.len() as u64).to_le_bytes())
        .expect("len");
    f.write_all(&header).expect("hdr");
    f.set_len(8 + header.len() as u64 + offset)
        .expect("sparse len");
    drop(f);

    let a_bytes = vec![0u8; 3072 * 2 * 4];
    let b_bytes = vec![0u8; 2 * 1024 * 4];
    let views = std::collections::HashMap::from([
        (
            "model.layers.0.self_attn.k_proj.lora_A.weight".to_string(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![3072, 2], &a_bytes)
                .expect("lora_A"),
        ),
        (
            "model.layers.0.self_attn.k_proj.lora_B.weight".to_string(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 1024], &b_bytes)
                .expect("lora_B"),
        ),
    ]);
    let metadata = std::collections::HashMap::from([
        ("format".to_string(), "ferrotensor-lora".to_string()),
        ("rank".to_string(), "2".to_string()),
        ("alpha".to_string(), "4".to_string()),
        ("target_modules".to_string(), "k_proj".to_string()),
    ]);
    let adapter = tmp.path().join("llama3_3b_k.safetensors");
    safetensors::tensor::serialize_to_file(views, &Some(metadata), &adapter).expect("adapter");

    let assert_refusal = |cmd: &str, stderr: &str| {
        for needle in [
            "model.layers.0.self_attn.k_proj.lora_A.weight",
            "[1024, 3072]",
            "model.layers.0.self_attn.qkv_proj.weight",
            "does not match",
            "config.json",
        ] {
            assert!(
                stderr.contains(needle),
                "{cmd} stderr missing {needle:?}: {stderr}"
            );
        }
    };

    let merged_out = tmp.path().join("merged");
    let run_merge = ferrotensor(&[
        "merge",
        "--model",
        s(&model),
        "--lora",
        s(&adapter),
        "--out",
        s(&merged_out),
    ]);
    let merge_stderr = text(&run_merge.stderr);
    assert_eq!(
        run_merge.status.code(),
        Some(2),
        "merge stderr: {merge_stderr}"
    );
    assert_refusal("merge", &merge_stderr);
    assert!(!merged_out.exists());

    let gguf_out = tmp.path().join("phi3.gguf");
    let run_export = ferrotensor(&[
        "export-gguf",
        "--model",
        s(&model),
        "--lora",
        s(&adapter),
        "--out",
        s(&gguf_out),
    ]);
    let export_stderr = text(&run_export.stderr);
    assert_eq!(
        run_export.status.code(),
        Some(2),
        "export-gguf stderr: {export_stderr}"
    );
    assert_refusal("export-gguf", &export_stderr);
    assert!(!gguf_out.exists());
}

#[test]
fn export_gguf_warns_when_base_has_no_chat_template() {
    let model = packable_model("export-no-template");
    let out = model.path().join("plain.gguf");
    let run = ferrotensor(&["export-gguf", "--model", s(model.path()), "--out", s(&out)]);
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("warning:") && stderr.contains("chat_template"),
        "expected missing chat_template warning on stderr, got: {stderr}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn generate_names_fallback_template_when_tokenizer_has_none() {
    let model = model_dir("generate-chatml-note");
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(model.path()),
        "--prompt",
        "w5",
        "--max-new-tokens",
        "1",
        "--temperature",
        "0",
    ]);
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("ChatML"),
        "expected stderr note naming ChatML fallback, got: {stderr}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn serve_uses_adapter_packed_inside_ferropack() {
    let model = model_dir("serve-pack-lora");
    let config_path = model.path().join("config.json");
    let mut config = read_json(&config_path);
    config["max_position_embeddings"] = 64.into();
    std::fs::write(&config_path, config.to_string()).expect("write config");

    // Byte-level BPE tokenizer (64 tokens) covering ASCII letters, space, newline, and ChatML markers.
    let mut vocab = serde_json::Map::new();
    vocab.insert("<|im_start|>".to_string(), 0.into());
    vocab.insert("<|im_end|>".to_string(), 1.into());
    vocab.insert("Ċ".to_string(), 2.into());
    vocab.insert("Ġ".to_string(), 3.into());
    for (i, ch) in ('a'..='z').enumerate() {
        vocab.insert(ch.to_string(), ((i + 4) as u64).into());
    }
    for (i, ch) in ('A'..='Z').enumerate() {
        vocab.insert(ch.to_string(), ((i + 30) as u64).into());
    }
    for i in 56..common::VOCAB {
        vocab.insert(
            format!("{}", (b'0' + (i - 56) as u8) as char),
            (i as u64).into(),
        );
    }
    let byte_level = serde_json::json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true
    });
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            {"id": 0, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": "0",
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": []
        }
    });
    std::fs::write(model.path().join("tokenizer.json"), tokenizer.to_string())
        .expect("write tokenizer");

    // Train 1 step to get exact adapter tensor names/metadata, then amplify lora_B so
    // the adapter deterministically changes greedy output from the base model.
    let train_out = common::TempDir::new("serve-pack-lora-train");
    let data = train_out.path().join("tokens.bin");
    common::write_token_bin(&data, 256);
    assert_success(&train(
        model.path(),
        &data,
        train_out.path(),
        1,
        &["--lora-alpha", "64"],
    ));
    let adapter_path = train_out.path().join("lora_adapters.safetensors");
    let raw = std::fs::read(&adapter_path).expect("read adapter");
    let parsed = safetensors::SafeTensors::deserialize(&raw).expect("parse adapter");
    let (_, header) = safetensors::SafeTensors::read_metadata(&raw).expect("read metadata");
    let meta = header.metadata().clone();
    let mut updated: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, view) in parsed.tensors() {
        let shape = view.shape().to_vec();
        let n: usize = shape.iter().product();
        let bytes: Vec<u8> = if name.contains("lora_B") || name.contains("lora_b") {
            (0..n)
                .map(|i| if i % 3 == 0 { -1.25f32 } else { 0.75f32 })
                .flat_map(f32::to_le_bytes)
                .collect()
        } else {
            (0..n)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.5f32)
                .flat_map(f32::to_le_bytes)
                .collect()
        };
        updated.push((name, shape, bytes));
    }
    let views: Vec<(&str, safetensors::tensor::TensorView<'_>)> = updated
        .iter()
        .map(|(n, sh, b)| {
            (
                n.as_str(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, sh.clone(), b)
                    .expect("view"),
            )
        })
        .collect();
    let serialized = safetensors::serialize(views, &meta).expect("serialize adapter");
    std::fs::write(&adapter_path, serialized).expect("write amplified adapter");

    let pack_path = train_out.path().join("packed.ft.gguf");
    assert_success(&ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--lora",
        s(&adapter_path),
        "--out",
        s(&pack_path),
    ]));

    let flags = ["--json", "--temperature", "0", "--f32-kv-cache"];
    let base_chat = chat(model.path(), &flags, "w5w6\n");
    assert_success(&base_chat);
    let base_reply = json_body(text(&base_chat.stdout).lines().next().expect("line"))["reply"]
        .as_str()
        .expect("base reply")
        .to_owned();

    let packed_chat = chat(&pack_path, &flags, "w5w6\n");
    assert_success(&packed_chat);
    let chat_reply = json_body(text(&packed_chat.stdout).lines().next().expect("line"))["reply"]
        .as_str()
        .expect("packed chat reply")
        .to_owned();
    assert_ne!(
        chat_reply, base_reply,
        "packed adapter must change greedy output vs base model"
    );

    let server = Server::start(&pack_path, &[]);
    let msgs = [("user", "w5w6")];
    let (status, body) = http_post(
        &server.addr,
        "/v1/chat/completions",
        &chat_body(&msgs, serde_json::json!({})),
    );
    assert_eq!(status, 200, "serve packed: {body}");
    let serve_reply = json_body(&body)["choices"][0]["message"]["content"]
        .as_str()
        .expect("serve reply")
        .to_owned();
    assert_eq!(
        serve_reply, chat_reply,
        "serve must apply the adapter inside the FerroPack file (got base={base_reply:?}, chat={chat_reply:?}, serve={serve_reply:?})"
    );
}

/// Writes a 1-layer Llama checkpoint using Ferrotensor's real byte-level
/// tokenizer (`byte_level_tokenizer_json`) plus ChatML `<|im_start|>` (259)
/// and `<|im_end|>` (260). Orthogonal unit embeddings and `lm_head` rows with
/// zero attention/MLP outputs make greedy decoding deterministically emit the
/// exact real byte token IDs of `target_text` after `\n` (token 13), or cycle
/// incomplete UTF-8 lead/continuation bytes when `loop_incomplete` is true.
fn write_utf8_chain_model(dir: &Path, target_text: &str, loop_incomplete: bool) -> Vec<u32> {
    const VOCAB: usize = 261;
    const HIDDEN: usize = 64;
    const FFN: usize = 128;
    const IM_START: u32 = 259;
    const IM_END: u32 = 260;
    const NEWLINE_ID: u32 =
        (b'\n' as u32) + ferrotensor_loader::tokenizer::BYTE_LEVEL_FIRST_BYTE_ID;

    let mut tok = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
    let vocab = tok["model"]["vocab"]
        .as_object_mut()
        .expect("byte-level vocab");
    vocab.insert("<|im_start|>".to_owned(), serde_json::json!(IM_START));
    vocab.insert("<|im_end|>".to_owned(), serde_json::json!(IM_END));
    let mut added = Vec::new();
    for (id, content) in [(IM_START, "<|im_start|>"), (IM_END, "<|im_end|>")] {
        added.push(serde_json::json!({
            "id": id,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }
    tok["added_tokens"] = serde_json::Value::Array(added);
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, tok.to_string()).expect("write byte-level chatml tokenizer");

    let tokenizer = ferrotensor_loader::Tokenizer::from_file(&tok_path).expect("load tokenizer");
    let target_ids = if loop_incomplete {
        vec![
            0xF0 + ferrotensor_loader::tokenizer::BYTE_LEVEL_FIRST_BYTE_ID,
            0x9F + ferrotensor_loader::tokenizer::BYTE_LEVEL_FIRST_BYTE_ID,
        ]
    } else {
        let ids = tokenizer
            .encode_continuation(target_text)
            .expect("encode target utf-8 text");
        assert!(
            ids.len() > target_text.chars().count(),
            "expected multi-token UTF-8 ids for {target_text:?}, got {ids:?}"
        );
        ids
    };

    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "bos_token_id": 1,
        "eos_token_id": IM_END,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");

    let mut embed = vec![0.0_f32; VOCAB * HIDDEN];
    let mut lm_head = vec![0.0_f32; VOCAB * HIDDEN];
    if loop_incomplete {
        let transitions = [
            (NEWLINE_ID, target_ids[0]),
            (target_ids[0], target_ids[1]),
            (target_ids[1], target_ids[0]),
        ];
        for (slot, (from, to)) in transitions.into_iter().enumerate() {
            embed[(from as usize) * HIDDEN + slot] = 1.0;
            lm_head[(to as usize) * HIDDEN + slot] = 10.0;
        }
    } else {
        let mut chain = Vec::with_capacity(target_ids.len() + 2);
        chain.push(NEWLINE_ID);
        chain.extend_from_slice(&target_ids);
        chain.push(IM_END);
        assert!(chain.len() <= HIDDEN, "chain exceeds hidden basis");
        for (slot, pair) in chain.windows(2).enumerate() {
            let (from, to) = (pair[0] as usize, pair[1] as usize);
            embed[from * HIDDEN + slot] = 1.0;
            lm_head[to * HIDDEN + slot] = 10.0;
        }
    }

    let kv = HIDDEN / 4 * 2;
    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight", vec![VOCAB, HIDDEN], embed),
        ("lm_head.weight", vec![VOCAB, HIDDEN], lm_head),
        (
            "model.layers.0.self_attn.q_proj.weight",
            vec![HIDDEN, HIDDEN],
            vec![0.0; HIDDEN * HIDDEN],
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            vec![kv, HIDDEN],
            vec![0.0; kv * HIDDEN],
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            vec![kv, HIDDEN],
            vec![0.0; kv * HIDDEN],
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            vec![HIDDEN, HIDDEN],
            vec![0.0; HIDDEN * HIDDEN],
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            vec![FFN, HIDDEN],
            vec![0.0; FFN * HIDDEN],
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            vec![FFN, HIDDEN],
            vec![0.0; FFN * HIDDEN],
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            vec![HIDDEN, FFN],
            vec![0.0; HIDDEN * FFN],
        ),
        (
            "model.layers.0.input_layernorm.weight",
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        ),
        ("model.norm.weight", vec![HIDDEN], vec![1.0; HIDDEN]),
    ];
    let bytes: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, sh, v)| (n, sh, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views: std::collections::HashMap<&str, safetensors::tensor::TensorView<'_>> = bytes
        .iter()
        .map(|(n, sh, b)| {
            (
                *n,
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, sh.clone(), b)
                    .expect("tensor view"),
            )
        })
        .collect();
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(dir.join("model.safetensors"), data).expect("write weights");
    target_ids
}

#[test]
#[ignore = "needs a GPU"]
fn split_utf8_characters_stream_whole_across_generate_chat_and_serve() {
    for (tag, target) in [
        ("utf8-accent", "aéb"),
        ("utf8-emoji", "a😊b"),
        ("utf8-cjk", "中文"),
    ] {
        let model = common::TempDir::new(tag);
        let ids = write_utf8_chain_model(model.path(), target, false);

        // 1. generate with KV cache (decode_ahead): plain stdout and --json
        let gen_cached_json = greedy_generate(model.path(), "hi", "16", &["--f32-kv-cache"]);
        assert_eq!(
            gen_cached_json["text"], target,
            "{tag} generate cached json"
        );
        assert_eq!(
            gen_cached_json["new_tokens"],
            ids.len(),
            "{tag} generate cached new_tokens"
        );
        let gen_cached_plain = ferrotensor(&[
            "generate",
            "--model",
            s(model.path()),
            "--prompt",
            "hi",
            "--max-new-tokens",
            "16",
            "--temperature",
            "0",
            "--f32-kv-cache",
        ]);
        assert_success(&gen_cached_plain);
        assert_eq!(
            text(&gen_cached_plain.stdout),
            format!("{target}\n"),
            "{tag} generate cached plain"
        );

        // 2. generate without KV cache (plain loop): plain stdout and --json
        let gen_nocache_json = greedy_generate(model.path(), "hi", "16", &["--no-kv-cache"]);
        assert_eq!(
            gen_nocache_json["text"], target,
            "{tag} generate no-kv-cache json"
        );
        let gen_nocache_plain = ferrotensor(&[
            "generate",
            "--model",
            s(model.path()),
            "--prompt",
            "hi",
            "--max-new-tokens",
            "16",
            "--temperature",
            "0",
            "--no-kv-cache",
        ]);
        assert_success(&gen_nocache_plain);
        assert_eq!(
            text(&gen_nocache_plain.stdout),
            format!("{target}\n"),
            "{tag} generate no-kv-cache plain"
        );

        // 3. generate --speculate ngram (decode_speculative) with prompt carrying target bytes
        let spec_prompt = format!("Repeat: {target}");
        let gen_spec = greedy_generate(
            model.path(),
            &spec_prompt,
            "16",
            &["--f32-kv-cache", "--speculate", "ngram"],
        );
        assert_eq!(gen_spec["text"], target, "{tag} generate speculate");
        assert!(
            gen_spec["draft_tokens_accepted"].as_u64().unwrap_or(0) > 0,
            "{tag} expected accepted draft tokens: {gen_spec}"
        );

        // 4. chat: plain stdout and --json across two turns
        let chat_json_out = ferrotensor_with_input(
            &[
                "chat",
                "--model",
                s(model.path()),
                "--max-new-tokens",
                "16",
                "--temperature",
                "0",
                "--f32-kv-cache",
                "--json",
            ],
            "hi\nagain\n",
        );
        let replies = chat_replies(&chat_json_out);
        assert_eq!(replies.len(), 2, "{tag} chat json turns");
        for (i, r) in replies.iter().enumerate() {
            assert_eq!(r["reply"], target, "{tag} chat json turn {i}");
        }
        let chat_plain_out = ferrotensor_with_input(
            &[
                "chat",
                "--model",
                s(model.path()),
                "--max-new-tokens",
                "16",
                "--temperature",
                "0",
                "--f32-kv-cache",
                "--plain",
            ],
            "hi\n",
        );
        assert_success(&chat_plain_out);
        assert_eq!(
            text(&chat_plain_out.stdout),
            format!("{target}\n"),
            "{tag} chat plain"
        );

        // 5. serve: without stream and with stream
        let server = Server::start(model.path(), &[]);
        let msgs = [("user", "hi")];
        let (st_plain, body_plain) = http_post(
            &server.addr,
            "/v1/chat/completions",
            &chat_body(&msgs, serde_json::json!({"max_tokens": 16})),
        );
        assert_eq!(st_plain, 200, "{tag} serve plain: {body_plain}");
        let resp_plain = json_body(&body_plain);
        assert_eq!(
            resp_plain["choices"][0]["message"]["content"], target,
            "{tag} serve non-stream content"
        );
        assert_eq!(resp_plain["choices"][0]["finish_reason"], "stop");

        let (st_stream, body_stream) = http_post(
            &server.addr,
            "/v1/chat/completions",
            &chat_body(&msgs, serde_json::json!({"max_tokens": 16, "stream": true})),
        );
        assert_eq!(st_stream, 200, "{tag} serve stream: {body_stream}");
        for ev in stream_events(&body_stream) {
            if let Some(piece) = ev["choices"][0]["delta"]["content"].as_str() {
                assert!(
                    !piece.contains('\u{FFFD}'),
                    "{tag} leaked replacement char in SSE chunk: {piece:?}"
                );
            }
        }
        let (streamed, reason) = stream_text_and_reason(&body_stream);
        assert_eq!(streamed, target, "{tag} serve stream content");
        assert_eq!(reason, "stop");

        // 6. Reply ending mid-character (only for the 4-byte emoji case):
        // 'a' + first 2 bytes of '😊' -> single U+FFFD at the very end, once.
        if target == "a😊b" {
            let cut_gen = greedy_generate(model.path(), "hi", "3", &["--f32-kv-cache"]);
            assert_eq!(cut_gen["text"], "a\u{FFFD}", "generate cut mid-emoji");
            let cut_nocache = greedy_generate(model.path(), "hi", "3", &["--no-kv-cache"]);
            assert_eq!(
                cut_nocache["text"], "a\u{FFFD}",
                "generate no-kv-cache cut mid-emoji"
            );
            let (st_cut, body_cut) = http_post(
                &server.addr,
                "/v1/chat/completions",
                &chat_body(&msgs, serde_json::json!({"max_tokens": 3})),
            );
            assert_eq!(st_cut, 200, "{body_cut}");
            assert_eq!(
                json_body(&body_cut)["choices"][0]["message"]["content"],
                "a\u{FFFD}"
            );
            let (st_cut_s, body_cut_s) = http_post(
                &server.addr,
                "/v1/chat/completions",
                &chat_body(&msgs, serde_json::json!({"max_tokens": 3, "stream": true})),
            );
            assert_eq!(st_cut_s, 200, "{body_cut_s}");
            let (cut_streamed, cut_reason) = stream_text_and_reason(&body_cut_s);
            assert_eq!(cut_streamed, "a\u{FFFD}");
            assert_eq!(cut_reason, "length");
        }
    }

    // 7. Stop word right after an emoji in serve (streamed and non-streamed).
    let stop_model = common::TempDir::new("utf8-stop-after-emoji");
    let _ = write_utf8_chain_model(stop_model.path(), "a😊END!", false);
    let stop_server = Server::start(stop_model.path(), &[]);
    let msgs = [("user", "hi")];
    for stream in [false, true] {
        let (st, body) = http_post(
            &stop_server.addr,
            "/v1/chat/completions",
            &chat_body(
                &msgs,
                serde_json::json!({
                    "max_tokens": 16,
                    "stop": ["END"],
                    "stream": stream,
                    "stream_options": {"include_usage": true}
                }),
            ),
        );
        assert_eq!(st, 200, "stop stream={stream}: {body}");
        if stream {
            let (out, reason) = stream_text_and_reason(&body);
            assert_eq!(out, "a😊", "stop stream=true content");
            assert_eq!(reason, "stop");
        } else {
            let resp = json_body(&body);
            assert_eq!(resp["choices"][0]["message"]["content"], "a😊");
            assert_eq!(resp["choices"][0]["finish_reason"], "stop");
            assert_eq!(resp["usage"]["completion_tokens"], 8, "stopped before '!'");
        }
    }

    // 8. Reply consisting solely of incomplete UTF-8 bytes still hits timeout / length
    // in both buffered and streamed modes and ends with a single replacement character once.
    let loop_model = common::TempDir::new("utf8-incomplete-loop");
    let _ = write_utf8_chain_model(loop_model.path(), "", true);
    let loop_server = Server::start(loop_model.path(), &["--request-timeout", "1"]);
    for stream in [false, true] {
        let (st, body) = http_post(
            &loop_server.addr,
            "/v1/chat/completions",
            &chat_body(
                &msgs,
                serde_json::json!({"max_tokens": 128, "stream": stream}),
            ),
        );
        assert_eq!(st, 200, "incomplete loop stream={stream}: {body}");
        if stream {
            let (out, reason) = stream_text_and_reason(&body);
            assert_eq!(out, "\u{FFFD}");
            assert_eq!(reason, "length");
        } else {
            let resp = json_body(&body);
            assert_eq!(resp["choices"][0]["message"]["content"], "\u{FFFD}");
            assert_eq!(resp["choices"][0]["finish_reason"], "length");
        }
    }
}

#[cfg(target_os = "linux")]
fn ferrotensor_to_full_disk(args: &[&str], stdin_text: Option<&str>) -> Output {
    let full = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .expect("open /dev/full");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
    cmd.args(args)
        .stdout(Stdio::from(full))
        .stderr(Stdio::piped());
    if stdin_text.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd.spawn().expect("run the ferrotensor binary");
    if let Some(input) = stdin_text {
        child
            .stdin
            .take()
            .expect("piped stdin")
            .write_all(input.as_bytes())
            .expect("write stdin");
    }
    child
        .wait_with_output()
        .expect("wait for the ferrotensor binary")
}

#[cfg(target_os = "linux")]
#[test]
fn json_output_to_full_disk_exits_with_1_without_panicking() {
    let model = model_dir("plan-full-disk");
    let out = ferrotensor_to_full_disk(
        &[
            "plan",
            "--model",
            s(model.path()),
            "--memory-mib",
            "4096",
            "--json",
        ],
        None,
    );
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
    assert!(stderr.contains("error:"), "stderr: {stderr}");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "needs a GPU"]
fn generate_and_chat_to_full_disk_exit_with_1_without_panicking() {
    let model = chatml_model_dir("generate-full-disk");
    let dir = s(model.path());
    for (args, input) in [
        (
            &[
                "generate",
                "--model",
                dir,
                "--raw",
                "--prompt",
                "w5",
                "--max-new-tokens",
                "2",
            ][..],
            None,
        ),
        (
            &[
                "generate",
                "--model",
                dir,
                "--raw",
                "--prompt",
                "w5",
                "--max-new-tokens",
                "2",
                "--json",
            ][..],
            None,
        ),
        (
            &["chat", "--model", dir, "--plain", "--max-new-tokens", "2"][..],
            Some("w5\n"),
        ),
        (
            &["chat", "--model", dir, "--json", "--max-new-tokens", "2"][..],
            Some("w5\n"),
        ),
    ] {
        let out = ferrotensor_to_full_disk(args, input);
        let stderr = text(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{args:?}: stderr: {stderr}");
        assert!(!stderr.contains("panicked"), "{args:?}: stderr: {stderr}");
        assert!(stderr.contains("error:"), "{args:?}: stderr: {stderr}");
    }
}

/// A 1-layer LFM2 model with a single convolution block and a ChatML tokenizer,
/// which cannot use a KV cache (`supports_kv_cache() == false`).
fn lfm2_conv_chatml_model_dir(tag: &str) -> common::TempDir {
    use std::collections::HashMap;
    let dir = common::TempDir::new(tag);
    let config = serde_json::json!({
        "model_type": "lfm2",
        "layer_types": ["conv"],
        "hidden_size": common::HIDDEN,
        "intermediate_size": common::FFN,
        "num_attention_heads": common::HEADS,
        "num_key_value_heads": common::KV_HEADS,
        "num_hidden_layers": 1,
        "vocab_size": common::VOCAB,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("write config");
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut seed = 101u64;
    let mut add = |name: &str, shape: Vec<usize>, scale: f32| {
        let n = shape.iter().product();
        seed += 1;
        let values = if scale == 0.0 {
            vec![1.0; n]
        } else {
            common::pseudo_random(n, seed, scale)
        };
        tensors.push((name.to_string(), shape, values));
    };
    add(
        "model.embed_tokens.weight",
        vec![common::VOCAB, common::HIDDEN],
        0.5,
    );
    add(
        "model.layers.0.operator_norm.weight",
        vec![common::HIDDEN],
        0.0,
    );
    add(
        "model.layers.0.conv.in_proj.weight",
        vec![common::HIDDEN, common::HIDDEN],
        0.2,
    );
    add(
        "model.layers.0.conv.conv.weight",
        vec![common::HIDDEN, 3],
        0.2,
    );
    add(
        "model.layers.0.conv.out_proj.weight",
        vec![common::HIDDEN, common::HIDDEN],
        0.2,
    );
    add("model.layers.0.ffn_norm.weight", vec![common::HIDDEN], 0.0);
    add(
        "model.layers.0.feed_forward.w1.weight",
        vec![common::FFN, common::HIDDEN],
        0.2,
    );
    add(
        "model.layers.0.feed_forward.w3.weight",
        vec![common::FFN, common::HIDDEN],
        0.2,
    );
    add(
        "model.layers.0.feed_forward.w2.weight",
        vec![common::HIDDEN, common::FFN],
        0.2,
    );
    add("model.norm.weight", vec![common::HIDDEN], 0.0);
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, s, v)| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = bytes
        .iter()
        .map(|(n, s, b)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                    .expect("tensor view"),
            )
        })
        .collect();
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(dir.path().join("model.safetensors"), data).expect("write weights");
    common::write_tiny_chatml_tokenizer(dir.path());
    dir
}

#[test]
fn qwen4_commands_refuse_ignored_flags_with_2() {
    let model = qwen4_model("qwen4-refused-flags");
    let pack = model.path().join("qwen4.ft.gguf");
    assert_success(&ferrotensor(&[
        "pack",
        "--model",
        s(model.path()),
        "--out",
        s(&pack),
    ]));
    let pack_str = s(&pack);

    let cases: &[(&[&str], &[&str], &str)] = &[
        (
            &["generate", "--model", pack_str, "--raw", "--prompt", "Hi"],
            &["--device", "cpu"],
            "--device cpu",
        ),
        (
            &["generate", "--model", pack_str, "--raw", "--prompt", "Hi"],
            &["--q8-weights"],
            "--q8-weights",
        ),
        (
            &["generate", "--model", pack_str, "--raw", "--prompt", "Hi"],
            &["--q4-weights"],
            "--q4-weights",
        ),
        (
            &["generate", "--model", pack_str, "--raw", "--prompt", "Hi"],
            &["--f32-kv-cache"],
            "--f32-kv-cache",
        ),
        (
            &["generate", "--model", pack_str, "--raw", "--prompt", "Hi"],
            &["--no-kv-cache"],
            "--no-kv-cache",
        ),
        (
            &["chat", "--model", pack_str, "--plain"],
            &["--device", "cpu"],
            "--device cpu",
        ),
        (
            &["chat", "--model", pack_str, "--plain"],
            &["--q8-weights"],
            "--q8-weights",
        ),
        (
            &["chat", "--model", pack_str, "--plain"],
            &["--q4-weights"],
            "--q4-weights",
        ),
        (
            &["chat", "--model", pack_str, "--plain"],
            &["--f32-kv-cache"],
            "--f32-kv-cache",
        ),
        (
            &["serve", "--model", pack_str, "--port", "0"],
            &["--device", "cpu"],
            "--device cpu",
        ),
        (
            &["serve", "--model", pack_str, "--port", "0"],
            &["--q8-weights"],
            "--q8-weights",
        ),
        (
            &["serve", "--model", pack_str, "--port", "0"],
            &["--q4-weights"],
            "--q4-weights",
        ),
        (
            &["serve", "--model", pack_str, "--port", "0"],
            &["--f32-kv-cache"],
            "--f32-kv-cache",
        ),
        (
            &["serve", "--model", pack_str, "--port", "0"],
            &["--max-context", "8192"],
            "--max-context",
        ),
        (
            &["serve", "--model", pack_str, "--port", "0"],
            &["--max-context", "4096"],
            "--max-context",
        ),
        (
            &["serve", "--model", pack_str, "--port", "0"],
            &["--max-context", "0"],
            "--max-context is not supported",
        ),
    ];

    for (base, extra, flag_name) in cases {
        let mut args = base.to_vec();
        args.extend_from_slice(extra);
        let run = ferrotensor(&args);
        let stderr = text(&run.stderr);
        assert_eq!(run.status.code(), Some(2), "{args:?}: stderr={stderr}");
        assert!(
            stderr.contains(flag_name),
            "{args:?}: expected {flag_name:?} in stderr={stderr}"
        );
    }

    let spec = ferrotensor(&[
        "generate",
        "--model",
        pack_str,
        "--raw",
        "--prompt",
        "Hi",
        "--speculate",
        "ngram",
    ]);
    let spec_err = text(&spec.stderr);
    assert!(
        spec_err.contains("--speculate ngram"),
        "expected unused --speculate ngram notice on stderr, got: {spec_err}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn chat_on_lfm2_conv_model_explains_unused_speculate_on_stderr() {
    let model = lfm2_conv_chatml_model_dir("chat-lfm2-speculate");
    let run = ferrotensor_with_input(
        &[
            "chat",
            "--model",
            s(model.path()),
            "--plain",
            "--temperature",
            "0",
            "--speculate",
            "ngram",
            "--max-new-tokens",
            "2",
            "--json",
        ],
        "w5\n/exit\n",
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("--speculate needs the KV cache; decoding without it"),
        "stderr: {stderr}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn train_lite_keeps_explicit_user_settings() {
    let model = model_dir("train-lite-explicit");
    let work = common::TempDir::new("train-lite-out");
    let data = work.path().join("tokens.bin");
    common::write_token_bin(&data, 300);

    let out1 = work.path().join("rank8");
    let run1 = ferrotensor(&[
        "train",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--out",
        s(&out1),
        "--max-steps",
        "1",
        "--grad-accum",
        "1",
        "--lite",
        "--lora-rank",
        "8",
    ]);
    assert_success(&run1);
    let bytes1 = std::fs::read(out1.join("lora_adapters.safetensors")).expect("read adapter 1");
    let (_, meta1) = safetensors::SafeTensors::read_metadata(&bytes1).expect("read metadata 1");
    let map1 = meta1.metadata().as_ref().expect("metadata map 1");
    assert_eq!(map1.get("rank").map(String::as_str), Some("8"), "{map1:?}");
    assert_eq!(
        map1.get("alpha").map(String::as_str),
        Some("16"),
        "{map1:?}"
    );

    let out2 = work.path().join("alpha32");
    let run2 = ferrotensor(&[
        "train",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--out",
        s(&out2),
        "--max-steps",
        "1",
        "--grad-accum",
        "1",
        "--lite",
        "--lora-alpha",
        "32",
    ]);
    assert_success(&run2);
    let bytes2 = std::fs::read(out2.join("lora_adapters.safetensors")).expect("read adapter 2");
    let (_, meta2) = safetensors::SafeTensors::read_metadata(&bytes2).expect("read metadata 2");
    let map2 = meta2.metadata().as_ref().expect("metadata map 2");
    assert_eq!(map2.get("rank").map(String::as_str), Some("4"), "{map2:?}");
    assert_eq!(
        map2.get("alpha").map(String::as_str),
        Some("32"),
        "{map2:?}"
    );
}

#[test]
fn qwen4_flags_report_missing_or_truncated_pack_before_family_check() {
    let dir = common::TempDir::new("qwen4-missing-pack");
    let missing = dir.path().join("none.ft.gguf");
    let truncated = dir.path().join("cut.ft.gguf");
    std::fs::write(&truncated, b"GGUF\x03\x00\x00\x00").expect("write truncated");

    for (args, expected_name) in [
        (
            vec!["chat", "--model", s(&missing), "--fast"],
            "none.ft.gguf",
        ),
        (
            vec!["chat", "--model", s(&truncated), "--fast"],
            "cut.ft.gguf",
        ),
        (
            vec![
                "generate",
                "--model",
                s(&missing),
                "--read-ahead",
                "layer",
                "--raw",
                "--prompt",
                "hi",
            ],
            "none.ft.gguf",
        ),
        (
            vec![
                "serve",
                "--model",
                s(&missing),
                "--read-ahead",
                "layer",
                "--port",
                "0",
            ],
            "none.ft.gguf",
        ),
    ] {
        let run = ferrotensor(&args);
        let stderr = text(&run.stderr);
        assert_eq!(run.status.code(), Some(2), "{args:?}: {stderr}");
        assert!(
            stderr.contains(expected_name),
            "{args:?} must name {expected_name}: {stderr}"
        );
        assert!(
            !stderr.contains("qwen4_moe models only"),
            "{args:?} must not blame model family: {stderr}"
        );
    }
}

#[test]
fn pre_quantized_checkpoint_is_refused_early_with_f16_bf16_message() {
    let dir = common::TempDir::new("pre-quant-mlx");
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 1,
        "vocab_size": 64,
        "quantization": {"group_size": 64, "bits": 4}
    });
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("config");
    let run = ferrotensor(&[
        "generate",
        "--model",
        s(dir.path()),
        "--raw",
        "--prompt",
        "hi",
    ]);
    let stderr = text(&run.stderr);
    assert_eq!(run.status.code(), Some(2), "stderr: {stderr}");
    assert!(stderr.contains("already quantized"), "stderr: {stderr}");
    assert!(stderr.contains("F16 or BF16"), "stderr: {stderr}");
}

#[test]
#[ignore = "needs a GPU"]
fn train_with_save_lora_creates_missing_parent_directory() {
    let model = model_dir("save-lora-mkdir");
    let out = common::TempDir::new("save-lora-mkdir-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 256);

    let nested_out = out.path().join("nested/out_dir");
    let save_path = out.path().join("nested/missing/dir/adapter.safetensors");
    assert!(!nested_out.exists());
    assert!(!save_path.parent().expect("parent").exists());
    let run = train(
        model.path(),
        &data,
        &nested_out,
        1,
        &["--save-lora", s(&save_path)],
    );
    assert_success(&run);
    assert!(
        std::fs::metadata(&save_path)
            .map(|m| m.len() > 0)
            .unwrap_or(false),
        "adapter must be written to newly created directory"
    );
    assert!(nested_out.join("metrics.jsonl").is_file());

    // A non-directory parent path must fail early before training starts.
    let out2 = common::TempDir::new("save-lora-bad-parent");
    let blocker = out2.path().join("not_a_dir");
    std::fs::write(&blocker, b"file").expect("write blocker");
    let bad_save = blocker.join("adapter.safetensors");
    let bad = train(
        model.path(),
        &data,
        out2.path(),
        1,
        &["--save-lora", s(&bad_save)],
    );
    assert_eq!(
        bad.status.code(),
        Some(2),
        "stdout: {}\nstderr: {}",
        text(&bad.stdout),
        text(&bad.stderr)
    );
    assert!(
        text(&bad.stderr).contains(&blocker.display().to_string()),
        "stderr should name the blocker path: {}",
        text(&bad.stderr)
    );
    assert!(
        !out2.path().join("metrics.jsonl").exists(),
        "must fail before creating metrics.jsonl or training"
    );

    // An existing directory, trailing slash, or dot target passed to --save-lora
    // must fail early before training starts or creating directories.
    let out3 = common::TempDir::new("save-lora-is-dir");
    let existing_dir = out3.path().join("dir_target");
    std::fs::create_dir_all(&existing_dir).expect("create dir target");
    let trailing_slash = format!("{}/", out3.path().join("slash_new/a.safetensors").display());
    let dot_target = format!("{}/.", out3.path().join("dot_new").display());
    for target in [
        existing_dir.display().to_string(),
        trailing_slash,
        dot_target,
    ] {
        let bad_dir = train(
            model.path(),
            &data,
            out3.path(),
            1,
            &["--save-lora", &target],
        );
        assert_eq!(
            bad_dir.status.code(),
            Some(2),
            "target={target}\nstdout: {}\nstderr: {}",
            text(&bad_dir.stdout),
            text(&bad_dir.stderr)
        );
    }
    assert!(!out3.path().join("slash_new").exists());
    assert!(!out3.path().join("dot_new").exists());
    assert!(
        !out3.path().join("metrics.jsonl").exists(),
        "must fail before creating metrics.jsonl or training"
    );

    // A failing --out must not leave a freshly created --save-lora directory behind.
    let out4 = common::TempDir::new("save-lora-bad-out");
    let bad_out = out4.path().join("out_is_file");
    std::fs::write(&bad_out, b"file").expect("write out blocker");
    let uncreated_lora = out4.path().join("should_not_exist/adapter.safetensors");
    let bad_both = train(
        model.path(),
        &data,
        &bad_out,
        1,
        &["--save-lora", s(&uncreated_lora)],
    );
    assert_eq!(
        bad_both.status.code(),
        Some(2),
        "stdout: {}\nstderr: {}",
        text(&bad_both.stdout),
        text(&bad_both.stderr)
    );
    assert!(
        !out4.path().join("should_not_exist").exists(),
        "failing --out must not leave --save-lora parent directory behind"
    );
}

#[test]
fn train_sample_prompt_refused_by_template_fails_before_training() {
    let model = model_dir("b6-sample-prompt-refused");
    std::fs::write(
        model.path().join("tokenizer_config.json"),
        serde_json::json!({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "chat_template": "{% if messages|length < 2 %}{{ raise_exception('need system and user') }}{% endif %}{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
        })
        .to_string(),
    )
    .expect("write tokenizer_config.json");
    let out = common::TempDir::new("b6-sample-prompt-out");
    let data = out.path().join("train.jsonl");
    std::fs::write(
        &data,
        "{\"system\":\"sys\",\"prompt\":\"w4\",\"response\":\"w5\"}\n",
    )
    .expect("write sft jsonl");

    let run = ferrotensor(&[
        "train",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--seq-len",
        "16",
        "--out",
        s(out.path()),
        "--max-steps",
        "1",
        "--sample-prompt",
        "w4",
        "--json",
    ]);
    let stdout = text(&run.stdout);
    let stderr = text(&run.stderr);
    assert_eq!(
        run.status.code(),
        Some(2),
        "refused --sample-prompt must exit with code 2 before training\nstdout: {stdout}\nstderr: {stderr}"
    );
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("error json on stdout");
    let error = json["error"].as_str().expect("error string");
    assert!(
        error.contains("--sample-prompt") && error.contains("need system and user"),
        "error must name --sample-prompt and template refusal: {error}"
    );
    assert!(
        !out.path().join("lora_adapters.safetensors").exists(),
        "must fail before training or saving an adapter"
    );
    assert!(
        !out.path().join("metrics.jsonl").exists(),
        "must fail before creating metrics.jsonl"
    );
}

#[test]
fn b4_lora_targets_help_mentions_lm_head_and_base_model_stop_counts() {
    for sub in ["train", "finetune"] {
        let run = ferrotensor(&[sub, "--help"]);
        assert_success(&run);
        let help = text(&run.stdout);
        let section = help
            .split("--lora-targets")
            .nth(1)
            .unwrap_or_else(|| panic!("{sub} --help missing --lora-targets:\n{help}"));
        let next_flag = section.find("\n      --").unwrap_or(section.len());
        let flag_help = &section[..next_flag];
        assert!(
            flag_help.contains("lm_head")
                && flag_help.contains("NVIDIA H100 NVL")
                && flag_help.contains("1 of 10")
                && flag_help.contains("10 of 10"),
            "{sub} --lora-targets help must state lm_head, NVIDIA H100 NVL, and both 1 of 10 and 10 of 10 counts:\n{flag_help}"
        );
    }
}
