//! Integration tests for `model_type` allowlist enforcement across CLI
//! commands without requiring a GPU or weight files.

#![allow(clippy::expect_used)]

mod common;

use std::collections::HashMap;
use std::path::Path;
use std::process::{Command, Output};

const SUPPORTED: &[&str] = &[
    "bloom",
    "falcon",
    "gpt2",
    "gpt_neo",
    "gpt_neox",
    "granite",
    "lfm2",
    "llama",
    "mistral",
    "olmo2",
    "opt",
    "phi",
    "phi3",
    "qwen2",
    "qwen3",
    "smollm3",
    "stablelm",
    "starcoder2",
];

fn ferrotensor(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(args)
        .output()
        .expect("run the ferrotensor binary")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn path_str(path: &Path) -> &str {
    path.to_str().expect("utf-8 path")
}

/// Writes only `config.json` (no safetensors or tokenizer files) into a fresh
/// temporary directory.
fn config_only_dir(tag: &str, config: &serde_json::Value) -> common::TempDir {
    let dir = common::TempDir::new(tag);
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("write config.json");
    dir
}

fn tiny_config(model_type: Option<&str>) -> serde_json::Value {
    let mut json = serde_json::json!({
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 64,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true
    });
    if let Some(kind) = model_type {
        json["model_type"] = serde_json::json!(kind);
    }
    json
}

/// Writes a minimal valid Ferrotensor LoRA adapter for `tiny_config`.
fn write_tiny_lora(path: &Path) {
    let a: Vec<u8> = vec![0.0f32; 32 * 2]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let b: Vec<u8> = vec![0.0f32; 2 * 32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let views = HashMap::from([
        (
            "model.layers.0.self_attn.q_proj.lora_A.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![32, 2], &a)
                .expect("lora_A view"),
        ),
        (
            "model.layers.0.self_attn.q_proj.lora_B.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 32], &b)
                .expect("lora_B view"),
        ),
        (
            "model.layers.1.self_attn.q_proj.lora_A.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![32, 2], &a)
                .expect("lora_A view"),
        ),
        (
            "model.layers.1.self_attn.q_proj.lora_B.weight",
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 32], &b)
                .expect("lora_B view"),
        ),
    ]);
    let metadata = HashMap::from([
        ("format".to_string(), "ferrotensor-lora".to_string()),
        ("rank".to_string(), "2".to_string()),
        ("alpha".to_string(), "4".to_string()),
        ("target_modules".to_string(), "q_proj".to_string()),
    ]);
    let bytes = safetensors::tensor::serialize(views, &Some(metadata)).expect("serialize lora");
    std::fs::write(path, bytes).expect("write lora file");
}

fn assumed_note_count(stderr: &str, assumed: &str) -> usize {
    let expected = format!("note: config.json has no model_type; assuming {assumed}");
    stderr.lines().filter(|line| *line == expected).count()
}

fn assert_refused_message(message: &str, context: &str, rejected: &str) {
    assert!(
        message.contains(rejected),
        "{context}: message does not name {rejected:?}: {message}"
    );
    for &supported in SUPPORTED {
        assert!(
            message.contains(supported),
            "{context}: message does not list {supported:?}: {message}"
        );
    }
}

fn assert_plain_refusal(args: &[&str], rejected: &str) {
    let out = ferrotensor(args);
    let stderr = text(&out.stderr);
    let stdout = text(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(2),
        "{args:?}: expected exit 2\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        !stderr.contains("panicked"),
        "{args:?}: unexpected panic\nstderr: {stderr}"
    );
    assert_refused_message(&stderr, &format!("{args:?}"), rejected);
}

fn assert_json_refusal(args: &[&str], rejected: &str) {
    let out = ferrotensor(args);
    let stdout = text(&out.stdout);
    let stderr = text(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "{args:?}: expected exit 2\nstdout: {stdout}\nstderr: {stderr}"
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&stdout).expect("json error object on stdout");
    let message = parsed["error"].as_str().expect("error string in json");
    assert_refused_message(message, &format!("{args:?}"), rejected);
}

#[test]
fn unknown_model_type_exits_with_2_before_reading_weights() {
    let dir = config_only_dir("unknown-type", &tiny_config(Some("made_up_type")));
    let ckpt = path_str(dir.path());
    let scratch = common::TempDir::new("unknown-type-out");
    let dummy_data = scratch.path().join("missing.jsonl");
    let dummy_lora = scratch.path().join("missing.safetensors");
    let out_dir = scratch.path().join("out");
    let out_gguf = scratch.path().join("out.gguf");
    let out_pack = scratch.path().join("out.ft.gguf");

    let data = path_str(&dummy_data);
    let lora = path_str(&dummy_lora);
    let out = path_str(&out_dir);
    let gguf = path_str(&out_gguf);
    let pack = path_str(&out_pack);

    // Core commands in plain mode.
    assert_plain_refusal(&["eval", "--model", ckpt, "--data", data], "made_up_type");
    assert_plain_refusal(
        &["eval", "--model", ckpt, "--data", data, "--task", "dpo"],
        "made_up_type",
    );
    assert_plain_refusal(&["plan", "--model", ckpt], "made_up_type");
    assert_plain_refusal(
        &["plan", "--model", ckpt, "--memory-mib", "8192"],
        "made_up_type",
    );
    assert_plain_refusal(
        &["generate", "--model", ckpt, "--prompt", "hi"],
        "made_up_type",
    );
    assert_plain_refusal(&["train", "--model", ckpt, "--data", data], "made_up_type");
    assert_plain_refusal(
        &[
            "train",
            "--model",
            ckpt,
            "--data",
            data,
            "--task",
            "dpo",
            "--seq-len",
            "16",
        ],
        "made_up_type",
    );
    assert_plain_refusal(
        &["finetune", "--model", ckpt, "--data", data],
        "made_up_type",
    );
    assert_plain_refusal(&["chat", "--model", ckpt], "made_up_type");
    assert_plain_refusal(&["serve", "--model", ckpt, "--port", "0"], "made_up_type");
    assert_plain_refusal(
        &["merge", "--model", ckpt, "--lora", lora, "--out", out],
        "made_up_type",
    );
    assert_plain_refusal(
        &["export-gguf", "--model", ckpt, "--out", gguf],
        "made_up_type",
    );
    assert_plain_refusal(
        &[
            "export-gguf",
            "--model",
            ckpt,
            "--lora",
            lora,
            "--out",
            gguf,
        ],
        "made_up_type",
    );
    assert_plain_refusal(
        &[
            "export-gguf",
            "--model",
            ckpt,
            "--lora",
            lora,
            "--adapter-only",
            "--out",
            gguf,
        ],
        "made_up_type",
    );
    assert_plain_refusal(&["pack", "--model", ckpt, "--out", pack], "made_up_type");
    assert_plain_refusal(
        &["pack", "--model", ckpt, "--lora", lora, "--out", pack],
        "made_up_type",
    );
    assert_plain_refusal(&["q4-report", "--model", ckpt], "made_up_type");
    assert_plain_refusal(
        &[
            "export-adapter",
            "--model",
            ckpt,
            "--lora",
            lora,
            "--output",
            out,
        ],
        "made_up_type",
    );

    // JSON error mode emits one JSON object on stdout with exit code 2.
    assert_json_refusal(
        &["eval", "--model", ckpt, "--data", data, "--json"],
        "made_up_type",
    );
    assert_json_refusal(
        &[
            "eval", "--model", ckpt, "--data", data, "--task", "dpo", "--json",
        ],
        "made_up_type",
    );
    assert_json_refusal(&["plan", "--model", ckpt, "--json"], "made_up_type");
    assert_json_refusal(
        &["plan", "--model", ckpt, "--memory-mib", "8192", "--json"],
        "made_up_type",
    );
    assert_json_refusal(
        &["generate", "--model", ckpt, "--prompt", "hi", "--json"],
        "made_up_type",
    );
    assert_json_refusal(
        &["train", "--model", ckpt, "--data", data, "--json"],
        "made_up_type",
    );
    assert_json_refusal(
        &[
            "train",
            "--model",
            ckpt,
            "--data",
            data,
            "--task",
            "dpo",
            "--seq-len",
            "16",
            "--json",
        ],
        "made_up_type",
    );
    assert_json_refusal(
        &["finetune", "--model", ckpt, "--data", data, "--json"],
        "made_up_type",
    );
    assert_json_refusal(&["chat", "--model", ckpt, "--json"], "made_up_type");
    assert_json_refusal(
        &[
            "merge", "--model", ckpt, "--lora", lora, "--out", out, "--json",
        ],
        "made_up_type",
    );
    assert_json_refusal(
        &["export-gguf", "--model", ckpt, "--out", gguf, "--json"],
        "made_up_type",
    );
    assert_json_refusal(
        &[
            "export-gguf",
            "--model",
            ckpt,
            "--lora",
            lora,
            "--out",
            gguf,
            "--json",
        ],
        "made_up_type",
    );
    assert_json_refusal(
        &["pack", "--model", ckpt, "--out", pack, "--json"],
        "made_up_type",
    );
    assert_json_refusal(
        &[
            "pack", "--model", ckpt, "--lora", lora, "--out", pack, "--json",
        ],
        "made_up_type",
    );
    assert_json_refusal(&["q4-report", "--model", ckpt, "--json"], "made_up_type");
}

#[test]
fn merge_rejects_non_string_model_type_and_accepts_minimal_config() {
    let scratch = common::TempDir::new("merge-model-type");
    let missing_lora_path = scratch.path().join("missing.safetensors");
    let out_dir_path = scratch.path().join("out");
    let missing_lora = path_str(&missing_lora_path);
    let out_dir = path_str(&out_dir_path);

    let bad_dir = config_only_dir("merge-non-string", &serde_json::json!({"model_type": 123}));
    let bad_ckpt = path_str(bad_dir.path());

    let plain = ferrotensor(&[
        "merge",
        "--model",
        bad_ckpt,
        "--lora",
        missing_lora,
        "--out",
        out_dir,
    ]);
    let plain_stderr = text(&plain.stderr);
    assert_eq!(plain.status.code(), Some(2), "stderr: {plain_stderr}");
    assert!(
        plain_stderr.contains("model_type must be a string"),
        "unexpected stderr: {plain_stderr}"
    );

    let json = ferrotensor(&[
        "merge",
        "--model",
        bad_ckpt,
        "--lora",
        missing_lora,
        "--out",
        out_dir,
        "--json",
    ]);
    let json_stdout = text(&json.stdout);
    assert_eq!(
        json.status.code(),
        Some(2),
        "stdout: {json_stdout}\nstderr: {}",
        text(&json.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&json_stdout).expect("json error object on stdout");
    let message = parsed["error"].as_str().expect("error string");
    assert!(
        message.contains("model_type must be a string"),
        "unexpected json error: {message}"
    );

    // Minimal `{}` config passes merge's lenient config check and emits one
    // fallback note before failing on the missing adapter file.
    let minimal_dir = config_only_dir("merge-minimal", &serde_json::json!({}));
    let minimal_out = ferrotensor(&[
        "merge",
        "--model",
        path_str(minimal_dir.path()),
        "--lora",
        missing_lora,
        "--out",
        out_dir,
    ]);
    let minimal_stderr = text(&minimal_out.stderr);
    assert_eq!(
        minimal_out.status.code(),
        Some(2),
        "stderr: {minimal_stderr}"
    );
    assert_eq!(
        assumed_note_count(&minimal_stderr, "llama"),
        1,
        "expected one assumed-llama note on stderr, got: {minimal_stderr:?}"
    );
    assert!(
        !minimal_stderr.contains("hidden_size"),
        "merge should not require full hyperparameters before reading the adapter: {minimal_stderr}"
    );
}

#[test]
fn omitted_model_type_emits_single_note_across_commands() {
    let llama_dir = config_only_dir("omitted-llama", &tiny_config(None));
    let llama_path = path_str(llama_dir.path());
    let scratch = common::TempDir::new("omitted-out");
    let lora_path = scratch.path().join("adapter.safetensors");
    write_tiny_lora(&lora_path);
    let lora = path_str(&lora_path);
    let missing_data_path = scratch.path().join("missing.jsonl");
    let export_dir_path = scratch.path().join("peft");
    let out_gguf_path = scratch.path().join("out.gguf");
    let out_pack_path = scratch.path().join("out.ft.gguf");
    let missing_data = path_str(&missing_data_path);
    let export_dir = path_str(&export_dir_path);
    let out_gguf = path_str(&out_gguf_path);
    let out_pack = path_str(&out_pack_path);

    // plan (plain and --json)
    let out = ferrotensor(&["plan", "--model", llama_path, "--memory-mib", "8192"]);
    let stderr = text(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "plan failed\nstdout: {}\nstderr: {stderr}",
        text(&out.stdout)
    );
    assert_eq!(
        assumed_note_count(&stderr, "llama"),
        1,
        "plan stderr: {stderr:?}"
    );

    let json_out = ferrotensor(&[
        "plan",
        "--model",
        llama_path,
        "--memory-mib",
        "8192",
        "--json",
    ]);
    let json_stdout = text(&json_out.stdout);
    let json_stderr = text(&json_out.stderr);
    assert_eq!(
        json_out.status.code(),
        Some(0),
        "plan --json failed\nstdout: {json_stdout}\nstderr: {json_stderr}"
    );
    let parsed: serde_json::Value =
        serde_json::from_str(&json_stdout).expect("valid plan json on stdout");
    assert_eq!(parsed["fits"], serde_json::json!(true));
    assert_eq!(
        assumed_note_count(&json_stderr, "llama"),
        1,
        "plan --json stderr: {json_stderr:?}"
    );

    // export-adapter succeeds end-to-end and calls family_spec twice internally,
    // yet emits exactly one stderr note.
    let export_out = ferrotensor(&[
        "export-adapter",
        "--model",
        llama_path,
        "--lora",
        lora,
        "--output",
        export_dir,
    ]);
    let export_stderr = text(&export_out.stderr);
    assert_eq!(
        export_out.status.code(),
        Some(0),
        "export-adapter failed\nstdout: {}\nstderr: {export_stderr}",
        text(&export_out.stdout)
    );
    assert_eq!(
        assumed_note_count(&export_stderr, "llama"),
        1,
        "export-adapter stderr: {export_stderr:?}"
    );

    // Model-loading and planning paths emit exactly one note before stopping on
    // the missing tokenizer or unsupported GGUF model_type.
    for args in [
        vec!["eval", "--model", llama_path, "--data", missing_data],
        vec!["generate", "--model", llama_path, "--prompt", "hi"],
        vec![
            "finetune",
            "--model",
            llama_path,
            "--data",
            missing_data,
            "--memory-mib",
            "8192",
        ],
        vec![
            "train",
            "--model",
            llama_path,
            "--data",
            missing_data,
            "--lora-init",
            "pissa",
        ],
        vec!["q4-report", "--model", llama_path],
        vec!["export-gguf", "--model", llama_path, "--out", out_gguf],
        vec!["pack", "--model", llama_path, "--out", out_pack],
    ] {
        let cmd_out = ferrotensor(&args);
        let cmd_stderr = text(&cmd_out.stderr);
        assert_ne!(
            cmd_out.status.code(),
            Some(0),
            "{args:?}: expected failure on config-only dir"
        );
        assert_eq!(
            assumed_note_count(&cmd_stderr, "llama"),
            1,
            "{args:?}: expected exactly one assumed-llama note, got: {cmd_stderr:?}"
        );
    }

    // q4-report --json keeps stdout as valid JSON while sending the single note
    // to stderr.
    let q4_json = ferrotensor(&["q4-report", "--model", llama_path, "--json"]);
    assert_ne!(
        q4_json.status.code(),
        Some(0),
        "q4-report --json should fail on config-only dir"
    );
    let q4_stdout = text(&q4_json.stdout);
    let q4_stderr = text(&q4_json.stderr);
    let _: serde_json::Value =
        serde_json::from_str(&q4_stdout).expect("valid json error object from q4-report --json");
    assert_eq!(
        assumed_note_count(&q4_stderr, "llama"),
        1,
        "q4-report --json stderr: {q4_stderr:?}"
    );

    // q4-report checks model_type leniently (like merge) rather than requiring
    // full forward-pass config validation such as hidden_act.
    let mut q4_act = tiny_config(Some("llama"));
    q4_act["hidden_act"] = serde_json::json!("quick_gelu");
    let q4_act_dir = config_only_dir("q4-lenient-act", &q4_act);
    let q4_act_out = ferrotensor(&["q4-report", "--model", path_str(q4_act_dir.path())]);
    let q4_act_stderr = text(&q4_act_out.stderr);
    assert!(
        !q4_act_stderr.contains("quick_gelu"),
        "q4-report must not reject unsupported hidden_act: {q4_act_stderr:?}"
    );

    // Non-string model_type exits 2 on plan as well as merge.
    let mut bad_type = tiny_config(None);
    bad_type["model_type"] = serde_json::json!(123);
    let bad_type_dir = config_only_dir("plan-non-string-model-type", &bad_type);
    let bad_plan_out = ferrotensor(&[
        "plan",
        "--model",
        path_str(bad_type_dir.path()),
        "--memory-mib",
        "8192",
    ]);
    assert_eq!(
        bad_plan_out.status.code(),
        Some(2),
        "plan non-string model_type stderr: {}",
        text(&bad_plan_out.stderr)
    );

    // Omitted model_type with layer_types assumes lfm2.
    let mut lfm2_json = tiny_config(None);
    lfm2_json["layer_types"] = serde_json::json!(["conv", "full_attention"]);
    let lfm2_dir = config_only_dir("omitted-lfm2", &lfm2_json);
    let lfm2_out = ferrotensor(&[
        "plan",
        "--model",
        path_str(lfm2_dir.path()),
        "--memory-mib",
        "8192",
    ]);
    let lfm2_stderr = text(&lfm2_out.stderr);
    assert_eq!(
        lfm2_out.status.code(),
        Some(2),
        "plan must refuse omitted lfm2 with conv layers\nstdout: {}\nstderr: {lfm2_stderr}",
        text(&lfm2_out.stdout)
    );
    assert_eq!(
        assumed_note_count(&lfm2_stderr, "lfm2"),
        1,
        "lfm2 stderr: {lfm2_stderr:?}"
    );
    assert!(
        lfm2_stderr.contains("conv layers"),
        "lfm2 stderr: {lfm2_stderr:?}"
    );
}

#[test]
fn plan_refuses_lfm2_with_conv_layers() {
    let mut attention_json = tiny_config(Some("lfm2"));
    attention_json["layer_types"] = serde_json::json!(["full_attention", "full_attention"]);
    let attention_dir = config_only_dir("lfm2-attention", &attention_json);
    let attention_out = ferrotensor(&[
        "plan",
        "--model",
        path_str(attention_dir.path()),
        "--memory-mib",
        "8192",
    ]);
    let attention_stderr = text(&attention_out.stderr);
    assert_eq!(
        attention_out.status.code(),
        Some(0),
        "plan failed for lfm2 attention\nstdout: {}\nstderr: {attention_stderr}",
        text(&attention_out.stdout)
    );

    let mut conv_json = tiny_config(Some("lfm2"));
    conv_json["layer_types"] = serde_json::json!(["conv", "full_attention"]);
    let conv_dir = config_only_dir("lfm2-conv", &conv_json);
    let conv_out = ferrotensor(&[
        "plan",
        "--model",
        path_str(conv_dir.path()),
        "--memory-mib",
        "8192",
    ]);
    let conv_stdout = text(&conv_out.stdout);
    let conv_stderr = text(&conv_out.stderr);
    assert_eq!(
        conv_out.status.code(),
        Some(2),
        "plan should refuse lfm2 conv\nstdout: {conv_stdout}\nstderr: {conv_stderr}"
    );
    assert!(
        !conv_stdout.contains("parameters"),
        "lfm2 conv stdout: {conv_stdout:?}"
    );
}
