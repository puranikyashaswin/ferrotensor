//! End-to-end CLI tests for `ferrotensor finetune --autotune-plan`.

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use serde_json::Value;
use std::path::Path;
use std::process::{Command, Output};

fn ferrotensor(args: &[&str], env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
    cmd.args(args);
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("run ferrotensor binary")
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

fn parse_stdout_json(out: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "command failed with {:?}\nstdout: {stdout}\nstderr: {stderr}",
        out.status.code()
    );
    serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!("invalid JSON on stdout: {e}\nstdout: {stdout}\nstderr: {stderr}")
    })
}

fn parse_error_json(out: &Output, expected_code: i32) -> Value {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(expected_code),
        "expected exit code {expected_code}, got {:?}\nstdout: {stdout}\nstderr: {stderr}",
        out.status.code()
    );
    let value: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!("invalid error JSON on stdout: {e}\nstdout: {stdout}\nstderr: {stderr}")
    });
    assert!(
        value["error"].as_str().is_some_and(|s| !s.is_empty()),
        "missing non-empty error string in JSON: {value}"
    );
    value
}

fn write_sft_jsonl(path: &Path, count: usize) {
    let mut lines = String::new();
    for i in 0..count {
        let row = serde_json::json!({
            "prompt": format!("w{} w{} w{}", 4 + (i % 10), 5 + (i % 10), 6 + (i % 10)),
            "response": format!("w{} w{}", 20 + (i % 10), 21 + (i % 10)),
        });
        lines.push_str(&row.to_string());
        lines.push('\n');
    }
    std::fs::write(path, lines).expect("write sft jsonl");
}

#[test]
fn invalid_autotune_budget_exits_with_code_2() {
    let tmp = common::TempDir::new("finetune-bad-budget");
    let model_dir = tmp.path().join("model");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    let data_path = tmp.path().join("train.jsonl");
    std::fs::write(&data_path, "").expect("write empty data");

    for bad_budget in ["301", "0"] {
        let out = ferrotensor(
            &[
                "finetune",
                "--model",
                s(&model_dir),
                "--data",
                s(&data_path),
                "--autotune-plan",
                "--autotune-budget-secs",
                bad_budget,
                "--json",
            ],
            &[],
        );
        let err = parse_error_json(&out, 2);
        assert!(
            err["error"]
                .as_str()
                .is_some_and(|m| m.contains("--autotune-budget-secs")),
            "unexpected error for budget {bad_budget}: {err}"
        );
    }
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn finetune_autotune_plan_runs_on_tiny_model_and_records_selected_plan() {
    let tmp = common::TempDir::new("finetune-autotune");
    let model_dir = tmp.path().join("model");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    common::write_tiny_llama(&model_dir);
    common::write_tiny_chatml_tokenizer(&model_dir);

    let data_path = tmp.path().join("train.jsonl");
    write_sft_jsonl(&data_path, 32);

    let cache_path = tmp.path().join("calibrate.txt");
    let cache_env = [("FERROTENSOR_CALIBRATE_CACHE", s(&cache_path))];

    let out_search = tmp.path().join("run-search");
    let json = parse_stdout_json(&ferrotensor(
        &[
            "finetune",
            "--model",
            s(&model_dir),
            "--data",
            s(&data_path),
            "--out",
            s(&out_search),
            "--memory-mib",
            "8192",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "30",
            "--log-every",
            "5",
            "--autotune-plan",
            "--autotune-budget-secs",
            "60",
            "--json",
        ],
        &cache_env,
    ));
    assert_eq!(json["steps"], 30, "{json}");
    assert!(json["chosen"].is_object(), "{json}");
    assert!(json["calibration"].is_object(), "{json}");
    let sp = &json["selected_plan"];
    assert_eq!(sp["searched"], true, "expected trials to run: {sp}");
    assert!(sp["trials_run"].as_u64().unwrap_or(0) >= 2, "{sp}");
    assert_eq!(
        json["chosen"]["batch_size"],
        sp["selected_plan"]["batch_size"]
    );
    assert_eq!(json["grad_accum"], sp["selected_plan"]["grad_accum"]);

    let out_skip = tmp.path().join("run-skip");
    let skip_json = parse_stdout_json(&ferrotensor(
        &[
            "finetune",
            "--model",
            s(&model_dir),
            "--data",
            s(&data_path),
            "--out",
            s(&out_skip),
            "--memory-mib",
            "8192",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "1",
            "--log-every",
            "1",
            "--autotune-plan",
            "--json",
        ],
        &cache_env,
    ));
    let skip_sp = &skip_json["selected_plan"];
    assert_eq!(skip_sp["searched"], false, "{skip_sp}");
    assert!(skip_sp["skipped_reason"]
        .as_str()
        .is_some_and(|r| !r.is_empty()));
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn finetune_force_autotune_plan_trains_when_budget_is_too_small() {
    let tmp = common::TempDir::new("finetune-force-autotune");
    let model_dir = tmp.path().join("model");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    common::write_tiny_llama(&model_dir);
    common::write_tiny_chatml_tokenizer(&model_dir);

    let data_path = tmp.path().join("train.jsonl");
    write_sft_jsonl(&data_path, 16);

    let cache_path = tmp.path().join("calibrate.txt");
    let cache_env = [("FERROTENSOR_CALIBRATE_CACHE", s(&cache_path))];
    let out_dir = tmp.path().join("run-force");

    let json = parse_stdout_json(&ferrotensor(
        &[
            "finetune",
            "--model",
            s(&model_dir),
            "--data",
            s(&data_path),
            "--out",
            s(&out_dir),
            "--memory-mib",
            "1",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "1",
            "--force",
            "--autotune-plan",
            "--json",
        ],
        &cache_env,
    ));
    assert_eq!(json["fits"], false, "{json}");
    assert_eq!(json["steps"], 1, "{json}");
    assert_eq!(json["selected_plan"]["searched"], false, "{json}");
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn finetune_autotune_plan_respects_calibrate_off_without_reading_or_writing_cache() {
    let tmp = common::TempDir::new("finetune-autotune-cal-off");
    let model_dir = tmp.path().join("model");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    common::write_tiny_llama(&model_dir);
    common::write_tiny_chatml_tokenizer(&model_dir);

    let data_path = tmp.path().join("train.jsonl");
    write_sft_jsonl(&data_path, 32);

    let cache_path = tmp.path().join("calibrate.txt");
    let env = [
        ("FERROTENSOR_CALIBRATE", "0"),
        ("FERROTENSOR_CALIBRATE_CACHE", s(&cache_path)),
    ];

    let out_dir1 = tmp.path().join("run-cal-off-1");
    let json1 = parse_stdout_json(&ferrotensor(
        &[
            "finetune",
            "--model",
            s(&model_dir),
            "--data",
            s(&data_path),
            "--out",
            s(&out_dir1),
            "--memory-mib",
            "8192",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "30",
            "--log-every",
            "5",
            "--autotune-plan",
            "--autotune-budget-secs",
            "60",
            "--json",
        ],
        &env,
    ));
    assert!(
        !cache_path.exists(),
        "FERROTENSOR_CALIBRATE=0 must not create calibration cache {}",
        cache_path.display()
    );
    assert!(
        json1["calibration"].is_null(),
        "FERROTENSOR_CALIBRATE=0 must emit null/omitted calibration: {json1}"
    );
    assert_eq!(json1["selected_plan"]["searched"], true, "{json1}");

    let sentinel = "corrupt-sentinel-must-not-be-read\n";
    std::fs::write(&cache_path, sentinel).expect("write sentinel cache");
    let out_dir2 = tmp.path().join("run-cal-off-2");
    let json2 = parse_stdout_json(&ferrotensor(
        &[
            "finetune",
            "--model",
            s(&model_dir),
            "--data",
            s(&data_path),
            "--out",
            s(&out_dir2),
            "--memory-mib",
            "8192",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "30",
            "--log-every",
            "5",
            "--autotune-plan",
            "--autotune-budget-secs",
            "60",
            "--json",
        ],
        &env,
    ));
    assert_eq!(
        std::fs::read_to_string(&cache_path).expect("read sentinel cache"),
        sentinel,
        "FERROTENSOR_CALIBRATE=0 must not overwrite existing calibration cache"
    );
    assert!(json2["calibration"].is_null(), "{json2}");
    assert_eq!(json2["selected_plan"]["searched"], true, "{json2}");
}
