//! End-to-end CLI tests for machine state reporting, `ferrotensor tune`, and
//! `ferrotensor finetune --autotune-plan`.
//!
//! Run on hardware GPUs or software Vulkan (lavapipe) with:
//!
//! ```text
//! WGPU_BACKEND=vulkan FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test --release -p ferrotensor-cli --test autotune_plan -- --ignored --test-threads=1
//! ```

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

#[test]
fn invalid_tune_and_finetune_flags_exit_with_code_2() {
    let bad_iters = ferrotensor(&["tune", "--exchange-iters", "0", "--json"], &[]);
    let err = parse_error_json(&bad_iters, 2);
    assert!(
        err["error"]
            .as_str()
            .is_some_and(|s| s.contains("--exchange-iters")),
        "unexpected error: {err}"
    );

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
                .is_some_and(|s| s.contains("--autotune-budget-secs")),
            "unexpected error for budget {bad_budget}: {err}"
        );
    }
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn tune_negative_cases_exit_with_code_2_and_json_error() {
    let bad_iters = ferrotensor(&["tune", "--exchange-iters", "0", "--json"], &[]);
    let err = parse_error_json(&bad_iters, 2);
    assert!(
        err["error"]
            .as_str()
            .is_some_and(|s| s.contains("--exchange-iters")),
        "{err}"
    );

    let tmp = common::TempDir::new("finetune-bad-budget-gpu");
    let model_dir = tmp.path().join("model");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    let data_path = tmp.path().join("train.jsonl");
    std::fs::write(&data_path, "").expect("write empty data");
    let bad_budget = ferrotensor(
        &[
            "finetune",
            "--model",
            s(&model_dir),
            "--data",
            s(&data_path),
            "--autotune-plan",
            "--autotune-budget-secs",
            "301",
            "--json",
        ],
        &[],
    );
    let err = parse_error_json(&bad_budget, 2);
    assert!(
        err["error"]
            .as_str()
            .is_some_and(|s| s.contains("--autotune-budget-secs")),
        "{err}"
    );

    let info = parse_stdout_json(&ferrotensor(&["info", "--json"], &[]));
    if info["status"] == "software_adapter" {
        let refused = ferrotensor(&["tune", "--json"], &[]);
        let err = parse_error_json(&refused, 2);
        assert!(
            err["error"]
                .as_str()
                .is_some_and(|s| s.contains("--allow-software")),
            "expected --allow-software hint: {err}"
        );
    }
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn info_json_emits_machine_state_fields() {
    let out = ferrotensor(&["info", "--json"], &[]);
    let info = parse_stdout_json(&out);
    assert!(
        info.get("power_source").is_some(),
        "missing power_source: {info}"
    );
    assert!(
        info.get("power_mode").is_some(),
        "missing power_mode: {info}"
    );
    assert!(info.get("thermal").is_some(), "missing thermal: {info}");
    assert!(
        info.get("gpu_clock_mhz").is_some(),
        "missing gpu_clock_mhz: {info}"
    );
    assert!(
        info["gpu_clock_mhz"].is_null() || info["gpu_clock_mhz"].is_u64(),
        "gpu_clock_mhz must be null or integer: {info}"
    );
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn tune_multi_card_json_emits_all_five_probes_and_caches_result() {
    let tmp = common::TempDir::new("tune-five-probes");
    let cache = tmp.path().join("calibrate.txt");
    let cache_str = s(&cache);

    let out = ferrotensor(
        &[
            "tune",
            "--allow-software",
            "--multi-card",
            "--exchange-iters",
            "20",
            "--cache",
            cache_str,
            "--json",
        ],
        &[],
    );
    let report = parse_stdout_json(&out);
    assert_eq!(report["from_cache"], false, "{report}");
    assert!(cache.is_file(), "calibration cache file not written");

    // Probe 1: memory_roofline.
    let p1 = &report["memory_roofline"];
    assert!(p1["vram_gbps"].as_f64().unwrap_or(0.0) > 0.0, "{p1}");
    assert!(p1["l2_gbps"].as_f64().unwrap_or(0.0) > 0.0, "{p1}");
    assert!(p1["reduction_gbps"].as_f64().unwrap_or(0.0) > 0.0, "{p1}");

    // Probe 2: matrix_cores.
    let p2 = &report["matrix_cores"];
    let buckets = p2["buckets"].as_array().expect("matrix_cores buckets");
    assert_eq!(buckets.len(), 4, "{p2}");
    assert!(
        buckets.iter().all(|b| b["verified"] == true),
        "all admitted matrix core buckets must be verified: {p2}"
    );

    // Probe 3: decode_skinny.
    let p3 = &report["decode_skinny"];
    assert_eq!(
        p3["buckets"].as_array().expect("decode buckets").len(),
        3,
        "{p3}"
    );

    // Probe 4: attention_fusion.
    let p4 = &report["attention_fusion"];
    assert!(p4["gate_up_fuse_max_width_by_rows"].is_object(), "{p4}");
    assert!(p4["flash_rows"].is_u64(), "{p4}");

    // Probe 5: multi_card_exchange + tp_viability.
    let p5 = &report["multi_card_exchange"];
    assert_eq!(p5["verified"], true, "{p5}");
    assert_eq!(p5["bidirectional"], false, "{p5}");
    assert!(p5["mappable_primary_buffers"].is_boolean(), "{p5}");
    assert!(
        p5["distinct_devices"].is_boolean(),
        "missing distinct_devices boolean: {p5}"
    );
    assert_eq!(p5["iterations"], 20, "{p5}");
    assert!(
        p5["exchange_12kb_median_us"].as_f64().unwrap_or(0.0) > 0.0,
        "{p5}"
    );
    assert!(
        p5["exchange_1mb_median_us"].as_f64().unwrap_or(0.0) > 0.0,
        "{p5}"
    );
    assert!(
        p5["exchange_1mb_gbps"].as_f64().unwrap_or(0.0) > 0.0,
        "{p5}"
    );
    if p5["distinct_devices"] == true && p5["verified"] == true {
        let tp = report["tp_viability"]
            .as_array()
            .expect("tp_viability array");
        assert!(!tp.is_empty(), "{report}");
    } else {
        assert!(
            report.get("tp_viability").is_none(),
            "non-distinct or unverified exchange must omit tp_viability: {report}"
        );
    }

    // Opt-in bidirectional exchange re-measures Probe 5 with KernelTiming::Off
    // and reports spin_poll_us + mappable_primary_buffers.
    let bidir_out = ferrotensor(
        &[
            "tune",
            "--allow-software",
            "--multi-card",
            "--bidirectional",
            "--exchange-iters",
            "20",
            "--cache",
            cache_str,
            "--json",
        ],
        &[],
    );
    let bidir_report = parse_stdout_json(&bidir_out);
    assert_eq!(bidir_report["from_cache"], false, "{bidir_report}");
    let bp5 = &bidir_report["multi_card_exchange"];
    assert_eq!(bp5["verified"], true, "{bp5}");
    assert_eq!(bp5["bidirectional"], true, "{bp5}");
    assert!(bp5["mappable_primary_buffers"].is_boolean(), "{bp5}");
    assert!(
        bp5["spin_poll_us"].as_f64().is_some_and(|v| v >= 0.0),
        "missing spin_poll_us: {bp5}"
    );
    assert!(
        bp5["exchange_1mb_gbps"].as_f64().unwrap_or(0.0) > 0.0,
        "{bp5}"
    );

    // Second unidirectional run without --retune serves Probe 5 from cache only when
    // distinct PCI-identified devices matched; single-card or software hosts re-measure Probe 5.
    let cached_out = ferrotensor(
        &[
            "tune",
            "--allow-software",
            "--multi-card",
            "--exchange-iters",
            "20",
            "--cache",
            cache_str,
            "--json",
        ],
        &[],
    );
    let cached_report = parse_stdout_json(&cached_out);
    if p5["distinct_devices"] == true {
        assert!(cached_report["from_cache"].is_boolean(), "{cached_report}");
    } else {
        assert_eq!(cached_report["from_cache"], false, "{cached_report}");
    }

    // Without `--multi-card` on a single-GPU / software host, `--bidirectional`
    // is rejected with exit code 2, and plain `tune --json` omits Probe 5.
    let info = parse_stdout_json(&ferrotensor(&["info", "--json"], &[]));
    let hw_gpus = info["adapters"].as_array().map_or(0, |arr| {
        arr.iter().filter(|a| a["device_type"] != "Cpu").count()
    });
    if hw_gpus < 2 {
        let bad_bidir = ferrotensor(
            &[
                "tune",
                "--allow-software",
                "--bidirectional",
                "--cache",
                cache_str,
                "--json",
            ],
            &[],
        );
        let err = parse_error_json(&bad_bidir, 2);
        assert!(
            err["error"]
                .as_str()
                .is_some_and(|s| s.contains("--bidirectional")),
            "{err}"
        );
        let single_out = ferrotensor(
            &["tune", "--allow-software", "--cache", cache_str, "--json"],
            &[],
        );
        let single_report = parse_stdout_json(&single_out);
        assert_eq!(single_report["from_cache"], true, "{single_report}");
        assert!(
            single_report.get("multi_card_exchange").is_none(),
            "single-card tune must omit multi_card_exchange: {single_report}"
        );
        assert!(
            single_report.get("tp_viability").is_none(),
            "single-card tune must omit tp_viability: {single_report}"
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

    // Run 1: multi-step run (30 steps) so the trial-step searcher actually runs
    // candidate trials (1 warmup + 2 timed steps each) and records the chosen plan.
    let out_search = tmp.path().join("run-search");
    let res = ferrotensor(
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
    );
    let json = parse_stdout_json(&res);
    assert_eq!(json["steps"], 30, "{json}");
    assert!(json["chosen"].is_object(), "{json}");
    assert!(json["calibration"].is_object(), "{json}");
    let sp = &json["selected_plan"];
    assert!(sp.is_object(), "missing selected_plan: {json}");
    assert_eq!(sp["searched"], true, "expected trials to run: {sp}");
    assert!(sp["trials_run"].as_u64().unwrap_or(0) >= 2, "{sp}");
    assert_eq!(
        json["chosen"]["batch_size"],
        sp["selected_plan"]["batch_size"]
    );
    assert_eq!(json["grad_accum"], sp["selected_plan"]["grad_accum"]);

    // Run 2: very short run (1 step) automatically skips candidate search
    // because estimated training time is below search cost, logging why.
    let out_skip = tmp.path().join("run-skip");
    let skip_res = ferrotensor(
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
    );
    let skip_json = parse_stdout_json(&skip_res);
    let skip_sp = &skip_json["selected_plan"];
    assert_eq!(skip_sp["searched"], false, "{skip_sp}");
    assert!(
        skip_sp["skipped_reason"]
            .as_str()
            .is_some_and(|r| !r.is_empty()),
        "{skip_sp}"
    );
}
