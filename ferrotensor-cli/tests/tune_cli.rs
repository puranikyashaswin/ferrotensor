//! End-to-end CLI tests for machine state reporting and `ferrotensor tune`.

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

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn info_json_emits_machine_state_fields() {
    let info = parse_stdout_json(&ferrotensor(&["info", "--json"], &[]));
    for key in ["power_source", "power_mode", "thermal", "gpu_clock_mhz"] {
        assert!(info.get(key).is_some(), "missing {key}: {info}");
    }
    assert!(
        info["gpu_clock_mhz"].is_null() || info["gpu_clock_mhz"].is_u64(),
        "gpu_clock_mhz must be null or integer: {info}"
    );
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn tune_json_emits_four_probes_caches_and_guards_software_adapter() {
    let info = parse_stdout_json(&ferrotensor(&["info", "--json"], &[]));
    if info["status"] == "software_adapter" {
        let refused = ferrotensor(&["tune", "--json"], &[]);
        let err = parse_error_json(&refused, 2);
        assert!(
            err["error"]
                .as_str()
                .is_some_and(|m| m.contains("--allow-software")),
            "{err}"
        );
    }

    let tmp = common::TempDir::new("tune-four-probes");
    let cache = tmp.path().join("calibrate.txt");
    let cache_str = s(&cache);

    let collision = ferrotensor(
        &["tune", "--allow-software", "--cache", cache_str, "--json"],
        &[("FERROTENSOR_AUTOTUNE_CACHE", cache_str)],
    );
    let err = parse_error_json(&collision, 2);
    assert!(
        err["error"]
            .as_str()
            .is_some_and(|m| m.contains("FERROTENSOR_AUTOTUNE_CACHE")),
        "{err}"
    );

    let report = parse_stdout_json(&ferrotensor(
        &["tune", "--allow-software", "--cache", cache_str, "--json"],
        &[],
    ));
    assert_eq!(report["from_cache"], false, "{report}");
    assert!(cache.is_file(), "calibration cache file not written");

    let p1 = &report["memory_roofline"];
    assert!(p1["vram_gbps"].as_f64().unwrap_or(0.0) > 0.0, "{p1}");
    assert!(p1["l2_gbps"].as_f64().unwrap_or(0.0) > 0.0, "{p1}");
    assert!(p1["reduction_gbps"].as_f64().unwrap_or(0.0) > 0.0, "{p1}");

    let buckets = report["matrix_cores"]["buckets"]
        .as_array()
        .expect("matrix_cores buckets");
    assert_eq!(buckets.len(), 4);
    assert!(buckets.iter().all(|b| b["verified"] == true));
    assert!(buckets.iter().all(|b| b.get("candidates_pruned").is_none()));

    assert_eq!(
        report["decode_skinny"]["buckets"]
            .as_array()
            .expect("decode buckets")
            .len(),
        3
    );
    let p4 = &report["attention_fusion"];
    assert!(p4["gate_up_fuse_max_width_by_rows"].is_object(), "{p4}");
    assert!(p4["flash_rows"].is_u64(), "{p4}");
    if report["matrix_cores"]["coop_available"] == false {
        assert!(p4["flash_coop_preferred"].is_null(), "{p4}");
    } else {
        assert!(
            p4["flash_coop_preferred"].is_null() || p4["flash_coop_preferred"].is_boolean(),
            "{p4}"
        );
    }

    let cached = parse_stdout_json(&ferrotensor(
        &["tune", "--allow-software", "--cache", cache_str, "--json"],
        &[],
    ));
    assert_eq!(cached["from_cache"], true, "{cached}");
}
