//! `--rslora`, `--lora-plus-ratio` and `--lora-init pissa` of `train` and
//! `finetune`: flag checks on the host, and on the GPU the scale an adapter
//! file carries and what `merge` makes of it.
//!
//! The GPU tests are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-cli --test lora_variants -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use std::path::Path;
use std::process::{Command, Output};

fn ferrotensor(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(args)
        .output()
        .expect("run the ferrotensor binary")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

fn model_dir(tag: &str) -> common::TempDir {
    let dir = common::TempDir::new(tag);
    common::write_tiny_llama(dir.path());
    common::write_tiny_tokenizer(dir.path());
    dir
}

/// `command` (`train` or `finetune`) on a pretrain-task token file, with
/// `extra` appended.
fn run(command: &str, model: &Path, out: &Path, extra: &[&str]) -> Output {
    let data = out.join("tokens.bin");
    if !data.exists() {
        common::write_token_bin(&data, 400);
    }
    let mut args = vec![
        command,
        "--model",
        s(model),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--out",
        s(out),
        "--max-steps",
        "2",
        "--grad-accum",
        "1",
        "--log-every",
        "1",
    ];
    args.extend_from_slice(extra);
    ferrotensor(&args)
}

#[test]
fn a_bad_ratio_or_a_variant_without_lora_exits_with_2_and_trains_nothing() {
    let model = model_dir("variants-flags");
    for command in ["train", "finetune"] {
        for (extra, mention) in [
            (vec!["--lora-plus-ratio", "0"], "--lora-plus-ratio"),
            (vec!["--lora-plus-ratio=-1"], "--lora-plus-ratio"),
            (vec!["--lora-plus-ratio", "nan"], "--lora-plus-ratio"),
            (vec!["--lora-plus-ratio", "inf"], "--lora-plus-ratio"),
            (vec!["--rslora", "--train-modules", "attn"], "--rslora"),
            (
                vec!["--lora-plus-ratio", "2", "--train-modules", "full"],
                "--lora-plus-ratio",
            ),
        ] {
            let out = common::TempDir::new("variants-flags-out");
            let result = run(command, model.path(), out.path(), &extra);
            let stderr = text(&result.stderr);
            assert_eq!(
                result.status.code(),
                Some(2),
                "{command} {extra:?}\nstdout: {}\nstderr: {stderr}",
                text(&result.stdout)
            );
            assert!(
                stderr.contains(mention),
                "{command} {extra:?} should name {mention}: {stderr}"
            );
            assert!(
                !out.path().join("lora_adapters.safetensors").exists(),
                "{command} {extra:?} wrote an adapter"
            );
        }
    }
}

#[test]
fn a_json_run_with_a_bad_ratio_prints_the_error_object() {
    let model = model_dir("variants-json");
    let out = common::TempDir::new("variants-json-out");
    let result = run(
        "train",
        model.path(),
        out.path(),
        &["--lora-plus-ratio", "0", "--json"],
    );
    assert_eq!(result.status.code(), Some(2));
    let json: serde_json::Value = serde_json::from_slice(&result.stdout).expect("one JSON object");
    assert!(
        json["error"]
            .as_str()
            .is_some_and(|e| e.contains("--lora-plus-ratio")),
        "{json}"
    );
}

#[test]
fn pretrain_has_neither_flag() {
    for flag in ["--rslora", "--lora-plus-ratio=2"] {
        let result = ferrotensor(&["pretrain", "--data", "x.txt", "--out", "y", flag]);
        assert_eq!(result.status.code(), Some(2), "{flag}");
        assert!(
            text(&result.stderr).contains("unexpected argument"),
            "{flag}: {}",
            text(&result.stderr)
        );
    }
}

/// The `rank` and `alpha` metadata of an adapter file.
fn rank_and_alpha(adapter: &Path) -> (usize, f32) {
    let bytes = std::fs::read(adapter).expect("read adapter");
    let (_, header) = safetensors::tensor::SafeTensors::read_metadata(&bytes).expect("header");
    let meta = header.metadata().clone().expect("metadata");
    (
        meta["rank"].parse().expect("rank"),
        meta["alpha"].parse().expect("alpha"),
    )
}

fn floats(view: &safetensors::tensor::TensorView<'_>) -> Vec<f32> {
    view.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn the_adapter_scale_is_alpha_over_sqrt_rank_with_rslora_and_alpha_over_rank_without() {
    let model = model_dir("variants-scale");
    let (rank, alpha) = (8usize, 16.0f64);
    for (rslora, want) in [
        (false, alpha / rank as f64),
        (true, alpha / (rank as f64).sqrt()),
    ] {
        let out = common::TempDir::new("variants-scale-out");
        let mut extra = vec!["--lora-rank", "8", "--lora-alpha", "16"];
        if rslora {
            extra.push("--rslora");
        }
        let result = run("train", model.path(), out.path(), &extra);
        assert!(result.status.success(), "stderr: {}", text(&result.stderr));
        let (saved_rank, saved_alpha) =
            rank_and_alpha(&out.path().join("lora_adapters.safetensors"));
        assert_eq!(saved_rank, rank);
        let scale = f64::from(saved_alpha) / saved_rank as f64;
        assert!(
            (scale - want).abs() <= 1e-6 * want,
            "rslora {rslora}: scale {scale}, want {want}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn merge_adds_alpha_over_sqrt_rank_times_b_a_for_an_rslora_adapter() {
    let model = model_dir("variants-merge");
    let out = common::TempDir::new("variants-merge-out");
    let result = run(
        "train",
        model.path(),
        out.path(),
        &[
            "--lora-rank",
            "8",
            "--lora-alpha",
            "16",
            "--rslora",
            "--lr",
            "1e-2",
            "--warmup-steps",
            "0",
        ],
    );
    assert!(result.status.success(), "stderr: {}", text(&result.stderr));
    let adapter = out.path().join("lora_adapters.safetensors");
    let merged_dir = out.path().join("merged");
    let merge = ferrotensor(&[
        "merge",
        "--model",
        s(model.path()),
        "--lora",
        s(&adapter),
        "--out",
        s(&merged_dir),
    ]);
    assert!(merge.status.success(), "stderr: {}", text(&merge.stderr));

    let adapter_bytes = std::fs::read(&adapter).expect("adapter");
    let adapter_file =
        safetensors::tensor::SafeTensors::deserialize(&adapter_bytes).expect("adapter file");
    let base_bytes = std::fs::read(model.path().join("model.safetensors")).expect("base");
    let base_file = safetensors::tensor::SafeTensors::deserialize(&base_bytes).expect("base file");
    let merged_bytes = std::fs::read(merged_dir.join("model.safetensors")).expect("merged");
    let merged_file =
        safetensors::tensor::SafeTensors::deserialize(&merged_bytes).expect("merged file");

    // The scale from the arguments, not from the file: 16 / sqrt(8).
    let scale = 16.0f64 / 8.0f64.sqrt();
    let (rank, hidden) = (8usize, common::HIDDEN);
    let mut largest_delta = 0.0f64;
    for layer in 0..common::LAYERS {
        let module = format!("model.layers.{layer}.self_attn.q_proj");
        let a = floats(
            &adapter_file
                .tensor(&format!("{module}.lora_A.weight"))
                .expect("A"),
        );
        let b = floats(
            &adapter_file
                .tensor(&format!("{module}.lora_B.weight"))
                .expect("B"),
        );
        let base = floats(
            &base_file
                .tensor(&format!("{module}.weight"))
                .expect("base weight"),
        );
        let merged = floats(
            &merged_file
                .tensor(&format!("{module}.weight"))
                .expect("merged weight"),
        );
        // A is [in, rank], B is [rank, out], the weight is [out, in].
        for o in 0..hidden {
            for i in 0..hidden {
                let delta: f64 = (0..rank)
                    .map(|r| f64::from(a[i * rank + r]) * f64::from(b[r * hidden + o]))
                    .sum::<f64>()
                    * scale;
                let want = f64::from(base[o * hidden + i]) + delta;
                let got = f64::from(merged[o * hidden + i]);
                assert!(
                    (got - want).abs() <= 2e-6,
                    "{module}[{o}][{i}]: merged {got}, want {want}"
                );
                largest_delta = largest_delta.max(delta.abs());
            }
        }
    }
    // The check is not vacuous: the adapter moved the weights by far more
    // than the tolerance, and a scale of alpha / rank would be caught.
    assert!(largest_delta > 1e-3, "largest delta {largest_delta}");
}

#[test]
#[ignore = "needs a GPU"]
fn lora_plus_scales_four_b_matrices_per_layer_of_the_tiny_model() {
    let model = model_dir("variants-count");
    let out = common::TempDir::new("variants-count-out");
    let result = run(
        "train",
        model.path(),
        out.path(),
        &["--lora-plus-ratio", "4"],
    );
    let stderr = text(&result.stderr);
    assert!(result.status.success(), "stderr: {stderr}");
    // The default targets are q, k, v and o, one B matrix each per layer.
    let want = format!("lora+:  {} B matrices", 4 * common::LAYERS);
    assert!(stderr.contains(&want), "want `{want}` in: {stderr}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_resume_with_another_rslora_flag_or_ratio_exits_with_2() {
    let model = model_dir("variants-resume");
    let first = common::TempDir::new("variants-resume-first");
    let trained = run(
        "train",
        model.path(),
        first.path(),
        &["--rslora", "--lora-plus-ratio", "4"],
    );
    assert!(
        trained.status.success(),
        "stderr: {}",
        text(&trained.stderr)
    );
    let adapter = first.path().join("lora_adapters.safetensors");
    let adapter = s(&adapter);

    for (extra, mention) in [
        (vec!["--lora-plus-ratio", "4"], "resume with --rslora"),
        (vec!["--rslora"], "resume with --lora-plus-ratio 4"),
        (
            vec!["--rslora", "--lora-plus-ratio", "8"],
            "resume with --lora-plus-ratio 4",
        ),
    ] {
        let out = common::TempDir::new("variants-resume-out");
        let mut args = vec!["--resume", adapter];
        args.extend(extra.iter().copied());
        let result = run("train", model.path(), out.path(), &args);
        let stderr = text(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{extra:?}: {stderr}");
        assert!(
            stderr.contains(mention),
            "{extra:?} want `{mention}`: {stderr}"
        );
    }

    // The same flags resume.
    let out = common::TempDir::new("variants-resume-same");
    let result = run(
        "train",
        model.path(),
        out.path(),
        &["--resume", adapter, "--rslora", "--lora-plus-ratio", "4"],
    );
    assert!(result.status.success(), "stderr: {}", text(&result.stderr));
}

#[test]
fn pissa_is_refused_for_quantized_or_trainable_bases_with_exit_2_and_trains_nothing() {
    let model = model_dir("pissa-flags");
    for command in ["train", "finetune"] {
        for extra in [
            vec!["--lora-init", "pissa", "--q4-weights"],
            vec!["--lora-init", "pissa", "--q8-weights"],
            vec!["--lora-init", "pissa", "--train-modules", "attn"],
            vec!["--lora-init", "pissa", "--train-modules", "full"],
        ] {
            let out = common::TempDir::new("pissa-flags-out");
            let result = run(command, model.path(), out.path(), &extra);
            let stderr = text(&result.stderr);
            assert_eq!(
                result.status.code(),
                Some(2),
                "{command} {extra:?}\nstdout: {}\nstderr: {stderr}",
                text(&result.stdout)
            );
            assert!(
                stderr.contains("--lora-init pissa"),
                "{command} {extra:?} should name the flag: {stderr}"
            );
            let written: Vec<_> = std::fs::read_dir(out.path())
                .expect("read the output directory")
                .filter_map(|e| e.ok())
                .map(|e| e.file_name())
                .filter(|n| n.to_string_lossy().contains("safetensors"))
                .collect();
            assert!(written.is_empty(), "{command} {extra:?} wrote {written:?}");
        }
    }
}

#[test]
fn an_unknown_init_is_a_usage_error() {
    let result = ferrotensor(&["train", "--lora-init", "svd", "--data", "x", "--model", "m"]);
    assert_eq!(result.status.code(), Some(2));
    assert!(
        text(&result.stderr).contains("possible values"),
        "{}",
        text(&result.stderr)
    );
}

#[test]
#[ignore = "needs a GPU"]
fn merge_of_a_pissa_run_adds_the_trained_adapter_to_the_residual_weights() {
    let model = model_dir("pissa-merge");
    let out = common::TempDir::new("pissa-merge-out");
    let result = run(
        "train",
        model.path(),
        out.path(),
        &[
            "--lora-init",
            "pissa",
            "--lora-rank",
            "8",
            "--lora-alpha",
            "16",
            "--lr",
            "1e-2",
            "--warmup-steps",
            "0",
            "--f32-weights",
        ],
    );
    assert!(result.status.success(), "stderr: {}", text(&result.stderr));
    let adapter = out.path().join("lora_adapters.safetensors");
    let residual = out
        .path()
        .join("lora_adapters.safetensors.pissa_base.safetensors");
    assert!(
        residual.is_file(),
        "the residual file is next to the adapter"
    );
    let merged_dir = out.path().join("merged");
    let merge = ferrotensor(&[
        "merge",
        "--model",
        s(model.path()),
        "--lora",
        s(&adapter),
        "--out",
        s(&merged_dir),
    ]);
    assert!(merge.status.success(), "stderr: {}", text(&merge.stderr));

    let adapter_bytes = std::fs::read(&adapter).expect("adapter");
    let adapter_file =
        safetensors::tensor::SafeTensors::deserialize(&adapter_bytes).expect("adapter file");
    let residual_bytes = std::fs::read(&residual).expect("residual");
    let residual_file =
        safetensors::tensor::SafeTensors::deserialize(&residual_bytes).expect("residual file");
    let base_bytes = std::fs::read(model.path().join("model.safetensors")).expect("base");
    let base_file = safetensors::tensor::SafeTensors::deserialize(&base_bytes).expect("base file");
    let merged_bytes = std::fs::read(merged_dir.join("model.safetensors")).expect("merged");
    let merged_file =
        safetensors::tensor::SafeTensors::deserialize(&merged_bytes).expect("merged file");

    let scale = 16.0f64 / 8.0f64;
    let (rank, hidden) = (8usize, common::HIDDEN);
    let mut largest_delta = 0.0f64;
    let mut residual_vs_base = 0.0f64;
    for layer in 0..common::LAYERS {
        let module = format!("model.layers.{layer}.self_attn.q_proj");
        let get = |file: &safetensors::tensor::SafeTensors<'_>, name: String| {
            floats(&file.tensor(&name).expect("tensor"))
        };
        let a = get(&adapter_file, format!("{module}.lora_A.weight"));
        let b = get(&adapter_file, format!("{module}.lora_B.weight"));
        let base = get(&base_file, format!("{module}.weight"));
        let res = get(&residual_file, format!("{module}.weight"));
        let merged = get(&merged_file, format!("{module}.weight"));
        for o in 0..hidden {
            for i in 0..hidden {
                let delta: f64 = (0..rank)
                    .map(|r| f64::from(a[i * rank + r]) * f64::from(b[r * hidden + o]))
                    .sum::<f64>()
                    * scale;
                let want = f64::from(res[o * hidden + i]) + delta;
                let got = f64::from(merged[o * hidden + i]);
                assert!(
                    (got - want).abs() <= 2e-6,
                    "{module}[{o}][{i}]: merged {got}, want {want}"
                );
                largest_delta = largest_delta.max(delta.abs());
                residual_vs_base = residual_vs_base
                    .max((f64::from(res[o * hidden + i]) - f64::from(base[o * hidden + i])).abs());
            }
        }
    }
    // Not vacuous: the adapter is large (it holds the top of the weight) and
    // the residual is not the base weight.
    assert!(largest_delta > 1e-3, "largest delta {largest_delta}");
    assert!(
        residual_vs_base > 1e-3,
        "residual differs by {residual_vs_base}"
    );
}
