//! `ferrotensor pretrain`: flag checks on the host, and on the GPU a tiny
//! model that learns a repeated sentence, continues it in `generate`, and
//! reloads from its directory with the logits it trained to.

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use ferrotensor_autograd::{Optimizer, Tensor, WarmupCosineScheduler};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::{Dataset, GradScaler, TextDataset, Trainer};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;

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

/// The one JSON object a successful `--json` run prints.
fn json_of(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        text(&out.stdout),
        text(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("one JSON object on stdout")
}

const SENTENCE: &str = "the quick brown fox jumps over the lazy dog.\n";

/// `pretrain` of a 2-block, hidden-64 model with a 64-byte context on
/// `corpus`, writing into `out`; `extra` is appended.
fn pretrain(corpus: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut args = vec![
        "pretrain",
        "--data",
        s(corpus),
        "--out",
        s(out),
        "--layers",
        "2",
        "--hidden",
        "64",
        "--heads",
        "4",
        "--context",
        "64",
        "--json",
    ];
    args.extend_from_slice(extra);
    ferrotensor(&args)
}

/// `--params` conflicts with the four size flags and refuses sizes outside
/// 1 million to 2 billion, all with exit code 2 before anything is written.
#[test]
fn params_conflicts_with_the_size_flags_and_refuses_bad_sizes() {
    let dir = common::TempDir::new("pretrain-params");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    for (extra, message) in [
        (&["--params", "10m", "--hidden", "64"][..], "--hidden"),
        (&["--params", "10m", "--layers", "2"][..], "--layers"),
        (&["--params", "10m", "--heads", "4"][..], "--heads"),
        (
            &["--params", "10m", "--mlp-hidden", "256"][..],
            "--mlp-hidden",
        ),
        (&["--params", "3b"][..], "between 1m and 2b"),
        (&["--params", "0"][..], "between 1m and 2b"),
        (&["--params", "abc"][..], "not a size"),
    ] {
        let mut args = vec!["pretrain", "--data", s(&corpus), "--out", s(&out)];
        args.extend_from_slice(extra);
        let run = ferrotensor(&args);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{extra:?}: {}",
            text(&run.stderr)
        );
        assert!(text(&run.stdout).is_empty(), "{extra:?}");
        let stderr = text(&run.stderr);
        assert!(stderr.contains(message), "{extra:?}: {stderr}");
    }
    assert!(!out.exists(), "nothing is written for invalid input");
}

/// The weights, gradients and AdamW moments of the 2b preset take over 30,000
/// MiB (1,991,538,688 x 16 bytes at vocabulary 8192, and the byte tokenizer's
/// 259 tokens change the shape little), so a 24,000 MiB budget is refused with
/// exit code 2 and a JSON `error`, before the corpus is read.
#[test]
fn a_model_whose_optimizer_state_exceeds_the_memory_budget_exits_with_2() {
    let dir = common::TempDir::new("pretrain-budget");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    let run = ferrotensor(&[
        "pretrain",
        "--data",
        s(&corpus),
        "--out",
        s(&out),
        "--params",
        "2b",
        "--memory-mib",
        "24000",
        "--json",
    ]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    let error = json_error(&run);
    for part in [
        "at least",
        "MiB",
        "24,000 MiB",
        "set with --memory-mib",
        "--force",
    ] {
        assert!(error.contains(part), "{part:?} missing from: {error}");
    }
    assert!(!out.exists(), "nothing is written for a refused run");
}

/// The memory decision needs only the shape and the budget, so it comes
/// before `--data` is opened: a refused run reports the memory, whatever the
/// file is (missing, a directory, a `.json` that does not parse, or rows).
#[test]
fn the_memory_refusal_comes_before_the_data_file_is_touched() {
    let dir = common::TempDir::new("pretrain-budget-order");
    let not_json = dir.path().join("not_json.json");
    std::fs::write(&not_json, "hello there").expect("write file");
    let folder = dir.path().join("folder.json");
    std::fs::create_dir(&folder).expect("create folder");
    let out = dir.path().join("model");
    for data in [
        dir.path().join("absent.jsonl"),
        dir.path().join("absent.txt"),
        folder,
        not_json,
    ] {
        let run = ferrotensor(&[
            "pretrain",
            "--data",
            s(&data),
            "--out",
            s(&out),
            "--params",
            "2b",
            "--memory-mib",
            "24000",
            "--json",
        ]);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{data:?}: {}",
            text(&run.stderr)
        );
        let error = json_error(&run);
        assert!(error.contains("24,000 MiB"), "{data:?}: {error}");
        assert!(!out.exists(), "nothing is written for a refused run");
    }
}

/// A directory in place of `--data` is invalid input, and so is a missing
/// `.json` file; both name the path and exit with 2.
#[test]
fn a_directory_or_a_missing_json_file_as_data_exits_with_2() {
    let dir = common::TempDir::new("pretrain-data-kinds");
    let folder = dir.path().join("folder.txt");
    std::fs::create_dir(&folder).expect("create folder");
    let out = dir.path().join("model");
    let run = pretrain(&folder, &out, &[]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    let error = json_error(&run);
    assert!(error.contains("folder.txt is not a file"), "{error}");
    let run = pretrain(&dir.path().join("absent.json"), &out, &[]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    let error = json_error(&run);
    assert!(error.contains("absent.json does not exist"), "{error}");
    assert!(!out.exists(), "nothing is written for invalid input");
}

/// A `--data` file that cannot be read for another reason than being absent
/// is a runtime failure, exit code 1: here a folder that denies access.
#[cfg(unix)]
#[test]
fn a_data_file_behind_a_closed_folder_exits_with_1() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = common::TempDir::new("pretrain-denied");
    let closed = dir.path().join("closed");
    std::fs::create_dir(&closed).expect("create folder");
    let corpus = closed.join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o000))
        .expect("close the folder");
    // A superuser opens it anyway; the test says nothing there.
    let readable = std::fs::metadata(&corpus).is_ok();
    let out = dir.path().join("model");
    let run = pretrain(&corpus, &out, &[]);
    std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o755))
        .expect("open the folder");
    if readable {
        return;
    }
    assert_eq!(run.status.code(), Some(1), "{}", text(&run.stderr));
    let error = json_error(&run);
    assert!(error.contains("corpus.txt"), "{error}");
    assert!(!out.exists(), "nothing is written for a failed read");
}

#[test]
fn invalid_sizes_and_a_missing_corpus_exit_with_2() {
    let dir = common::TempDir::new("pretrain-flags");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    for (extra, message) in [
        (&["--hidden", "30"][..], "is not a multiple of --heads"),
        (&["--hidden", "12"][..], "head size --hidden / --heads is 3"),
        (&["--hidden", "1032"][..], "is 258"),
        (&["--layers", "0"][..], "must be positive"),
        (
            &["--seq-len", "257"][..],
            "--seq-len must be between 2 and --context 256",
        ),
    ] {
        // The default sizes (hidden 128, 4 heads, context 256) plus `extra`.
        let mut args = vec!["pretrain", "--data", s(&corpus), "--out", s(&out), "--json"];
        args.extend_from_slice(extra);
        let run = ferrotensor(&args);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{extra:?}: {}",
            text(&run.stderr)
        );
        let error = json_error(&run);
        assert!(error.contains(message), "{extra:?}: {error}");
    }
    let missing = pretrain(&dir.path().join("absent.txt"), &out, &[]);
    assert_eq!(missing.status.code(), Some(2));
    assert!(json_error(&missing).contains("absent.txt does not exist"));
    assert!(!out.exists(), "nothing is written for invalid input");

    std::fs::create_dir_all(&out).expect("create out");
    std::fs::write(out.join("model.safetensors"), b"").expect("write model");
    let taken = pretrain(&corpus, &out, &[]);
    assert_eq!(taken.status.code(), Some(2));
    assert!(json_error(&taken).contains("already holds a model; pass --resume"));
    let no_state = pretrain(&corpus, &out, &["--resume"]);
    assert_eq!(no_state.status.code(), Some(2));
    assert!(json_error(&no_state).contains("trained_weights.safetensors does not exist"));
}

/// The BPE flags and a corpus the BPE tokenizer cannot use exit with 2
/// before anything is written.
#[test]
fn bpe_flags_and_unusable_corpora_exit_with_2() {
    let dir = common::TempDir::new("pretrain-bpe-flags");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let binary = dir.path().join("binary.txt");
    std::fs::write(&binary, b"caf\xe9\n").expect("write latin-1 corpus");
    let out = dir.path().join("model");
    for (data, extra, message) in [
        (
            &corpus,
            &["--vocab-size", "512"][..],
            "--vocab-size needs --tokenizer bpe",
        ),
        (
            &corpus,
            &["--tokenizer", "bpe", "--vocab-size", "259"][..],
            "--vocab-size 259 leaves no token to learn",
        ),
        // The sentence's nine words hold well under 4096 - 259 merges.
        (
            &corpus,
            &["--tokenizer", "bpe"][..],
            "--vocab-size 4096: the corpus yields",
        ),
        (
            &binary,
            &["--tokenizer", "bpe"][..],
            "binary.txt is not UTF-8 text (byte 3)",
        ),
    ] {
        let run = pretrain(data, &out, extra);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{extra:?}: {}",
            text(&run.stderr)
        );
        let error = json_error(&run);
        assert!(error.contains(message), "{extra:?}: {error}");
    }
    assert!(!out.exists(), "nothing is written for invalid input");
}

/// A model directory without `model.safetensors` names `pretrain --resume`
/// when it holds the `init` directory of an unfinished run, and only then.
#[test]
fn an_unfinished_run_points_to_resume() {
    let dir = common::TempDir::new("pretrain-unfinished");
    common::write_tiny_llama(dir.path());
    common::write_tiny_tokenizer(dir.path());
    std::fs::remove_file(dir.path().join("model.safetensors")).expect("remove weights");
    let generate = || {
        let run = ferrotensor(&[
            "generate",
            "--model",
            s(dir.path()),
            "--raw",
            "--prompt",
            "the",
            "--json",
        ]);
        assert_eq!(run.status.code(), Some(1), "{}", text(&run.stderr));
        json_error(&run)
    };
    let plain = generate();
    assert!(plain.contains("no model.safetensors"), "{plain}");
    assert!(!plain.contains("--resume"), "{plain}");
    std::fs::create_dir(dir.path().join("init")).expect("create init");
    let unfinished = generate();
    assert!(
        unfinished.contains("unfinished `pretrain` run: `pretrain --resume`"),
        "{unfinished}"
    );
}

/// The `error` of the JSON object a failed `--json` run prints.
fn json_error(out: &Output) -> String {
    let value: Value = serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("no JSON on stdout ({e}); stderr: {}", text(&out.stderr)));
    value["error"].as_str().expect("error string").to_string()
}

/// `--adam-beta2` must lie above 0 and below 1; anything else exits with 2
/// before anything is written.
#[test]
fn an_adam_beta2_outside_zero_to_one_exits_with_2() {
    let dir = common::TempDir::new("pretrain-beta2");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    for value in ["0", "1", "1.0", "-0.5", "1.5", "NaN", "inf"] {
        let run = pretrain(&corpus, &out, &["--adam-beta2", value]);
        assert_eq!(run.status.code(), Some(2), "{value}: {}", text(&run.stderr));
        let error = json_error(&run);
        assert!(
            error.contains("--adam-beta2 must be above 0 and below 1"),
            "{value}: {error}"
        );
    }
    assert!(!out.exists(), "nothing is written for invalid input");
    // A value that is not a number is clap's own usage error, also code 2.
    let word = pretrain(&corpus, &out, &["--adam-beta2", "high"]);
    assert_eq!(word.status.code(), Some(2));
    assert!(text(&word.stderr).contains("--adam-beta2"));
}

#[test]
fn an_unknown_optimizer_exits_with_2() {
    let run = ferrotensor(&[
        "pretrain",
        "--data",
        "corpus.txt",
        "--out",
        "model",
        "--optimizer",
        "sgd",
    ]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("adamw") && stderr.contains("muon"),
        "{stderr}"
    );
}

/// `--muon-lr` needs `--optimizer muon` (spelled `--optim` too) and a rate
/// above 0; anything else exits with 2 before anything is written.
#[test]
fn a_muon_lr_without_muon_or_not_above_zero_exits_with_2() {
    let dir = common::TempDir::new("pretrain-muon-lr");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    // One step, so that a lost refusal fails here and does not train for long.
    let alone = pretrain(&corpus, &out, &["--max-steps", "1", "--muon-lr", "0.02"]);
    assert_eq!(alone.status.code(), Some(2), "{}", text(&alone.stderr));
    let error = json_error(&alone);
    assert!(
        error.contains("--muon-lr needs --optimizer muon"),
        "{error}"
    );
    for value in ["0", "-0.5", "NaN", "inf"] {
        let extra = ["--max-steps", "1", "--optim", "muon", "--muon-lr", value];
        let run = pretrain(&corpus, &out, &extra);
        assert_eq!(run.status.code(), Some(2), "{value}: {}", text(&run.stderr));
        let error = json_error(&run);
        assert!(
            error.contains("--muon-lr must be above 0"),
            "{value}: {error}"
        );
    }
    assert!(!out.exists(), "nothing is written for invalid input");
}

/// With `--optimizer muon`, `--lr` is the AdamW rate and the rate against which
/// the schedule of `--muon-lr` is read, so it must be above 0: anything else
/// exits with 2 before anything is read or written.
#[test]
fn muon_with_an_lr_not_above_zero_exits_with_2() {
    let dir = common::TempDir::new("pretrain-muon-zero-lr");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    let refused = |run: Output, what: &str| {
        assert_eq!(run.status.code(), Some(2), "{what}: {}", text(&run.stderr));
        let error = json_error(&run);
        assert!(
            error.contains("--lr") && error.contains("--muon-lr") && error.contains("above 0"),
            "{what}: {error}"
        );
    };
    for value in ["0", "-0.5", "NaN", "inf"] {
        let lr = format!("--lr={value}");
        // One step, so that a lost refusal fails here and does not train for long.
        let extra = ["--max-steps", "1", "--optimizer", "muon", &lr];
        refused(pretrain(&corpus, &out, &extra), value);
    }
    // `train` and `finetune` refuse it before they look for the model.
    let missing = dir.path().join("no-model");
    for command in ["train", "finetune"] {
        let run = ferrotensor(&[
            command,
            "--model",
            s(&missing),
            "--data",
            s(&corpus),
            "--train-modules",
            "all",
            "--optimizer",
            "muon",
            "--lr=0",
            "--json",
        ]);
        refused(run, command);
    }
    assert!(!out.exists(), "nothing is written for invalid input");
}

/// The 350m shape has 5,472 MiB of weights and optimizer state, so a budget of
/// 6,000 MiB passes the floor check, and no micro-batch fits it: the plan
/// refuses with exit code 2 and says what would fit.
#[test]
fn a_budget_that_no_configuration_fits_exits_with_2_and_says_what_would_fit() {
    let dir = common::TempDir::new("pretrain-plan-refusal");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    let run = ferrotensor(&[
        "pretrain",
        "--data",
        s(&corpus),
        "--out",
        s(&out),
        "--params",
        "350m",
        "--context",
        "512",
        "--seq-len",
        "512",
        "--memory-mib",
        "6000",
        "--json",
    ]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    let error = json_error(&run);
    for part in [
        "no configuration fits the 6,000 MiB budget",
        "the smallest (--batch-size 1 with --checkpoint-blocks) needs",
        "or more; the largest shape that fits is --params 100m",
        "pass --force to train anyway",
    ] {
        assert!(error.contains(part), "{part:?} missing from: {error}");
    }
    assert!(!out.exists(), "nothing is written for a refused run");
}

/// The memory decision needs only the shape and the budget, so it comes
/// before the data file is looked at; a missing file is still exit code 2.
#[test]
fn the_memory_refusal_comes_before_the_data_file_is_opened() {
    let dir = common::TempDir::new("pretrain-plan-order");
    let missing = dir.path().join("missing.txt");
    let out = dir.path().join("model");
    let base = |memory: &'static str| {
        ferrotensor(&[
            "pretrain",
            "--data",
            s(&missing),
            "--out",
            s(&out),
            "--params",
            "350m",
            "--context",
            "512",
            "--seq-len",
            "512",
            "--memory-mib",
            memory,
            "--json",
        ])
    };
    let refused = base("6000");
    assert_eq!(refused.status.code(), Some(2), "{}", text(&refused.stderr));
    assert!(json_error(&refused).contains("no configuration fits"));
    let absent = base("24000");
    assert_eq!(absent.status.code(), Some(2), "{}", text(&absent.stderr));
    assert!(json_error(&absent).contains("does not exist"));
}

fn plan_pretrain(params: &str, memory_mib: &str) -> Output {
    ferrotensor(&[
        "plan",
        "--task",
        "pretrain",
        "--params",
        params,
        "--tokenizer",
        "bpe",
        "--vocab-size",
        "8192",
        "--context",
        "512",
        "--memory-mib",
        memory_mib,
        "--json",
    ])
}

/// `plan --task pretrain` reports what `pretrain` would choose, without a GPU
/// run. The 100m preset is the measured shape E: 10 layers of 832, whose
/// estimate at batch 8 is 4,403 MiB.
#[test]
fn plan_task_pretrain_reports_the_100m_preset_at_two_budgets() {
    for budget in ["23028", "8192"] {
        let out = plan_pretrain("100m", budget);
        let plan = json_of(&out);
        assert_eq!(plan["task"], "pretrain");
        assert_eq!(plan["parameters"], 97_248_320);
        assert_eq!(plan["shape"]["layers"], 10);
        assert_eq!(plan["shape"]["hidden"], 832);
        assert_eq!(plan["shape"]["mlp_hidden"], 2240);
        assert_eq!(plan["chosen"]["batch_size"], 8);
        assert_eq!(plan["chosen"]["seq_len"], 512);
        assert_eq!(plan["chosen"]["checkpoint_blocks"], false);
        assert_eq!(plan["grad_accum"], 1);
        assert_eq!(plan["estimated_peak_mib"], 4403);
        assert_eq!(plan["fits"], true);
        assert_eq!(plan["budget_mib"].to_string(), budget);
        assert_eq!(
            plan["train_command"],
            "ferrotensor pretrain --data corpus.txt --out outputs/run --params 100000000 \
             --tokenizer bpe --vocab-size 8192 --context 512 --seq-len 512 --batch-size 8 \
             --grad-accum 1 --json"
        );
    }
}

/// The 1b preset takes batch 1 x accumulation 8 on 23,028 MiB when the margin
/// is the measured 15 percent (a Vulkan GPU with memory of its own), and is
/// refused with exit code 2 on 8,192 MiB.
#[test]
fn plan_task_pretrain_splits_the_1b_step_and_refuses_a_small_budget() {
    let plan = json_of(&plan_pretrain("1b", "23028"));
    if plan["margin"] == 0.15 {
        assert_eq!(plan["chosen"]["batch_size"], 1);
        assert_eq!(plan["grad_accum"], 8);
        assert_eq!(plan["chosen"]["checkpoint_blocks"], false);
        assert_eq!(plan["estimated_peak_mib"], 18_125);
        assert_eq!(plan["needed_budget_mib"], 22_194);
        assert_eq!(plan["fits"], true);
    }
    let out = plan_pretrain("1b", "8192");
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    let refused: Value = serde_json::from_slice(&out.stdout).expect("one JSON object");
    assert_eq!(refused["fits"], false);
    assert!(refused["notes"][0]
        .as_str()
        .expect("text")
        .contains("pass --force"));
}

/// `pretrain` and `plan --task pretrain` print the same refusal for the same
/// flags, whether the weights alone are too large (the floor) or no
/// configuration fits, and both name the largest `--params` that fits.
#[test]
fn pretrain_and_plan_print_the_same_refusal_for_the_same_flags() {
    let dir = common::TempDir::new("pretrain-plan-same-text");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let shape = [
        "--tokenizer",
        "bpe",
        "--vocab-size",
        "8192",
        "--context",
        "512",
        "--json",
    ];
    for (params, memory, extra) in [
        ("1b", "12000", vec![]),
        ("350m", "6000", vec![]),
        ("1b", "21000", vec!["--batch-size", "8"]),
    ] {
        let out = dir.path().join(format!("model-{params}-{memory}"));
        let mut train = vec![
            "pretrain",
            "--data",
            s(&corpus),
            "--out",
            s(&out),
            "--params",
            params,
            "--memory-mib",
            memory,
        ];
        train.extend(&extra);
        train.extend(shape);
        let mut plan = vec![
            "plan",
            "--task",
            "pretrain",
            "--params",
            params,
            "--memory-mib",
            memory,
        ];
        plan.extend(&extra);
        plan.extend(shape);
        let trained = ferrotensor(&train);
        let planned = ferrotensor(&plan);
        assert_eq!(trained.status.code(), Some(2), "{}", text(&trained.stderr));
        assert_eq!(planned.status.code(), Some(2), "{}", text(&planned.stderr));
        let refusal = json_error(&trained);
        let reported: Value = serde_json::from_slice(&planned.stdout).expect("one JSON object");
        assert_eq!(reported["notes"][0].as_str(), Some(refusal.as_str()));
        assert!(
            refusal.contains("the largest shape that fits is --params"),
            "{params} at {memory}: {refusal}"
        );
    }
}

/// `plan` refuses a flag of the other task with exit code 2 and names the
/// flag and the task, and a zero batch size or accumulation like `pretrain`.
#[test]
fn plan_refuses_the_flags_of_the_other_task_and_a_zero_batch() {
    let call = |args: &[&str]| {
        let mut full = vec!["plan", "--memory-mib", "8000", "--json"];
        full.extend(args);
        ferrotensor(&full)
    };
    for (args, flag, task) in [
        (vec!["--params", "1b"], "--params", "--task pretrain"),
        (vec!["--batch-size", "4"], "--batch-size", "--task pretrain"),
        (
            vec!["--precision", "f16-mixed"],
            "--precision",
            "--task pretrain",
        ),
        (
            vec!["--task", "pretrain", "--model", "m"],
            "--model",
            "--task sft",
        ),
        (
            vec!["--task", "pretrain", "--weights", "f32"],
            "--weights",
            "--task sft",
        ),
        (
            vec!["--task", "pretrain", "--lora-rank", "4"],
            "--lora-rank",
            "--task sft",
        ),
    ] {
        let out = call(&args);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{args:?}: {}",
            text(&out.stderr)
        );
        let error = json_error(&out);
        assert!(error.contains(flag), "{args:?}: {error}");
        assert!(error.contains(task), "{args:?}: {error}");
    }
    for zero in ["--batch-size", "--grad-accum"] {
        let out = call(&["--task", "pretrain", zero, "0"]);
        assert_eq!(out.status.code(), Some(2), "{zero}: {}", text(&out.stderr));
        assert!(json_error(&out).contains(zero), "{zero}");
    }
}

/// A given `--batch-size` is kept: the refusal names the smallest
/// configuration of that batch, not batch 1.
#[test]
fn a_given_batch_size_is_kept_in_the_refusal() {
    let dir = common::TempDir::new("pretrain-plan-pinned");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    let run = ferrotensor(&[
        "pretrain",
        "--data",
        s(&corpus),
        "--out",
        s(&out),
        "--params",
        "350m",
        "--context",
        "512",
        "--seq-len",
        "512",
        "--batch-size",
        "4",
        "--grad-accum",
        "2",
        "--memory-mib",
        "6000",
        "--json",
    ]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    let error = json_error(&run);
    assert!(
        error.contains("the smallest (--batch-size 4 with --checkpoint-blocks) needs"),
        "{error}"
    );
}

/// The default run of a model that fits the budget is the run that the flags
/// and defaults ask for, and the summary says so.
#[test]
#[ignore = "needs a GPU"]
fn a_run_that_fits_keeps_its_flags_and_the_summary_holds_the_plan() {
    let dir = common::TempDir::new("pretrain-plan-fits");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    let model = dir.path().join("model");
    let run = pretrain(
        &corpus,
        &model,
        &["--max-steps", "3", "--memory-mib", "6000"],
    );
    let summary = json_of(&run);
    assert_eq!(summary["chosen"]["batch_size"], 8);
    assert_eq!(summary["chosen"]["seq_len"], 64);
    assert_eq!(summary["chosen"]["precision"], "f32");
    assert_eq!(summary["chosen"]["checkpoint_blocks"], false);
    assert_eq!(summary["grad_accum"], 1);
    assert_eq!(summary["budget_mib"], 6000);
    assert_eq!(summary["fits"], true);
    let estimate = summary["estimated_peak_mib"].as_u64().expect("number");
    let measured = summary["measured_peak_mib"].as_u64().expect("number");
    // The pool adds 512 MiB that a model this small never fills, so only the
    // upper side of the documented band holds here: the estimate is not below
    // the measured peak. The band itself is held by the next test.
    assert!(
        estimate > 500 && estimate >= measured,
        "{estimate} {measured}"
    );
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("pretrain: micro-batch 8 x accumulation 1, checkpoint-blocks off"),
        "{stderr}"
    );
    assert!(stderr.contains("(as asked)"), "{stderr}");
}

/// The README says the estimate is at most 5% below and at most 10% above the
/// measured peak at 512 tokens. This holds it on the 100M preset with a BPE
/// vocabulary of 8,192, the shape that the fit used. It trains a 100M model, so
/// it runs only on a GPU with 8 GB or more and `FERROTENSOR_RUN_PLAN_BAND=1`.
#[test]
#[ignore = "needs a GPU with 8 GB"]
fn the_measured_peak_of_a_100m_run_is_within_the_documented_band_of_the_estimate() {
    if std::env::var("FERROTENSOR_RUN_PLAN_BAND").as_deref() != Ok("1") {
        eprintln!("skipped: set FERROTENSOR_RUN_PLAN_BAND=1 on a GPU with 8 GB or more");
        return;
    }
    let dir = common::TempDir::new("pretrain-plan-band");
    let corpus = dir.path().join("corpus.txt");
    // Words made of syllables in a fixed pseudo-random order, so that the BPE
    // has enough pairs to reach 8,192 tokens.
    let syllables = [
        "ba", "ke", "di", "mo", "tu", "ra", "sel", "vin", "go", "pha", "lu", "ne", "or", "zi",
        "qua", "ten", "ho", "wa", "yu", "fre",
    ];
    let mut state = 12345_u64;
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % n
    };
    let mut corpus_text = String::new();
    for _ in 0..60_000 {
        for _ in 0..=next(3) {
            corpus_text.push_str(syllables[next(syllables.len())]);
        }
        corpus_text.push(if next(12) == 0 { '\n' } else { ' ' });
    }
    std::fs::write(&corpus, corpus_text).expect("write corpus");
    let model = dir.path().join("model");
    let out = ferrotensor(&[
        "pretrain",
        "--data",
        s(&corpus),
        "--out",
        s(&model),
        "--params",
        "100m",
        "--tokenizer",
        "bpe",
        "--vocab-size",
        "8192",
        "--context",
        "512",
        "--seq-len",
        "512",
        "--max-steps",
        "8",
        "--json",
    ]);
    let summary = json_of(&out);
    assert_eq!(summary["chosen"]["batch_size"], 8);
    assert_eq!(summary["chosen"]["checkpoint_blocks"], false);
    let estimate = summary["estimated_peak_mib"].as_f64().expect("number");
    let measured = summary["measured_peak_mib"].as_f64().expect("number");
    let error = (estimate - measured) / measured;
    assert!(
        (-0.05..=0.10).contains(&error),
        "estimate {estimate} MiB, measured {measured} MiB, error {error:+.3}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn pretrain_learns_a_repeated_sentence_and_the_directory_reloads() {
    let dir = common::TempDir::new("pretrain-overfit");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    let model = dir.path().join("model");
    let summary = json_of(&pretrain(
        &corpus,
        &model,
        &[
            "--max-steps",
            "150",
            "--warmup-steps",
            "20",
            "--lr",
            "3e-3",
            "--log-every",
            "25",
        ],
    ));
    // 259 x 64 twice; per block four 64 x 64, three 256 x 64 and two norms
    // of 64; the final norm.
    assert_eq!(
        summary["parameters"],
        2 * 259 * 64 + 2 * (4 * 64 * 64 + 3 * 256 * 64 + 2 * 64) + 64
    );
    assert_eq!(summary["vocab_size"], 259);
    assert_eq!(summary["tokenizer"], "byte");
    assert_eq!(summary["optimizer"], "adamw");
    assert_eq!(
        summary["shape"],
        serde_json::json!({
            "layers": 2, "hidden": 64, "heads": 4, "mlp_hidden": 256, "context": 64
        })
    );
    assert_eq!(summary["steps"], 150);
    let first = summary["first_loss"].as_f64().expect("first loss");
    let last = summary["final_loss"].as_f64().expect("final loss");
    eprintln!("pretrain loss: first logged {first:.4}, final {last:.4}");
    // Uniform guessing over 259 tokens costs ln 259 = 5.56. This test on
    // software Vulkan logged 3.91 at step 25, 0.041 at step 75 and 0.0114 at
    // step 150; the bound, 2% of ln 259 (0.111), leaves about a tenfold
    // margin and still fails a model that has not memorised the sentence.
    assert!(first > 1.0, "first logged loss {first}");
    assert!(last < 0.02 * 259f64.ln(), "final loss {last}");
    for file in [
        "config.json",
        "tokenizer.json",
        "model.safetensors",
        "tokens.bin",
        "trained_weights.safetensors",
    ] {
        assert!(model.join(file).is_file(), "{file}");
    }
    assert_eq!(
        std::fs::metadata(model.join("tokens.bin"))
            .expect("tokens.bin")
            .len(),
        4 * SENTENCE.len() as u64 * 100
    );

    let generated = json_of(&ferrotensor(&[
        "generate",
        "--model",
        s(&model),
        "--raw",
        "--prompt",
        "the quick brown",
        "--temperature",
        "0",
        "--max-new-tokens",
        "10",
        "--f32-weights",
        "--json",
    ]));
    let continuation = generated["text"].as_str().expect("text");
    eprintln!("greedy continuation: {continuation:?}");
    assert!(
        continuation.starts_with(" fox jum"),
        "continuation {continuation:?}"
    );

    // The trained weights as `train` saved them, applied on top of the
    // exported directory, and the exported directory alone, give one loss.
    let eval = |extra: &[&str]| {
        let tokens = model.join("tokens.bin");
        let mut args = vec![
            "eval",
            "--model",
            s(&model),
            "--data",
            s(&tokens),
            "--task",
            "pretrain",
            "--seq-len",
            "64",
            "--max-samples",
            "8",
            "--f32-weights",
            "--json",
        ];
        args.extend_from_slice(extra);
        json_of(&ferrotensor(&args))["loss"]
            .as_f64()
            .expect("eval loss")
    };
    let exported = eval(&[]);
    let trained = model.join("trained_weights.safetensors");
    let in_training_layout = eval(&["--lora", s(&trained)]);
    eprintln!("eval loss: exported {exported:.6}, trained weights {in_training_layout:.6}");
    assert!(
        (exported - in_training_layout).abs() < 1e-5,
        "exported {exported}, trained {in_training_layout}"
    );
    assert!(exported < 0.02 * 259f64.ln(), "exported loss {exported}");
}

/// With a learned BPE tokenizer the model memorises the sentence, `generate`
/// decodes its continuation, and a resume reuses the saved tokenizer.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_with_bpe_learns_a_repeated_sentence_and_resume_keeps_the_tokenizer() {
    let dir = common::TempDir::new("pretrain-bpe");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    let model = dir.path().join("model");
    let bpe = [
        "--tokenizer",
        "bpe",
        "--vocab-size",
        "288",
        "--max-steps",
        "150",
        "--warmup-steps",
        "20",
        "--lr",
        "3e-3",
        "--log-every",
        "1",
    ];
    let run = pretrain(&corpus, &model, &bpe);
    assert!(text(&run.stderr).contains("bpe:    288 tokens learned"));
    let summary = json_of(&run);
    assert_eq!(summary["vocab_size"], 288);
    assert_eq!(summary["tokenizer"], "bpe");
    assert_eq!(summary["steps"], 150);
    let first = summary["first_loss"].as_f64().expect("first loss");
    let last = summary["final_loss"].as_f64().expect("final loss");
    eprintln!("bpe pretrain loss: first {first:.4}, final {last:.4}");
    // Random weights guess near uniformly, ln 288 = 5.66; every token of the
    // sentence follows from the one before it, so the model can drive the
    // loss to near zero.
    assert!(first > 0.5 * 288f64.ln(), "first loss {first}");
    assert!(last < 0.02 * 288f64.ln(), "final loss {last}");
    let config: Value =
        serde_json::from_slice(&std::fs::read(model.join("config.json")).expect("config.json"))
            .expect("config JSON");
    assert_eq!(config["vocab_size"], 288);

    // Ten tokens cover at least ten bytes, so at least " fox jum".
    let generated = json_of(&ferrotensor(&[
        "generate",
        "--model",
        s(&model),
        "--raw",
        "--prompt",
        "the quick brown",
        "--temperature",
        "0",
        "--max-new-tokens",
        "10",
        "--f32-weights",
        "--json",
    ]));
    let continuation = generated["text"].as_str().expect("text");
    eprintln!("bpe greedy continuation: {continuation:?}");
    assert!(
        continuation.starts_with(" fox jum"),
        "continuation {continuation:?}"
    );

    let tokenizer = std::fs::read(model.join("tokenizer.json")).expect("tokenizer.json");
    let byte_flags = pretrain(&corpus, &model, &["--resume"]);
    assert_eq!(byte_flags.status.code(), Some(2));
    assert!(
        json_error(&byte_flags).contains("has 288 tokens and the flags ask for 259"),
        "{}",
        text(&byte_flags.stdout)
    );
    let mut resume = bpe.to_vec();
    resume.push("--resume");
    let resumed = pretrain(&corpus, &model, &resume);
    let stderr = text(&resumed.stderr);
    assert_eq!(json_of(&resumed)["steps"], 150, "{stderr}");
    assert!(
        !stderr.contains("bpe:"),
        "a resume learns nothing: {stderr}"
    );
    assert_eq!(
        std::fs::read(model.join("tokenizer.json")).expect("tokenizer.json"),
        tokenizer
    );
}

#[test]
#[ignore = "needs a GPU"]
fn resume_continues_the_run_in_the_same_directory() {
    let dir = common::TempDir::new("pretrain-resume");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(20)).expect("write corpus");
    let model = dir.path().join("model");
    let first = json_of(&pretrain(&corpus, &model, &["--max-steps", "2"]));
    assert_eq!(first["steps"], 2);
    let resumed = pretrain(&corpus, &model, &["--max-steps", "4", "--resume"]);
    let stderr = text(&resumed.stderr);
    assert_eq!(json_of(&resumed)["steps"], 4);
    assert!(stderr.contains("continuing at step 2"), "{stderr}");
    assert!(
        !stderr.contains("init:"),
        "a resume keeps the model: {stderr}"
    );
}

/// A run stopped after its last checkpoint and before the export, as an
/// interrupt leaves it: `generate` refuses the directory instead of loading
/// random weights, and a resume at the saved step trains nothing and
/// exports the saved weights.
#[test]
#[ignore = "needs a GPU"]
fn resume_at_the_saved_step_exports_an_interrupted_run() {
    let dir = common::TempDir::new("pretrain-interrupted");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(20)).expect("write corpus");
    let model = dir.path().join("model");
    assert_eq!(
        json_of(&pretrain(&corpus, &model, &["--max-steps", "2"]))["steps"],
        2
    );
    let weights = model.join("model.safetensors");
    std::fs::remove_file(&weights).expect("remove the export");
    let metrics = std::fs::read(model.join("metrics.jsonl")).expect("metrics");

    let refused = ferrotensor(&[
        "generate",
        "--model",
        s(&model),
        "--raw",
        "--prompt",
        "the",
        "--json",
    ]);
    assert!(json_error(&refused).contains("pretrain --resume"));

    let recovered = pretrain(&corpus, &model, &["--max-steps", "2", "--resume"]);
    let stderr = text(&recovered.stderr);
    // Before the fix the loop took one more step (3) after skipping the
    // batches it had already seen.
    assert_eq!(json_of(&recovered)["steps"], 2, "{stderr}");
    assert!(stderr.contains("continuing at step 2"), "{stderr}");
    assert!(weights.is_file(), "{stderr}");
    assert_eq!(
        std::fs::read(model.join("metrics.jsonl")).expect("metrics"),
        metrics,
        "a resume at the saved step logs no step"
    );

    let eval = |extra: &[&str]| {
        let tokens = model.join("tokens.bin");
        let mut args = vec![
            "eval",
            "--model",
            s(&model),
            "--data",
            s(&tokens),
            "--task",
            "pretrain",
            "--seq-len",
            "64",
            "--max-samples",
            "4",
            "--f32-weights",
            "--json",
        ];
        args.extend_from_slice(extra);
        json_of(&ferrotensor(&args))["loss"]
            .as_f64()
            .expect("eval loss")
    };
    let exported = eval(&[]);
    let trained = model.join("trained_weights.safetensors");
    let in_training_layout = eval(&["--lora", s(&trained)]);
    assert!(
        (exported - in_training_layout).abs() < 1e-5,
        "exported {exported}, trained {in_training_layout}"
    );
}

/// Muon trains the tiny model on the repeated sentence: the loss falls well
/// below its first logged value, the summary names the optimizer, and the
/// run says how it split the weights. The loss check alone could pass with
/// only the AdamW tensors learning; the f64 reference tests in
/// `ferrotensor-autograd/tests/muon.rs` show the Muon rule itself.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_with_muon_lowers_the_loss() {
    let dir = common::TempDir::new("pretrain-muon");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    let model = dir.path().join("model");
    let run = pretrain(
        &corpus,
        &model,
        &[
            "--optimizer",
            "muon",
            "--max-steps",
            "150",
            "--warmup-steps",
            "20",
            "--lr",
            "3e-3",
            "--log-every",
            "10",
        ],
    );
    let stderr = text(&run.stderr);
    let summary = json_of(&run);
    assert_eq!(summary["optimizer"], "muon");
    // Per block the four attention and three MLP projections are matrices:
    // 2 blocks give 14. The embedding, the output head, two norms per block
    // and the final norm stay with AdamW: 7 tensors.
    assert!(
        stderr.contains("optimizer: muon on 14 projection matrices, adamw on 7 other tensors"),
        "{stderr}"
    );
    let first = summary["first_loss"].as_f64().expect("first loss");
    let last = summary["final_loss"].as_f64().expect("final loss");
    eprintln!("muon loss: first logged {first:.4}, final {last:.4}");
    // The first logged loss is the mean of the first 10 steps. Guessing over
    // 259 tokens costs ln 259 = 5.56, so it starts above 1. The bound is
    // half of the first logged value; it fails an optimizer that does not
    // learn the sentence.
    assert!(first > 1.0, "first logged loss {first}");
    assert!(last < 0.5 * first, "first {first}, final {last}");
}

/// A resume needs the optimizer of the first run: the state of the other
/// one is refused with exit code 2, and the same one continues the run.
#[test]
#[ignore = "needs a GPU"]
fn resume_needs_the_same_optimizer() {
    let dir = common::TempDir::new("pretrain-muon-resume");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(20)).expect("write corpus");
    let model = dir.path().join("model");
    let first = json_of(&pretrain(
        &corpus,
        &model,
        &["--optimizer", "muon", "--max-steps", "2"],
    ));
    assert_eq!(first["steps"], 2);

    let wrong = pretrain(&corpus, &model, &["--max-steps", "4", "--resume"]);
    assert_eq!(wrong.status.code(), Some(2), "{}", text(&wrong.stderr));
    let error = json_error(&wrong);
    assert!(
        error.contains("holds the state of muon") && error.contains("--optimizer adamw"),
        "{error}"
    );

    let resumed = pretrain(
        &corpus,
        &model,
        &["--optimizer", "muon", "--max-steps", "4", "--resume"],
    );
    let stderr = text(&resumed.stderr);
    let summary = json_of(&resumed);
    assert_eq!(summary["steps"], 4);
    assert_eq!(summary["optimizer"], "muon");
    assert!(stderr.contains("continuing at step 2"), "{stderr}");
}

/// The default rates of `pretrain --optimizer muon`, and the weight decay of
/// the run that is compared with them: large, so that a lost decay shows.
const HOST_ADAMW_LR: f64 = 3e-4;
const HOST_MUON_LR: f64 = 0.02;
const HOST_DECAY: f64 = 1.0;

/// Muon and AdamW in f64 on the host, as their references write them, for a
/// trainer that hands over clipped gradients and the scheduled rate. The test
/// names the matrices, so neither the rule nor the split comes from the code
/// under test.
struct HostMuon {
    ctx: Arc<WgpuContext>,
    /// The weights that take Muon, by the address of their data.
    matrices: HashSet<usize>,
    /// The AdamW rate in force.
    lr: f32,
    steps: i32,
    momentum: HashMap<usize, Vec<f64>>,
    moments: HashMap<usize, (Vec<f64>, Vec<f64>)>,
}

fn host(ctx: &Arc<WgpuContext>, tensor: &UnifiedTensor) -> Vec<f64> {
    let values = pollster::block_on(tensor.to_vec(ctx)).expect("readback");
    values.into_iter().map(f64::from).collect()
}

/// `a` (m x k) times `b` (k x n).
fn host_matmul(a: &[f64], b: &[f64], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                out[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    out
}

/// Muon's five quintic Newton-Schulz iterations on `u` (rows x cols) divided
/// by its norm, worked with the short side first.
fn host_newton_schulz(u: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let (r, c) = (rows.min(cols), rows.max(cols));
    let at = |i: usize, j: usize| {
        if rows > cols {
            j * cols + i
        } else {
            i * cols + j
        }
    };
    let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x: Vec<f64> = (0..r * c)
        .map(|k| u[at(k / c, k % c)] / (norm + 1e-7))
        .collect();
    for _ in 0..5 {
        let transposed: Vec<f64> = (0..c * r).map(|k| x[(k % r) * c + k / r]).collect();
        let gram = host_matmul(&x, &transposed, (r, c, r));
        let squared = host_matmul(&gram, &gram, (r, r, r));
        let poly: Vec<f64> = gram
            .iter()
            .zip(&squared)
            .map(|(g, g2)| -4.775 * g + 2.0315 * g2)
            .collect();
        let step = host_matmul(&poly, &x, (r, r, c));
        x = x.iter().zip(&step).map(|(x, s)| 3.4445 * x + s).collect();
    }
    let mut out = vec![0.0; u.len()];
    for i in 0..r {
        for j in 0..c {
            out[at(i, j)] = x[i * c + j];
        }
    }
    out
}

impl Optimizer for HostMuon {
    fn step(&mut self, params: &[Tensor]) {
        self.steps += 1;
        let lr = f64::from(self.lr);
        for param in params {
            let Some(grad) = param.grad.borrow().clone() else {
                continue;
            };
            let key = Arc::as_ptr(&param.data) as usize;
            let mut w = host(&self.ctx, &param.data);
            let g = host(&self.ctx, &grad);
            if self.matrices.contains(&key) {
                // Weights are [inputs, outputs]; the iteration gives the same
                // result either way round, the shape factor does not.
                let (rows, cols) = (param.data.shape[0], param.data.shape[1]);
                let m = self
                    .momentum
                    .entry(key)
                    .or_insert_with(|| vec![0.0; g.len()]);
                for (m, g) in m.iter_mut().zip(&g) {
                    *m = 0.95 * *m + 0.05 * g;
                }
                let nesterov: Vec<f64> = g
                    .iter()
                    .zip(m.iter())
                    .map(|(g, m)| 0.05 * g + 0.95 * m)
                    .collect();
                let rate = HOST_MUON_LR * lr / HOST_ADAMW_LR;
                let scaled = rate * (cols as f64 / rows as f64).max(1.0).sqrt();
                for (w, o) in w.iter_mut().zip(host_newton_schulz(&nesterov, rows, cols)) {
                    *w = *w * (1.0 - rate * HOST_DECAY) - scaled * o;
                }
            } else {
                let decay = if param.data.shape.len() >= 2 {
                    HOST_DECAY
                } else {
                    0.0
                };
                let (m, v) = self
                    .moments
                    .entry(key)
                    .or_insert_with(|| (vec![0.0; g.len()], vec![0.0; g.len()]));
                let c1 = 1.0 - 0.9f64.powi(self.steps);
                let c2 = 1.0 - 0.999f64.powi(self.steps);
                for (((w, g), m), v) in w.iter_mut().zip(&g).zip(m).zip(v) {
                    *m = 0.9 * *m + 0.1 * g;
                    *v = 0.999 * *v + 0.001 * g * g;
                    *w -= lr * (*m / c1 / ((*v / c2).sqrt() + 1e-8) + decay * *w);
                }
            }
            let bytes: Vec<u8> = w.iter().flat_map(|&w| (w as f32).to_le_bytes()).collect();
            param.data.write_data(&self.ctx, &bytes);
        }
    }

    fn zero_grad(&mut self, params: &[Tensor]) {
        params.iter().for_each(Tensor::zero_grad);
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// The model in `dir` in f32 with every weight trainable, as `pretrain`
/// trains it.
fn full_model(ctx: &Arc<WgpuContext>, engine: &Arc<ComputeEngine>, dir: &Path) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config)
        .with_trainable_base(true)
        .with_f16_weights(false)
        .build()
        .expect("build")
        .with_trainable_base_weights(|_| true)
        .expect("train every weight")
}

/// Three optimizer steps of `pretrain --optimizer muon` at its default rates
/// against the same three steps with `HostMuon` as the optimizer. Another
/// step size, another share of the schedule or another split between the two
/// optimizers moves the weights.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_with_muon_takes_the_steps_of_the_host_reference() {
    let dir = common::TempDir::new("pretrain-muon-reference");
    // 46 bytes with a period of 15: three windows of 16 tokens, all alike, so
    // the order in which the run takes them does not matter.
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, "abcdefghijklmno".repeat(3) + "a").expect("write corpus");
    let model = dir.path().join("model");
    let summary = json_of(&pretrain(
        &corpus,
        &model,
        &[
            "--optimizer",
            "muon",
            "--max-steps",
            "3",
            "--warmup-steps",
            "0",
            "--weight-decay",
            "1",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--seq-len",
            "16",
        ],
    ));
    assert_eq!(summary["steps"], 3);

    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = Arc::new(ComputeEngine::new(&ctx));
    let windows = TextDataset::from_token_bin(model.join("tokens.bin"), 16).expect("tokens");
    assert_eq!(windows.len(), 3);
    let (inputs, targets) = windows.get(0);
    for i in 1..windows.len() {
        assert_eq!(windows.get(i), (inputs.clone(), targets.clone()));
    }

    let reference = full_model(&ctx, &engine, &model.join("init"));
    let named = reference.named_params();
    let mut names: Vec<&String> = named.keys().collect();
    names.sort();
    let params: Vec<Tensor> = names.iter().map(|&name| named[name].clone()).collect();
    let matrices: HashSet<usize> = (0..2)
        .flat_map(|layer| {
            [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ]
            .map(|part| format!("model.layers.{layer}.{part}.weight"))
        })
        .map(|name| Arc::as_ptr(&named[&name].data) as usize)
        .collect();
    let optimizer = HostMuon {
        ctx: ctx.clone(),
        matrices,
        lr: HOST_ADAMW_LR as f32,
        steps: 0,
        momentum: HashMap::new(),
        moments: HashMap::new(),
    };
    let schedule = WarmupCosineScheduler::new(3e-4, 3e-5, 0, 3);
    let mut trainer = Trainer::new(reference, Box::new(optimizer), ctx.clone(), engine.clone())
        .with_clip_grad_norm(1.0)
        .with_lr_scheduler(Box::new(schedule));
    if engine.coop_matmul_active() {
        trainer = trainer.with_grad_scaler(GradScaler::new());
    }
    for _ in 0..3 {
        trainer
            .train_step(&inputs, &targets, &params)
            .expect("reference step");
    }

    let trained = full_model(&ctx, &engine, &model).named_params();
    assert_eq!(trained.len(), named.len());
    for name in names {
        let got = host(&ctx, &trained[name].data);
        let want = host(&ctx, &named[name].data);
        assert_eq!(got.len(), want.len(), "{name}");
        // A NaN would drop out of the maximum below and pass.
        assert!(got.iter().all(|v| v.is_finite()), "{name}: not finite");
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        // A step moves a weight by some 1e-3; f32 rounding is under 1e-6.
        assert!(worst <= 1e-5, "{name}: off by {worst:e}");
    }
}

/// An unknown `--precision` is a usage error: exit code 2, the accepted
/// names on stderr, nothing written.
#[test]
fn an_unknown_precision_exits_with_2() {
    let dir = common::TempDir::new("pretrain-precision-flag");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(4)).expect("write corpus");
    let model = dir.path().join("model");
    let run = pretrain(&corpus, &model, &["--precision", "bf16"]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("f32") && stderr.contains("f16-mixed"),
        "{stderr}"
    );
    assert!(!model.exists(), "nothing is written for a usage error");
}

/// With `--precision f16-mixed` the tiny model learns the repeated sentence
/// as it does in f32: the loss falls below half of its first logged value.
/// The summary names the precision and counts the f16 copies (the seven
/// projections of each of two blocks, and the head), and the loss scaler
/// reports its state. A default run has `"precision": "f32"` and no copies.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_f16_mixed_lowers_the_loss() {
    let dir = common::TempDir::new("pretrain-mixed");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    let model = dir.path().join("model");
    let run = pretrain(
        &corpus,
        &model,
        &[
            "--precision",
            "f16-mixed",
            "--max-steps",
            "150",
            "--warmup-steps",
            "20",
            "--lr",
            "3e-3",
            "--log-every",
            "10",
        ],
    );
    let summary = json_of(&run);
    assert_eq!(summary["precision"], "f16-mixed");
    assert_eq!(summary["f16_tensors"], 15);
    let scaler = &summary["loss_scaler"];
    assert!(scaler["scale"].as_f64().expect("scale") >= 1.0, "{scaler}");
    let skipped = scaler["skipped_steps"].as_u64().expect("skipped steps");
    assert!(skipped < 75, "{skipped} of 150 steps were skipped");
    let first = summary["first_loss"].as_f64().expect("first loss");
    let last = summary["final_loss"].as_f64().expect("final loss");
    eprintln!("f16-mixed loss: first logged {first:.4}, final {last:.4}");
    assert!(first > 1.0, "first logged loss {first}");
    assert!(last < 0.5 * first, "first {first}, final {last}");

    let plain_dir = dir.path().join("plain");
    let plain = json_of(&pretrain(&corpus, &plain_dir, &["--max-steps", "2"]));
    assert_eq!(plain["precision"], "f32");
    assert!(plain.get("f16_tensors").is_none(), "{plain}");
}

/// Muon steps the f32 masters under `f16-mixed`: the loss falls below half
/// of its first logged value, as in the f32 Muon run.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_with_muon_and_f16_mixed_lowers_the_loss() {
    let dir = common::TempDir::new("pretrain-muon-mixed");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    let model = dir.path().join("model");
    let run = pretrain(
        &corpus,
        &model,
        &[
            "--optimizer",
            "muon",
            "--precision",
            "f16-mixed",
            "--max-steps",
            "150",
            "--warmup-steps",
            "20",
            "--lr",
            "3e-3",
            "--log-every",
            "10",
        ],
    );
    let summary = json_of(&run);
    assert_eq!(summary["optimizer"], "muon");
    assert_eq!(summary["precision"], "f16-mixed");
    assert_eq!(summary["f16_tensors"], 15);
    let first = summary["first_loss"].as_f64().expect("first loss");
    let last = summary["final_loss"].as_f64().expect("final loss");
    eprintln!("muon f16-mixed loss: first logged {first:.4}, final {last:.4}");
    assert!(first > 1.0, "first logged loss {first}");
    assert!(last < 0.5 * first, "first {first}, final {last}");
}

/// 250 Muon steps in each precision: every step's loss and every saved weight
/// is finite.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_with_muon_stays_finite_for_250_steps_in_f32_and_f16_mixed() {
    let dir = common::TempDir::new("pretrain-muon-finite");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    for precision in ["f32", "f16-mixed"] {
        let model = dir.path().join(precision);
        let summary = json_of(&pretrain(
            &corpus,
            &model,
            &[
                "--optimizer",
                "muon",
                "--precision",
                precision,
                "--max-steps",
                "250",
                "--warmup-steps",
                "20",
                "--lr",
                "3e-3",
                "--log-every",
                "1",
            ],
        ));
        assert_eq!(summary["optimizer"], "muon", "{precision}");
        // Under f16-mixed the matmuls did read f16 copies of the weights.
        let copies = summary["f16_tensors"].as_u64();
        assert_eq!(
            copies,
            (precision == "f16-mixed").then_some(15),
            "{precision}"
        );
        let metrics = std::fs::read_to_string(model.join("metrics.jsonl")).expect("metrics");
        let losses: Vec<Option<f64>> = metrics
            .lines()
            .map(|line| {
                let row: Value = serde_json::from_str(line).expect("a metrics row");
                // JSON has no NaN or infinity: such a loss is written null.
                row["loss"].as_f64()
            })
            .collect();
        assert_eq!(losses.len(), 250, "{precision}");
        assert!(
            losses.iter().all(|l| l.is_some_and(f64::is_finite)),
            "{precision}: {losses:?}"
        );
        // The loss scaler skips a step whose gradient is not finite, which the
        // losses and weights would not show. Only its first fit may skip.
        if precision == "f16-mixed" {
            let skipped = summary["loss_scaler"]["skipped_steps"].as_u64();
            assert!(
                skipped.is_some_and(|n| n <= 10),
                "{}",
                summary["loss_scaler"]
            );
        }
        let bytes = std::fs::read(model.join("model.safetensors")).expect("weights");
        let weights = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
        for (name, view) in weights.tensors() {
            assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name}");
            assert!(
                view.data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|b| f32::from_le_bytes(*b).is_finite()),
                "{precision}: {name} holds a value that is not finite"
            );
        }
        eprintln!(
            "muon {precision}: loss {:?} after 250 steps, loss scaler {}",
            losses.last(),
            summary["loss_scaler"]
        );
    }
}

/// `train` and `finetune` with `--optim muon` on a model that `pretrain` wrote.
/// The LoRA factors stay with AdamW, so a LoRA run has no matrix for Muon and
/// is refused; with --train-modules all the projections step with Muon at its
/// default rate and the rest with AdamW at the reference's 3e-4.
#[test]
#[ignore = "needs a GPU"]
fn train_and_finetune_with_muon_take_the_projections_and_refuse_a_lora_run() {
    let dir = common::TempDir::new("train-muon");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(100)).expect("write corpus");
    let model = dir.path().join("model");
    json_of(&pretrain(
        &corpus,
        &model,
        &["--max-steps", "2", "--warmup-steps", "1"],
    ));
    let data = dir.path().join("sft.jsonl");
    let row = "{\"prompt\": \"the quick\", \"response\": \" brown fox\"}\n";
    std::fs::write(&data, row.repeat(4)).expect("write data");
    let train = |command: &str, out: &Path, extra: &[&str]| {
        let mut args = vec![
            command,
            "--model",
            s(&model),
            "--data",
            s(&data),
            "--out",
            s(out),
            "--no-chat-template",
            "--optim",
            "muon",
            "--seq-len",
            "64",
            "--max-steps",
            "3",
            "--json",
        ];
        args.extend_from_slice(extra);
        ferrotensor(&args)
    };

    for command in ["train", "finetune"] {
        let lora = train(command, &dir.path().join(format!("{command}-lora")), &[]);
        assert_eq!(lora.status.code(), Some(2), "{}", text(&lora.stderr));
        let error = json_error(&lora);
        assert!(error.contains("--train-modules all"), "{command}: {error}");

        let out = dir.path().join(format!("{command}-all"));
        let run = train(command, &out, &["--train-modules", "all"]);
        let stderr = text(&run.stderr);
        let summary = json_of(&run);
        // 14 projections in 2 blocks; the output head, two norms per block and
        // the final norm stay with AdamW. `all` leaves the embedding frozen.
        assert!(
            stderr.contains(
                "optimizer: muon on 14 projection matrices, adamw on 6 other tensors \
                 (muon lr 0.02, adamw lr 0.0003)"
            ),
            "{command}: {stderr}"
        );
        let last = summary["final_loss"].as_f64().expect("final loss");
        assert!(last.is_finite(), "{command}: {summary}");
        assert!(out.join("trained_weights.safetensors").is_file());
    }
}

/// A resume keeps the precision of the first run: the other one is refused
/// with exit code 2, and the same one continues the run.
#[test]
#[ignore = "needs a GPU"]
fn resume_needs_the_same_precision() {
    let dir = common::TempDir::new("pretrain-mixed-resume");
    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(20)).expect("write corpus");
    let model = dir.path().join("model");
    let first = json_of(&pretrain(
        &corpus,
        &model,
        &["--precision", "f16-mixed", "--max-steps", "2"],
    ));
    assert_eq!(first["steps"], 2);

    let wrong = pretrain(&corpus, &model, &["--max-steps", "4", "--resume"]);
    assert_eq!(wrong.status.code(), Some(2), "{}", text(&wrong.stderr));
    let error = json_error(&wrong);
    assert!(
        error.contains("--precision f16-mixed") && error.contains("asks for f32"),
        "{error}"
    );

    let resumed = pretrain(
        &corpus,
        &model,
        &["--precision", "f16-mixed", "--max-steps", "4", "--resume"],
    );
    let stderr = text(&resumed.stderr);
    let summary = json_of(&resumed);
    assert_eq!(summary["steps"], 4);
    assert_eq!(summary["precision"], "f16-mixed");
    assert!(stderr.contains("continuing at step 2"), "{stderr}");
}

/// `rows` of `finetune`'s SFT format: "hi" and "who are you?" in turn,
/// `repeat` times each.
fn chat_rows(repeat: usize) -> String {
    let pair = "{\"prompt\": \"hi\", \"response\": \"hello there\"}\n\
                {\"prompt\": \"who are you?\", \"response\": \"i am ferro\"}\n";
    pair.repeat(repeat)
}

/// Row files that cannot train a chat model exit with 2 before anything is
/// written, and `--loss-on` belongs to row input only.
#[test]
fn unusable_chat_rows_and_loss_on_with_text_exit_with_2() {
    let dir = common::TempDir::new("pretrain-chat-flags");
    let missing_key = dir.path().join("bad.jsonl");
    std::fs::write(
        &missing_key,
        "{\"prompt\": \"a\", \"response\": \"b\"}\n{\"prompt\": \"x\"}\n",
    )
    .expect("write rows");
    let not_array = dir.path().join("bad.json");
    std::fs::write(&not_array, "{\"prompt\": \"a\", \"response\": \"b\"}").expect("write rows");
    let two_users = dir.path().join("two_users.jsonl");
    std::fs::write(
        &two_users,
        "{\"messages\": [{\"role\": \"user\", \"content\": \"a\"}, {\"role\": \"user\", \"content\": \"b\"}]}\n",
    )
    .expect("write rows");
    let not_utf8 = dir.path().join("latin.jsonl");
    let mut bytes = b"{\"prompt\": \"a\", \"response\": \"b\"}\n".to_vec();
    bytes.extend_from_slice(b"{\"prompt\": \"caf\xe9\", \"response\": \"b\"}\n");
    std::fs::write(&not_utf8, bytes).expect("write rows");
    // A broken first record never turns the file into text.
    let broken_first = dir.path().join("broken.jsonl");
    std::fs::write(
        &broken_first,
        "{\"prompt\": \"a\", \"respo\n{\"prompt\": \"a\", \"response\": \"b\"}\n",
    )
    .expect("write rows");
    let latin_first = dir.path().join("latin_first.jsonl");
    let mut bytes = b"{\"prompt\": \"caf\xe9\", \"response\": \"b\"}\n".to_vec();
    bytes.extend_from_slice(b"{\"prompt\": \"a\", \"response\": \"b\"}\n");
    std::fs::write(&latin_first, bytes).expect("write rows");
    let trailing_comma = dir.path().join("trailing.json");
    std::fs::write(
        &trailing_comma,
        "[{\"prompt\": \"a\", \"response\": \"b\"},]",
    )
    .expect("write rows");
    let blank_lines = dir.path().join("blank.jsonl");
    std::fs::write(&blank_lines, "\n \n\n").expect("write rows");
    let empty_array = dir.path().join("empty.json");
    std::fs::write(&empty_array, "[]").expect("write rows");
    let not_json = dir.path().join("not_json.json");
    std::fs::write(&not_json, "hello there").expect("write rows");
    let rows = dir.path().join("rows.jsonl");
    std::fs::write(&rows, chat_rows(2)).expect("write rows");
    let text_corpus = dir.path().join("corpus.txt");
    std::fs::write(&text_corpus, SENTENCE.repeat(4)).expect("write corpus");
    let out = dir.path().join("model");
    for (data, extra, message) in [
        (
            &not_utf8,
            &[][..],
            "latin.jsonl: line 2: cannot read it: stream did not contain valid UTF-8",
        ),
        (
            &missing_key,
            &[][..],
            "bad.jsonl: line 2: expected {\"prompt\": ..., \"response\": ...}",
        ),
        (
            &broken_first,
            &[][..],
            "broken.jsonl: line 1: expected {\"prompt\": ..., \"response\": ...}",
        ),
        (
            &latin_first,
            &[][..],
            "latin_first.jsonl: line 1: cannot read it: stream did not contain valid UTF-8",
        ),
        (&trailing_comma, &[][..], "trailing.json: trailing comma"),
        (&blank_lines, &[][..], "blank.jsonl: holds no usable examples"),
        (&empty_array, &[][..], "empty.json: holds no usable examples"),
        (&not_json, &[][..], "not_json.json: expected value"),
        (&not_array, &[][..], "bad.json: expected a JSON array of"),
        (
            &two_users,
            &[][..],
            "two_users.jsonl: line 1: \"messages\" must be an optional system message, then user and assistant in turn; message 2 is user, not assistant",
        ),
        (
            &rows,
            &["--tokenizer", "bpe", "--vocab-size", "261"][..],
            "--vocab-size 261 leaves no token to learn",
        ),
        (
            &rows,
            &["--loss-on", "everything"][..],
            "invalid value 'everything'",
        ),
        (
            &text_corpus,
            &["--loss-on", "all"][..],
            "--loss-on needs rows",
        ),
    ] {
        let run = pretrain(data, &out, extra);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{extra:?}: {}",
            text(&run.stderr)
        );
        if message.starts_with("invalid value") {
            // clap's usage error: text on stderr, nothing on stdout.
            assert!(text(&run.stderr).contains(message), "{}", text(&run.stderr));
        } else {
            let error = json_error(&run);
            assert!(error.contains(message), "{extra:?}: {error}");
        }
    }
    assert!(!out.exists(), "nothing is written for invalid input");
}

/// Run `ferrotensor chat` on `input`, one line per message, and return the
/// replies of its JSON lines.
fn chat_replies(model: &Path, input: &str) -> Vec<String> {
    use std::io::Write as _;
    use std::process::Stdio;
    let mut child = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args([
            "chat",
            "--model",
            s(model),
            "--temperature",
            "0",
            "--max-new-tokens",
            "24",
            "--f32-weights",
            "--json",
        ])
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
    let out = child.wait_with_output().expect("wait for chat");
    assert!(out.status.success(), "stderr: {}", text(&out.stderr));
    text(&out.stdout)
        .lines()
        .map(|line| {
            let reply: Value = serde_json::from_str(line).expect("one JSON object per line");
            reply["reply"].as_str().expect("reply").to_string()
        })
        .collect()
}

/// Rows in, a chat model out: `chat` answers with the trained replies, and
/// `finetune`, `eval` and `--resume` work on the directory as they do on any
/// model.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_on_chat_rows_gives_a_model_that_chat_finetune_and_eval_use() {
    let dir = common::TempDir::new("pretrain-chat");
    let rows = dir.path().join("rows.jsonl");
    std::fs::write(&rows, chat_rows(100)).expect("write rows");
    let model = dir.path().join("model");
    let flags = [
        "--max-steps",
        "200",
        "--warmup-steps",
        "20",
        "--lr",
        "3e-3",
        "--log-every",
        "50",
    ];
    let summary = json_of(&pretrain(&rows, &model, &flags));
    assert_eq!(summary["vocab_size"], 261);
    assert_eq!(summary["loss_on"], "response");
    let last = summary["final_loss"].as_f64().expect("final loss");
    eprintln!("chat pretrain: final loss {last:.4}");
    assert!(last < 0.3, "final loss {last}");
    // One mask byte per token.
    assert_eq!(
        std::fs::metadata(model.join("loss_mask.bin"))
            .expect("loss_mask.bin")
            .len()
            * 4,
        std::fs::metadata(model.join("tokens.bin"))
            .expect("tokens.bin")
            .len()
    );

    // Both messages in one conversation: the model answers each.
    let replies = chat_replies(&model, "hi\n/reset\nwho are you?\n");
    eprintln!("chat replies: {replies:?}");
    assert_eq!(replies, ["hello there", "i am ferro"]);

    let eval = json_of(&ferrotensor(&[
        "eval",
        "--model",
        s(&model),
        "--data",
        s(&rows),
        "--seq-len",
        "64",
        "--f32-weights",
        "--json",
    ]));
    assert_eq!(eval["examples"], 200);
    let loss = eval["loss"].as_f64().expect("eval loss");
    eprintln!("eval loss on the rows: {loss:.4}");
    assert!(loss < 0.3, "eval loss {loss}");

    let adapter_dir = dir.path().join("adapter");
    let finetune = json_of(&ferrotensor(&[
        "finetune",
        "--model",
        s(&model),
        "--data",
        s(&rows),
        "--out",
        s(&adapter_dir),
        "--seq-len",
        "64",
        "--max-steps",
        "5",
        "--json",
    ]));
    assert_eq!(finetune["steps"], 5);
    assert!(adapter_dir.join("lora_adapters.safetensors").is_file());

    let resumed = json_of(&pretrain(
        &rows,
        &model,
        &[
            "--max-steps",
            "210",
            "--warmup-steps",
            "20",
            "--lr",
            "3e-3",
            "--resume",
        ],
    ));
    assert_eq!(resumed["steps"], 210);
}

/// A byte-level run and a `--loss-on all` run write the same tokens and a
/// mask of ones; a text corpus writes no mask.
#[test]
#[ignore = "needs a GPU"]
fn loss_on_all_puts_the_loss_on_every_token_and_text_writes_no_mask() {
    let dir = common::TempDir::new("pretrain-chat-all");
    let rows = dir.path().join("rows.jsonl");
    std::fs::write(&rows, chat_rows(4)).expect("write rows");
    let flags = ["--max-steps", "2", "--warmup-steps", "1"];
    let response = dir.path().join("response");
    assert_eq!(
        json_of(&pretrain(&rows, &response, &flags))["loss_on"],
        "response"
    );
    let all = dir.path().join("all");
    let mut all_flags = flags.to_vec();
    all_flags.extend(["--loss-on", "all"]);
    assert_eq!(
        json_of(&pretrain(&rows, &all, &all_flags))["loss_on"],
        "all"
    );
    assert_eq!(
        std::fs::read(response.join("tokens.bin")).expect("tokens"),
        std::fs::read(all.join("tokens.bin")).expect("tokens")
    );
    let mask = std::fs::read(all.join("loss_mask.bin")).expect("mask");
    assert!(mask.iter().all(|&b| b == 1));
    let narrow = std::fs::read(response.join("loss_mask.bin")).expect("mask");
    assert_eq!(narrow.len(), mask.len());
    assert!(narrow.contains(&0) && narrow.contains(&1));

    let corpus = dir.path().join("corpus.txt");
    std::fs::write(&corpus, SENTENCE.repeat(20)).expect("write corpus");
    let text_run = dir.path().join("text");
    let summary = json_of(&pretrain(&corpus, &text_run, &["--max-steps", "2"]));
    assert!(summary.get("loss_on").is_none(), "{summary}");
    assert!(!text_run.join("loss_mask.bin").exists());
}

/// A `.json` or `.jsonl` file that is no rows file trains as text, as on develop: every byte of the
/// file is a token.
// An object with other keys also prints one note; a file of strings and a rows file print none.
#[test]
#[ignore = "needs a GPU"]
fn json_files_that_are_not_rows_train_as_text() {
    // Nine tokens are a short corpus: windows of 4 tokens, one at a time.
    const SHORT: [&str; 6] = ["--max-steps", "2", "--seq-len", "4", "--batch-size", "1"];
    let dir = common::TempDir::new("pretrain-json-text");
    let strings = dir.path().join("strings.json");
    std::fs::write(&strings, "[\"hello\"]").expect("write");
    let run = pretrain(&strings, &dir.path().join("a"), &SHORT);
    assert!(run.status.success(), "{}", text(&run.stderr));
    let tokens = std::fs::read(dir.path().join("a").join("tokens.bin")).expect("tokens");
    let ids: Vec<u32> = tokens
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert_eq!(ids, [94, 37, 107, 104, 111, 111, 114, 37, 96]);
    assert!(!dir.path().join("a").join("loss_mask.bin").exists());
    assert!(
        !text(&run.stderr).contains("plain text"),
        "{}",
        text(&run.stderr)
    );

    let other = dir.path().join("notes.jsonl");
    std::fs::write(&other, "{\"text\": \"hi\"}\n").expect("write");
    let run = pretrain(&other, &dir.path().join("b"), &SHORT);
    assert!(run.status.success(), "{}", text(&run.stderr));
    let stderr = text(&run.stderr);
    assert_eq!(
        stderr.matches("it is read as plain text").count(),
        1,
        "{stderr}"
    );
    assert!(
        stderr.contains("notes.jsonl starts with an object"),
        "{stderr}"
    );
    let size = std::fs::metadata(dir.path().join("b").join("tokens.bin")).expect("tokens");
    assert_eq!(size.len(), 4 * "{\"text\": \"hi\"}\n".len() as u64);
    assert!(!dir.path().join("b").join("loss_mask.bin").exists());
}

/// Conversation rows (`messages`) in, a chat model out: the second reply of
/// one `chat` session is the second assistant turn the model trained on, so
/// the loss reached every assistant turn and the rendering matches what
/// `chat` sends for a running conversation.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_on_conversation_rows_trains_every_assistant_turn() {
    let dir = common::TempDir::new("pretrain-messages");
    let row = "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}, \
               {\"role\": \"assistant\", \"content\": \"hello there\"}, \
               {\"role\": \"user\", \"content\": \"who are you?\"}, \
               {\"role\": \"assistant\", \"content\": \"i am ferro\"}]}\n";
    let rows = dir.path().join("train.messages.jsonl");
    std::fs::write(&rows, row.repeat(100)).expect("write rows");
    let model = dir.path().join("model");
    let flags = [
        "--max-steps",
        "200",
        "--warmup-steps",
        "20",
        "--lr",
        "3e-3",
        "--log-every",
        "50",
    ];
    let summary = json_of(&pretrain(&rows, &model, &flags));
    let last = summary["final_loss"].as_f64().expect("final loss");
    eprintln!("conversation pretrain: final loss {last:.4}");
    assert!(last < 0.3, "final loss {last}");
    let replies = chat_replies(&model, "hi\nwho are you?\n");
    eprintln!("conversation replies: {replies:?}");
    assert_eq!(replies, ["hello there", "i am ferro"]);
}
