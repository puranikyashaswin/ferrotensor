//! `--batches-per-pass` through the binary: one forward and backward pass over
//! several batches logs what one pass per batch logs, for `train`, `finetune`
//! and `pretrain`.

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use serde_json::Value;
use std::path::Path;
use std::process::Command;

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

/// What one run logged.
struct Run {
    /// `(step, loss)` of the training rows of metrics.jsonl.
    losses: Vec<(u64, f64)>,
    /// `(step, eval_loss)` of its evaluation rows.
    eval_losses: Vec<(u64, f64)>,
    /// The `--json` summary.
    summary: Value,
    stderr: String,
}

/// The variable that lets passes take memory for speed.
const HINT: &str = "FERROTENSOR_MEMORY_HINT";

/// Runs the binary with `args`, which must succeed, writing into `out`, with
/// the memory hint unset.
fn run(args: &[&str], out: &Path, extra: &[&str]) -> Run {
    run_hinted(None, args, out, extra)
}

/// [`run`] with the memory hint `hint`.
fn run_hinted(hint: Option<&str>, args: &[&str], out: &Path, extra: &[&str]) -> Run {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
    command
        .args(args)
        .args(["--out", s(out), "--json", "--log-every", "1"])
        .args(extra)
        .env_remove(HINT);
    if let Some(hint) = hint {
        command.env(HINT, hint);
    }
    let output = command.output().expect("run the ferrotensor binary");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {stderr}",
        String::from_utf8_lossy(&output.stdout)
    );
    let summary = serde_json::from_slice(&output.stdout).expect("one JSON object on stdout");
    let metrics = std::fs::read_to_string(out.join("metrics.jsonl")).expect("metrics.jsonl");
    let rows: Vec<Value> = metrics
        .lines()
        .map(|line| serde_json::from_str(line).expect("a JSON row"))
        .collect();
    let column = |name: &str| {
        rows.iter()
            .filter_map(|row| Some((row["step"].as_u64()?, row[name].as_f64()?)))
            .collect()
    };
    Run {
        losses: column("loss"),
        eval_losses: column("eval_loss"),
        summary,
        stderr,
    }
}

/// The same steps with losses within 1e-5 of each other, relative, or within
/// 5e-4 with cooperative matrices: on an L4, SmolLM2-1.7B's loss with 8 batches
/// per pass stayed within 3.8e-4 of one per pass over 60 steps (step 1:
/// 0.8341301679611206 against 0.8342909812927246), and within 2.9e-7 with them
/// off (0.8341430425643921 against 0.834142804145813).
fn assert_same(want: &Run, got: &Run, what: &str) {
    // The binary says when its matmuls run on cooperative matrices.
    let bound = if got.stderr.contains("matmuls: f16 cooperative matrices") {
        5e-4
    } else {
        1e-5
    };
    for (kind, want, got) in [
        ("loss", &want.losses, &got.losses),
        ("eval loss", &want.eval_losses, &got.eval_losses),
    ] {
        assert_eq!(want.len(), got.len(), "{what}: {kind} rows");
        for (&(step, w), &(other, g)) in want.iter().zip(got) {
            assert_eq!(step, other, "{what}: {kind}");
            assert!(
                (w - g).abs() <= bound * w.abs(),
                "{what}: {kind} at step {step}: {g} for {w}"
            );
        }
    }
}

/// The peak the line that chose the pass size estimated, in MiB.
fn chosen_peak(run: &Run) -> u64 {
    run.stderr
        .lines()
        .filter(|line| line.starts_with("batches per pass: "))
        .find_map(|line| line.split_once("(estimated peak "))
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .and_then(|peak| peak.parse().ok())
        .expect("a line with the estimated peak")
}

/// `count` prompts and responses of unlike length in the tiny tokenizer.
fn write_sft(path: &Path, count: usize, salt: usize) {
    let words = |from: usize, n: usize| {
        let words: Vec<String> = (0..n)
            .map(|i| format!("w{}", 4 + (from + i * 7) % (common::VOCAB - 6)))
            .collect();
        words.join(" ")
    };
    let lines: String = (0..count)
        .map(|e| {
            let prompt = words(e * 3 + salt, 1 + e * 5 % 9);
            let response = words(e * 11 + salt, 2 + e * 3 % 13);
            format!(
                "{}\n",
                serde_json::json!({ "prompt": prompt, "response": response })
            )
        })
        .collect();
    std::fs::write(path, lines).expect("write data");
}

/// A tiny model, 10 training examples and 4 held-out ones.
fn sft(tag: &str) -> (common::TempDir, Vec<String>) {
    let dir = common::TempDir::new(tag);
    common::write_tiny_llama(dir.path());
    common::write_tiny_tokenizer(dir.path());
    let data = dir.path().join("train.jsonl");
    let held_out = dir.path().join("eval.jsonl");
    write_sft(&data, 10, 0);
    write_sft(&held_out, 4, 29);
    let args = [
        "--model",
        s(dir.path()),
        "--data",
        s(&data),
        "--eval-data",
        s(&held_out),
        "--eval-every",
        "1",
        "--no-chat-template",
        "--seq-len",
        "32",
        "--max-steps",
        "3",
        "--lr",
        "1e-2",
        "--warmup-steps",
        "0",
        "--lora-rank",
        "4",
    ];
    let args = args.map(String::from).to_vec();
    (dir, args)
}

fn train<'a>(command: &'a str, args: &'a [String], more: &[&'a str]) -> Vec<&'a str> {
    let mut all = vec![command];
    all.extend(args.iter().map(String::as_str));
    all.extend_from_slice(more);
    all
}

/// 7 batches per step over 10 examples: 4 per pass leaves a pass of 3, and
/// the second and third steps cross the end of an epoch.
#[test]
#[ignore = "needs a GPU"]
fn train_logs_the_same_losses_with_merged_passes() {
    let (dir, args) = sft("pack-train");
    let args = train("train", &args, &["--grad-accum", "7", "--batch-size", "1"]);
    let out = |name: &str| dir.path().join(name);
    let one = run(&args, &out("one"), &["--batches-per-pass", "1"]);
    assert_eq!(one.losses.len(), 3, "{:?}", one.losses);
    assert_eq!(one.eval_losses.len(), 4, "{:?}", one.eval_losses);
    assert!(
        one.losses[0].1 != one.losses[2].1,
        "the steps train: {:?}",
        one.losses
    );
    assert!(one.summary["batches_per_pass"].is_null());
    assert!(
        one.stderr
            .contains("batches per pass: 1 (set with --batches-per-pass)"),
        "{}",
        one.stderr
    );

    let four = run(&args, &out("four"), &["--batches-per-pass", "4"]);
    assert_eq!(four.summary["batches_per_pass"], 4);
    // A merged pass runs the head over one batch's rows at a time.
    assert!(
        four.stderr.contains(
            "batches per pass: 4 (set with --batches-per-pass; the head in chunks of 32 rows)"
        ),
        "{}",
        four.stderr
    );
    assert_same(&one, &four, "4 batches per pass");

    // The default: a model this small fits a whole step in one pass.
    let auto = run(&args, &out("auto"), &[]);
    assert_eq!(auto.summary["batches_per_pass"], 7, "{}", auto.stderr);
    assert!(
        auto.stderr.contains("batches per pass: 7 (estimated peak "),
        "{}",
        auto.stderr
    );
    assert_same(&one, &auto, "automatic batches per pass");
}

/// Batches of 2 with and without length buckets: passes of 2 batches, then
/// the 1 batch left of the step.
#[test]
#[ignore = "needs a GPU"]
fn train_in_batches_logs_the_same_losses_with_merged_passes() {
    let (dir, args) = sft("pack-batches");
    let args = train("train", &args, &["--grad-accum", "3", "--batch-size", "2"]);
    let out = |name: &str| dir.path().join(name);
    for (tag, order) in [
        ("bucketed", &[][..]),
        ("shuffled", &["--no-length-buckets"]),
    ] {
        let extra = |k| [order, &["--batches-per-pass", k]].concat();
        let one = run(&args, &out(&format!("{tag}-1")), &extra("1"));
        let two = run(&args, &out(&format!("{tag}-2")), &extra("2"));
        assert_eq!(two.summary["batches_per_pass"], 2);
        assert_same(&one, &two, tag);
    }
}

/// `finetune` takes the same choice within its budget flag, and reports the
/// estimate of the passes it took.
#[test]
#[ignore = "needs a GPU"]
fn finetune_logs_the_same_losses_with_merged_passes() {
    let (dir, args) = sft("pack-finetune");
    let budget = [
        "--grad-accum",
        "4",
        "--batch-size",
        "1",
        "--memory-mib",
        "4096",
    ];
    let args = train("finetune", &args, &budget);
    let out = |name: &str| dir.path().join(name);
    let one = run(&args, &out("one"), &["--batches-per-pass", "1"]);
    let auto = run(&args, &out("auto"), &[]);
    assert!(
        auto.stderr.contains("batches per pass: 4 (estimated peak "),
        "{}",
        auto.stderr
    );
    assert!(
        auto.stderr
            .contains("that estimate is for passes of 4 batches"),
        "{}",
        auto.stderr
    );
    assert_eq!(auto.summary["estimated_peak_mib"], chosen_peak(&auto));
    assert_eq!(auto.summary["fits"], true);
    assert_same(&one, &auto, "finetune");
}

/// A pass of 1024 windows of 128 tokens binds more than the 128 MiB the
/// software adapter allows, so a hand-set 8 batches per pass is taken down to
/// what fits there, without a memory flag; a GPU that binds more takes 8.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_takes_a_hand_set_number_down_to_what_the_gpu_can_bind() {
    let dir = common::TempDir::new("pack-binding");
    let corpus = dir.path().join("corpus.txt");
    let text: String = (0..6000)
        .map(|i| format!("line {i}: the quick brown fox jumps over the lazy dog.\n"))
        .collect();
    std::fs::write(&corpus, text).expect("write corpus");
    let args = [
        "pretrain",
        "--data",
        s(&corpus),
        "--layers",
        "1",
        "--hidden",
        "16",
        "--heads",
        "2",
        "--context",
        "128",
        "--batch-size",
        "128",
        "--grad-accum",
        "8",
        "--max-steps",
        "1",
        "--warmup-steps",
        "0",
    ];
    let got = run(&args, &dir.path().join("out"), &["--batches-per-pass", "8"]);
    let k = got.summary["batches_per_pass"].as_u64().unwrap_or(1);
    let line = got
        .stderr
        .lines()
        .find(|line| line.starts_with("batches per pass: "))
        .expect("the line of the choice");
    let whole = "(set with --batches-per-pass; the head in chunks of 512 rows)";
    assert!(
        (k == 8 && line.ends_with(whole)) || (k < 8 && line.contains("binds at most")),
        "{line}"
    );
}

/// 64 batches of 64 windows with 16 heads: all of them in one pass would put
/// 4096 sequences, 65536 attention dispatch groups, over the 65535 a dimension
/// may have. So a pass takes 32 batches, asked for or chosen for speed. Chosen
/// within the memory hint it takes fewer.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_keeps_an_attention_dispatch_within_the_group_limit() {
    let dir = common::TempDir::new("pack-dispatch");
    let corpus = dir.path().join("corpus.txt");
    let text: String = (0..1500)
        .map(|i| format!("line {i}: the quick brown fox jumps over the lazy dog.\n"))
        .collect();
    std::fs::write(&corpus, text).expect("write corpus");
    let args = [
        "pretrain",
        "--data",
        s(&corpus),
        "--layers",
        "1",
        "--hidden",
        "64",
        "--heads",
        "16",
        "--context",
        "16",
        "--batch-size",
        "64",
        "--grad-accum",
        "64",
        "--max-steps",
        "2",
        "--lr",
        "1e-2",
        "--warmup-steps",
        "0",
    ];
    let out = |name: &str| dir.path().join(name);
    let one = run(&args, &out("one"), &["--batches-per-pass", "1"]);
    let speed = run_hinted(Some("performance"), &args, &out("auto"), &[]);
    let asked = run(&args, &out("asked"), &["--batches-per-pass", "64"]);
    for (tag, got) in [("auto for speed", &speed), ("asked", &asked)] {
        assert_eq!(got.summary["batches_per_pass"], 32, "{tag}: {}", got.stderr);
        assert_same(&one, got, tag);
    }
    let held = run(&args, &out("held"), &[]);
    let k = held.summary["batches_per_pass"].as_u64().unwrap_or(1);
    assert!(k > 1 && k < 32, "{}", held.stderr);
    assert_same(&one, &held, "auto within the memory hint");
}

/// `pretrain` of a model from a small text, with and without merged passes.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_logs_the_same_losses_with_merged_passes() {
    let dir = common::TempDir::new("pack-pretrain");
    let corpus = dir.path().join("corpus.txt");
    let text: String = (0..60)
        .map(|i| format!("line {i}: the quick brown fox jumps over the lazy dog.\n"))
        .collect();
    std::fs::write(&corpus, text).expect("write corpus");
    let args = [
        "pretrain",
        "--data",
        s(&corpus),
        "--layers",
        "2",
        "--hidden",
        "64",
        "--heads",
        "4",
        "--context",
        "64",
        "--batch-size",
        "1",
        "--grad-accum",
        "4",
        "--max-steps",
        "3",
        "--lr",
        "1e-2",
        "--warmup-steps",
        "0",
    ];
    let out = |name: &str| dir.path().join(name);
    let budget = ["--memory-mib", "4096"];
    let one = run(
        &args,
        &out("one"),
        &[&budget[..], &["--batches-per-pass", "1"]].concat(),
    );
    let auto = run(&args, &out("auto"), &budget);
    assert_eq!(one.losses.len(), 3, "{:?}", one.losses);
    assert!(
        auto.stderr.contains("batches per pass: 4 (estimated peak "),
        "{}",
        auto.stderr
    );
    assert_eq!(auto.summary["estimated_peak_mib"], chosen_peak(&auto));
    assert_same(&one, &auto, "pretrain");
}
