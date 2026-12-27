//! `--resume` goes on with the data the first run had not read: past the window
//! of a skipped optimizer step, and from inside a batch.
//!
//! The GPU tests are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-cli --test resume -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use std::path::Path;
use std::process::{Command, Output};

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

/// Run `train --lora-rank 4 --max-steps steps` on `data` with a log line a
/// step, and return what it wrote to stderr.
fn train(model: &Path, data: &Path, out: &Path, steps: usize, extra: &[&str]) -> String {
    let steps = steps.to_string();
    let mut args = vec![
        "train",
        "--model",
        s(model),
        "--data",
        s(data),
        "--out",
        s(out),
        "--seq-len",
        "16",
        "--log-every",
        "1",
        "--lora-rank",
        "4",
        "--max-steps",
        &steps,
    ];
    args.extend_from_slice(extra);
    let run: Output = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(&args)
        .output()
        .expect("run the ferrotensor binary");
    let stderr = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(
        run.status.success(),
        "stdout: {}\nstderr: {stderr}",
        String::from_utf8_lossy(&run.stdout)
    );
    stderr
}

/// The supervised tokens of every step in `metrics.jsonl`, by step number. A
/// step whose window had a NaN loss logs a null loss.
fn tokens_by_step(out: &Path) -> Vec<(u64, u64)> {
    let metrics = std::fs::read_to_string(out.join("metrics.jsonl")).expect("metrics");
    metrics
        .lines()
        .map(|line| {
            let row: serde_json::Value = serde_json::from_str(line).expect("metrics line");
            (
                row["step"].as_u64().expect("step"),
                row["tokens"].as_u64().expect("tokens"),
            )
        })
        .collect()
}

/// `words` words from `w4` on.
fn words(words: usize) -> String {
    (4..4 + words)
        .map(|w| format!("w{w}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Rows of responses of 2, 3, ... words, so the tokens of a step name the rows
/// it trained. `poisoned` puts an unknown word in that row's prompt.
fn write_rows(path: &Path, rows: usize, poisoned: Option<usize>) {
    let lines: String = (0..rows)
        .map(|row| {
            let prompt = if poisoned == Some(row) { "zzz" } else { "w4" };
            format!(
                "{{\"prompt\": \"{prompt}\", \"response\": \"{}\"}}\n",
                words(row + 2)
            )
        })
        .collect();
    std::fs::write(path, lines).expect("write rows");
}

/// Preference pairs whose chosen responses are those of [`write_rows`].
fn write_pairs(path: &Path, pairs: usize) {
    let lines: String = (0..pairs)
        .map(|pair| {
            format!(
                "{{\"prompt\": \"w4\", \"chosen\": \"{}\", \"rejected\": \"w5 w6\"}}\n",
                words(pair + 2)
            )
        })
        .collect();
    std::fs::write(path, lines).expect("write pairs");
}

/// Train `steps` steps in one run, then again as `first` steps and a resume of
/// the rest, and return both runs' tokens by step and the first run's stderr.
#[allow(clippy::type_complexity)]
fn straight_and_resumed(
    model: &Path,
    data: &Path,
    out: &Path,
    (first, steps): (usize, usize),
    extra: &[&str],
) -> (Vec<(u64, u64)>, Vec<(u64, u64)>, String) {
    let straight = out.join("straight");
    train(model, data, &straight, steps, extra);
    let resumed = out.join("resumed");
    let stopped = train(model, data, &resumed, first, extra);
    let adapter = resumed.join("lora_adapters.safetensors");
    train(
        model,
        data,
        &resumed,
        steps,
        &[extra, &["--resume", s(&adapter)]].concat(),
    );
    (tokens_by_step(&straight), tokens_by_step(&resumed), stopped)
}

/// A window whose gradient is not finite is skipped and still read: a resumed
/// run goes on after the windows the first run read, not after its steps.
#[test]
#[ignore = "needs a GPU"]
fn a_resumed_run_passes_over_the_window_of_a_skipped_step() {
    let model = common::TempDir::new("resume-skip");
    common::write_tiny_llama_with_nan_unk(model.path());
    common::write_tiny_tokenizer(model.path());
    let tmp = common::TempDir::new("resume-skip-data");
    let data = tmp.path().join("rows.jsonl");
    write_rows(&data, 8, Some(2));
    // Ten steps read more than the eight rows of one epoch, the unknown word
    // among them.
    let (straight, resumed, stopped) = straight_and_resumed(
        model.path(),
        &data,
        tmp.path(),
        (10, 14),
        &["--task", "sft", "--no-chat-template", "--batch-size", "1"],
    );
    assert!(stopped.contains("skipping optimizer step"), "{stopped}");
    assert_eq!(straight.len(), 14);
    assert_eq!(resumed, straight);
}

/// Nine rows in batches of two and windows of eight rows: the second window
/// ends inside a batch of the second epoch, so a resume after two steps goes on
/// from inside that batch.
fn goes_on_inside_a_batch(task: &str, extra: &[&str], write: fn(&Path)) {
    let model = common::TempDir::new(&format!("resume-batch-{task}"));
    common::write_tiny_llama(model.path());
    common::write_tiny_tokenizer(model.path());
    let tmp = common::TempDir::new(&format!("resume-batch-data-{task}"));
    let data = tmp.path().join("rows.jsonl");
    write(&data);
    let (straight, resumed, _) = straight_and_resumed(
        model.path(),
        &data,
        tmp.path(),
        (2, 5),
        &[&["--task", task, "--batch-size", "2"][..], extra].concat(),
    );
    assert_eq!(straight.len(), 5);
    assert_eq!(resumed, straight);
}

#[test]
#[ignore = "needs a GPU"]
fn a_resumed_sft_run_goes_on_inside_a_batch() {
    goes_on_inside_a_batch(
        "sft",
        // Without length buckets the short batch is the last of an epoch.
        &["--no-chat-template", "--no-length-buckets"],
        |data| write_rows(data, 9, None),
    );
}

#[test]
#[ignore = "needs a GPU"]
fn a_resumed_dpo_run_goes_on_inside_a_batch() {
    goes_on_inside_a_batch("dpo", &["--no-chat-template"], |data| write_pairs(data, 9));
}
