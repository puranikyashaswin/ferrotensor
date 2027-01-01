//! The rows that do not fill the last window of a run take its step, in
//! `train` and `finetune`, and a run without a step is an error that saves
//! nothing.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-cli --test last_window -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use common::{write_tiny_llama, write_tiny_llama_with_norm, write_tiny_tokenizer, TempDir};
use ferrotensor_loader::Tokenizer;
use ferrotensor_trainer::{DataLoader, Dataset, TextDataset};
use serde_json::Value;

const ADAPTER: &str = "lora_adapters.safetensors";

/// The tiny llama and a folder for data and runs.
struct Fixture(TempDir);

impl Fixture {
    fn new(tag: &str) -> Self {
        let fixture = Self(TempDir::new(tag));
        let model = fixture.path("model");
        std::fs::create_dir(&model).expect("model folder");
        write_tiny_llama(&model);
        write_tiny_tokenizer(&model);
        fixture
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    /// A file of `count` rows; row `i` has `i + 2` words in its response.
    fn rows(&self, count: usize) -> PathBuf {
        let word = |n: usize| format!("w{}", 4 + n % 58);
        let text: String = (0..count)
            .map(|i| {
                let response: Vec<String> = (0..i + 2).map(|k| word(i * 7 + k * 3)).collect();
                let prompt = format!("{} {}", word(i), word(i * 5));
                let row = serde_json::json!({"prompt": prompt, "response": response.join(" ")});
                format!("{row}\n")
            })
            .collect();
        let path = self.path(&format!("rows-{count}.jsonl"));
        std::fs::write(&path, text).expect("write rows");
        path
    }

    fn command(&self, command: &str, data: &Path, out: &str, extra: &[&str]) -> Command {
        let mut run = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
        run.current_dir(self.0.path())
            .args([command, "--model", "model", "--out", out, "--data"])
            .arg(data)
            .args(["--seq-len", "32", "--lora-rank", "4", "--lr", "1e-2"])
            .args(["--no-chat-template", "--json"])
            .args(extra)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        run
    }

    /// The tokens, step and loss of each line of the log of `out`.
    fn log(&self, out: &str) -> Vec<Value> {
        std::fs::read_to_string(self.path(out).join("metrics.jsonl"))
            .expect("metrics.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).expect("a JSON line"))
            .collect()
    }

    fn adapter(&self, out: &str) -> Vec<(String, Vec<f32>)> {
        let bytes = std::fs::read(self.path(out).join(ADAPTER)).expect("the adapter");
        let mut tensors: Vec<(String, Vec<f32>)> = safetensors::SafeTensors::deserialize(&bytes)
            .expect("safetensors")
            .tensors()
            .into_iter()
            .map(|(name, view)| {
                let values = view.data().as_chunks::<4>().0;
                let values = values.iter().map(|b| f32::from_le_bytes(*b)).collect();
                (name, values)
            })
            .collect();
        tensors.sort_by(|a, b| a.0.cmp(&b.0));
        tensors
    }
}

fn text(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    format!(
        "{}\n{}",
        String::from_utf8_lossy(stdout),
        String::from_utf8_lossy(stderr)
    )
}

/// The JSON object of a run that ended with 0, and everything it printed.
fn summary(out: &Output) -> (Value, String) {
    let text = text(out);
    assert_eq!(out.status.code(), Some(0), "{text}");
    (serde_json::from_slice(&out.stdout).expect("JSON"), text)
}

fn assert_b_moved(adapter: &[(String, Vec<f32>)]) {
    // `B` starts at zero.
    let moved = |(name, values): &(String, Vec<f32>)| {
        name.contains("lora_B") && values.iter().any(|&v| v != 0.0)
    };
    let names: Vec<&String> = adapter.iter().map(|(name, _)| name).collect();
    assert!(adapter.iter().any(moved), "{names:?}");
}

/// Issue #529: 3 rows and the planned batch of 8 took no step, and the
/// merged model was the base model.
#[test]
#[ignore = "needs a GPU"]
fn finetune_with_three_rows_takes_one_step_and_merges_it() {
    let fixture = Fixture::new("few-rows");
    let data = fixture.rows(3);
    let extra = ["--memory-mib", "100000"];
    let out = fixture.command("finetune", &data, "out", &extra).output();
    let (json, text) = summary(&out.expect("run"));
    assert_eq!(json["chosen"]["batch_size"], 8, "{json}");
    assert_eq!(json["steps"], 1, "{json}");
    assert!(json["final_loss"].is_f64(), "{json}");
    assert!(text.contains("every row is trained on"), "{text}");
    // The default logs every tenth step, and the last one.
    let log = fixture.log("out");
    assert_eq!((log.len(), &log[0]["step"]), (1, &1.into()), "{log:?}");
    assert_b_moved(&fixture.adapter("out"));
    let weights = |path: &str| std::fs::read(fixture.path(path).join("model.safetensors"));
    assert_ne!(
        weights("out/merged").expect("the merged model"),
        weights("model").expect("the model")
    );
}

/// `--max-steps` can end a run before it has seen every row.
#[test]
#[ignore = "needs a GPU"]
fn finetune_says_every_row_only_when_the_steps_reach_them() {
    let fixture = Fixture::new("every-row");
    let data = fixture.rows(17);
    for (steps, every_row) in [("2", false), ("3", true)] {
        let extra = ["--memory-mib", "100000", "--no-merge", "--max-steps", steps];
        let out = fixture.command("finetune", &data, "out", &extra).output();
        let (_, text) = summary(&out.expect("run"));
        assert_eq!(
            text.contains("every row is trained on"),
            every_row,
            "{text}"
        );
        assert!(text.contains("no held-out loss is measured"), "{text}");
    }
}

/// Windows of 8 sequences run on over the epochs, and the rest takes the
/// last step: the log has the tokens of every row once per epoch, in the
/// order of the loader.
#[test]
#[ignore = "needs a GPU"]
fn every_row_is_trained_on_once_per_epoch() {
    let fixture = Fixture::new("rows-per-epoch");
    let tokenizer = Tokenizer::from_file(fixture.path("model/tokenizer.json")).expect("tokenizer");
    for rows in [1, 3, 8, 9, 12, 17] {
        let data = fixture.rows(rows);
        let dataset = TextDataset::from_jsonl_sft(&data, &tokenizer, false, 32).expect("rows");
        let supervised = |i: usize| -> usize {
            let mask = dataset.get_loss_mask(i).expect("mask");
            mask.iter().map(|&m| usize::from(m)).sum()
        };
        let every_row: Vec<usize> = (0..rows).map(supervised).collect();
        assert!(every_row.windows(2).all(|w| w[0] < w[1]), "{every_row:?}");
        for (batch_size, grad_accum) in [("8", "1"), ("4", "2"), ("2", "4"), ("1", "8")] {
            for epochs in [1, 3] {
                let out = format!("out-{rows}-{batch_size}-{epochs}");
                let label = format!("{rows} rows, batch {batch_size}, {epochs} epochs");
                let mut loader =
                    DataLoader::new(dataset.clone(), batch_size.parse().expect("a number"), true)
                        .with_seed(0)
                        .with_length_buckets();
                let mut order: Vec<usize> = Vec::new();
                for epoch in 0..epochs {
                    loader.set_epoch(epoch);
                    loader.reset();
                    let tokens = |mask: &Vec<u8>| mask.iter().map(|&m| usize::from(m)).sum();
                    let of_epoch: Vec<usize> = (&mut loader)
                        .flat_map(|batch| batch.loss_masks.iter().map(tokens).collect::<Vec<_>>())
                        .collect();
                    let mut sorted = of_epoch.clone();
                    sorted.sort_unstable();
                    assert_eq!(sorted, every_row, "{label}");
                    order.extend(of_epoch);
                }
                let want: Vec<usize> = order.chunks(8).map(|w| w.iter().sum()).collect();

                let epochs = epochs.to_string();
                let extra = [
                    "--batch-size",
                    batch_size,
                    "--grad-accum",
                    grad_accum,
                    "--epochs",
                    &epochs,
                    "--log-every",
                    "1",
                    "--seed",
                    "0",
                ];
                let ended = fixture.command("train", &data, &out, &extra).output();
                let (json, _) = summary(&ended.expect("run"));
                assert_eq!(json["steps"], want.len(), "{label}: {json}");
                let got: Vec<usize> = fixture
                    .log(&out)
                    .iter()
                    .map(|line| line["tokens"].as_u64().expect("tokens") as usize)
                    .collect();
                assert_eq!(got, want, "{label}");
            }
        }
    }
}

/// 9 rows in windows of 8 are planned as 2 steps an epoch and take 4 in 3
/// epochs; the last of them is logged and recorded although it is neither a
/// tenth step nor the sixth.
#[test]
#[ignore = "needs a GPU"]
fn the_last_step_is_logged_when_the_plan_has_more() {
    let fixture = Fixture::new("last-line");
    let data = fixture.rows(9);
    let extra = ["--batch-size", "8", "--grad-accum", "1", "--epochs", "3"];
    let out = fixture.command("train", &data, "out", &extra).output();
    let (json, text) = summary(&out.expect("run"));
    assert_eq!(json["steps"], 4, "{json}");
    let log = fixture.log("out");
    assert_eq!((log.len(), &log[0]["step"]), (1, &4.into()), "{log:?}");
    let loss = |value: &Value| value.as_f64().expect("a loss") as f32;
    assert_eq!(loss(&json["final_loss"]), loss(&log[0]["loss"]), "{json}");
    assert!(text.contains("     4 | "), "{text}");
    let state = std::fs::read_to_string(fixture.path("out/training_state.json"));
    let state: Value = serde_json::from_str(&state.expect("state")).expect("JSON");
    assert_eq!(
        (&state["step"], &state["total_steps"]),
        (&4.into(), &6.into())
    );
}

/// Gradients that are not finite skip the only step: no adapter and no
/// merged model, and the exit code says so.
#[test]
#[ignore = "needs a GPU"]
fn a_run_without_a_step_is_an_error_and_saves_nothing() {
    let fixture = Fixture::new("no-step");
    write_tiny_llama_with_norm(&fixture.path("model"), f32::NAN);
    let data = fixture.rows(3);
    for (command, extra) in [
        ("finetune", &["--memory-mib", "100000"][..]),
        ("train", &["--batch-size", "8"][..]),
        ("train", &["--batch-size", "1", "--grad-accum", "1"][..]),
        // Writes an adapter and its base weights before the first step.
        ("train", &["--batch-size", "8", "--lora-init", "pissa"][..]),
    ] {
        let out = fixture.command(command, &data, command, extra).output();
        let out = out.expect("run");
        let text = text(&out);
        assert_eq!(out.status.code(), Some(1), "{text}");
        let json: Value = serde_json::from_slice(&out.stdout).expect("JSON");
        let error = json["error"].as_str().expect("the error");
        assert!(error.contains("nothing was trained"), "{error}");
        assert!(error.contains("not finite"), "{error}");
        let saved: Vec<PathBuf> = std::fs::read_dir(fixture.path(command))
            .expect("the output folder")
            .map(|entry| entry.expect("an entry").path())
            .filter(|path| !path.ends_with("metrics.jsonl"))
            .collect();
        assert!(saved.is_empty(), "{saved:?}: {text}");
    }
}

/// A text of two tokens is one row with one input token, which training
/// leaves out.
#[test]
#[ignore = "needs a GPU"]
fn a_run_with_no_row_to_train_on_is_an_error() {
    let fixture = Fixture::new("short-row");
    let data = fixture.path("short.txt");
    std::fs::write(&data, "w5 w6\n").expect("write the text");
    let extra = ["--task", "pretrain", "--batch-size", "8"];
    let out = fixture.command("train", &data, "out", &extra).output();
    let out = out.expect("run");
    let text = text(&out);
    assert_eq!(out.status.code(), Some(2), "{text}");
    assert!(text.contains("no row of three tokens"), "{text}");
    assert!(!fixture.path("out").join(ADAPTER).exists(), "{text}");
}

/// Two processes end together with the weights of one process that has all
/// the rows, also when one of them has more rows than the other, or none.
#[test]
#[ignore = "needs a GPU"]
fn two_processes_take_the_same_last_step() {
    let fixture = Fixture::new("two-processes");
    let plan = [
        "--batch-size",
        "4",
        "--grad-accum",
        "2",
        "--warmup-steps",
        "0",
    ];
    for (rows, steps) in [(5, 1), (3, 1), (1, 1), (17, 2)] {
        let data = fixture.rows(rows);
        let sync = format!("two-{rows}");
        let ranks: Vec<_> = ["0", "1"]
            .into_iter()
            .map(|rank| {
                // Only the first process saves into it.
                let extra = [&plan[..], &["--world-size", "2", "--rank", rank]].concat();
                let run = fixture.command("train", &data, &sync, &extra).spawn();
                run.expect("start")
            })
            .collect();
        for rank in ranks {
            let (json, _) = summary(&rank.wait_with_output().expect("wait"));
            assert_eq!(json["steps"], steps, "{rows} rows: {json}");
        }
        if steps == 1 {
            let out = format!("one-{rows}");
            let one = fixture.command("train", &data, &out, &plan).output();
            summary(&one.expect("run"));
            let (got, want) = (fixture.adapter(&sync), fixture.adapter(&out));
            assert_b_moved(&got);
            for ((name, got), (_, want)) in got.iter().zip(&want) {
                for (a, b) in got.iter().zip(want) {
                    // A thousandth of a step.
                    assert!((a - b).abs() <= 1e-5, "{rows} rows, {name}: {a} vs {b}");
                }
            }
        }
    }
}
