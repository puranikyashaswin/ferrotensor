//! `--precision q8-train` from the command line: flag checks on the host, and
//! on the GPU a tiny model trained in it next to f16-mixed with part of the
//! text held out, resumed after an interrupt, and adapted with LoRA.
//!
//! The GPU tests are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-cli --test q8_train -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use serde_json::Value;
use std::collections::BTreeMap;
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

/// Sentences put together in a fixed pseudo-random order: there is something
/// to learn, and the end of the text, which is held out, does not repeat what
/// comes before it.
fn corpus(sentences: usize) -> String {
    const SUBJECTS: [&str; 6] = [
        "the cat",
        "a dog",
        "the old man",
        "a child",
        "the bird",
        "my friend",
    ];
    const VERBS: [&str; 5] = ["sees", "likes", "finds", "follows", "remembers"];
    const OBJECTS: [&str; 6] = [
        "the river",
        "a red ball",
        "the house",
        "a book",
        "the moon",
        "a small boat",
    ];
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    let mut pick = |words: &[&'static str]| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        words[(state % words.len() as u64) as usize]
    };
    (0..sentences)
        .map(|_| format!("{} {} {}.\n", pick(&SUBJECTS), pick(&VERBS), pick(&OBJECTS)))
        .collect()
}

/// The flags of a `pretrain` of a 2-block, hidden-64 model that holds out a
/// tenth of `data`.
fn pretrain_args<'a>(
    data: &'a Path,
    out: &'a Path,
    precision: &'a str,
    steps: &'a str,
) -> Vec<&'a str> {
    vec![
        "pretrain",
        "--data",
        s(data),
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
        "--precision",
        precision,
        "--max-steps",
        steps,
        "--held-out",
        "0.1",
        "--eval-samples",
        "64",
        "--seed",
        "0",
        "--log-every",
        "1",
        "--json",
    ]
}

/// The training loss of every step logged in `out`; a loss that is not a
/// number is logged as null and missing here.
fn step_losses(out: &Path) -> Vec<f64> {
    std::fs::read_to_string(out.join("metrics.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter_map(|row| row["loss"].as_f64())
        .collect()
}

/// Every tensor of a safetensors file, by name.
fn tensors(path: &Path) -> BTreeMap<String, Vec<u8>> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    safetensors::SafeTensors::deserialize(&bytes)
        .expect("safetensors")
        .tensors()
        .into_iter()
        .map(|(name, view)| (name, view.data().to_vec()))
        .collect()
}

/// What cannot train in q8-train, and a held-out fraction outside (0, 1),
/// are refused with exit code 2 before anything is read.
#[test]
fn q8_train_refuses_preference_pairs_and_other_weight_formats() {
    let dir = common::TempDir::new("q8-train-flags");
    let missing = dir.path().join("missing");
    let missing = s(&missing);
    for (args, message) in [
        (
            vec![
                "train", "--model", missing, "--data", missing, "--task", "dpo",
            ],
            "does not train preference pairs",
        ),
        (
            vec![
                "finetune",
                "--model",
                missing,
                "--data",
                missing,
                "--f32-weights",
            ],
            "keeps the frozen base in int8",
        ),
    ] {
        let mut args = args;
        args.extend_from_slice(&["--precision", "q8-train", "--json"]);
        let run = ferrotensor(&args);
        assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
        assert!(text(&run.stdout).contains(message), "{}", text(&run.stdout));
    }
    let run = ferrotensor(&[
        "pretrain",
        "--data",
        missing,
        "--out",
        missing,
        "--held-out",
        "1.5",
        "--json",
    ]);
    assert_eq!(run.status.code(), Some(2), "{}", text(&run.stderr));
    assert!(
        text(&run.stdout).contains("--held-out must be above 0 and below 1"),
        "{}",
        text(&run.stdout)
    );
    assert!(!Path::new(missing).exists(), "nothing was written");
}

/// 250 steps in q8-train and in f16-mixed from the same seed on the same
/// text: every logged loss is a number, both learn, and the held-out losses
/// are printed side by side. The int8 copies take under a third of their f32
/// masters.
#[test]
#[ignore = "needs a GPU"]
fn q8_train_learns_like_f16_mixed_on_a_held_out_text() {
    let dir = common::TempDir::new("q8-train-held-out");
    let data = dir.path().join("corpus.txt");
    std::fs::write(&data, corpus(2000)).expect("write corpus");
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let mut held = Vec::new();
    for precision in ["f16-mixed", "q8-train"] {
        let out = dir.path().join(precision);
        let summary = json_of(&ferrotensor(&pretrain_args(&data, &out, precision, "250")));
        assert_eq!(summary["steps"], 250);
        assert_eq!(summary["precision"], precision);
        let losses = step_losses(&out);
        assert_eq!(losses.len(), 250, "{precision}: a finite loss every step");
        let (first, last) = (mean(&losses[..20]), mean(&losses[230..]));
        assert!(last < 0.7 * first, "{precision}: loss {first} to {last}");
        let before = summary["eval_loss_before"].as_f64().expect("held out");
        let after = summary["eval_loss_after"].as_f64().expect("held out");
        assert!(after < before, "{precision}: held out {before} to {after}");
        eprintln!(
            "{precision}: training loss {first:.4} to {last:.4}, held out {before:.4} to {after:.4}"
        );
        let int8 = &summary["int8_copies"];
        if precision == "q8-train" {
            // q, k, v, o, gate, up and down of two blocks, and the head.
            assert_eq!(int8["tensors"], 15, "{int8}");
            let copy = int8["copy_bytes"].as_u64().expect("bytes");
            let master = int8["master_bytes"].as_u64().expect("bytes");
            assert!(copy * 3 < master, "{int8}");
            eprintln!(
                "int8 copies {copy} B; f16 copies would take {} B; f32 masters {master} B",
                master / 2
            );
        } else {
            assert!(int8.is_null(), "{int8}");
        }
        held.push(after);
    }
    let difference = held[1] - held[0];
    eprintln!("held-out loss after 250 steps, q8-train minus f16-mixed: {difference:+.4}");
    assert!(difference.abs() < 0.1, "{difference}");
}

/// A q8-train run stopped by Ctrl-C and resumed ends with the very weights of
/// a run that was never stopped: the roundings follow the seed, the step and
/// the weight.
#[cfg(unix)]
#[test]
#[ignore = "needs a GPU"]
fn a_resumed_q8_train_run_repeats_an_unbroken_one() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let dir = common::TempDir::new("q8-train-resume");
    let data = dir.path().join("corpus.txt");
    std::fs::write(&data, corpus(2000)).expect("write corpus");
    let straight = dir.path().join("straight");
    let summary = json_of(&ferrotensor(&pretrain_args(
        &data, &straight, "q8-train", "80",
    )));
    assert_eq!(summary["steps"], 80);

    let stopped = dir.path().join("stopped");
    let mut run = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(pretrain_args(&data, &stopped, "q8-train", "80"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the run");
    let deadline = Instant::now() + Duration::from_secs(120);
    while step_losses(&stopped).len() < 3 {
        assert!(
            run.try_wait().expect("status").is_none() && Instant::now() < deadline,
            "the run never reached its third step"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let signal = Command::new("kill")
        .args(["-INT", &run.id().to_string()])
        .status()
        .expect("send SIGINT");
    assert!(signal.success());
    let run = run.wait_with_output().expect("wait");
    assert_eq!(run.status.code(), Some(130), "{}", text(&run.stderr));
    let at = step_losses(&stopped).len();
    assert!((3..80).contains(&at), "stopped at step {at}");

    let mut args = pretrain_args(&data, &stopped, "q8-train", "80");
    args.push("--resume");
    let resumed = ferrotensor(&args);
    assert_eq!(json_of(&resumed)["steps"], 80);
    let log = text(&resumed.stderr);
    assert!(log.contains(&format!("continuing at step {at}")), "{log}");
    let file = "model.safetensors";
    let (a, b) = (tensors(&straight.join(file)), tensors(&stopped.join(file)));
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (name, values) in &a {
        assert!(values == &b[name], "{name} differs after the resume");
    }
    eprintln!("stopped at step {at} of 80 and resumed: every tensor is bit for bit the same");
}

/// `finetune --precision q8-train` keeps the frozen base in int8 and trains
/// f32 adapters: it is the `--q8-weights` run, whose gradients
/// `ferrotensor-trainer/tests/q8_base_weights.rs` checks against the
/// dequantised base.
#[test]
#[ignore = "needs a GPU"]
fn finetune_q8_train_is_the_int8_base_run() {
    let dir = common::TempDir::new("q8-train-finetune");
    let rows = dir.path().join("rows.jsonl");
    let pair = "{\"prompt\": \"hi\", \"response\": \"hello there\"}\n\
                {\"prompt\": \"who are you?\", \"response\": \"i am ferro\"}\n";
    std::fs::write(&rows, pair.repeat(100)).expect("write rows");
    let model = dir.path().join("model");
    json_of(&ferrotensor(&[
        "pretrain",
        "--data",
        s(&rows),
        "--out",
        s(&model),
        "--layers",
        "2",
        "--hidden",
        "64",
        "--heads",
        "4",
        "--context",
        "64",
        "--max-steps",
        "5",
        "--json",
    ]));

    let mut runs = Vec::new();
    for (name, flags) in [
        ("q8-train", &["--precision", "q8-train"][..]),
        ("q8-weights", &["--q8-weights"][..]),
    ] {
        let out = dir.path().join(name);
        let mut args = vec![
            "finetune",
            "--model",
            s(&model),
            "--data",
            s(&rows),
            "--out",
            s(&out),
            "--seq-len",
            "64",
            "--max-steps",
            "5",
            "--seed",
            "0",
            "--json",
        ];
        args.extend_from_slice(flags);
        let summary = json_of(&ferrotensor(&args));
        assert_eq!(summary["steps"], 5);
        assert!(!summary["q8_weights"].is_null(), "{name}: the base is int8");
        assert!(
            summary["int8_copies"].is_null(),
            "{name}: nothing is redrawn"
        );
        assert!(
            summary["final_loss"].as_f64().is_some(),
            "{name}: a finite loss"
        );
        runs.push((
            summary["final_loss"].clone(),
            tensors(&out.join("lora_adapters.safetensors")),
        ));
    }
    assert_eq!(runs[0].0, runs[1].0, "the same loss");
    assert!(runs[0].1 == runs[1].1, "the same adapters");
    eprintln!(
        "finetune in q8-train: final loss {}, adapters as with --q8-weights",
        runs[0].0
    );
}
