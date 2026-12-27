//! `--pack` and `--curriculum` of `train`, `finetune` and `pretrain`: what they
//! refuse on the host, and on the GPU the order and the steps they train.
//!
//! The GPU tests are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-cli --test seqpack -- --ignored --test-threads=1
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

/// Run `train --lora-rank 4` on `data` with one window of `--seq-len 16` a
/// step, unless `extra` sets `--batch-size` or `--grad-accum`, and a log line a
/// step.
fn train(model: &Path, data: &Path, out: &Path, extra: &[&str]) -> Output {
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
    ];
    for flag in ["--batch-size", "--grad-accum"] {
        if !extra.contains(&flag) {
            args.extend([flag, "1"]);
        }
    }
    args.extend_from_slice(extra);
    ferrotensor(&args)
}

fn assert_success(out: &Output) {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        text(&out.stdout),
        text(&out.stderr)
    );
}

/// The supervised tokens of every step in `metrics.jsonl`, by step number. A
/// step whose window had a NaN loss logs a null loss.
fn step_rows(out: &Path) -> Vec<(u64, u64)> {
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

/// [`step_rows`], with every logged loss finite.
fn tokens_by_step(out: &Path) -> Vec<(u64, u64)> {
    let metrics = std::fs::read_to_string(out.join("metrics.jsonl")).expect("metrics");
    for line in metrics.lines() {
        let row: serde_json::Value = serde_json::from_str(line).expect("metrics line");
        assert!(row["loss"].as_f64().is_some_and(f64::is_finite), "{line}");
    }
    step_rows(out)
}

/// The tokens each logged step must have when the windows come in the order of
/// `stream`, again from the start for each epoch: a skipped step has read its
/// window all the same, so the next row holds it too.
fn tokens_in_order(stderr: &str, stream: &[u64]) -> Vec<u64> {
    let mut windows = stream.iter().copied().cycle();
    let mut skipped = 0;
    let mut rows = Vec::new();
    for line in stderr.lines() {
        if line.contains("skipping optimizer step") {
            skipped += 1;
        } else if line
            .split_once('|')
            .is_some_and(|(step, _)| step.trim().parse::<u64>().is_ok())
        {
            rows.push(windows.by_ref().take(1 + skipped).sum());
            skipped = 0;
        }
    }
    rows
}

/// SFT rows, two of each difficulty, in mixed order. The response of an easy
/// row is the longest, so an order by length would run the other way.
fn write_tagged_rows(path: &Path) {
    let rows = [
        ("w4 w5", "w6 w7", "\"hard\""),
        ("w8 w9", "w10 w11 w12 w13 w14 w15", "\"easy\""),
        ("w16 w17", "w18 w19 w20 w21", "\"medium\""),
        ("w22 w23", "w24 w25", "3"),
        ("w26 w27", "w28 w29 w30 w31 w32 w33", "1"),
        ("w34 w35", "w36 w37 w38 w39", "\"Medium\""),
    ];
    let lines: String = rows
        .iter()
        .map(|(prompt, response, difficulty)| {
            format!(
                "{{\"prompt\": \"{prompt}\", \"response\": \"{response}\", \"difficulty\": {difficulty}}}\n"
            )
        })
        .collect();
    std::fs::write(path, lines).expect("write rows");
}

fn refused(out: &Output, message: &str) {
    let stdout = text(&out.stdout);
    assert_eq!(out.status.code(), Some(2), "stdout: {stdout}");
    assert!(stdout.contains(message), "{stdout}");
    assert!(!text(&out.stderr).contains("panicked"));
}

/// The runs that have no examples to order or no way to pack them exit with 2
/// before a GPU is needed.
#[test]
fn pack_and_curriculum_are_refused_where_they_do_not_apply() {
    let model = model_dir("seqpack-refusals");
    let tmp = common::TempDir::new("seqpack-refusals-data");
    let data = tmp.path().join("corpus.txt");
    std::fs::write(&data, "w5 w6 w7\n").expect("write text");
    let out = tmp.path().join("out");
    for flag in ["--pack", "--curriculum"] {
        let run = train(
            model.path(),
            &data,
            &out,
            &["--task", "dpo", flag, "--json"],
        );
        refused(&run, "--pack and --curriculum do not go with --task dpo");
        let run = ferrotensor(&[
            "pretrain",
            "--data",
            s(&data),
            "--out",
            s(&out),
            "--layers",
            "2",
            "--hidden",
            "64",
            "--heads",
            "4",
            "--context",
            "64",
            flag,
            "--json",
        ]);
        refused(&run, "--pack and --curriculum need rows in --data");
    }
    let ranks = [
        "--task",
        "pretrain",
        "--pack",
        "--world-size",
        "2",
        "--rank",
        "0",
        "--json",
    ];
    // The refusal comes before the model is read, so this directory holds none:
    // a run that got past it fails on that instead of waiting for rank 1.
    let run = train(tmp.path(), &data, &out, &ranks);
    refused(&run, "--pack does not run with --world-size > 1");
}

/// A token file does not say where an example ends.
#[test]
#[ignore = "needs a GPU"]
fn a_token_file_cannot_be_packed() {
    let model = model_dir("seqpack-bin");
    let tmp = common::TempDir::new("seqpack-bin-data");
    let data = tmp.path().join("tokens.bin");
    common::write_token_bin(&data, 64);
    for flag in ["--pack", "--curriculum"] {
        let run = train(
            model.path(),
            &data,
            &tmp.path().join("out"),
            &["--task", "pretrain", flag, "--json"],
        );
        refused(&run, "need to know where one example ends");
    }
}

/// Only `--curriculum` reads `difficulty`: a file that keeps something of its
/// own in that field trains with `--pack`, as it does with neither flag.
#[test]
#[ignore = "needs a GPU"]
fn only_curriculum_reads_the_difficulty_field() {
    let model = model_dir("seqpack-difficulty");
    let tmp = common::TempDir::new("seqpack-difficulty-data");
    let data = tmp.path().join("rows.jsonl");
    std::fs::write(
        &data,
        "{\"prompt\": \"w4\", \"response\": \"w5 w6\", \"difficulty\": \"expert\"}\n\
         {\"prompt\": \"w7\", \"response\": \"w8 w9\", \"difficulty\": 2.0}\n",
    )
    .expect("write rows");
    let out = tmp.path().join("out");
    let flags = [
        "--task",
        "sft",
        "--no-chat-template",
        "--max-steps",
        "1",
        "--json",
    ];
    assert_success(&train(
        model.path(),
        &data,
        &out,
        &[&flags[..], &["--pack"]].concat(),
    ));
    for extra in [&["--curriculum"][..], &["--pack", "--curriculum"]] {
        let run = train(model.path(), &data, &out, &[&flags[..], extra].concat());
        refused(&run, "difficulty must be");
    }
}

/// `--curriculum` trains the easy rows first and the hard ones last, by their
/// tags and not by their length.
#[test]
#[ignore = "needs a GPU"]
fn curriculum_trains_easy_rows_before_hard_ones() {
    let model = model_dir("seqpack-curriculum");
    let tmp = common::TempDir::new("seqpack-curriculum-data");
    let data = tmp.path().join("rows.jsonl");
    write_tagged_rows(&data);
    let out = tmp.path().join("out");
    let run = train(
        model.path(),
        &data,
        &out,
        &[
            "--task",
            "sft",
            "--no-chat-template",
            "--curriculum",
            "--max-steps",
            "6",
        ],
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("curriculum: 2 easy, 2 medium, 2 hard examples (6 by their difficulty"),
        "{stderr}"
    );
    let steps: Vec<u64> = tokens_by_step(&out).iter().map(|&(_, t)| t).collect();
    assert_eq!(steps.len(), 6);
    assert_eq!(steps, tokens_in_order(&stderr, &[6, 6, 4, 4, 2, 2]));
}

/// With `--pack` a window holds rows of one class only: the two easy rows fill
/// the first, the two medium ones the second, the two hard ones the third.
#[test]
#[ignore = "needs a GPU"]
fn packed_curriculum_windows_hold_one_class() {
    let model = model_dir("seqpack-windows");
    let tmp = common::TempDir::new("seqpack-windows-data");
    let data = tmp.path().join("rows.jsonl");
    write_tagged_rows(&data);
    let out = tmp.path().join("out");
    let run = train(
        model.path(),
        &data,
        &out,
        &[
            "--task",
            "sft",
            "--no-chat-template",
            "--pack",
            "--curriculum",
            "--max-steps",
            "3",
        ],
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("pack:   6 examples in 3 windows of 16 tokens"),
        "{stderr}"
    );
    let steps: Vec<u64> = tokens_by_step(&out).iter().map(|&(_, t)| t).collect();
    assert_eq!(steps.len(), 3);
    assert_eq!(steps, tokens_in_order(&stderr, &[12, 8, 4]));
}

/// A skipped step leaves the curriculum order as it is: its window is read,
/// and the next row holds it too. The unknown word in the first easy row makes
/// the first window of every epoch or its second skip.
#[test]
#[ignore = "needs a GPU"]
fn a_skipped_step_keeps_the_curriculum_order() {
    let model = common::TempDir::new("seqpack-skip-order");
    common::write_tiny_llama_with_nan_unk(model.path());
    common::write_tiny_tokenizer(model.path());
    let tmp = common::TempDir::new("seqpack-skip-order-data");
    let data = tmp.path().join("rows.jsonl");
    write_tagged_rows(&data);
    let rows = std::fs::read_to_string(&data).expect("rows");
    std::fs::write(&data, rows.replace("w8 w9", "w8 zzz")).expect("write rows");
    for (tag, extra, stream) in [
        ("plain", &[][..], &[6, 6, 4, 4, 2, 2][..]),
        ("packed", &["--pack"], &[12, 8, 4]),
    ] {
        let out = tmp.path().join(tag);
        let flags = [
            "--task",
            "sft",
            "--no-chat-template",
            "--curriculum",
            "--max-steps",
            "6",
        ];
        let run = train(model.path(), &data, &out, &[&flags[..], extra].concat());
        assert_success(&run);
        let stderr = text(&run.stderr);
        assert!(stderr.contains("skipping optimizer step"), "{stderr}");
        let steps: Vec<u64> = step_rows(&out).iter().map(|&(_, t)| t).collect();
        assert_eq!(steps.len(), 6, "{tag}");
        assert_eq!(steps, tokens_in_order(&stderr, stream), "{tag}: {stderr}");
    }
}

/// The loss of a packed step is the loss of its examples run alone: in the
/// first step both runs hold the two easy rows. The packed one also gives
/// attention a segment table, so it computes no pad: only then does RoPE run
/// on the real rows, in a kernel of its own.
#[test]
#[ignore = "needs a GPU"]
fn a_packed_step_has_the_loss_of_its_examples_run_alone() {
    let model = model_dir("seqpack-loss");
    let tmp = common::TempDir::new("seqpack-loss-data");
    let data = tmp.path().join("rows.jsonl");
    write_tagged_rows(&data);
    // The loss of the step, and whether it rotated by segment (`None` on an
    // adapter without timestamp queries, which lists no kernels).
    let first_step = |out: &str, extra: &[&str]| {
        let out = tmp.path().join(out);
        let flags = [
            "--task",
            "sft",
            "--no-chat-template",
            "--curriculum",
            "--max-steps",
            "1",
            "--profile",
        ];
        assert_success(&train(
            model.path(),
            &data,
            &out,
            &[&flags[..], extra].concat(),
        ));
        let read = |name: &str| std::fs::read_to_string(out.join(name)).expect(name);
        let row: serde_json::Value =
            serde_json::from_str(read("metrics.jsonl").trim()).expect("one row");
        assert_eq!(row["tokens"], 12, "{row}");
        let report: serde_json::Value =
            serde_json::from_str(&read("profile.json")).expect("profile");
        let by_segment = (!report["kernel_timing"].is_null()).then(|| {
            let kernels = report["kernels"].as_array().expect("kernels");
            kernels.iter().any(|k| k["name"] == "rope_segments")
        });
        (row["loss"].as_f64().expect("loss"), by_segment)
    };
    let (alone, alone_by_segment) = first_step("alone", &["--grad-accum", "2"]);
    let (packed, packed_by_segment) = first_step("packed", &["--pack"]);
    assert!(
        (alone - packed).abs() < 1e-5,
        "alone {alone}, packed {packed}"
    );
    assert_ne!(alone_by_segment, Some(true));
    assert_ne!(packed_by_segment, Some(false));
}

/// A packed micro-batch whose logits are more than one binding holds goes over
/// them in chunks, with the loss and gradient norm of its examples run alone.
/// The 24 windows hold all 30 examples, over 168 supervised rows, and with a
/// 200,000-word head 168 rows are already more than the 128 MiB a binding
/// holds on llvmpipe, the software GPU.
#[test]
#[ignore = "needs a GPU"]
fn a_packed_micro_batch_bigger_than_one_binding_runs_in_chunks() {
    let model = common::TempDir::new("seqpack-chunk");
    common::write_tiny_llama_with_vocab(model.path(), 200_000);
    common::write_tiny_tokenizer(model.path());
    let tmp = common::TempDir::new("seqpack-chunk-data");
    let data = tmp.path().join("rows.jsonl");
    // Responses of 5 and 11 words in turn, so a window holds one long example
    // or two short ones.
    let lines: String = (0..30)
        .map(|i| {
            let response: Vec<String> = (0..if i % 2 == 0 { 5 } else { 11 })
                .map(|w| format!("w{}", 5 + (i + w) % 59))
                .collect();
            format!(
                "{{\"prompt\": \"w4\", \"response\": \"{}\"}}\n",
                response.join(" ")
            )
        })
        .collect();
    std::fs::write(&data, lines).expect("write rows");

    let step = |out: &str, extra: &[&str]| {
        let out = tmp.path().join(out);
        let flags = ["--task", "sft", "--no-chat-template", "--max-steps", "1"];
        assert_success(&train(
            model.path(),
            &data,
            &out,
            &[&flags[..], extra].concat(),
        ));
        let row: serde_json::Value = serde_json::from_str(
            std::fs::read_to_string(out.join("metrics.jsonl"))
                .expect("metrics")
                .trim(),
        )
        .expect("one row");
        (
            row["tokens"].as_u64().expect("tokens"),
            row["loss"].as_f64().expect("loss"),
            row["grad_norm"].as_f64().expect("grad norm"),
        )
    };
    let (alone_tokens, alone_loss, alone_norm) = step("alone", &["--grad-accum", "30"]);
    let (tokens, loss, norm) = step("packed", &["--pack", "--batch-size", "24"]);
    assert_eq!(tokens, alone_tokens);
    assert!(tokens > 168, "{tokens} supervised rows");
    assert!(
        (alone_loss - loss).abs() < 1e-5,
        "loss: alone {alone_loss}, packed {loss}"
    );
    assert!(
        (alone_norm - norm).abs() <= 1e-4 * alone_norm,
        "gradient norm: alone {alone_norm}, packed {norm}"
    );
}

/// 12 documents of 3 to 13 words, one a line.
fn write_documents(path: &Path) {
    let lines: String = (0..12)
        .map(|i| {
            let words: Vec<String> = (0..3 + (i * 5) % 11)
                .map(|w| format!("w{}", 4 + (i + w) % 60))
                .collect();
            words.join(" ") + "\n"
        })
        .collect();
    std::fs::write(path, lines).expect("write documents");
}

/// The saved epoch counts the steps each epoch has. With `--seed 5` the first
/// epoch packs these documents into 7 windows and the second into 6, so two
/// epochs are done after 13 steps.
#[test]
#[ignore = "needs a GPU"]
fn the_saved_epoch_counts_packed_epochs_of_unequal_length() {
    let model = model_dir("seqpack-epoch");
    let tmp = common::TempDir::new("seqpack-epoch-data");
    let data = tmp.path().join("documents.txt");
    write_documents(&data);
    let out = tmp.path().join("out");
    let run = train(
        model.path(),
        &data,
        &out,
        &[
            "--task",
            "pretrain",
            "--pack",
            "--seed",
            "5",
            "--max-steps",
            "13",
        ],
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("pack:   12 examples in 7 windows of 16 tokens"),
        "{stderr}"
    );
    let state = std::fs::read_to_string(out.join("training_state.json")).expect("state");
    let state: serde_json::Value = serde_json::from_str(&state).expect("state json");
    assert_eq!((&state["step"], &state["epoch"]), (&13.into(), &2.into()));
}

/// A resumed `--pack` run goes on at the window where the first one stopped,
/// across the end of an epoch too.
#[test]
#[ignore = "needs a GPU"]
fn a_resumed_packed_run_trains_the_same_windows() {
    let model = model_dir("seqpack-resume");
    let tmp = common::TempDir::new("seqpack-resume-data");
    let data = tmp.path().join("documents.txt");
    write_documents(&data);

    let flags = ["--task", "pretrain", "--pack", "--max-steps"];
    let straight = tmp.path().join("straight");
    assert_success(&train(
        model.path(),
        &data,
        &straight,
        &[&flags[..], &["9"]].concat(),
    ));
    let straight = tokens_by_step(&straight);
    assert_eq!(straight.len(), 9);
    assert!(
        straight.iter().any(|&(_, t)| t != straight[0].1),
        "every step is alike, the test cannot tell windows apart: {straight:?}"
    );

    let resumed = tmp.path().join("resumed");
    assert_success(&train(
        model.path(),
        &data,
        &resumed,
        &[&flags[..], &["7"]].concat(),
    ));
    let adapter = resumed.join("lora_adapters.safetensors");
    let run = train(
        model.path(),
        &data,
        &resumed,
        &[&flags[..], &["9", "--resume", s(&adapter)]].concat(),
    );
    assert_success(&run);
    assert_eq!(tokens_by_step(&resumed), straight);
}

/// A window whose gradient is not finite is skipped and still read: a resumed
/// `--pack` run goes on after the windows the first run read, not after its
/// steps.
#[test]
#[ignore = "needs a GPU"]
fn a_resumed_packed_run_passes_over_the_window_of_a_skipped_step() {
    let model = common::TempDir::new("seqpack-skip");
    common::write_tiny_llama_with_nan_unk(model.path());
    common::write_tiny_tokenizer(model.path());
    let tmp = common::TempDir::new("seqpack-skip-data");
    let data = tmp.path().join("documents.txt");
    write_documents(&data);
    // An unknown word in the first document.
    let documents = std::fs::read_to_string(&data).expect("documents");
    std::fs::write(&data, documents.replacen(" w5", " zzz", 1)).expect("write documents");

    let flags = ["--task", "pretrain", "--pack", "--seed", "5", "--max-steps"];
    let straight = tmp.path().join("straight");
    assert_success(&train(
        model.path(),
        &data,
        &straight,
        &[&flags[..], &["11"]].concat(),
    ));
    // The first epoch is 7 windows, so 8 steps read the unknown word and one
    // window more than their count.
    let resumed = tmp.path().join("resumed");
    let first = train(
        model.path(),
        &data,
        &resumed,
        &[&flags[..], &["8"]].concat(),
    );
    assert_success(&first);
    let stderr = text(&first.stderr);
    assert!(stderr.contains("skipping optimizer step"), "{stderr}");
    let adapter = resumed.join("lora_adapters.safetensors");
    let run = train(
        model.path(),
        &data,
        &resumed,
        &[&flags[..], &["11", "--resume", s(&adapter)]].concat(),
    );
    assert_success(&run);
    assert_eq!(step_rows(&resumed).len(), 11);
    assert_eq!(step_rows(&resumed), step_rows(&straight));
}

/// `pretrain` keeps where its rows end and what their difficulty is, and
/// trains them packed, easy to hard.
#[test]
#[ignore = "needs a GPU"]
fn pretrain_rows_keep_their_bounds_and_difficulty() {
    let tmp = common::TempDir::new("seqpack-pretrain");
    let data = tmp.path().join("rows.jsonl");
    write_tagged_rows(&data);
    let out = tmp.path().join("out");
    let run = ferrotensor(&[
        "pretrain",
        "--data",
        s(&data),
        "--out",
        s(&out),
        "--layers",
        "2",
        "--hidden",
        "64",
        "--heads",
        "4",
        "--context",
        "128",
        "--batch-size",
        "1",
        "--grad-accum",
        "1",
        "--max-steps",
        "2",
        "--pack",
        "--curriculum",
    ]);
    assert_success(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("curriculum: 2 easy, 2 medium, 2 hard examples"),
        "{stderr}"
    );
    assert!(stderr.contains("pack:   6 examples in "), "{stderr}");
    // A u32 token count and the class of every row, in file order.
    let index = std::fs::read(out.join("rows.bin")).expect("row index");
    let (rows, rest) = index.as_chunks::<5>();
    assert!(rest.is_empty(), "{} bytes left over", rest.len());
    let codes: Vec<u8> = rows.iter().map(|row| row[4]).collect();
    assert_eq!(codes, [3, 1, 2, 3, 1, 2]);
    let total: u64 = rows
        .iter()
        .map(|&[a, b, c, d, _]| u64::from(u32::from_le_bytes([a, b, c, d])))
        .sum();
    let tokens = std::fs::metadata(out.join("tokens.bin")).expect("tokens");
    assert_eq!(total * 4, tokens.len());
}
