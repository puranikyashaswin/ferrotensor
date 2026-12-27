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
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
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

type Weights = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// The f32 tensors of a safetensors file and its metadata.
fn read_f32(path: &Path) -> (Weights, Option<HashMap<String, String>>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (_, header) = safetensors::SafeTensors::read_metadata(&bytes).expect("header");
    let weights = safetensors::SafeTensors::deserialize(&bytes)
        .expect("safetensors")
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name}");
            let (words, _) = view.data().as_chunks::<4>();
            let values = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
            (name, (view.shape().to_vec(), values))
        })
        .collect();
    (weights, header.metadata().clone())
}

fn write_f32(path: &Path, weights: &Weights, metadata: Option<HashMap<String, String>>) {
    let bytes: Vec<Vec<u8>> = weights
        .values()
        .map(|(_, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
        .collect();
    let views = weights
        .iter()
        .zip(&bytes)
        .map(|((name, (shape, _)), data)| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), data)
                    .expect("tensor view");
            (name.as_str(), view)
        });
    safetensors::serialize_to_file(views, &metadata, path).expect("write weights");
}

/// The tiny model with a head of its own and, in every block of 32 inputs of
/// each projection and of the head, one weight far above the rest. The int8
/// scale of a block follows its largest weight, so the others keep few int8
/// levels, and a model that reads the copies gives another loss than the f32
/// model.
fn write_outlier_model(dir: &Path) {
    common::write_tiny_llama(dir);
    common::write_tiny_tokenizer(dir);
    let path = dir.join("config.json");
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("config")).expect("json");
    config["tie_word_embeddings"] = false.into();
    std::fs::write(&path, config.to_string()).expect("write config");

    let path = dir.join("model.safetensors");
    let (mut weights, metadata) = read_f32(&path);
    let head = common::pseudo_random(common::VOCAB * common::HIDDEN, 99, 0.2);
    let shape = vec![common::VOCAB, common::HIDDEN];
    weights.insert("lm_head.weight".into(), (shape, head));
    for (name, (shape, values)) in &mut weights {
        if shape.len() == 2 && !name.contains("embed_tokens") {
            // Hugging Face layout: a row holds the inputs of one output.
            for (row, inputs) in values.chunks_mut(shape[1]).enumerate() {
                for block in inputs.chunks_mut(32) {
                    let at = row * 7 % block.len();
                    block[at] = if row % 2 == 0 { OUTLIER } else { -OUTLIER };
                }
            }
        }
    }
    write_f32(&path, &weights, metadata);
}

const OUTLIER: f32 = 8.0;

/// What an int8 copy rounded to nearest holds for `values`, one block of 32
/// inputs of one output: one f16 scale, the smallest not below amax / 127,
/// and each weight over the scale rounded to the nearest integer, ties away
/// from zero.
fn int8_block(values: &[f32]) -> Vec<f32> {
    let amax = values.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
    if amax == 0.0 {
        return values.to_vec();
    }
    let target = amax / 127.0;
    // The spacing of f16 values where `target` lies.
    let exponent = ((target.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let spacing = 2f64.powi(exponent.max(-14) - 10);
    let scale = (target / spacing).ceil() * spacing;
    values
        .iter()
        .map(|&v| ((f64::from(v) / scale).round() * scale) as f32)
        .collect()
}

/// Replaces every matrix but the embedding table by what its int8 copy holds.
/// `inputs_along_rows` says which axis the blocks run along: the rows of a
/// Hugging Face file (`[out, in]`), or the columns of a file of trained
/// weights (`[in, out]`).
fn round_to_int8(weights: &mut Weights, inputs_along_rows: bool) {
    for (name, (shape, values)) in weights {
        if shape.len() != 2 || name.contains("embed_tokens") {
            continue;
        }
        let (rows, cols) = (shape[0], shape[1]);
        let (inputs, outputs) = if inputs_along_rows {
            (cols, rows)
        } else {
            (rows, cols)
        };
        for output in 0..outputs {
            let at = |input: usize| {
                if inputs_along_rows {
                    output * cols + input
                } else {
                    input * cols + output
                }
            };
            for start in (0..inputs).step_by(32) {
                let block: Vec<usize> = (start..inputs.min(start + 32)).map(at).collect();
                let rounded = int8_block(&block.iter().map(|&i| values[i]).collect::<Vec<_>>());
                for (&i, v) in block.iter().zip(rounded) {
                    values[i] = v;
                }
            }
        }
    }
}

/// The held-out loss `eval` gives for `model` (with the weights of `lora`, a
/// file of trained weights) on `data`, in f32.
fn f32_loss(model: &Path, data: &Path, lora: Option<&Path>) -> f64 {
    let mut args = vec![
        "eval",
        "--model",
        s(model),
        "--data",
        s(data),
        "--task",
        "pretrain",
        "--seq-len",
        "16",
        "--f32-weights",
        "--json",
    ];
    if let Some(lora) = lora {
        args.extend_from_slice(&["--lora", s(lora)]);
    }
    json_of(&ferrotensor(&args))["loss"].as_f64().expect("loss")
}

/// A model directory and token files for q8-train runs of a tiny model.
struct Outlier {
    dir: common::TempDir,
}

impl Outlier {
    fn new(tag: &str) -> Self {
        let dir = common::TempDir::new(tag);
        std::fs::create_dir(dir.path().join("model")).expect("model dir");
        write_outlier_model(&dir.path().join("model"));
        common::write_token_bin(&dir.path().join("train.bin"), 16 * 32 + 1);
        common::write_token_bin(&dir.path().join("eval.bin"), 16 * 8 + 1);
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// `train` in q8-train on every weight but the embedding table, into
    /// `out`, with the flags of `extra`.
    fn train(&self, command: &str, out: &str, extra: &[&str]) -> Value {
        let (model, data, out) = (self.path("model"), self.path("train.bin"), self.path(out));
        let mut args = vec![
            command,
            "--model",
            s(&model),
            "--data",
            s(&data),
            "--task",
            "pretrain",
            "--seq-len",
            "16",
            "--out",
            s(&out),
            "--precision",
            "q8-train",
            "--train-modules",
            "all",
            "--f32-weights",
            "--warmup-steps",
            "0",
            "--log-every",
            "1",
            "--json",
        ];
        args.extend_from_slice(extra);
        json_of(&ferrotensor(&args))
    }
}

/// `(step, eval_loss, eval_loss_f32_masters)` of every evaluation logged in
/// `out`.
fn eval_rows(out: &Path) -> Vec<(u64, f64, f64)> {
    std::fs::read_to_string(out.join("metrics.jsonl"))
        .expect("metrics")
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|row| !row["eval_loss"].is_null())
        .map(|row| {
            (
                row["step"].as_u64().expect("step"),
                row["eval_loss"].as_f64().expect("eval_loss"),
                row["eval_loss_f32_masters"].as_f64().unwrap_or(f64::NAN),
            )
        })
        .collect()
}

/// Two losses of the same weights agree to this fraction: the int8 kernels and
/// the f32 kernels add in another order.
const TOLERANCE: f64 = 1e-4;

/// Whether two losses are those of the same weights.
fn same_loss(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOLERANCE * b.abs().max(1.0)
}

/// Whether two losses are clearly those of different weights.
fn different_loss(a: f64, b: f64) -> bool {
    (a - b).abs() > 20.0 * TOLERANCE * b.abs().max(1.0)
}

/// Every held-out loss of a q8-train run (before, every `--eval-every` steps
/// and after) is that of the weights the run trains with: the int8 copies,
/// rounded to nearest. The loss of the f32 masters is logged next to it. Both
/// are checked against `eval` on weights built here, on the host.
#[test]
#[ignore = "needs a GPU"]
fn q8_train_scores_the_int8_copies_and_the_f32_masters() {
    let run = Outlier::new("q8-train-eval");
    let (model, eval) = (run.path("model"), run.path("eval.bin"));
    // Before training: the model as written, and with its int8 values.
    let rounded = run.path("rounded");
    std::fs::create_dir(&rounded).expect("model dir");
    for file in ["config.json", "tokenizer.json"] {
        std::fs::copy(model.join(file), rounded.join(file)).expect("copy");
    }
    let (mut weights, metadata) = read_f32(&model.join("model.safetensors"));
    round_to_int8(&mut weights, true);
    write_f32(&rounded.join("model.safetensors"), &weights, metadata);
    let (int8_before, f32_before) = (
        f32_loss(&rounded, &eval, None),
        f32_loss(&model, &eval, None),
    );
    eprintln!("before training: int8 {int8_before:.4}, f32 masters {f32_before:.4}");
    assert!(
        different_loss(int8_before, f32_before),
        "the model must tell the two apart: {int8_before} {f32_before}"
    );

    // A small rate: q8-train closes the gap between its int8 copies and the
    // masters as it trains, and the figures below must still tell them apart.
    let summary = run.train(
        "train",
        "out",
        &[
            "--eval-data",
            s(&eval),
            "--eval-every",
            "1",
            "--eval-samples",
            "1000",
            "--max-steps",
            "2",
            "--grad-accum",
            "1",
            "--lr",
            "5e-3",
        ],
    );
    let figure = |name: &str| {
        summary[name]
            .as_f64()
            .unwrap_or_else(|| panic!("no {name}: {summary}"))
    };
    let before = figure("eval_loss_before");
    assert!(
        same_loss(before, int8_before),
        "eval before {before}, the int8 copies give {int8_before}, the f32 masters {f32_before}"
    );
    let masters = figure("eval_loss_before_f32_masters");
    assert!(same_loss(masters, f32_before), "{masters} {f32_before}");

    // After training: the trained weights the run saved, and their int8 values.
    let out = run.path("out");
    let trained = out.join("trained_weights.safetensors");
    let (mut weights, metadata) = read_f32(&trained);
    let down = "model.layers.0.mlp.down_proj.weight";
    assert_eq!(
        weights[down].0,
        [common::FFN, common::HIDDEN],
        "a file of trained weights holds [in, out]"
    );
    round_to_int8(&mut weights, false);
    let rounded_trained = run.path("trained_int8.safetensors");
    write_f32(&rounded_trained, &weights, metadata);
    let int8_after = f32_loss(&model, &eval, Some(&rounded_trained));
    let f32_after = f32_loss(&model, &eval, Some(&trained));
    eprintln!("after training: int8 {int8_after:.4}, f32 masters {f32_after:.4}");
    assert!(
        different_loss(int8_after, f32_after),
        "{int8_after} {f32_after}"
    );
    let after = figure("eval_loss_after");
    assert!(
        same_loss(after, int8_after),
        "eval after {after}, the int8 copies give {int8_after}, the f32 masters {f32_after}"
    );
    let masters = figure("eval_loss_after_f32_masters");
    assert!(same_loss(masters, f32_after), "{masters} {f32_after}");

    // The log has both figures of every evaluation; the one after a step is
    // the int8 one of that step's weights too.
    let rows = eval_rows(&out);
    assert_eq!(
        rows.iter().map(|r| r.0).collect::<Vec<_>>(),
        [0, 1, 2],
        "{rows:?}"
    );
    for &(step, int8, masters) in &rows {
        assert!(
            different_loss(int8, masters),
            "step {step}: {int8} {masters}"
        );
    }
    // The log holds the f32 value widened to f64, the summary its short form.
    let last = (after, figure("eval_loss_after_f32_masters"));
    assert_eq!(
        (rows[2].1 as f32, rows[2].2 as f32),
        (last.0 as f32, last.1 as f32)
    );

    // `finetune` evaluates the same way.
    let summary = run.train(
        "finetune",
        "finetune",
        &[
            "--eval-data",
            s(&eval),
            "--eval-samples",
            "1000",
            "--max-steps",
            "1",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--lr",
            "1e-2",
        ],
    );
    let before = summary["eval_loss_before"].as_f64().expect("held out");
    assert!(same_loss(before, int8_before), "{before} {int8_before}");
    let masters = summary["eval_loss_before_f32_masters"]
        .as_f64()
        .expect("masters");
    assert!(same_loss(masters, f32_before), "{masters} {f32_before}");
}

/// The evaluation of a q8-train run rounds to nearest, so its figure depends
/// on the weights alone: bit for bit the same at every step and seed while the
/// weights stay.
#[test]
#[ignore = "needs a GPU"]
fn q8_train_evaluation_is_repeatable() {
    let run = Outlier::new("q8-train-repeat");
    let eval = run.path("eval.bin");
    let mut seen = Vec::new();
    for seed in ["0", "1"] {
        let out = format!("seed-{seed}");
        run.train(
            "train",
            &out,
            &[
                "--eval-data",
                s(&eval),
                "--eval-every",
                "1",
                "--max-steps",
                "3",
                "--grad-accum",
                "1",
                "--lr",
                "0",
                "--seed",
                seed,
            ],
        );
        seen.extend(eval_rows(&run.path(&out)));
    }
    assert_eq!(seen.len(), 8, "{seen:?}");
    for &(step, int8, masters) in &seen {
        assert_eq!(
            (int8.to_bits(), masters.to_bits()),
            (seen[0].1.to_bits(), seen[0].2.to_bits()),
            "step {step}: {seen:?}"
        );
    }
}

/// An evaluation reads copies rounded to nearest; the next training step
/// redraws the copies of its own step, so a run that evaluates, also between
/// the two halves of an accumulation window, ends with the very losses and
/// weights of one that never does.
#[test]
#[ignore = "needs a GPU"]
fn q8_train_evaluation_does_not_change_the_run() {
    let run = Outlier::new("q8-train-undisturbed");
    let eval = run.path("eval.bin");
    let flags = [
        "--max-steps",
        "4",
        "--batch-size",
        "3",
        "--grad-accum",
        "2",
        "--lr",
        "1e-2",
    ];
    let mut evaluated = flags.to_vec();
    evaluated.extend_from_slice(&["--eval-data", s(&eval), "--eval-every", "1"]);
    run.train("train", "evaluated", &evaluated);
    run.train("train", "plain", &flags);
    let (evaluated, plain) = (run.path("evaluated"), run.path("plain"));
    assert_eq!(eval_rows(&evaluated).len(), 5);
    let losses = step_losses(&plain);
    assert_eq!(losses.len(), 4);
    assert_eq!(step_losses(&evaluated), losses);
    let file = "trained_weights.safetensors";
    let (a, b) = (tensors(&evaluated.join(file)), tensors(&plain.join(file)));
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (name, values) in &a {
        assert!(values == &b[name], "{name}: evaluating changed the run");
    }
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
/// (of the f16 copies and of the int8 copies) lie within 0.02 of each other.
/// The int8 copies take under a third of their f32 masters.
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
    assert!(difference.abs() <= 0.02, "{difference}");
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
