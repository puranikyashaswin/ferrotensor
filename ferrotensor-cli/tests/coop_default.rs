//! The cooperative-matrix kernels as the default on a Vulkan NVIDIA GPU: the
//! cached self-check verdict, the fall back to the f32 kernels when f16
//! overflows in generate, chat, serve, eval and training, the `f16_overflows`
//! keys, and the commands that send products with 4-bit and 8-bit weights there.
//!
//! Each test asks `info --json` for `coop_default` and skips, with a message,
//! when the kernels are not running on this device (any adapter but Vulkan
//! NVIDIA without `FERROTENSOR_EXPERIMENTAL=1`).

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Output};

const EXPERIMENTAL: &str = "FERROTENSOR_EXPERIMENTAL";

/// The binary with `FERROTENSOR_EXPERIMENTAL` set to `policy` (removed when
/// `None`) and its autotune cache, and so its self-check file, in `cache`.
fn ferrotensor(args: &[&str], policy: Option<&str>, cache: &Path) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
    command
        .args(args)
        .env("FERROTENSOR_AUTOTUNE_CACHE", cache.join("autotune.txt"));
    match policy {
        Some(value) => command.env(EXPERIMENTAL, value),
        None => command.env_remove(EXPERIMENTAL),
    };
    command.output().expect("run the ferrotensor binary")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

fn assert_success(out: &Output) {
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        text(&out.stdout),
        text(&out.stderr)
    );
}

fn json(out: &Output) -> serde_json::Value {
    assert_success(out);
    serde_json::from_slice(&out.stdout).expect("one JSON object on stdout")
}

/// What `info --json` says the kernels are doing under `policy`.
fn coop_default(policy: Option<&str>, cache: &Path) -> String {
    let info = json(&ferrotensor(&["info", "--json"], policy, cache));
    info["coop_default"]
        .as_str()
        .expect("coop_default is a string")
        .to_owned()
}

/// Whether the kernels run by default here; prints why a test skips if not.
fn runs_by_default(test: &str, cache: &Path) -> bool {
    let state = coop_default(None, cache);
    if state == "on" {
        return true;
    }
    eprintln!("{test}: skipped, coop_default is {state:?} on this device");
    false
}

/// A model directory whose RMSNorm weights are `norm`.
fn model_dir(tag: &str, norm: f32) -> common::TempDir {
    let dir = common::TempDir::new(tag);
    common::write_tiny_llama_with_norm(dir.path(), norm);
    common::write_tiny_tokenizer(dir.path());
    dir
}

/// 40 words: enough rows for the cooperative matmul (32 and up).
fn long_prompt() -> String {
    (0..40)
        .map(|i| format!("w{}", 4 + i % 50))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
#[ignore = "needs a GPU"]
fn the_off_switch_and_the_override_are_reported() {
    let cache = common::TempDir::new("coop-policy");
    assert_eq!(coop_default(Some("0"), cache.path()), "off");
    // A device without the matrices stays off whatever the override says.
    let forced = coop_default(Some("1"), cache.path());
    assert!(["forced", "off"].contains(&forced.as_str()), "{forced}");
}

#[test]
#[ignore = "needs a GPU"]
fn the_self_check_verdict_is_stored_and_read_back() {
    let cache = common::TempDir::new("coop-check");
    if !runs_by_default(
        "the_self_check_verdict_is_stored_and_read_back",
        cache.path(),
    ) {
        return;
    }
    // `info --json` only reads a verdict; the first use of the kernels, here
    // the engine that `info --check` builds, runs the check and stores it.
    let file = cache.path().join("coop-check.txt");
    json(&ferrotensor(
        &["info", "--check", "--json"],
        None,
        cache.path(),
    ));
    let stored = std::fs::read_to_string(&file).expect("the first run stores a verdict");
    assert_eq!(stored.lines().nth(1), Some("result=pass"), "{stored}");

    // A second run reads the verdict: a stored failure keeps the kernels off
    // without a recheck, and the first line of the file still names this
    // adapter, driver and version.
    let header = stored.lines().next().expect("header line");
    std::fs::write(
        &file,
        format!("{header}\nresult=fail\tinjected by the test\n"),
    )
    .expect("write a failed verdict");
    let out = ferrotensor(&["info", "--json"], None, cache.path());
    let info = json(&out);
    assert_eq!(info["coop_default"], "refused by self-check", "{info}");
    assert!(info["needs_many_workgroups"].is_null(), "{info}");

    // The answer of the first start stands on the line after the verdict.
    for (line, many) in [("workgroups=256", true), ("workgroups=64", false)] {
        std::fs::write(&file, format!("{header}\nresult=pass\n{line}\n")).expect("an answer");
        let info = json(&ferrotensor(&["info", "--json"], None, cache.path()));
        assert_eq!(info["coop_default"], "on", "{info}");
        assert_eq!(info["needs_many_workgroups"], many, "{info}");
    }

    // A verdict for another driver is not read: the check runs again.
    std::fs::write(&file, "adapter=other\nresult=fail\tstale\n").expect("write a stale verdict");
    json(&ferrotensor(
        &["info", "--check", "--json"],
        None,
        cache.path(),
    ));
    assert_eq!(coop_default(None, cache.path()), "on");
    let stored = std::fs::read_to_string(&file).expect("the check stored a new verdict");
    assert_eq!(stored.lines().nth(1), Some("result=pass"), "{stored}");

    // FERROTENSOR_EXPERIMENTAL=1 skips the check, so a stored failure is ignored.
    std::fs::write(
        &file,
        format!("{header}\nresult=fail\tinjected by the test\n"),
    )
    .expect("write a failed verdict");
    assert_eq!(coop_default(Some("1"), cache.path()), "forced");
}

#[test]
#[ignore = "needs a GPU"]
fn info_check_runs_the_coop_checks() {
    let cache = common::TempDir::new("coop-info-check");
    if !runs_by_default("info_check_runs_the_coop_checks", cache.path()) {
        return;
    }
    let info = json(&ferrotensor(
        &["info", "--check", "--json"],
        None,
        cache.path(),
    ));
    let checks = info["checks"].as_array().expect("checks");
    let coop: Vec<_> = checks
        .iter()
        .filter(|c| c["name"].as_str().is_some_and(|n| n.contains("coop")))
        .collect();
    assert!(coop.len() >= 3, "coop checks missing: {checks:?}");
    assert!(
        coop.iter().all(|c| c["passed"] == true),
        "a coop check failed: {coop:?}"
    );
}

/// Greedy `generate --raw --json` of `prompt`.
fn generate(model: &Path, prompt: &str, policy: Option<&str>, cache: &Path) -> Output {
    ferrotensor(
        &[
            "generate",
            "--model",
            s(model),
            "--raw",
            "--prompt",
            prompt,
            "--max-new-tokens",
            "6",
            "--temperature",
            "0",
            "--json",
        ],
        policy,
        cache,
    )
}

#[test]
#[ignore = "needs a GPU"]
fn an_f16_overflow_in_the_prompt_reruns_it_on_the_f32_kernels() {
    let cache = common::TempDir::new("coop-overflow-generate");
    if !runs_by_default(
        "an_f16_overflow_in_the_prompt_reruns_it_on_the_f32_kernels",
        cache.path(),
    ) {
        return;
    }
    // Norm weights of 1e5 put activations past 65,504 in the projections' input.
    let model = model_dir("coop-overflow-model", 1.0e5);
    let prompt = long_prompt();

    let guarded = generate(model.path(), &prompt, None, cache.path());
    let guarded_json = json(&guarded);
    let scalar = generate(model.path(), &prompt, Some("0"), cache.path());
    let scalar_json = json(&scalar);

    assert!(
        guarded_json["f16_overflows"].as_u64() > Some(0),
        "the prompt should overflow f16: {guarded_json}"
    );
    assert_eq!(scalar_json["f16_overflows"], 0, "{scalar_json}");
    let stderr = text(&guarded.stderr);
    assert!(
        stderr.contains("FERROTENSOR_EXPERIMENTAL=0"),
        "one warning names the switch: {stderr}"
    );
    assert_eq!(
        stderr.matches("went past the f16 range").count(),
        1,
        "warned once: {stderr}"
    );
    assert_eq!(
        guarded_json["text"], scalar_json["text"],
        "the rerun gives the f32 result"
    );

    // A prompt in range does not overflow and does not warn.
    let plain = model_dir("coop-plain-model", 1.0);
    let calm = generate(plain.path(), &prompt, None, cache.path());
    let calm_json = json(&calm);
    assert_eq!(calm_json["f16_overflows"], 0, "{calm_json}");
    assert!(!text(&calm.stderr).contains("f16 range"));
}

/// Without a cache every token of a reply takes a pass over the whole text. The prompt is one
/// token, whose pass is too short for the kernels, so the first that can overflow writes a token.
#[test]
#[ignore = "needs a GPU"]
fn an_f16_overflow_in_a_token_pass_without_a_cache_reruns_it_on_the_f32_kernels() {
    let cache = common::TempDir::new("coop-overflow-no-cache");
    if !runs_by_default(
        "an_f16_overflow_in_a_token_pass_without_a_cache_reruns_it_on_the_f32_kernels",
        cache.path(),
    ) {
        return;
    }
    let model = model_dir("coop-no-cache-model", 1.0e5);
    let run = |policy| {
        let mut args = vec!["generate", "--model", s(model.path()), "--raw"];
        args.extend(["--prompt", "w4", "--max-new-tokens", "6"]);
        args.extend(["--temperature", "0", "--no-kv-cache", "--json"]);
        json(&ferrotensor(&args, policy, cache.path()))
    };
    let (guarded, scalar) = (run(None), run(Some("0")));
    assert_eq!(guarded["prompt_tokens"], 1, "{guarded}");
    assert!(
        guarded["f16_overflows"].as_u64() > Some(0),
        "a pass of two rows should overflow f16: {guarded}"
    );
    assert_eq!(scalar["f16_overflows"], 0, "{scalar}");
    assert_eq!(
        guarded["text"], scalar["text"],
        "the rerun gives the f32 result"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn eval_reports_f16_overflows_and_matches_the_f32_run() {
    let cache = common::TempDir::new("coop-overflow-eval");
    if !runs_by_default(
        "eval_reports_f16_overflows_and_matches_the_f32_run",
        cache.path(),
    ) {
        return;
    }
    let model = model_dir("coop-eval-model", 1.0e5);
    let data = common::TempDir::new("coop-eval-data");
    let file = data.path().join("val.jsonl");
    let line = serde_json::json!({ "prompt": long_prompt(), "response": "w9 w10 w11" });
    std::fs::write(&file, format!("{line}\n{line}\n")).expect("write the eval data");
    let eval = |policy| {
        json(&ferrotensor(
            &[
                "eval",
                "--model",
                s(model.path()),
                "--data",
                s(&file),
                "--no-chat-template",
                "--json",
            ],
            policy,
            cache.path(),
        ))
    };
    let guarded = eval(None);
    let scalar = eval(Some("0"));
    assert!(
        guarded["f16_overflows"].as_u64() > Some(0),
        "no overflow seen: {guarded}"
    );
    assert_eq!(scalar["f16_overflows"], 0, "{scalar}");
    assert_eq!(
        guarded["loss"], scalar["loss"],
        "the rerun gives the f32 loss"
    );
    assert_eq!(guarded["tokens"], scalar["tokens"]);
}

#[test]
#[ignore = "needs a GPU"]
fn training_turns_the_coop_kernels_off_after_skipped_steps() {
    let cache = common::TempDir::new("coop-overflow-train");
    if !runs_by_default(
        "training_turns_the_coop_kernels_off_after_skipped_steps",
        cache.path(),
    ) {
        return;
    }
    // Large enough that the MLP's f16 staging overflows, small enough that the
    // f32 gradients (and their norm, a sum of squares) stay finite.
    let model = model_dir("coop-train-model", 3.0e3);
    let out = common::TempDir::new("coop-train-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 2_000);
    let run = ferrotensor(
        &[
            "train",
            "--model",
            s(model.path()),
            "--data",
            s(&data),
            "--task",
            "pretrain",
            "--seq-len",
            "64",
            "--out",
            s(out.path()),
            "--max-steps",
            "8",
            "--grad-accum",
            "1",
            "--batch-size",
            "1",
            "--log-every",
            "1",
            "--lora-rank",
            "4",
            "--json",
        ],
        None,
        cache.path(),
    );
    let summary = json(&run);
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("cooperative-matrix kernels are off from now on"),
        "{stderr}"
    );
    assert!(stderr.contains("FERROTENSOR_EXPERIMENTAL=0"), "{stderr}");
    let scaler = &summary["loss_scaler"];
    assert!(
        scaler["skipped_steps"].as_u64() >= Some(3),
        "skipped steps stay counted: {scaler}"
    );
    assert_eq!(summary["steps"], 8, "training goes on after the fallback");
}

#[test]
#[ignore = "needs a GPU"]
fn an_f16_overflow_in_a_speculative_verify_pass_reruns_it_on_the_f32_kernels() {
    let cache = common::TempDir::new("coop-overflow-speculate");
    if !runs_by_default(
        "an_f16_overflow_in_a_speculative_verify_pass_reruns_it_on_the_f32_kernels",
        cache.path(),
    ) {
        return;
    }
    // The prompt has 31 tokens, so its pass runs on the f32 kernels. The
    // n-gram drafter guesses from the earlier copy of the last token; a
    // prompt that starts and ends on the same word gives it 30 tokens at
    // once, and a verify pass with 31 guesses has 32 rows. Which word does
    // it depends on the model, so the test looks for one on the f32 kernels.
    let model = model_dir("coop-speculate-model", 1.0e5);
    let run = |policy, prompt: &str| {
        let out = ferrotensor(
            &[
                "generate",
                "--model",
                s(model.path()),
                "--raw",
                "--prompt",
                prompt,
                "--max-new-tokens",
                "160",
                "--temperature",
                "0",
                "--speculate",
                "ngram",
                "--draft-tokens",
                "40",
                "--json",
            ],
            policy,
            cache.path(),
        );
        (json(&out), text(&out.stderr))
    };
    let prompts: Vec<String> = (4..64)
        .map(|c| {
            let middle: Vec<String> = (5..34).map(|i| format!("w{i}")).collect();
            format!("w{c} {} w{c}", middle.join(" "))
        })
        .collect();
    let prompt = prompts
        .iter()
        .find(|p| run(Some("0"), p).0["draft_tokens_proposed"].as_u64() >= Some(31))
        .expect("some prompt makes the drafter guess 31 tokens or more");
    let (guarded, stderr) = run(None, prompt);
    let (scalar, _) = run(Some("0"), prompt);
    assert!(
        guarded["f16_overflows"].as_u64() > Some(0),
        "a verify pass of 32 rows should overflow f16: {guarded}"
    );
    assert!(stderr.contains("FERROTENSOR_EXPERIMENTAL=0"), "{stderr}");
    assert_eq!(scalar["f16_overflows"], 0, "{scalar}");
    assert_eq!(
        guarded["text"], scalar["text"],
        "the rerun gives the f32 result"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn refused_self_check_overrules_calibration_in_tune_and_train() {
    let cache = common::TempDir::new("coop-refused-cal");
    if !runs_by_default(
        "refused_self_check_overrules_calibration_in_tune_and_train",
        cache.path(),
    ) {
        return;
    }
    let cal_pass = cache.path().join("calibrate_pass.txt");
    let cal_refused = cache.path().join("calibrate_refused.txt");
    let first = json(&ferrotensor(
        &["tune", "--cache", s(&cal_pass), "--json"],
        None,
        cache.path(),
    ));
    assert_eq!(first["matrix_cores"]["coop_available"], true, "{first}");
    let check_file = cache.path().join("coop-check.txt");
    let stored = std::fs::read_to_string(&check_file).expect("coop-check.txt written");
    let header = stored.lines().next().expect("header line");
    std::fs::write(
        &check_file,
        format!("{header}\nresult=fail\tinjected by test\n"),
    )
    .expect("write failed self-check");

    let refused_tune = json(&ferrotensor(
        &["tune", "--retune", "--cache", s(&cal_refused), "--json"],
        None,
        cache.path(),
    ));
    assert_eq!(
        refused_tune["matrix_cores"]["coop_available"], false,
        "{refused_tune}"
    );
    assert!(
        refused_tune["attention_fusion"]["flash_coop_preferred"].is_null(),
        "{refused_tune}"
    );
    for b in refused_tune["attention_fusion"]["buckets"]
        .as_array()
        .expect("buckets")
    {
        assert!(b["flash_coop_32_us"].is_null(), "{b}");
        assert!(b["flash_coop_64_us"].is_null(), "{b}");
    }

    let model = model_dir("coop-refused-train-model", 1.0);
    let out = common::TempDir::new("coop-refused-train-out");
    let data = out.path().join("tokens.bin");
    common::write_token_bin(&data, 512);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
    cmd.args([
        "train",
        "--model",
        s(model.path()),
        "--data",
        s(&data),
        "--task",
        "pretrain",
        "--seq-len",
        "64",
        "--out",
        s(out.path()),
        "--max-steps",
        "1",
        "--grad-accum",
        "1",
        "--batch-size",
        "1",
        "--log-every",
        "1",
        "--lora-rank",
        "4",
        "--json",
    ])
    .env(
        "FERROTENSOR_AUTOTUNE_CACHE",
        cache.path().join("autotune.txt"),
    )
    .env("FERROTENSOR_CALIBRATE_CACHE", &cal_pass)
    .env_remove(EXPERIMENTAL);
    let train_out = cmd.output().expect("run train");
    let summary = json(&train_out);
    assert!(
        summary.get("loss_scaler").is_none(),
        "refused self-check must keep coop kernels off despite cached calibration: {summary}"
    );
}

/// Whether the selected GPU runs the kernels by default and offers 16x16 matrices, which those
/// for 4-bit and 8-bit weights take; prints why a test skips if not.
fn runs_16x16_by_default(test: &str, cache: &Path) -> bool {
    if !runs_by_default(test, cache) {
        return false;
    }
    let info = json(&ferrotensor(&["info", "--json"], None, cache));
    let adapters = info["adapters"].as_array().expect("adapters");
    let selected = adapters.iter().find(|a| a["selected"] == true);
    let shapes = selected.and_then(|a| a["cooperative_matrix"].as_array());
    let sixteen = shapes.is_some_and(|shapes| {
        let of_16 = |shape: &serde_json::Value| ["m", "n", "k"].iter().all(|d| shape[d] == 16);
        shapes.iter().any(of_16)
    });
    if !sixteen {
        eprintln!("{test}: skipped, this device has no 16x16 matrices");
    }
    sixteen
}

/// The summary of a run with `quant` for `FERROTENSOR_COOP_QUANT`, and whether it sent a product
/// with quantized weights to these kernels: the first one checks them and keeps the verdict.
fn run_quantized(args: &[&str], quant: Option<&str>) -> (serde_json::Value, bool) {
    let cache = common::TempDir::new("coop-quant-cache");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
    command
        .args(args)
        .env(
            "FERROTENSOR_AUTOTUNE_CACHE",
            cache.path().join("autotune.txt"),
        )
        .env_remove(EXPERIMENTAL)
        .env_remove("FERROTENSOR_COOP_QUANT")
        .envs(quant.map(|value| ("FERROTENSOR_COOP_QUANT", value)));
    let summary = json(&command.output().expect("run the ferrotensor binary"));
    match std::fs::read_to_string(cache.path().join("coop-quant-check.txt")) {
        Ok(stored) => {
            assert_eq!(stored.lines().nth(1), Some("result=pass"), "{stored}");
            (summary, true)
        }
        Err(_) => (summary, false),
    }
}

fn write_lines(path: &Path, lines: &[serde_json::Value]) {
    let lines: String = lines.iter().map(|line| format!("{line}\n")).collect();
    std::fs::write(path, lines).expect("write the data");
}

/// Trains two steps and scores a few rows on 4-bit and on 8-bit weights.
#[test]
#[ignore = "needs a GPU"]
fn training_and_scoring_send_quantized_weights_to_the_coop_kernels() {
    let cache = common::TempDir::new("coop-quant");
    if !runs_16x16_by_default(
        "training_and_scoring_send_quantized_weights_to_the_coop_kernels",
        cache.path(),
    ) {
        return;
    }
    let model = model_dir("coop-quant-model", 1.0);
    let data = common::TempDir::new("coop-quant-data");
    let (rows, pairs, items, answers) = (
        data.path().join("rows.jsonl"),
        data.path().join("pairs.jsonl"),
        data.path().join("items.jsonl"),
        data.path().join("answers.jsonl"),
    );
    let prompt = long_prompt();
    write_lines(
        &rows,
        &vec![serde_json::json!({ "prompt": prompt, "response": "w9 w10 w11" }); 4],
    );
    write_lines(
        &pairs,
        &vec![
            serde_json::json!({ "prompt": prompt, "chosen": "w9 w10", "rejected": "w11 w12" });
            4
        ],
    );
    write_lines(
        &items,
        &[serde_json::json!({ "id": 1, "context": prompt, "choices": ["w9 w10", "w11 w12"] })],
    );
    write_lines(
        &answers,
        &[serde_json::json!({ "id": 1, "context": prompt, "until": [], "max_new_tokens": 2 })],
    );
    let run = |command: &str, task: &str, file: &Path, bits: &str, quant: Option<&str>| {
        let out = common::TempDir::new("coop-quant-out");
        let mut args = vec![command, "--model", s(model.path()), "--data", s(file)];
        args.extend(["--task", task, "--json", bits]);
        if bits == "--q4-weights" {
            args.extend(["--q4-group", "32"]);
        }
        if !matches!(task, "choices" | "generate") {
            args.push("--no-chat-template");
        }
        if command == "train" {
            args.extend([
                "--out",
                s(out.path()),
                "--max-steps",
                "2",
                "--lora-rank",
                "4",
            ]);
            args.extend([
                "--batch-size",
                "2",
                "--grad-accum",
                "1",
                "--eval-data",
                s(file),
            ]);
        }
        run_quantized(&args, quant)
    };
    for (command, task, file, bits, takes) in [
        ("train", "sft", &rows, "--q4-weights", true),
        ("train", "sft", &rows, "--q8-weights", true),
        // The held-out score of pairs is not taken again after an overflow.
        ("train", "dpo", &pairs, "--q4-weights", false),
        ("eval", "sft", &rows, "--q4-weights", true),
        ("eval", "sft", &rows, "--q8-weights", false),
        ("eval", "choices", &items, "--q4-weights", true),
        ("eval", "choices", &items, "--q8-weights", false),
        ("eval", "dpo", &pairs, "--q4-weights", false),
        ("eval", "generate", &answers, "--q4-weights", true),
        ("eval", "generate", &answers, "--q8-weights", false),
    ] {
        let label = format!("{command} --task {task} {bits}");
        let (summary, took) = run(command, task, file, bits, None);
        assert_eq!(took, takes, "{label}: {summary}");
        let (scalar, took) = run(command, task, file, bits, Some("0"));
        assert!(!took, "{label} with the kernels kept off");
        if task == "sft" {
            let key = if command == "train" {
                "final_loss"
            } else {
                "loss"
            };
            let of = |summary: &serde_json::Value| summary[key].as_f64().expect("a loss");
            let (got, want) = (of(&summary), of(&scalar));
            assert!(
                (got - want).abs() < 2e-3 * want,
                "{label}: {got} and {want}"
            );
        }
    }
}

/// A way to ask for a reply: a command, or a server with flags.
#[derive(Clone, Copy, Debug)]
enum Ask {
    Generate,
    Chat,
    Serve(&'static [&'static str]),
}

/// The servers keep the text of a client that is alone in one piece, keep every text in pages, and
/// answer one request at a time.
const ASKS: [Ask; 5] = [
    Ask::Generate,
    Ask::Chat,
    Ask::Serve(&["--vram-mib", "4096"]),
    Ask::Serve(&["--vram-mib", "4096", "--cache-gb", "100"]),
    Ask::Serve(&["--cache-gb", "0.000001"]),
];

/// The greedy reply to a long prompt with the weights that `bits` names, and what was printed to
/// stderr. `cache` holds the verdicts on the kernels, `set` is the environment; a server must have
/// checked the kernels for quantized weights before it listens, if `checks`.
fn ask(
    (ask, model, bits): (Ask, &Path, &[&str]),
    cache: &Path,
    set: &[(&str, &str)],
    checks: bool,
) -> (String, String) {
    let environment = |command: &mut Command| choose(command, cache, set);
    let prompt = long_prompt();
    let run = |args: &[&str], key: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
        environment(&mut command);
        command.args(args).args(["--model", s(model), "--json"]);
        command.args(["--temperature", "0", "--max-new-tokens", "4"]);
        command.args(bits).stdin(std::process::Stdio::piped());
        command.stdout(std::process::Stdio::piped());
        command.stderr(std::process::Stdio::piped());
        let mut child = command.spawn().expect("run the ferrotensor binary");
        let mut stdin = child.stdin.take().expect("piped stdin");
        writeln!(stdin, "{prompt}").expect("write the message");
        drop(stdin);
        let out = child.wait_with_output().expect("wait for the reply");
        let reply = json(&out)[key].as_str().expect("a reply").to_owned();
        (reply, text(&out.stderr))
    };
    match ask {
        Ask::Generate => run(&["generate", "--prompt", &prompt], "text"),
        Ask::Chat => run(&["chat"], "reply"),
        Ask::Serve(flags) => {
            let server = common::Server::start_with(model, &[flags, bits].concat(), environment);
            let checked = cache.join("coop-quant-check.txt").exists();
            assert_eq!(checked, checks, "{ask:?}: {}", server.log);
            (served_reply(&server.addr, &prompt, 4), server.stop())
        }
    }
}

/// Gives `command` the environment `set`, and the kernels their verdicts in `cache`.
fn choose(command: &mut Command, cache: &Path, set: &[(&str, &str)]) {
    command
        .env("FERROTENSOR_AUTOTUNE_CACHE", cache.join("autotune.txt"))
        .env_remove(EXPERIMENTAL)
        .env_remove("FERROTENSOR_COOP_QUANT")
        .envs(set.iter().copied());
}

/// The greedy reply of the server at `addr` to one message.
fn served_reply(addr: &str, message: &str, tokens: usize) -> String {
    let messages = [serde_json::json!({ "role": "user", "content": message })];
    let body = serde_json::json!({ "messages": messages, "max_tokens": tokens });
    let (status, body) = common::http_post(addr, "/v1/chat/completions", &body.to_string());
    assert_eq!(status, 200, "{body}");
    let reply = &common::json_body(&body)["choices"][0]["message"]["content"];
    reply.as_str().expect("a reply").to_owned()
}

/// A model of [`model_dir`] with a chat template.
fn chat_model_dir(tag: &str, norm: f32) -> common::TempDir {
    let dir = model_dir(tag, norm);
    common::write_tiny_chatml_tokenizer(dir.path());
    dir
}

const FOUR_BITS: [&str; 3] = ["--q4-weights", "--q4-group", "32"];

#[test]
#[ignore = "needs a GPU"]
fn replies_send_4_bit_weights_to_the_coop_kernels() {
    let name = "replies_send_4_bit_weights_to_the_coop_kernels";
    let first = common::TempDir::new("coop-replies");
    if !runs_16x16_by_default(name, first.path()) {
        return;
    }
    let model = chat_model_dir("coop-replies-model", 1.0);
    for way in ASKS {
        for (bits, set, takes) in [
            (&FOUR_BITS[..], &[][..], true),
            (&FOUR_BITS, &[("FERROTENSOR_COOP_QUANT", "0")], false),
            (&["--q8-weights"], &[], false),
        ] {
            let cache = common::TempDir::new("coop-replies-cache");
            ask((way, model.path(), bits), cache.path(), set, takes);
            let checked = cache.path().join("coop-quant-check.txt").exists();
            assert_eq!(checked, takes, "{way:?} {bits:?} {set:?}");
        }
    }
}

/// The attention stays on the f32 kernels here and the head runs on one row, so only a product
/// with 4-bit weights can overflow.
#[test]
#[ignore = "needs a GPU"]
fn an_f16_overflow_on_4_bit_weights_gives_the_reply_of_the_f32_kernels() {
    let name = "an_f16_overflow_on_4_bit_weights_gives_the_reply_of_the_f32_kernels";
    let cache = common::TempDir::new("coop-replies-overflow");
    if !runs_16x16_by_default(name, cache.path()) {
        return;
    }
    let model = chat_model_dir("coop-replies-overflow-model", 1.0e5);
    // The pages have a message of their own.
    let overflowed = |log: &str| {
        log.contains("went past the f16 range") || log.contains("f16 overflow in cooperative")
    };
    for way in ASKS {
        let asked = (way, model.path(), &FOUR_BITS[..]);
        let set = |quant| {
            [
                ("FERROTENSOR_FLASH_COOP", "0"),
                ("FERROTENSOR_COOP_QUANT", quant),
            ]
        };
        let (reply, log) = ask(asked, cache.path(), &set(""), true);
        assert!(overflowed(&log), "{way:?}: {log}");
        let scalar = common::TempDir::new("coop-replies-scalar");
        let (want, log) = ask(asked, scalar.path(), &set("0"), false);
        assert!(!overflowed(&log), "{way:?} on the f32 kernels: {log}");
        assert_eq!(reply, want, "{way:?}");
    }
}

/// Messages of 24 words from the given one on, and the greedy replies of transformers 5.26.0 to
/// them on the tiny chat model with these norm weights, its 4-bit weights decoded. At every token
/// the best two are more than 0.1 standard deviations of the logits apart, so the rounding to f16
/// leaves the order alone.
const REPLIES: [(f32, [(usize, &str); 3]); 2] = [
    (
        30.0,
        [
            (18, "w48 w50 w26 </s> w20 w55 w53 w26 </s> w52 w4 w48"),
            (15, "w26 <pad> w39 w54 w28 w60 w12 w25 w39 w9 w28 w11"),
            (32, "<pad> w51 w39 w56 w54 w39 w8 w20 w39 w39 w39 <pad>"),
        ],
    ),
    (
        1.0e5,
        [
            (21, "w39 w24 w32 w54 w28 w39 w20 w7 w27 w50 w53 w26"),
            (10, "w55 w59 <pad> <pad> w22 w36 w11 w11 w21 w32 <pad> w11"),
            (18, "w48 w50 w26 </s> w20 w55 w53 w26 </s> w52 w4 w48"),
        ],
    ),
];

/// Three clients that ask at the same moment get their own replies, also where values leave f16.
/// That they share their steps is what
/// `clients_in_one_step_on_4_bit_weights_get_the_replies_of_transformers` counts.
#[test]
#[ignore = "needs a GPU"]
fn clients_at_once_on_4_bit_weights_get_the_replies_of_transformers() {
    let name = "clients_at_once_on_4_bit_weights_get_the_replies_of_transformers";
    let cache = common::TempDir::new("coop-clients");
    if !runs_16x16_by_default(name, cache.path()) {
        return;
    }
    let flags = ["--vram-mib", "4096", "--cache-gb", "100"];
    // The attention stays on its f32 kernels, so only a product can overflow.
    let set = [("FERROTENSOR_FLASH_COOP", "0")];
    for (norm, replies) in REPLIES {
        let model = chat_model_dir("coop-clients-model", norm);
        let environment = |command: &mut Command| choose(command, cache.path(), &set);
        let flags = [&flags[..], &FOUR_BITS].concat();
        let server = common::Server::start_with(model.path(), &flags, environment);
        let start = std::sync::Barrier::new(replies.len());
        let got = std::thread::scope(|scope| {
            let clients = replies.map(|(first, _)| {
                let (start, addr) = (&start, &server.addr);
                scope.spawn(move || {
                    let words: Vec<_> = (first..first + 24).map(|i| format!("w{i}")).collect();
                    start.wait();
                    served_reply(addr, &words.join(" "), 12)
                })
            });
            clients.map(|client| client.join().expect("a client"))
        });
        let log = server.stop();
        assert_eq!(got, replies.map(|(_, reply)| reply), "norm {norm}");
        let warned = log.contains("f16 overflow in cooperative");
        assert_eq!(warned, norm > 65_504.0, "norm {norm}: {log}");
    }
}

/// The plan search times its steps on the kernels that the training takes. Each of the two loads
/// the model and so says once that a stored failure keeps them off.
#[test]
#[ignore = "needs a GPU"]
fn the_plan_search_times_quantized_weights_on_the_coop_kernels() {
    let cache = common::TempDir::new("coop-quant-plan");
    if !runs_16x16_by_default(
        "the_plan_search_times_quantized_weights_on_the_coop_kernels",
        cache.path(),
    ) {
        return;
    }
    let check = ["info", "--check", "--json"];
    json(&ferrotensor(&check, None, cache.path()));
    let stored = std::fs::read_to_string(cache.path().join("coop-check.txt")).expect("a verdict");
    let header = stored.lines().next().expect("header line");
    std::fs::write(
        cache.path().join("coop-quant-check.txt"),
        format!("{header}\nresult=fail\tinjected by the test\n"),
    )
    .expect("write a failed verdict");

    let model = common::TempDir::new("coop-quant-plan-model");
    common::write_tiny_llama(model.path());
    common::write_tiny_chatml_tokenizer(model.path());
    let data = model.path().join("rows.jsonl");
    let row = |i| serde_json::json!({ "prompt": format!("w{i} w5 w6"), "response": "w20 w21" });
    write_lines(&data, &(4..36).map(row).collect::<Vec<_>>());
    let out = common::TempDir::new("coop-quant-plan-out");
    let run = ferrotensor(
        &[
            "finetune",
            "--model",
            s(model.path()),
            "--data",
            s(&data),
            "--out",
            s(out.path()),
            "--memory-mib",
            "8192",
            "--seq-len",
            "32",
            "--max-steps",
            "2",
            "--no-merge",
            "--q4-weights",
            "--q4-group",
            "32",
            "--autotune-plan",
            "--json",
        ],
        None,
        cache.path(),
    );
    assert_success(&run);
    let stderr = text(&run.stderr);
    let said = stderr
        .matches("quantized/MoE cooperative kernels failed")
        .count();
    assert_eq!(said, 2, "{stderr}");
}
