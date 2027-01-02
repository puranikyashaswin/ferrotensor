//! The cooperative-matrix kernels as the default on a Vulkan NVIDIA GPU: the
//! cached self-check verdict, the fall back to the f32 kernels when f16
//! overflows in generate, eval and training, and the `f16_overflows` keys.
//!
//! Each test asks `info --json` for `coop_default` and skips, with a message,
//! when the kernels are not running on this device (any adapter but Vulkan
//! NVIDIA without `FERROTENSOR_EXPERIMENTAL=1`).

#![allow(clippy::expect_used, clippy::panic)]

mod common;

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
