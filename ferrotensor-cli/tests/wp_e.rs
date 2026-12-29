//! `ferrotensor finetune` from a hub id to a merged model with its card, with
//! a stand-in for the `hf` program that copies a tiny checkpoint: no network.
//! The stand-in keeps the cache layout and the habits of the real one: a file
//! is written under `blobs/<name>.incomplete`, renamed when it is whole, and
//! linked into the snapshot.

#![cfg(unix)]
#![allow(clippy::expect_used, clippy::panic)]

mod common;

use serde_json::{json, Value};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The commit every download of the stand-in gives.
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// `hf download ID NAMES... [--revision=R] --cache-dir DIR`, from the folder
/// STAND_IN_REPO. Every call goes to STAND_IN_LOG.
const STAND_IN: &str = r#"#!/bin/sh
echo "$*" >> "$STAND_IN_LOG"
[ "$1" = download ] || exit 64
id=$2; shift 2
revision=main; names=
while [ $# -gt 0 ]; do
  case "$1" in
    --revision=*) revision=${1#--revision=};;
    --cache-dir) cache=$2; shift;;
    -*) echo "unknown option $1" >&2; exit 64;;
    *) names="$names $1";;
  esac
  shift
done
commit=0123456789abcdef0123456789abcdef01234567
model="$cache/models--$(echo "$id" | sed 's|/|--|')"
mkdir -p "$model/blobs" "$model/refs" "$model/snapshots/$commit"
[ "$revision" = $commit ] || printf %s $commit > "$model/refs/$revision"
for name in $names; do
  [ -f "$STAND_IN_REPO/$name" ] || continue
  [ -e "$model/snapshots/$commit/$name" ] && continue
  cp "$STAND_IN_REPO/$name" "$model/blobs/$name.incomplete" || exit 1
  mv "$model/blobs/$name.incomplete" "$model/blobs/$name"
  ln -s "../../blobs/$name" "$model/snapshots/$commit/$name"
done
"#;

/// The front matter and text of the base model's card.
const BASE_CARD: &str = "---\nlicense: apache-2.0\nlanguage:\n- en\n---\n# Tiny\n";

/// A hub repository, an empty cache, a stand-in `hf` and a data file.
struct Hub {
    dir: common::TempDir,
}

impl Hub {
    fn new(tag: &str) -> Self {
        let dir = common::TempDir::new(tag);
        for sub in ["repo", "cache", "bin"] {
            std::fs::create_dir(dir.path().join(sub)).expect("create folder");
        }
        let hub = Self { dir };
        let repo = hub.path("repo");
        common::write_tiny_llama(&repo);
        common::write_tiny_chatml_tokenizer(&repo);
        for (name, text) in [
            ("README.md", BASE_CARD),
            ("LICENSE", "the licence of the base model\n"),
            // Nothing asks for these: a pickle file and code.
            ("pytorch_model.bin", "pickle"),
            ("modeling_tiny.py", "raise SystemExit"),
        ] {
            std::fs::write(repo.join(name), text).expect("write repository file");
        }
        let hf = hub.path("bin/hf");
        std::fs::write(&hf, STAND_IN).expect("write stand-in");
        std::fs::set_permissions(&hf, std::fs::Permissions::from_mode(0o755))
            .expect("make it executable");
        std::fs::write(hub.path("rows.jsonl"), rows(0..24)).expect("write rows");
        std::fs::write(hub.path("held_out.jsonl"), rows(24..32)).expect("write rows");
        hub
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn text(&self, name: &str) -> String {
        self.path(name).to_str().expect("utf-8 path").to_string()
    }

    /// The snapshot that a download makes.
    fn snapshot(&self) -> PathBuf {
        self.path("cache/models--org--tiny/snapshots").join(COMMIT)
    }

    /// `ferrotensor` with the stand-in first on the search path.
    fn command(&self, args: &[&str]) -> Command {
        let path = std::env::var("PATH").expect("a search path");
        let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
        command
            .args(args)
            .current_dir(self.dir.path())
            .env("PATH", format!("{}:{path}", self.text("bin")))
            .env("HF_HUB_CACHE", self.path("cache"))
            .env("STAND_IN_REPO", self.path("repo"))
            .env("STAND_IN_LOG", self.path("calls"))
            .env_remove("HF_TOKEN");
        command
    }

    /// `finetune --model org/tiny` on the rows, into `out`.
    fn finetune(&self, extra: &[&str]) -> Command {
        let data = self.text("rows.jsonl");
        let mut args = vec!["finetune", "--model", "org/tiny", "--data", &data];
        args.extend_from_slice(&["--seq-len", "32", "--lora-rank", "4", "--log-every", "1"]);
        args.extend_from_slice(extra);
        self.command(&args)
    }

    /// What `hf` was called with, one line per call.
    fn calls(&self) -> Vec<String> {
        match std::fs::read_to_string(self.path("calls")) {
            Ok(text) => text.lines().map(str::to_string).collect(),
            Err(_) => Vec::new(),
        }
    }
}

/// Prompt and response rows in the words of the tiny tokenizer.
fn rows(range: std::ops::Range<usize>) -> String {
    range
        .map(|i| {
            let word = |n: usize| format!("w{}", 4 + (i * 7 + n) % 50);
            let prompt = format!("{} {}", word(0), word(1));
            let response = format!("{} {} w9", word(2), word(3));
            format!("{}\n", json!({"prompt": prompt, "response": response}))
        })
        .collect()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn run(command: &mut Command) -> Output {
    command.output().expect("run the ferrotensor binary")
}

/// Runs `command`, which has to end with code 0, and returns its JSON object.
fn json_of(command: &mut Command) -> (Value, String) {
    let out = run(command);
    let (stdout, stderr) = (text(&out.stdout), text(&out.stderr));
    assert_eq!(out.status.code(), Some(0), "{stdout}\n{stderr}");
    let json = serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}\n{stdout}"));
    (json, stderr)
}

/// The lines that announce a stage, without what follows the name.
fn stages(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| line.starts_with('['))
        .filter_map(|line| line.split(':').next())
        .collect()
}

/// The names of the files in `dir`, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("read folder")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    names
}

/// The value of the row `name` of the tables in a card.
fn card_row<'a>(card: &'a str, name: &str) -> &'a str {
    let start = format!("| {name} | ");
    card.lines()
        .find_map(|line| line.strip_prefix(&start)?.strip_suffix(" |"))
        .unwrap_or_else(|| panic!("no row {name:?} in\n{card}"))
}

fn sha256sum(path: &Path) -> String {
    let out = Command::new("sha256sum").arg(path).output();
    let out = match out {
        Ok(out) => out,
        // macOS has the Perl program instead.
        Err(_) => Command::new("shasum")
            .args(["-a", "256"])
            .arg(path)
            .output()
            .expect("run shasum"),
    };
    text(&out.stdout)[..64].to_string()
}

/// The download needs no GPU: a budget nothing fits ends the run at the plan.
#[test]
fn a_hub_id_is_downloaded_once_and_only_files_that_are_read() {
    let hub = Hub::new("wp-e-download");
    let too_small = ["--memory-mib", "1"];
    let out = run(&mut hub.finetune(&too_small));
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("no configuration fits"), "{stderr}");
    assert_eq!(
        names(&hub.snapshot()),
        [
            "LICENSE",
            "README.md",
            "config.json",
            "model.safetensors",
            "tokenizer.json"
        ]
    );
    let calls = hub.calls();
    assert_eq!(calls.len(), 2, "{calls:?}");
    // Small files first, then the weights of the same commit.
    assert!(calls[0].starts_with("download org/tiny config.json "));
    assert!(!calls[0].contains(" model.safetensors "), "{}", calls[0]);
    assert!(
        calls[1].contains(&format!("model.safetensors --revision={COMMIT} ")),
        "{}",
        calls[1]
    );

    let out = run(&mut hub.finetune(&too_small));
    assert_eq!(out.status.code(), Some(2));
    assert!(text(&out.stderr).contains("nothing to do, org/tiny is in the cache"));
    assert_eq!(hub.calls(), calls, "the second run called hf");
}

/// Runs a `finetune` that has to be refused: code 2, one JSON object, and no
/// weights fetched. Returns the message.
fn refused(hub: &Hub, command: &mut Command) -> String {
    let out = run(command);
    let stdout = text(&out.stdout);
    let json: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{e}\n{stdout}"));
    let error = json["error"].as_str().expect("an error").to_string();
    assert_eq!(out.status.code(), Some(2), "{error}");
    assert!(
        !hub.snapshot().join("model.safetensors").exists(),
        "the weights were fetched before: {error}"
    );
    error
}

/// A model whose `lm_head` is larger than what a shader of this GPU can read of
/// one buffer. Only the config says so: nothing of that size is made.
#[test]
#[ignore = "needs a GPU"]
fn a_head_that_the_gpu_cannot_bind_is_refused_before_the_weights_are_fetched() {
    let hub = Hub::new("wp-e-binding");
    let info = run(&mut hub.command(&["info", "--json"]));
    let info: Value = serde_json::from_slice(&info.stdout).expect("info json");
    let selected = info["adapters"].as_array().expect("adapters").iter();
    let limit = selected
        .filter(|a| a["selected"] == true)
        .find_map(|a| a["max_storage_buffer_binding_size"].as_u64())
        .expect("the limit of the selected adapter");
    let config = hub.path("repo/config.json");
    let mut json: Value =
        serde_json::from_slice(&std::fs::read(&config).expect("read config")).expect("parse");
    let mut set_vocab = |vocab: u64| {
        json["vocab_size"] = json!(vocab);
        std::fs::write(&config, json.to_string()).expect("write config");
    };
    let args = ["--json", "--force", "--memory-mib", "100000000"];
    // Two bytes for each of `vocab` x 32 weights, one row more than fits.
    let vocab = limit / 64 + 1;
    set_vocab(vocab);
    let error = refused(&hub, &mut hub.finetune(&args));
    let sizes = format!(
        "its lm_head.weight ({vocab} x 32, f16) takes {} bytes, and a shader here reads at most \
         {limit} bytes of one buffer",
        vocab * 64
    );
    assert!(error.contains(&sizes), "{sizes}\n{error}");
    let plan = |model: &str| {
        let out = run(&mut hub.command(&["plan", "--model", model, "--json"]));
        let json: Value = serde_json::from_slice(&out.stdout).expect("plan json");
        (out.status.code(), json)
    };
    let (code, planned) = plan(&hub.text("repo"));
    assert_eq!(code, Some(2), "{planned}");
    assert_eq!(planned["fits"], false, "{planned}");
    let note = planned["notes"][0].as_str().expect("a note");
    assert!(note.contains(&sizes), "{note}");

    // Half of it fits an adapter run and not one that trains the weights
    // themselves, which holds them in f32.
    std::fs::remove_dir_all(hub.path("cache/models--org--tiny")).expect("empty the cache");
    set_vocab(vocab / 2 + 1);
    let mut trains_base = hub.finetune(&args);
    trains_base.args(["--train-modules", "attn"]);
    let error = refused(&hub, &mut trains_base);
    assert!(error.contains("x 32, f32) takes"), "{error}");
    let out = run(&mut hub.finetune(&args));
    let stderr = text(&out.stderr);
    assert!(stderr.contains("[4/6] train"), "{stderr}");
}

/// What the user reads before anything else has to be right for this command,
/// which downloads where the others do not.
#[test]
fn the_help_says_that_a_model_id_is_downloaded() {
    let hub = Hub::new("wp-e-help");
    let help = |command: &str| {
        let out = run(&mut hub.command(&[command, "--help"]));
        assert_eq!(out.status.code(), Some(0));
        let words = text(&out.stdout);
        words.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    let finetune = help("finetune");
    for phrase in [
        "downloaded when the local cache does not have it",
        "--revision <REVISION>",
        "--no-merge",
    ] {
        assert!(finetune.contains(phrase), "{phrase:?} in {finetune}");
    }
    assert!(
        !finetune.contains("already in the local cache"),
        "{finetune}"
    );
    assert!(help("train").contains("already in the local cache"));
}

/// Without `hf` nothing is downloaded, and the message has the commands that
/// help.
#[test]
fn without_hf_the_command_says_how_to_get_it() {
    let hub = Hub::new("wp-e-no-hf");
    let out = run(hub.finetune(&["--json"]).env("PATH", hub.path("cache")));
    let json: Value = serde_json::from_slice(&out.stdout).expect("one object");
    let error = json["error"].as_str().expect("an error");
    assert_eq!(out.status.code(), Some(2), "{error}");
    for part in [
        "org/tiny",
        "`pipx install \"huggingface_hub[cli]\"`",
        "`pipx ensurepath`",
    ] {
        assert!(error.contains(part), "{part} in {error}");
    }
    assert!(names(&hub.path("cache")).is_empty());
}

/// The command a user types, from an empty cache to the merged model.
#[test]
#[ignore = "needs a GPU"]
fn one_command_downloads_trains_merges_and_writes_the_card() {
    let hub = Hub::new("wp-e-all");
    let held_out = hub.text("held_out.jsonl");
    let args = [
        "--out",
        "run",
        "--max-steps",
        "6",
        "--lr",
        "1e-2",
        "--seed",
        "7",
        "--memory-mib",
        "100000",
        "--eval-data",
        &held_out,
        "--json",
    ];
    let (json, stderr) = json_of(&mut hub.finetune(&args));
    assert_eq!(
        stages(&stderr),
        [
            "[1/6] download",
            "[2/6] check",
            "[3/6] plan",
            "[4/6] train",
            "[5/6] merge",
            "[6/6] card",
        ],
        "{stderr}"
    );
    let digest = sha256sum(&hub.path("rows.jsonl"));
    for (key, value) in [
        ("steps", json!(6)),
        ("adapter", json!("run/lora_adapters.safetensors")),
        ("base_model", json!("org/tiny")),
        ("revision", json!(COMMIT)),
        ("data_sha256", json!(digest)),
        ("merged", json!("run/merged")),
        ("model_card", json!("run/merged/README.md")),
    ] {
        assert_eq!(json[key], value, "{key} in {json}");
    }
    assert_eq!(
        names(&hub.path("run/merged")),
        [
            "LICENSE",
            "README.md",
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            // The base has no chat template, so the one of the training is written.
            "tokenizer_config.json"
        ]
    );
    assert!(!hub.path("run/merged.partial").exists());

    let card = std::fs::read_to_string(hub.path("run/merged/README.md")).expect("the card");
    assert!(
        card.starts_with(
            "---\nbase_model: org/tiny\nbase_model_relation: finetune\nlicense: apache-2.0\n\
             tags:\n- ferrotensor\n- lora\n---\n"
        ),
        "{card}"
    );
    let four = |key: &str| format!("{:.4}", json[key].as_f64().expect("a loss"));
    let steps_loss = four("final_loss");
    for (name, value) in [
        ("Model", "[org/tiny](https://huggingface.co/org/tiny)"),
        ("Revision", &format!("`{COMMIT}`")),
        ("Licence", "`apache-2.0`"),
        ("Held-out loss before training", &four("eval_loss_before")),
        ("Held-out loss after training", &four("eval_loss_after")),
        ("Held-out examples", "8"),
        ("Training loss, first logged", &four("first_loss")),
        ("Training loss, last logged", &steps_loss),
        ("Task scores", "not measured"),
        ("Training file", "`rows.jsonl`"),
        ("SHA-256", &format!("`{digest}`")),
        ("Held-out file", "`held_out.jsonl`"),
        (
            "SHA-256 of the held-out file",
            &format!("`{}`", sha256sum(&hub.path("held_out.jsonl"))),
        ),
        ("Task", "sft"),
        ("Training examples", "24"),
        ("Optimizer steps", "6 of 6 planned"),
        ("Batch size", &json["chosen"]["batch_size"].to_string()),
        ("Gradient accumulation", &json["grad_accum"].to_string()),
        ("Sequence length", "32 tokens at most"),
        (
            "Learning rate",
            "0.01, 5 warmup steps, then cosine decay to a tenth",
        ),
        ("Optimizer", "AdamW, beta2 0.999, weight decay 0"),
        ("Gradient clipping", "global norm 1"),
        ("Seed", "7"),
        ("LoRA rank", "4"),
        ("LoRA alpha", "16"),
        ("LoRA targets", "q_proj, k_proj, v_proj, o_proj"),
        ("Base weights while training", "f16"),
        ("Block checkpointing", "off"),
        ("Chat template", "chatml"),
        ("Ferrotensor", env!("CARGO_PKG_VERSION")),
    ] {
        assert_eq!(card_row(&card, name), value, "{name} in\n{card}");
    }
    let device = stderr
        .lines()
        .find_map(|line| line.strip_prefix("device: "))
        .expect("the device line");
    assert_eq!(card_row(&card, "GPU (backend)"), device);
    // The card is made to be shared: no path of this machine is in it.
    assert!(
        !card.contains(hub.dir.path().to_str().expect("utf-8")),
        "{card}"
    );
    assert!(json["eval_loss_after"].as_f64() < json["eval_loss_before"].as_f64());

    // The merged model computes what base plus adapter compute.
    let eval = |args: &[&str]| {
        let mut all = vec![
            "eval",
            "--data",
            &held_out,
            "--seq-len",
            "32",
            "--f32-weights",
            "--json",
        ];
        all.extend_from_slice(args);
        json_of(&mut hub.command(&all)).0["loss"]
            .as_f64()
            .expect("a loss")
    };
    let merged = eval(&["--model", "run/merged"]);
    let adapter = [
        "--model",
        "org/tiny",
        "--lora",
        "run/lora_adapters.safetensors",
    ];
    let base = eval(&adapter[..2]);
    let both = eval(&adapter);
    assert!(
        (merged - both).abs() < 1e-5,
        "merged {merged}, base plus adapter {both}"
    );
    assert!(
        (base - both).abs() > 1e-2,
        "the adapter changed nothing: {base}, {both}"
    );

    // Again, into the same folder: nothing is downloaded, and the merged
    // model is replaced.
    let calls = hub.calls();
    std::fs::write(hub.path("run/merged/config.json"), "old").expect("spoil the old model");
    let again = run(&mut hub.finetune(&args[..args.len() - 1]));
    let stderr = text(&again.stderr);
    assert_eq!(again.status.code(), Some(0), "{stderr}");
    assert!(
        stderr.contains("next:\n  ferrotensor chat --model run/merged\n"),
        "{stderr}"
    );
    assert!(!stderr.contains("ferrotensor merge"), "{stderr}");
    assert_eq!(hub.calls(), calls, "the second run called hf");
    assert_eq!(eval(&["--model", "run/merged"]), merged);
}
