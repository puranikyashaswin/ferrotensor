//! `ferrotensor finetune` from a hub id to a merged model with its card, with
//! a stand-in for the `hf` program that copies a tiny checkpoint: no network.
//! The stand-in keeps the cache layout and the habits of the real one: a file
//! is written under `blobs/<name>.incomplete`, renamed when it is whole, and
//! linked into the snapshot.

#![cfg(unix)]
#![allow(clippy::expect_used, clippy::panic)]

mod common;

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{q4, ComputeEngine, DType, UnifiedTensor, WgpuContext};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, Q4Selection};
use ferrotensor_graph::Linear;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Arc;

/// The commit every download of the stand-in gives.
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// `hf download ID NAMES... [--revision=R] --cache-dir DIR`, from the folder
/// STAND_IN_REPO. Every call goes to STAND_IN_LOG. Half-way through the file
/// STAND_IN_DIES_AT it is killed, with the program that called it when
/// STAND_IN_KILLS is `both`.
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
  if [ "$name" = "$STAND_IN_DIES_AT" ]; then
    size=$(wc -c < "$STAND_IN_REPO/$name")
    head -c $((size / 2)) "$STAND_IN_REPO/$name" > "$model/blobs/$name.incomplete"
    [ "$STAND_IN_KILLS" = both ] && kill -9 $PPID
    kill -9 $$
  fi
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

const SHARDS: [&str; 2] = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
];

/// Splits the weights in `repo` into files named `shard_names` with an index.
fn shard_with(repo: &Path, shard_names: &[&str]) {
    let whole = repo.join("model.safetensors");
    let bytes = std::fs::read(&whole).expect("read weights");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let mut names: Vec<String> = tensors.names().into_iter().cloned().collect();
    names.sort();
    let mut map = serde_json::Map::new();
    let mut total = 0;
    for (file, part) in shard_names
        .iter()
        .zip(names.chunks(names.len().div_ceil(shard_names.len())))
    {
        let views: HashMap<String, _> = part
            .iter()
            .map(|name| (name.clone(), tensors.tensor(name).expect("a tensor")))
            .collect();
        total += views.values().map(|v| v.data().len()).sum::<usize>();
        for name in part {
            map.insert(name.clone(), json!(file));
        }
        let data = safetensors::tensor::serialize(views, &None).expect("serialize");
        std::fs::write(repo.join(file), data).expect("write shard");
    }
    let index = json!({"metadata": {"total_size": total}, "weight_map": map});
    std::fs::write(repo.join("model.safetensors.index.json"), index.to_string())
        .expect("write index");
    std::fs::remove_file(whole).expect("remove the whole file");
}

/// Splits the weights in `repo` into two files with an index, as the hub has
/// large models.
fn shard(repo: &Path) {
    shard_with(repo, &SHARDS);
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

/// The download needs no GPU: without an adapter the run ends after it.
#[test]
fn a_hub_id_is_downloaded_once_and_only_files_that_are_read() {
    let hub = Hub::new("finetune-download");
    let without_gpu = |hub: &Hub| {
        let out = run(hub
            .finetune(&["--memory-mib", "100000"])
            .env("WGPU_BACKEND", "dx12"));
        let stderr = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{stderr}");
        assert!(stderr.contains("[4/6] train"), "{stderr}");
        stderr
    };
    without_gpu(&hub);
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

    let stderr = without_gpu(&hub);
    assert!(
        stderr.contains("nothing to do, org/tiny is in the cache"),
        "{stderr}"
    );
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

#[test]
fn data_that_cannot_be_trained_on_is_refused_before_the_weights_are_fetched() {
    let hub = Hub::new("finetune-data");
    let with = |name: &str| {
        let data = hub.text(name);
        let args = ["finetune", "--model", "org/tiny", "--json", "--data", &data];
        refused(&hub, &mut hub.command(&args))
    };
    assert!(with("missing.csv").contains("missing.csv does not exist"));
    assert!(hub.calls().is_empty(), "hf was called for a missing file");

    for (name, content, message) in [
        (
            "columns.csv",
            "question,answer\nw5,w6\n",
            "columns.csv: line 1: the columns are `question`, `answer`, and `prompt`, `response`",
        ),
        (
            "row.csv",
            "prompt,response\nw5,w6\n\"w7\nw8\",w9\nw5\n",
            "row.csv: line 5: 1 fields, and the first line names 2 columns",
        ),
        (
            "header.csv",
            "prompt,response\n",
            "produced no usable examples",
        ),
        (
            "keys.jsonl",
            "{\"question\": \"w5\", \"answer\": \"w6\"}\n",
            "keys.jsonl: line 1: expected {\"prompt\": ..., \"response\": ...} or {\"instruction\": ..., \"output\": ...}: missing field `prompt` (found: answer, question)",
        ),
        (
            "row.jsonl",
            "{\"prompt\": \"w5\", \"response\": \"w6\"}\n{\"prompt\": \"w5\"}\n",
            "row.jsonl: line 2: expected {\"prompt\": ..., \"response\": ...}",
        ),
        ("empty.jsonl", "", "produced no usable examples"),
    ] {
        std::fs::write(hub.path(name), content).expect("write data");
        let error = with(name);
        assert!(error.contains(message), "{message}\n{error}");
    }

    for (extra, message) in [
        (
            &["--hold-out", "24"][..],
            "--hold-out 24 leaves nothing to train on: --data has 24 usable rows",
        ),
        (
            &["--hold-out", "2", "--task", "pretrain"][..],
            "--hold-out takes rows of prompt and response",
        ),
    ] {
        let error = refused(
            &hub,
            hub.finetune(&["--json", "--memory-mib", "100000"])
                .args(extra),
        );
        assert!(error.contains(message), "{message}\n{error}");
    }

    // The held-out file is read as early as the training file.
    std::fs::write(hub.path("bad.jsonl"), "{}\n").expect("write data");
    let error = refused(
        &hub,
        &mut hub.finetune(&["--json", "--eval-data", &hub.text("bad.jsonl")]),
    );
    assert!(error.contains("bad.jsonl: line 1"), "{error}");
}

#[test]
fn the_choices_task_is_refused_before_anything_is_downloaded() {
    let hub = Hub::new("finetune-choices");
    let error = refused(&hub, &mut hub.finetune(&["--json", "--task", "choices"]));
    assert!(
        error.contains("--task choices scores answers and is for eval only"),
        "{error}"
    );
    assert!(hub.calls().is_empty(), "hf was called: {:?}", hub.calls());
}

#[test]
fn inputs_inside_merged_and_foreign_files_are_refused() {
    let hub = Hub::new("finetune-merged-guards");
    let merged = hub.path("run/merged");
    std::fs::create_dir_all(&merged).expect("create run/merged");
    common::write_tiny_llama(&merged);
    common::write_tiny_chatml_tokenizer(&merged);
    std::fs::write(
        merged.join("README.md"),
        "---\ntags:\n- ferrotensor\n---\n# Merged\n",
    )
    .expect("write card");

    // 1. Base model inside OUT/merged is refused before training, preserving run/merged.
    let err = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &hub.text("run/merged"),
            "--data",
            &hub.text("rows.jsonl"),
            "--out",
            &hub.text("run"),
            "--json",
        ]),
    );
    assert!(err.contains("which finetune replaces"), "{err}");
    assert!(merged.join("config.json").is_file());

    // 2. Data file inside OUT/merged is refused before training, preserving d.jsonl.
    let data_in_merged = merged.join("d.jsonl");
    std::fs::write(&data_in_merged, rows(0..8)).expect("write d.jsonl");
    let err = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &hub.text("repo"),
            "--data",
            data_in_merged.to_str().expect("utf-8 path"),
            "--out",
            &hub.text("run"),
            "--json",
        ]),
    );
    assert!(err.contains("which finetune replaces"), "{err}");
    assert!(data_in_merged.is_file());
    std::fs::remove_file(&data_in_merged).expect("remove d.jsonl");

    // 3. --eval-data, --resume, and --save-lora inside OUT/merged are refused before training.
    let eval_in_merged = merged.join("e.jsonl");
    std::fs::write(&eval_in_merged, rows(0..4)).expect("write e.jsonl");
    let err = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &hub.text("repo"),
            "--data",
            &hub.text("rows.jsonl"),
            "--eval-data",
            eval_in_merged.to_str().expect("utf-8 path"),
            "--out",
            &hub.text("run"),
            "--json",
        ]),
    );
    assert!(err.contains("which finetune replaces"), "{err}");
    assert!(eval_in_merged.is_file());
    std::fs::remove_file(&eval_in_merged).expect("remove e.jsonl");

    let resume_in_merged = merged.join("resume.safetensors");
    std::fs::write(&resume_in_merged, b"stub").expect("write resume stub");
    let err = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &hub.text("repo"),
            "--data",
            &hub.text("rows.jsonl"),
            "--resume",
            resume_in_merged.to_str().expect("utf-8 path"),
            "--out",
            &hub.text("run"),
            "--json",
        ]),
    );
    assert!(err.contains("which finetune replaces"), "{err}");
    assert!(resume_in_merged.is_file());
    std::fs::remove_file(&resume_in_merged).expect("remove resume stub");

    // --save-lora inside OUT/merged (both existing and non-existent target dir)
    // and inside OUT/merged.partial must be refused before training.
    for (out_dir, save_path) in [
        ("run", "run/merged/a.safetensors"),
        ("fresh", "fresh/merged/a.safetensors"),
        ("fresh", "fresh/merged.partial/a.safetensors"),
    ] {
        let err = refused(
            &hub,
            &mut hub.command(&[
                "finetune",
                "--model",
                &hub.text("repo"),
                "--data",
                &hub.text("rows.jsonl"),
                "--out",
                &hub.text(out_dir),
                "--save-lora",
                &hub.text(save_path),
                "--json",
            ]),
        );
        assert!(
            err.contains("which finetune replaces"),
            "{save_path}: {err}"
        );
    }

    // 4. Base model inside OUT/merged.partial is refused before training, preserving it.
    let partial = hub.path("run/merged.partial");
    std::fs::create_dir_all(&partial).expect("create run/merged.partial");
    common::write_tiny_llama(&partial);
    common::write_tiny_chatml_tokenizer(&partial);
    let err = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &hub.text("run/merged.partial"),
            "--data",
            &hub.text("rows.jsonl"),
            "--out",
            &hub.text("run"),
            "--json",
        ]),
    );
    assert!(err.contains("which finetune replaces"), "{err}");
    assert!(partial.join("config.json").is_file());

    // 5. A foreign file beside finetune's files in OUT/merged is refused and named.
    let gguf = merged.join("export.gguf");
    std::fs::write(&gguf, b"GGUF").expect("write foreign gguf");
    let err = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &hub.text("repo"),
            "--data",
            &hub.text("rows.jsonl"),
            "--out",
            &hub.text("run"),
            "--json",
        ]),
    );
    assert!(err.contains("(export.gguf)"), "{err}");
    assert!(gguf.is_file());
}

#[test]
fn a_model_that_cannot_be_trained_is_refused_before_its_weights_are_fetched() {
    let hub = Hub::new("finetune-model");
    let too_large = refused(&hub, &mut hub.finetune(&["--json", "--memory-mib", "1"]));
    assert!(too_large.contains("no configuration fits"), "{too_large}");

    let hub = Hub::new("finetune-type");
    let config = hub.path("repo/config.json");
    let text = std::fs::read_to_string(&config).expect("read config");
    std::fs::write(&config, text.replace("\"llama\"", "\"made_up\"")).expect("write config");
    let error = refused(&hub, &mut hub.finetune(&["--json"]));
    assert!(error.contains("made_up"), "{error}");
    assert!(error.contains("qwen2"), "{error}");

    // Pre-quantized hub checkpoints (GPTQ, AWQ, bitsandbytes) are refused after
    // fetching config.json, before any weights are downloaded.
    for quant in ["gptq", "awq", "bitsandbytes"] {
        let hub = Hub::new(&format!("finetune-quant-{quant}"));
        let cfg_path = hub.path("repo/config.json");
        let mut cfg: Value =
            serde_json::from_slice(&std::fs::read(&cfg_path).expect("read config"))
                .expect("parse config");
        cfg["quantization_config"] = json!({"quant_method": quant});
        std::fs::write(&cfg_path, cfg.to_string()).expect("write config");
        let error = refused(&hub, &mut hub.finetune(&["--json"]));
        assert!(error.contains("pre-quantized"), "{quant}: {error}");
    }

    // A hub index naming an unsafe shard filename is refused during the
    // download flow before any weights are fetched.
    for unsafe_shard in ["shard 1.safetensors", "-flag.safetensors"] {
        let hub = Hub::new("finetune-bad-shard");
        std::fs::write(
            hub.path("repo/model.safetensors.index.json"),
            json!({"weight_map": {"w": unsafe_shard}}).to_string(),
        )
        .expect("write bad index");
        let error = refused(
            &hub,
            &mut hub.finetune(&["--json", "--memory-mib", "100000"]),
        );
        assert!(
            error.contains("is not the name of a safetensors file"),
            "{unsafe_shard}: {error}"
        );
        assert_eq!(
            hub.calls().len(),
            1,
            "{unsafe_shard}: hf must not be called for weights: {:?}",
            hub.calls()
        );
    }
}

/// Vocabulary and width of a model whose f16 `lm_head` is one row larger than
/// `limit` bytes hold. The width grows until the config reader takes the
/// vocabulary, which it bounds at 2^24.
fn one_row_over(limit: u64) -> (u64, u64) {
    let mut width = common::HIDDEN as u64;
    while limit / (2 * width) + 1 > 1 << 24 {
        width *= 2;
    }
    (limit / (2 * width) + 1, width)
}

/// Gives the config in `repo` a vocabulary and a width, with heads of the size
/// the tiny model has.
fn set_head_size(repo: &Path, vocab: u64, width: u64) {
    let path = repo.join("config.json");
    let mut json: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read config")).expect("parse");
    let heads = width / (common::HIDDEN / common::HEADS) as u64;
    json["vocab_size"] = json!(vocab);
    json["hidden_size"] = json!(width);
    json["num_attention_heads"] = json!(heads);
    json["num_key_value_heads"] = json!(heads / 2);
    std::fs::write(&path, json.to_string()).expect("write config");
}

/// The sizes the next test makes for the GPU it runs on, for the limits that
/// llvmpipe, an H100 and a virtual Mac report and for others up to 16 GiB: one
/// row too many, not two, and a config that the program reads.
#[test]
fn a_head_one_row_over_the_limit_exists_for_every_gpu() {
    let hub = Hub::new("finetune-sizes");
    let repo = hub.text("repo");
    for limit in [
        134_217_728,
        268_435_456,
        1_073_741_823,
        2_147_483_644,
        3_758_096_384,
        4_294_967_295,
        17_179_869_184,
    ] {
        let (vocab, width) = one_row_over(limit);
        assert!(vocab * width * 2 > limit, "{limit}: {vocab} x {width}");
        assert!(
            (vocab - 1) * width * 2 <= limit,
            "{limit}: {vocab} x {width}"
        );
        // Half of it is too large in f32 only.
        let half = vocab / 2 + 1;
        assert!(
            half * width * 4 > limit && half * width * 2 <= limit,
            "{limit}"
        );
        for vocab in [vocab, half] {
            set_head_size(&hub.path("repo"), vocab, width);
            let args = [
                "plan",
                "--model",
                &repo,
                "--memory-mib",
                "100000000",
                "--json",
            ];
            let out = run(&mut hub.command(&args));
            let stdout = text(&out.stdout);
            let json: Value = serde_json::from_str(&stdout).expect("plan json");
            assert_eq!(json["error"], Value::Null, "{limit}: {stdout}");
            assert!(json["chosen"].is_object(), "{limit}: {stdout}");
        }
    }
}

/// A model whose `lm_head` is larger than what a shader of this GPU can read of
/// one buffer. Only the config says so: nothing of that size is made.
#[test]
#[ignore = "needs a GPU"]
fn a_head_that_the_gpu_cannot_bind_is_refused_before_the_weights_are_fetched() {
    let hub = Hub::new("finetune-binding");
    let info = run(&mut hub.command(&["info", "--json"]));
    let info: Value = serde_json::from_slice(&info.stdout).expect("info json");
    let selected = info["adapters"].as_array().expect("adapters").iter();
    let limit = selected
        .filter(|a| a["selected"] == true)
        .find_map(|a| a["max_storage_buffer_binding_size"].as_u64())
        .expect("the limit of the selected adapter");
    let args = ["--json", "--force", "--memory-mib", "100000000"];
    let (vocab, width) = one_row_over(limit);
    set_head_size(&hub.path("repo"), vocab, width);
    let error = refused(&hub, &mut hub.finetune(&args));
    let sizes = format!(
        "its lm_head.weight ({vocab} x {width}, f16) takes {} bytes, and a shader here reads at \
         most {limit} bytes of one buffer",
        vocab * width * 2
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
    // What decodes stops at the same place, where wgpu would panic.
    let (repo, rows) = (hub.text("repo"), hub.text("rows.jsonl"));
    for command in [
        &["generate", "--raw", "--prompt", "w5"][..],
        &["chat"][..],
        &["eval", "--data", &rows][..],
        &["serve", "--port", "0"][..],
    ] {
        let out = run(hub
            .command(command)
            .args(["--model", &repo])
            .stdin(Stdio::null()));
        let stderr = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{command:?}: {stderr}");
        assert!(stderr.contains(&sizes), "{command:?}: {stderr}");
    }

    // Half of it fits an adapter run and not one that trains the weights
    // themselves, which holds them in f32.
    std::fs::remove_dir_all(hub.path("cache/models--org--tiny")).expect("empty the cache");
    set_head_size(&hub.path("repo"), vocab / 2 + 1, width);
    let mut trains_base = hub.finetune(&args);
    trains_base.args(["--train-modules", "attn"]);
    let error = refused(&hub, &mut trains_base);
    assert!(error.contains(&format!("x {width}, f32) takes")), "{error}");
    assert!(
        error.contains("; train an adapter (--train-modules lora), or"),
        "{error}"
    );
    let out = run(&mut hub.finetune(&args));
    let stderr = text(&out.stderr);
    assert!(stderr.contains("[4/6] train"), "{stderr}");
}

/// A stand-in `df` tells how much is free. The tiny model has 20,640 weights,
/// so the download and the merged model take 82,560 bytes each in f32, and the
/// planner counts 1 MiB for the adapter: 1,213,696 bytes in all.
#[test]
fn a_disk_without_room_is_refused_before_the_download_and_before_training() {
    let hub = Hub::new("finetune-disk");
    let config = hub.path("repo/config.json");
    let mut json: Value =
        serde_json::from_slice(&std::fs::read(&config).expect("read config")).expect("parse");
    json["torch_dtype"] = json!("float32");
    std::fs::write(&config, json.to_string()).expect("write config");
    let df = "#!/bin/sh\necho header\necho \"/dev/x 9 9 $STAND_IN_FREE 9% /mnt/small disk\"\n";
    std::fs::write(hub.path("bin/df"), df).expect("write stand-in");
    std::fs::set_permissions(hub.path("bin/df"), std::fs::Permissions::from_mode(0o755))
        .expect("make it executable");
    let with_free = |kib: &str, extra: &[&str]| {
        let mut args = vec!["--json", "--memory-mib", "100000"];
        args.extend_from_slice(extra);
        let mut command = hub.finetune(&args);
        command
            .env("STAND_IN_FREE", kib)
            .env("WGPU_BACKEND", "dx12");
        command
    };
    let error = refused(&hub, &mut with_free("1185", &[]));
    for part in [
        "the disk mounted on /mnt/small disk has 1 MiB free",
        "needs about 2 MiB there",
        "1 MiB for the merged model in outputs/run",
        "1 MiB for the download in ",
        "--no-merge",
    ] {
        assert!(error.contains(part), "{part} in {error}");
    }
    // One KiB more is enough, and so is the same disk without the merge: the
    // run then ends at the missing GPU.
    for (kib, extra) in [("1105", &["--no-merge"][..]), ("1186", &[][..])] {
        let out = run(&mut with_free(kib, extra));
        assert!(text(&out.stderr).contains("train: into"), "{kib}");
    }
    // The model is in the cache now; the results still need their room.
    let out = run(&mut with_free("1104", &[]));
    let stdout = text(&out.stdout);
    assert_eq!(out.status.code(), Some(2), "{stdout}");
    assert!(stdout.contains("this run needs about 2 MiB"), "{stdout}");
    assert!(!stdout.contains("the download"), "{stdout}");
    assert!(
        !hub.path("outputs").exists(),
        "a refused run made its folder"
    );
    // `write_merged` writes the new model whole into `OUT/merged.partial`
    // before removing an earlier `OUT/merged`, so an earlier `OUT/merged`
    // stays on disk during the write and still needs adapter + weights free; a
    // leftover `OUT/merged.partial` IS removed first, freeing its weights so
    // only the 1 MiB of the adapter (1,024 KiB) is needed.
    let old = hub.path("outputs/run/merged");
    std::fs::create_dir_all(&old).expect("create folder");
    std::fs::write(old.join("README.md"), "---\ntags:\n- ferrotensor\n---\n").expect("write card");
    let weights = hub.path("repo/model.safetensors");
    std::fs::copy(&weights, old.join("model.safetensors")).expect("copy weights");
    let weights_len = std::fs::metadata(&weights).expect("weights metadata").len();
    let need_kib = (1_048_576 + weights_len).div_ceil(1024);
    for (kib, enough) in [
        ((need_kib - 1).to_string(), false),
        (need_kib.to_string(), true),
    ] {
        let out = run(&mut with_free(&kib, &[]));
        let stderr = text(&out.stderr);
        assert_eq!(stderr.contains("train: into"), enough, "{kib}: {stderr}");
        if !enough {
            let stdout = text(&out.stdout);
            assert!(
                stdout.contains("room for both merged models"),
                "expected second-run merged room note: {stdout}"
            );
            assert!(
                stdout.contains("delete outputs/run/merged"),
                "expected OUT/merged deletion hint: {stdout}"
            );
            assert!(stdout.contains("--no-merge"), "{stdout}");
        }
    }
    assert!(old.join("model.safetensors").is_file(), "deleted too early");
    // A leftover `merged.partial` from a killed merge can hold `.tmp.*` files
    // and non-weight files; every file in it is removed before writing, so all
    // of their bytes must be subtracted.
    let partial = hub.path("outputs/run/merged.partial");
    std::fs::create_dir_all(&partial).expect("create partial folder");
    let raw_weights = std::fs::read(&weights).expect("read weights");
    let split_at = raw_weights.len() / 2;
    std::fs::write(
        partial.join("model.safetensors.tmp.1234.0"),
        &raw_weights[..split_at],
    )
    .expect("write partial temp weights");
    std::fs::write(partial.join("tokenizer.json"), &raw_weights[split_at..])
        .expect("write partial non-weight file");
    for (kib, enough) in [("1023", false), ("1024", true)] {
        let out = run(&mut with_free(kib, &[]));
        let stderr = text(&out.stderr);
        assert_eq!(stderr.contains("train: into"), enough, "{kib}: {stderr}");
    }
    std::fs::remove_dir_all(&partial).expect("remove partial");
    // A folder that somebody else filled is not touched.
    std::fs::write(old.join("README.md"), "# mine\n").expect("write card");
    let out = run(&mut with_free("9999", &[]));
    let stdout = text(&out.stdout);
    assert_eq!(out.status.code(), Some(2), "{stdout}");
    let message = "holds files that finetune did not write";
    assert!(stdout.contains(message), "{stdout}");
}

/// `--hold-out` trains and measures as the same split does in two files, and
/// `--data` alone goes on meaning every row.
#[test]
#[ignore = "needs a GPU"]
fn held_out_rows_are_measured_and_not_trained_on() {
    let hub = Hub::new("finetune-hold-out");
    let all = rows(0..24);
    // The middles of four stretches of six rows.
    let held = [3, 9, 15, 21];
    let part = |keep: &dyn Fn(usize) -> bool| -> String {
        let lines = all.lines().enumerate();
        lines
            .filter(|(i, _)| keep(*i))
            .map(|(_, line)| format!("{line}\n"))
            .collect()
    };
    std::fs::write(hub.path("rest.jsonl"), part(&|i| !held.contains(&i))).expect("write rows");
    std::fs::write(hub.path("four.jsonl"), part(&|i| held.contains(&i))).expect("write rows");
    let train = |data: &str, out: &str, extra: &[&str]| {
        let mut args = vec![
            "finetune", "--model", "org/tiny", "--data", data, "--out", out,
        ];
        args.extend_from_slice(&["--seq-len", "32", "--max-steps", "3", "--log-every", "1"]);
        args.extend_from_slice(&["--memory-mib", "100000", "--json"]);
        args.extend_from_slice(extra);
        let (json, stderr) = json_of(&mut hub.command(&args));
        let card = std::fs::read_to_string(hub.path(out).join("merged/README.md"));
        let adapter = std::fs::read(hub.path(out).join("lora_adapters.safetensors"));
        (
            json,
            stderr,
            card.expect("a card"),
            adapter.expect("an adapter"),
        )
    };
    let (flag, stderr, card, adapter) = train("rows.jsonl", "flag", &["--hold-out", "4"]);
    let (files, _, _, same) = train("rest.jsonl", "files", &["--eval-data", "four.jsonl"]);
    assert!(adapter == same, "another adapter than from two files");
    for key in ["eval_loss_before", "eval_loss_after"] {
        assert!(flag[key].is_f64(), "{key} in {flag}");
        assert_eq!(flag[key], files[key], "{key}");
    }
    assert!(!stderr.contains("no held-out loss is measured"), "{stderr}");
    assert!(!stderr.contains("was not measured"), "{stderr}");
    assert_eq!(card_row(&card, "Training examples"), "20");
    assert_eq!(card_row(&card, "Held-out examples"), "4");
    assert_eq!(
        card_row(&card, "Held-out rows"),
        "4 of the training file, spread evenly over it and not trained on"
    );

    let (json, stderr, card, _) = train("rows.jsonl", "all", &[]);
    assert_eq!(json["eval_loss_before"], Value::Null, "{json}");
    assert_eq!(card_row(&card, "Training examples"), "24");
    for when in ["before", "after"] {
        let row = card_row(&card, &format!("Held-out loss {when} training")).to_string();
        assert_eq!(row, "not measured");
    }
    assert!(stderr.contains("no held-out loss is measured"), "{stderr}");
    let advice = "note: how well the model does on rows it has not seen was not measured; with \
                  --hold-out 2 the same command";
    assert!(stderr.contains(advice), "{stderr}");
}

/// The same rows as JSONL, CSV and a JSON array of the Alpaca form train the
/// same adapter, bit for bit.
#[test]
#[ignore = "needs a GPU"]
fn csv_and_json_rows_train_like_the_same_rows_in_jsonl() {
    let hub = Hub::new("finetune-csv");
    let rows: Vec<Value> = std::fs::read_to_string(hub.path("rows.jsonl"))
        .expect("read rows")
        .lines()
        .map(|line| serde_json::from_str(line).expect("a row"))
        .collect();
    let field = |row: &Value, key: &str| row[key].as_str().expect("text").to_string();
    let csv: String = rows
        .iter()
        .map(|row| {
            let (prompt, response) = (field(row, "prompt"), field(row, "response"));
            format!("\"{response}\",{prompt}\r\n")
        })
        .collect();
    std::fs::write(
        hub.path("rows.csv"),
        format!("\u{feff}response,prompt\r\n{csv}"),
    )
    .expect("write CSV");
    let alpaca: Vec<Value> = rows
        .iter()
        .map(|row| json!({"instruction": row["prompt"], "input": "", "output": row["response"]}))
        .collect();
    std::fs::write(hub.path("rows.json"), json!(alpaca).to_string()).expect("write JSON");
    let adapter = |name: &str| {
        let out = format!("run-{name}");
        let args = [
            "finetune",
            "--model",
            "org/tiny",
            "--data",
            name,
            "--out",
            &out,
            "--seq-len",
            "32",
            "--max-steps",
            "3",
            "--no-merge",
            "--memory-mib",
            "100000",
            "--json",
        ];
        let (json, _) = json_of(&mut hub.command(&args));
        assert_eq!(json["merged"], Value::Null, "{json}");
        assert_eq!(json["not_merged"], "--no-merge was given", "{json}");
        assert!(!hub.path(&out).join("merged").exists());
        std::fs::read(hub.path(&out).join("lora_adapters.safetensors")).expect("the adapter")
    };
    let jsonl = adapter("rows.jsonl");
    assert!(adapter("rows.csv") == jsonl, "CSV trained another adapter");
    assert!(
        adapter("rows.json") == jsonl,
        "JSON trained another adapter"
    );
}

/// What the user reads before anything else has to be right for this command,
/// which downloads where the others do not.
#[test]
fn the_help_says_that_a_model_id_is_downloaded() {
    let hub = Hub::new("finetune-help");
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
    let hub = Hub::new("finetune-no-hf");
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
    let hub = Hub::new("finetune-all");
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
        ("Optimizer steps", "6 taken of 6 planned"),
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

    // Without a merge the old model stays, and the run says whose it is, at the
    // start and as the last thing.
    let mut unmerged = args[..args.len() - 1].to_vec();
    unmerged.push("--no-merge");
    let out = run(&mut hub.finetune(&unmerged));
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    let old = "run/merged is the model of an earlier run";
    assert_eq!(stderr.matches(old).count(), 2, "{stderr}");
    assert!(
        stderr
            .trim_end()
            .ends_with("does not hold the adapter of this one"),
        "{stderr}"
    );
    assert_eq!(eval(&["--model", "run/merged"]), merged);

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
    assert!(stderr.contains(old), "{stderr}");
    assert!(
        stderr.contains("is replaced when this one merges"),
        "{stderr}"
    );
    assert_eq!(hub.calls(), calls, "the second run called hf");
    assert_eq!(eval(&["--model", "run/merged"]), merged);
}

/// `hf` killed in the middle of the second shard, alone and together with the
/// command: the half file is taken for nothing, and the next run fetches just
/// what is missing.
#[test]
fn a_killed_download_is_finished_by_the_next_run() {
    for kills in ["hf", "both"] {
        let hub = Hub::new("finetune-kill-download");
        shard(&hub.path("repo"));
        let command = || {
            let mut command = hub.finetune(&["--memory-mib", "100000"]);
            command.env("WGPU_BACKEND", "dx12");
            command
        };
        let out = run(command()
            .env("STAND_IN_DIES_AT", SHARDS[1])
            .env("STAND_IN_KILLS", kills));
        let stderr = text(&out.stderr);
        if kills == "both" {
            assert_eq!(out.status.signal(), Some(9), "{stderr}");
        } else {
            assert_eq!(out.status.code(), Some(1), "{stderr}");
            assert!(stderr.contains("run this command again"), "{stderr}");
        }
        assert!(!stderr.contains("[2/6] check"), "{stderr}");
        let snapshot = hub.snapshot();
        assert!(snapshot.join(SHARDS[0]).is_file());
        assert!(!snapshot.join(SHARDS[1]).exists());

        // Also remove a small file so the resume proves small files are
        // re-fetched whenever weights are still missing.
        if kills == "both" {
            std::fs::remove_file(snapshot.join("model.safetensors.index.json"))
                .expect("drop index from partial snapshot");
        }

        let out = run(&mut command());
        let stderr = text(&out.stderr);
        assert!(stderr.contains("[4/6] train"), "{stderr}");
        let calls = hub.calls();
        assert_eq!(calls.len(), 4, "{calls:?}");
        assert!(
            calls[2].contains("model.safetensors.index.json"),
            "{calls:?}"
        );
        let weights = calls[3].split(" --revision").next();
        assert_eq!(
            weights,
            Some(format!("download org/tiny config.json {}", SHARDS[1]).as_str())
        );
        for name in names(&snapshot) {
            assert!(
                std::fs::read(snapshot.join(&name)).expect("read")
                    == std::fs::read(hub.path("repo").join(&name)).expect("read"),
                "{name} differs from the repository"
            );
        }
    }
}

/// A weights file that has its name but not its length, as an interrupted copy
/// of a cache leaves it.
#[test]
fn a_weights_file_cut_short_is_refused_by_name() {
    let hub = Hub::new("finetune-cut");
    let command = |extra: &[&str]| {
        let mut command = hub.finetune(&["--memory-mib", "100000"]);
        command.args(extra).env("WGPU_BACKEND", "dx12");
        command
    };
    assert!(text(&run(&mut command(&[])).stderr).contains("[4/6] train"));
    let weights = hub.snapshot().join("model.safetensors");
    let whole = std::fs::read(&weights).expect("read weights");
    for keep in [4, 100, whole.len() - 1] {
        std::fs::write(&weights, &whole[..keep]).expect("cut the file");
        let out = run(&mut command(&["--json"]));
        let stdout = text(&out.stdout);
        assert_eq!(out.status.code(), Some(2), "{stdout}");
        assert!(
            stdout.contains("model.safetensors is cut short"),
            "{stdout}"
        );
        assert!(stdout.contains(&format!("it has {keep} of ")), "{stdout}");
        assert!(!text(&out.stderr).contains("[3/6] plan"));
    }
}

/// The arguments of a run into `out` that has all three outputs, long enough
/// to be stopped.
fn whole_run(out: &str) -> Vec<String> {
    [
        "--out",
        out,
        "--max-steps",
        "60",
        "--warmup-steps",
        "2",
        "--lr",
        "1e-2",
        "--memory-mib",
        "100000",
        "--hold-out",
        "4",
    ]
    .map(String::from)
    .to_vec()
}

fn refs(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

/// Adds a tensor of 128 MB that no layer reads and the merge copies, so that
/// writing the merged weights takes long enough to be interrupted.
fn add_ballast(weights: &Path) {
    let bytes = std::fs::read(weights).expect("read weights");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let ballast = vec![0u8; 128 << 20];
    let mut views: HashMap<String, _> = tensors.tensors().into_iter().collect();
    let shape = vec![ballast.len() / 4];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape, &ballast);
    views.insert("ballast".to_string(), view.expect("tensor view"));
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(weights, data).expect("write weights");
}

/// Every file a run ends with that a user takes away: the adapter, the merged
/// model and the card.
fn outputs(out: &Path) -> Vec<(String, Vec<u8>)> {
    let merged = names(&out.join("merged"))
        .into_iter()
        .map(|name| format!("merged/{name}"));
    let mut files = vec!["lora_adapters.safetensors".to_string()];
    files.extend(merged);
    files
        .into_iter()
        .map(|name| {
            let bytes = std::fs::read(out.join(&name)).expect("read output");
            (name, bytes)
        })
        .collect()
}

fn assert_same_outputs(hub: &Hub, whole: &str, parts: &str) {
    let (whole, parts) = (outputs(&hub.path(whole)), outputs(&hub.path(parts)));
    let list = |files: &[(String, Vec<u8>)]| -> Vec<String> {
        files.iter().map(|(name, _)| name.clone()).collect()
    };
    assert_eq!(list(&whole), list(&parts));
    for ((name, expected), (_, got)) in whole.iter().zip(&parts) {
        assert!(expected == got, "{name} differs from the run in one go");
    }
}

/// Ctrl-C in training, then a run that is killed while it writes the merged
/// weights, then one to the end: the same adapter, model and card as a run in
/// one go, and no merged model in between.
#[test]
#[ignore = "needs a GPU"]
fn a_run_stopped_in_training_and_killed_in_the_merge_ends_like_one_run() {
    let hub = Hub::new("finetune-kill-merge");
    add_ballast(&hub.path("repo/model.safetensors"));
    let out = run(&mut hub.finetune(&refs(&whole_run("whole"))));
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));

    let mut child = hub
        .finetune(&refs(&whole_run("parts")))
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the ferrotensor binary");
    let mut stderr = BufReader::new(child.stderr.take().expect("piped stderr"));
    let mut line = String::new();
    while !line.starts_with("     5 |") {
        line.clear();
        assert!(
            stderr.read_line(&mut line).expect("read stderr") > 0,
            "ended"
        );
    }
    let status = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .status()
        .expect("send a signal");
    assert!(status.success());
    let mut rest = String::new();
    stderr.read_to_string(&mut rest).expect("read stderr");
    assert_eq!(child.wait().expect("wait").code(), Some(130), "{rest}");
    assert!(!hub.path("parts/merged").exists(), "merged after Ctrl-C");

    // Killed as soon as the merged weights have a file that is being written.
    let mut resume = whole_run("parts");
    resume.extend(["--resume", "parts/lora_adapters.safetensors"].map(String::from));
    let mut child = hub
        .finetune(&refs(&resume))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("start the ferrotensor binary");
    let partial = hub.path("parts/merged.partial");
    let half_written = || {
        let entries = std::fs::read_dir(&partial).into_iter().flatten().flatten();
        let mut names = entries.map(|entry| entry.file_name().to_string_lossy().into_owned());
        names.any(|name| name.starts_with("model.safetensors.tmp"))
    };
    while !half_written() {
        let ended = child.try_wait().expect("look at the process");
        assert!(
            ended.is_none(),
            "ended before the merge was seen: {ended:?}"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    child.kill().expect("kill it");
    assert_eq!(child.wait().expect("wait").signal(), Some(9));
    assert!(
        half_written(),
        "the kill came after the weights were written"
    );
    assert!(
        !hub.path("parts/merged").exists(),
        "a cut model looks finished"
    );

    let out = run(&mut hub.finetune(&refs(&resume)));
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    assert!(!hub.path("parts/merged.partial").exists());
    assert_same_outputs(&hub, "whole", "parts");
}

/// Rows whose prompt does not fit `--seq-len` are counted and reported in both
/// stderr and the generated model card, and the run does not claim every row
/// was trained on.
#[test]
#[ignore = "needs a GPU"]
fn overlong_prompt_rows_are_counted_and_reported() {
    let hub = Hub::new("finetune-skipped");
    let long_prompt = vec!["w5"; 40].join(" ");
    let mut jsonl = rows(0..6);
    jsonl.push_str(&format!(
        "{}\n{}\n",
        json!({"prompt": long_prompt, "response": "w6 w7"}),
        json!({"prompt": long_prompt, "response": "w8 w9"})
    ));
    std::fs::write(hub.path("mixed.jsonl"), &jsonl).expect("write mixed.jsonl");
    let (json, stderr) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &hub.text("repo"),
        "--data",
        &hub.text("mixed.jsonl"),
        "--out",
        "run",
        "--seq-len",
        "24",
        "--max-steps",
        "2",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert_eq!(json["merged"], json!("run/merged"), "{json}");
    assert!(
        stderr.contains("2 rows skipped"),
        "expected skipped row count on stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("every row is trained on"),
        "must not claim every row is trained on when rows were skipped:\n{stderr}"
    );
    let card = std::fs::read_to_string(hub.path("run/merged/README.md")).expect("read card");
    assert_eq!(
        card_row(&card, "Skipped rows"),
        "2 rows whose prompt did not fit --seq-len"
    );
    assert_eq!(card_row(&card, "Training examples"), "6");

    // CSV files count and report overlong prompts the same way.
    let mut csv = String::from("prompt,response\n");
    for i in 0..4 {
        csv.push_str(&format!("w{} w{},w8 w9\n", 4 + i, 10 + i));
    }
    csv.push_str(&format!("{long_prompt},w6 w7\n"));
    std::fs::write(hub.path("mixed.csv"), csv).expect("write mixed.csv");
    let (_, csv_stderr) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &hub.text("repo"),
        "--data",
        &hub.text("mixed.csv"),
        "--out",
        "run-csv",
        "--seq-len",
        "24",
        "--max-steps",
        "2",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert!(csv_stderr.contains("1 row skipped"), "{csv_stderr}");
    assert!(
        !csv_stderr.contains("every row is trained on"),
        "{csv_stderr}"
    );
    let csv_card =
        std::fs::read_to_string(hub.path("run-csv/merged/README.md")).expect("read csv card");
    assert_eq!(
        card_row(&csv_card, "Skipped rows"),
        "1 row whose prompt did not fit --seq-len"
    );
    assert_eq!(card_row(&csv_card, "Training examples"), "4");
}

/// Serializes `(name, shape, f32 values)` tensors into `dir/model.safetensors`.
fn write_tensors(dir: &Path, tensors: Vec<(String, Vec<usize>, Vec<f32>)>) {
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .into_iter()
        .map(|(n, s, v)| (n, s, v.iter().flat_map(|x| x.to_le_bytes()).collect()))
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = bytes
        .iter()
        .map(|(n, s, b)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                    .expect("tensor view"),
            )
        })
        .collect();
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(dir.join("model.safetensors"), data).expect("write weights");
}

/// Writes a tiny synthetic checkpoint for any family in
/// `ferrotensor_graph::family::SUPPORTED_MODEL_TYPES`.
fn write_tiny_family(dir: &Path, family: &str) {
    let kv = common::HIDDEN / common::HEADS * common::KV_HEADS;
    let head_dim = common::HIDDEN / common::HEADS;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut seed = 10u64;
    let mut add = |name: &str, shape: Vec<usize>, scale: f32| {
        let n = shape.iter().product();
        seed += 1;
        let values = if scale == 0.0 {
            vec![1.0; n]
        } else if scale < 0.0 {
            vec![0.0; n]
        } else {
            common::pseudo_random(n, seed, scale)
        };
        tensors.push((name.to_string(), shape, values));
    };

    match family {
        "granite" | "llama" | "mistral" | "qwen2" | "qwen3" | "smollm3" => {
            let mut cfg = json!({
                "model_type": family,
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_key_value_heads": common::KV_HEADS,
                "num_hidden_layers": common::LAYERS,
                "vocab_size": common::VOCAB,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true,
            });
            if family == "granite" {
                cfg["embedding_multiplier"] = json!(12.0);
                cfg["residual_multiplier"] = json!(0.22);
                cfg["attention_multiplier"] = json!(0.25);
                cfg["logits_scaling"] = json!(2.0);
            }
            if family == "smollm3" {
                cfg["no_rope_layers"] = json!([1, 0]);
            }
            if family == "mistral" {
                cfg["sliding_window"] = json!(16);
            }
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.embed_tokens.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("model.layers.{l}");
                add(
                    &format!("{p}.self_attn.q_proj.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.self_attn.k_proj.weight"),
                    vec![kv, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.self_attn.v_proj.weight"),
                    vec![kv, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.self_attn.o_proj.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                if family == "qwen2" {
                    add(
                        &format!("{p}.self_attn.q_proj.bias"),
                        vec![common::HIDDEN],
                        0.05,
                    );
                    add(&format!("{p}.self_attn.k_proj.bias"), vec![kv], 0.05);
                    add(&format!("{p}.self_attn.v_proj.bias"), vec![kv], 0.05);
                }
                if family == "qwen3" {
                    add(&format!("{p}.self_attn.q_norm.weight"), vec![head_dim], 0.0);
                    add(&format!("{p}.self_attn.k_norm.weight"), vec![head_dim], 0.0);
                }
                add(
                    &format!("{p}.mlp.gate_proj.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.up_proj.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.down_proj.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
            }
            add("model.norm.weight", vec![common::HIDDEN], 0.0);
        }
        "lfm2" => {
            let cfg = json!({
                "model_type": "lfm2",
                "layer_types": ["conv", "full_attention"],
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_key_value_heads": common::KV_HEADS,
                "num_hidden_layers": 2,
                "vocab_size": common::VOCAB,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.embed_tokens.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            // Layer 0: short conv
            add(
                "model.layers.0.operator_norm.weight",
                vec![common::HIDDEN],
                0.0,
            );
            add(
                "model.layers.0.conv.in_proj.weight",
                vec![common::HIDDEN, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.0.conv.conv.weight",
                vec![common::HIDDEN, 3],
                0.2,
            );
            add(
                "model.layers.0.conv.out_proj.weight",
                vec![common::HIDDEN, common::HIDDEN],
                0.2,
            );
            add("model.layers.0.ffn_norm.weight", vec![common::HIDDEN], 0.0);
            add(
                "model.layers.0.feed_forward.w1.weight",
                vec![common::FFN, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.0.feed_forward.w3.weight",
                vec![common::FFN, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.0.feed_forward.w2.weight",
                vec![common::HIDDEN, common::FFN],
                0.2,
            );
            // Layer 1: full attention
            add(
                "model.layers.1.operator_norm.weight",
                vec![common::HIDDEN],
                0.0,
            );
            add(
                "model.layers.1.self_attn.q_proj.weight",
                vec![common::HIDDEN, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.1.self_attn.k_proj.weight",
                vec![kv, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.1.self_attn.v_proj.weight",
                vec![kv, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.1.self_attn.out_proj.weight",
                vec![common::HIDDEN, common::HIDDEN],
                0.2,
            );
            add("model.layers.1.ffn_norm.weight", vec![common::HIDDEN], 0.0);
            add(
                "model.layers.1.feed_forward.w1.weight",
                vec![common::FFN, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.1.feed_forward.w3.weight",
                vec![common::FFN, common::HIDDEN],
                0.2,
            );
            add(
                "model.layers.1.feed_forward.w2.weight",
                vec![common::HIDDEN, common::FFN],
                0.2,
            );
            add("model.embedding_norm.weight", vec![common::HIDDEN], 0.0);
        }
        "phi3" => {
            let cfg = json!({
                "model_type": "phi3",
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_key_value_heads": common::KV_HEADS,
                "num_hidden_layers": common::LAYERS,
                "vocab_size": common::VOCAB,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.embed_tokens.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("model.layers.{l}");
                add(
                    &format!("{p}.self_attn.qkv_proj.weight"),
                    vec![common::HIDDEN + 2 * kv, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.self_attn.o_proj.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.gate_up_proj.weight"),
                    vec![2 * common::FFN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.down_proj.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
            }
            add("model.norm.weight", vec![common::HIDDEN], 0.0);
        }
        "gpt2" => {
            let cfg = json!({
                "model_type": "gpt2",
                "n_embd": common::HIDDEN,
                "n_head": common::HEADS,
                "n_layer": common::LAYERS,
                "n_inner": common::FFN,
                "n_positions": 64,
                "vocab_size": common::VOCAB,
                "layer_norm_epsilon": 1e-5,
                "activation_function": "gelu_new",
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "transformer.wte.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            add("transformer.wpe.weight", vec![64, common::HIDDEN], 0.05);
            for l in 0..common::LAYERS {
                let p = format!("transformer.h.{l}");
                add(&format!("{p}.ln_1.weight"), vec![common::HIDDEN], 0.0);
                add(&format!("{p}.ln_1.bias"), vec![common::HIDDEN], -1.0);
                add(
                    &format!("{p}.attn.c_attn.weight"),
                    vec![common::HIDDEN, 3 * common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.attn.c_attn.bias"),
                    vec![3 * common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.attn.c_proj.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(&format!("{p}.attn.c_proj.bias"), vec![common::HIDDEN], -1.0);
                add(&format!("{p}.ln_2.weight"), vec![common::HIDDEN], 0.0);
                add(&format!("{p}.ln_2.bias"), vec![common::HIDDEN], -1.0);
                add(
                    &format!("{p}.mlp.c_fc.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(&format!("{p}.mlp.c_fc.bias"), vec![common::FFN], -1.0);
                add(
                    &format!("{p}.mlp.c_proj.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(&format!("{p}.mlp.c_proj.bias"), vec![common::HIDDEN], -1.0);
            }
            add("transformer.ln_f.weight", vec![common::HIDDEN], 0.0);
            add("transformer.ln_f.bias", vec![common::HIDDEN], -1.0);
        }
        "gpt_neo" => {
            let positions = 128;
            let cfg = json!({
                "model_type": "gpt_neo",
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_heads": common::HEADS,
                "num_layers": common::LAYERS,
                "max_position_embeddings": positions,
                "vocab_size": common::VOCAB,
                "layer_norm_epsilon": 1e-5,
                "activation_function": "gelu_new",
                "attention_types": [[["global", "local"], 1]],
                "attention_layers": ["global", "local"],
                "window_size": 16,
                "tie_word_embeddings": true,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "transformer.wte.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            add(
                "transformer.wpe.weight",
                vec![positions, common::HIDDEN],
                0.05,
            );
            for l in 0..common::LAYERS {
                let p = format!("transformer.h.{l}");
                add(&format!("{p}.ln_1.weight"), vec![common::HIDDEN], 0.0);
                add(&format!("{p}.ln_1.bias"), vec![common::HIDDEN], -1.0);
                for proj in ["q_proj", "k_proj", "v_proj"] {
                    add(
                        &format!("{p}.attn.attention.{proj}.weight"),
                        vec![common::HIDDEN, common::HIDDEN],
                        0.2,
                    );
                }
                add(
                    &format!("{p}.attn.attention.out_proj.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.attn.attention.out_proj.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(&format!("{p}.ln_2.weight"), vec![common::HIDDEN], 0.0);
                add(&format!("{p}.ln_2.bias"), vec![common::HIDDEN], -1.0);
                add(
                    &format!("{p}.mlp.c_fc.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(&format!("{p}.mlp.c_fc.bias"), vec![common::FFN], -1.0);
                add(
                    &format!("{p}.mlp.c_proj.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(&format!("{p}.mlp.c_proj.bias"), vec![common::HIDDEN], -1.0);
            }
            add("transformer.ln_f.weight", vec![common::HIDDEN], 0.0);
            add("transformer.ln_f.bias", vec![common::HIDDEN], -1.0);
        }
        "gpt_neox" => {
            let cfg = json!({
                "model_type": "gpt_neox",
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_hidden_layers": common::LAYERS,
                "max_position_embeddings": 128,
                "vocab_size": common::VOCAB,
                "layer_norm_eps": 1e-5,
                "hidden_act": "gelu",
                "rotary_pct": 0.5,
                "rotary_emb_base": 10000.0,
                "use_parallel_residual": true,
                "attention_bias": true,
                "tie_word_embeddings": false,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "gpt_neox.embed_in.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("gpt_neox.layers.{l}");
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.input_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.attention.query_key_value.weight"),
                    vec![3 * common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.attention.query_key_value.bias"),
                    vec![3 * common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.attention.dense.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.attention.dense.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.mlp.dense_h_to_4h.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.dense_h_to_4h.bias"),
                    vec![common::FFN],
                    -1.0,
                );
                add(
                    &format!("{p}.mlp.dense_4h_to_h.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.dense_4h_to_h.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
            }
            add(
                "gpt_neox.final_layer_norm.weight",
                vec![common::HIDDEN],
                0.0,
            );
            add("gpt_neox.final_layer_norm.bias", vec![common::HIDDEN], -1.0);
            add("embed_out.weight", vec![common::VOCAB, common::HIDDEN], 0.2);
        }
        "bloom" => {
            let cfg = json!({
                "model_type": "bloom",
                "hidden_size": common::HIDDEN,
                "n_head": common::HEADS,
                "n_layer": common::LAYERS,
                "vocab_size": common::VOCAB,
                "layer_norm_epsilon": 1e-5,
                "apply_residual_connection_post_layernorm": false,
                "tie_word_embeddings": true,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "transformer.word_embeddings.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            add(
                "transformer.word_embeddings_layernorm.weight",
                vec![common::HIDDEN],
                0.0,
            );
            add(
                "transformer.word_embeddings_layernorm.bias",
                vec![common::HIDDEN],
                -1.0,
            );
            for l in 0..common::LAYERS {
                let p = format!("transformer.h.{l}");
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.input_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.self_attention.query_key_value.weight"),
                    vec![3 * common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.self_attention.query_key_value.bias"),
                    vec![3 * common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.self_attention.dense.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.self_attention.dense.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.mlp.dense_h_to_4h.weight"),
                    vec![4 * common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.dense_h_to_4h.bias"),
                    vec![4 * common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.mlp.dense_4h_to_h.weight"),
                    vec![common::HIDDEN, 4 * common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.dense_4h_to_h.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
            }
            add("transformer.ln_f.weight", vec![common::HIDDEN], 0.0);
            add("transformer.ln_f.bias", vec![common::HIDDEN], -1.0);
        }
        "falcon" => {
            let head_dim = common::HIDDEN / common::HEADS;
            let cfg = json!({
                "model_type": "falcon",
                "hidden_size": common::HIDDEN,
                "ffn_hidden_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_hidden_layers": common::LAYERS,
                "max_position_embeddings": 128,
                "vocab_size": common::VOCAB,
                "layer_norm_epsilon": 1e-5,
                "activation": "gelu",
                "rope_theta": 10000.0,
                "multi_query": true,
                "parallel_attn": true,
                "new_decoder_architecture": false,
                "alibi": false,
                "bias": false,
                "tie_word_embeddings": true,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "transformer.word_embeddings.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("transformer.h.{l}");
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.input_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.self_attention.query_key_value.weight"),
                    vec![common::HIDDEN + 2 * head_dim, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.self_attention.dense.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.dense_h_to_4h.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.dense_4h_to_h.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
            }
            add("transformer.ln_f.weight", vec![common::HIDDEN], 0.0);
            add("transformer.ln_f.bias", vec![common::HIDDEN], -1.0);
        }
        "opt" => {
            let positions = 128;
            let cfg = json!({
                "model_type": "opt",
                "hidden_size": common::HIDDEN,
                "ffn_dim": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_hidden_layers": common::LAYERS,
                "max_position_embeddings": positions,
                "vocab_size": common::VOCAB,
                "word_embed_proj_dim": common::HIDDEN,
                "activation_function": "relu",
                "do_layer_norm_before": true,
                "enable_bias": true,
                "layer_norm_elementwise_affine": true,
                "_remove_final_layer_norm": false,
                "layerdrop": 0.0,
                "tie_word_embeddings": true,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.decoder.embed_tokens.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            add(
                "model.decoder.embed_positions.weight",
                vec![positions + 2, common::HIDDEN],
                0.05,
            );
            for l in 0..common::LAYERS {
                let p = format!("model.decoder.layers.{l}");
                add(
                    &format!("{p}.self_attn_layer_norm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.self_attn_layer_norm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    add(
                        &format!("{p}.self_attn.{proj}.weight"),
                        vec![common::HIDDEN, common::HIDDEN],
                        0.2,
                    );
                    add(
                        &format!("{p}.self_attn.{proj}.bias"),
                        vec![common::HIDDEN],
                        -1.0,
                    );
                }
                add(
                    &format!("{p}.final_layer_norm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.final_layer_norm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.fc1.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(&format!("{p}.fc1.bias"), vec![common::FFN], -1.0);
                add(
                    &format!("{p}.fc2.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(&format!("{p}.fc2.bias"), vec![common::HIDDEN], -1.0);
            }
            add(
                "model.decoder.final_layer_norm.weight",
                vec![common::HIDDEN],
                0.0,
            );
            add(
                "model.decoder.final_layer_norm.bias",
                vec![common::HIDDEN],
                -1.0,
            );
        }
        "phi" => {
            let cfg = json!({
                "model_type": "phi",
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_key_value_heads": common::KV_HEADS,
                "num_hidden_layers": common::LAYERS,
                "max_position_embeddings": 128,
                "vocab_size": common::VOCAB,
                "hidden_act": "gelu_new",
                "layer_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "qk_layernorm": false,
                "tie_word_embeddings": false,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.embed_tokens.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("model.layers.{l}");
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.input_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                for (proj, out) in [
                    ("q_proj", common::HIDDEN),
                    ("k_proj", kv),
                    ("v_proj", kv),
                    ("dense", common::HIDDEN),
                ] {
                    add(
                        &format!("{p}.self_attn.{proj}.weight"),
                        vec![out, common::HIDDEN],
                        0.2,
                    );
                    add(&format!("{p}.self_attn.{proj}.bias"), vec![out], 0.05);
                }
                add(
                    &format!("{p}.mlp.fc1.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(&format!("{p}.mlp.fc1.bias"), vec![common::FFN], 0.05);
                add(
                    &format!("{p}.mlp.fc2.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(&format!("{p}.mlp.fc2.bias"), vec![common::HIDDEN], 0.05);
            }
            add("model.final_layernorm.weight", vec![common::HIDDEN], 0.0);
            add("model.final_layernorm.bias", vec![common::HIDDEN], -1.0);
            add("lm_head.weight", vec![common::VOCAB, common::HIDDEN], 0.2);
            add("lm_head.bias", vec![common::VOCAB], 0.05);
        }
        "stablelm" => {
            let cfg = json!({
                "model_type": "stablelm",
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_key_value_heads": common::KV_HEADS,
                "num_hidden_layers": common::LAYERS,
                "max_position_embeddings": 128,
                "vocab_size": common::VOCAB,
                "hidden_act": "silu",
                "layer_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "use_qkv_bias": true,
                "qk_layernorm": false,
                "use_parallel_residual": false,
                "tie_word_embeddings": false,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.embed_tokens.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("model.layers.{l}");
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.input_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                for (proj, out) in [("q_proj", common::HIDDEN), ("k_proj", kv), ("v_proj", kv)] {
                    add(
                        &format!("{p}.self_attn.{proj}.weight"),
                        vec![out, common::HIDDEN],
                        0.2,
                    );
                    add(&format!("{p}.self_attn.{proj}.bias"), vec![out], 0.05);
                }
                add(
                    &format!("{p}.self_attn.o_proj.weight"),
                    vec![common::HIDDEN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.mlp.gate_proj.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.up_proj.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(
                    &format!("{p}.mlp.down_proj.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
            }
            add("model.norm.weight", vec![common::HIDDEN], 0.0);
            add("model.norm.bias", vec![common::HIDDEN], -1.0);
            add("lm_head.weight", vec![common::VOCAB, common::HIDDEN], 0.2);
        }
        "olmo2" => {
            let hidden = 64usize;
            let ffn = 128usize;
            let kv = 32usize;
            let cfg = json!({
                "model_type": "olmo2",
                "hidden_size": hidden,
                "intermediate_size": ffn,
                "num_attention_heads": common::HEADS,
                "num_key_value_heads": common::KV_HEADS,
                "num_hidden_layers": common::LAYERS,
                "max_position_embeddings": 128,
                "vocab_size": common::VOCAB,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "rope_theta": 500000.0,
                "tie_word_embeddings": false,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.embed_tokens.weight",
                vec![common::VOCAB, hidden],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("model.layers.{l}");
                for (proj, out) in [
                    ("q_proj", hidden),
                    ("k_proj", kv),
                    ("v_proj", kv),
                    ("o_proj", hidden),
                ] {
                    add(
                        &format!("{p}.self_attn.{proj}.weight"),
                        vec![out, hidden],
                        0.2,
                    );
                }
                add(&format!("{p}.self_attn.q_norm.weight"), vec![hidden], 0.0);
                add(&format!("{p}.self_attn.k_norm.weight"), vec![kv], 0.0);
                add(
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![hidden],
                    0.0,
                );
                add(
                    &format!("{p}.post_feedforward_layernorm.weight"),
                    vec![hidden],
                    0.0,
                );
                add(&format!("{p}.mlp.gate_proj.weight"), vec![ffn, hidden], 0.2);
                add(&format!("{p}.mlp.up_proj.weight"), vec![ffn, hidden], 0.2);
                add(&format!("{p}.mlp.down_proj.weight"), vec![hidden, ffn], 0.2);
            }
            add("model.norm.weight", vec![hidden], 0.0);
            add("lm_head.weight", vec![common::VOCAB, hidden], 0.2);
        }
        "starcoder2" => {
            let cfg = json!({
                "model_type": "starcoder2",
                "hidden_size": common::HIDDEN,
                "intermediate_size": common::FFN,
                "num_attention_heads": common::HEADS,
                "num_key_value_heads": common::KV_HEADS,
                "num_hidden_layers": common::LAYERS,
                "max_position_embeddings": 128,
                "vocab_size": common::VOCAB,
                "hidden_act": "gelu_pytorch_tanh",
                "norm_epsilon": 1e-5,
                "rope_theta": 100000.0,
                "sliding_window": 4,
                "use_bias": true,
                "norm_type": "layer_norm",
                "mlp_type": "default",
                "tie_word_embeddings": true,
            });
            std::fs::write(dir.join("config.json"), cfg.to_string()).expect("write config");
            add(
                "model.embed_tokens.weight",
                vec![common::VOCAB, common::HIDDEN],
                0.5,
            );
            for l in 0..common::LAYERS {
                let p = format!("model.layers.{l}");
                add(
                    &format!("{p}.input_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.input_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                for (proj, out) in [
                    ("q_proj", common::HIDDEN),
                    ("k_proj", kv),
                    ("v_proj", kv),
                    ("o_proj", common::HIDDEN),
                ] {
                    add(
                        &format!("{p}.self_attn.{proj}.weight"),
                        vec![out, common::HIDDEN],
                        0.2,
                    );
                    add(&format!("{p}.self_attn.{proj}.bias"), vec![out], 0.05);
                }
                add(
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![common::HIDDEN],
                    0.0,
                );
                add(
                    &format!("{p}.post_attention_layernorm.bias"),
                    vec![common::HIDDEN],
                    -1.0,
                );
                add(
                    &format!("{p}.mlp.c_fc.weight"),
                    vec![common::FFN, common::HIDDEN],
                    0.2,
                );
                add(&format!("{p}.mlp.c_fc.bias"), vec![common::FFN], 0.05);
                add(
                    &format!("{p}.mlp.c_proj.weight"),
                    vec![common::HIDDEN, common::FFN],
                    0.2,
                );
                add(&format!("{p}.mlp.c_proj.bias"), vec![common::HIDDEN], 0.05);
            }
            add("model.norm.weight", vec![common::HIDDEN], 0.0);
            add("model.norm.bias", vec![common::HIDDEN], -1.0);
        }
        other => panic!("unexpected model family: {other}"),
    }
    write_tensors(dir, tensors);
    common::write_tiny_chatml_tokenizer(dir);
}

/// Every trainable family in `SUPPORTED_MODEL_TYPES` trains cleanly with
/// `finetune`: mergeable families fold into `OUT/merged` and match base+adapter
/// on reload; fused-projection families (`phi3`, `gpt2`) announce `not_merged`
/// upfront, preserve any earlier `OUT/merged`, and reload cleanly via `--lora`.
/// A family that `plan` does not model (`bloom`, `falcon`, `gpt_neo`,
/// `gpt_neox`, `olmo2`, `opt`, `phi`, `stablelm`, `starcoder2`) is refused by
/// `finetune` before it writes anything, and trains with `train`.
#[test]
#[ignore = "needs a GPU"]
fn every_supported_family_trains_merges_and_reloads() {
    let hub = Hub::new("finetune-families");
    let cases = [
        ("bloom", false),
        ("falcon", false),
        ("gpt2", false),
        ("gpt_neo", false),
        ("gpt_neox", false),
        ("granite", true),
        ("lfm2", true),
        ("llama", true),
        ("mistral", true),
        ("olmo2", false),
        ("opt", false),
        ("phi", false),
        ("phi3", false),
        ("qwen2", true),
        ("qwen3", true),
        ("smollm3", true),
        ("stablelm", false),
        ("starcoder2", false),
    ];
    let tested: Vec<&str> = cases.iter().map(|(name, _)| *name).collect();
    assert_eq!(tested, ferrotensor_graph::family::SUPPORTED_MODEL_TYPES);

    let unplanned = [
        "bloom",
        "falcon",
        "gpt_neo",
        "gpt_neox",
        "olmo2",
        "opt",
        "phi",
        "stablelm",
        "starcoder2",
    ];

    for (family, merges) in cases {
        let model_dir = hub.path(&format!("model-{family}"));
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        write_tiny_family(&model_dir, family);
        let out_name = format!("out-{family}");
        let old_merged = hub.path(&out_name).join("merged");
        if !merges {
            // Earlier merged directory must survive when the family announces
            // upfront that its adapter cannot be merged.
            std::fs::create_dir_all(&old_merged).expect("create old merged");
            std::fs::write(
                old_merged.join("README.md"),
                "---\ntags:\n- ferrotensor\n---\n# Old\n",
            )
            .expect("write old card");
            std::fs::write(old_merged.join("model.safetensors"), b"keep").expect("write marker");
        }
        let rows = hub.text("rows.jsonl");
        let flags = [
            "--model",
            model_dir.to_str().expect("utf-8"),
            "--data",
            &rows,
            "--out",
            &out_name,
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "3",
            "--lr",
            "1e-2",
            "--json",
        ];
        let mut finetune = hub.command(&["finetune", "--memory-mib", "100000"]);
        finetune.args(flags);
        let finetuned = if unplanned.contains(&family) {
            let error = refused(&hub, &mut finetune);
            assert!(
                error.contains(&format!("do not support {family} models yet")),
                "{family}: {error}"
            );
            assert_eq!(names(&hub.path(&out_name)), ["merged"], "{family}");
            json_of(hub.command(&["train"]).args(flags));
            None
        } else {
            Some(json_of(&mut finetune))
        };
        let adapter_path = format!("{out_name}/lora_adapters.safetensors");
        assert!(hub.path(&adapter_path).is_file(), "{family}: no adapter");

        let eval = |extra: &[&str]| -> f64 {
            let mut args = vec![
                "eval",
                "--data",
                "held_out.jsonl",
                "--seq-len",
                "32",
                "--f32-weights",
                "--json",
            ];
            args.extend_from_slice(extra);
            json_of(&mut hub.command(&args)).0["loss"]
                .as_f64()
                .expect("eval loss")
        };
        let model_arg = model_dir.to_str().expect("utf-8");
        let base_loss = eval(&["--model", model_arg]);
        let adapted_loss = eval(&["--model", model_arg, "--lora", &adapter_path]);
        assert!(
            (base_loss - adapted_loss).abs() > 1e-4,
            "{family}: adapter did not change loss ({base_loss} vs {adapted_loss})"
        );

        if merges {
            let (json, _) = finetuned.as_ref().expect("a merged model is finetuned");
            let merged_dir = format!("{out_name}/merged");
            assert_eq!(json["merged"], json!(merged_dir), "{family}: {json}");
            assert_eq!(json["not_merged"], Value::Null, "{family}: {json}");
            assert!(
                hub.path(&merged_dir).join("README.md").is_file(),
                "{family}: no card"
            );
            let merged_loss = eval(&["--model", &merged_dir]);
            assert!(
                (merged_loss - adapted_loss).abs() < 1e-5,
                "{family}: merged ({merged_loss}) != base+lora ({adapted_loss})"
            );
            let (gen, _) = json_of(&mut hub.command(&[
                "generate",
                "--model",
                &merged_dir,
                "--raw",
                "--prompt",
                "w5 w6",
                "--max-new-tokens",
                "2",
                "--temperature",
                "0",
                "--json",
            ]));
            assert_eq!(gen["new_tokens"], json!(2), "{family}: {gen}");
        } else {
            if let Some((json, stderr)) = &finetuned {
                assert_eq!(json["merged"], Value::Null, "{family}: {json}");
                assert!(
                    json["not_merged"]
                        .as_str()
                        .is_some_and(|s| s.contains("cannot be merged")),
                    "{family}: {json}"
                );
                assert!(
                    stderr.contains("no merged model will be written"),
                    "{family}: {stderr}"
                );
            }
            assert_eq!(
                std::fs::read(old_merged.join("model.safetensors")).expect("marker kept"),
                b"keep",
                "{family}: earlier OUT/merged was overwritten"
            );
            let (gen, _) = json_of(&mut hub.command(&[
                "generate",
                "--model",
                model_arg,
                "--lora",
                &adapter_path,
                "--raw",
                "--prompt",
                "w5 w6",
                "--max-new-tokens",
                "2",
                "--temperature",
                "0",
                "--json",
            ]));
            assert_eq!(gen["new_tokens"], json!(2), "{family}: {gen}");
        }
    }
}

/// Ends the server when a test is done with it or fails.
struct Serving(std::process::Child);

impl Drop for Serving {
    fn drop(&mut self) {
        if let Err(e) = self.0.kill().and_then(|()| self.0.wait()) {
            eprintln!("cannot stop the server: {e}");
        }
    }
}

/// The linear layers of every block, with the block and a name.
fn block_linears(model: &mut Lfm2Model) -> Vec<(usize, &'static str, &mut Linear)> {
    let mut linears = Vec::new();
    for (block, layer) in model.layers.iter_mut().enumerate() {
        let of_op = match &mut layer.op {
            Lfm2LayerOp::Attention(attn) => vec![
                ("query", &mut attn.q_proj),
                ("key", &mut attn.k_proj),
                ("value", &mut attn.v_proj),
                ("attention output", &mut attn.o_proj),
            ],
            Lfm2LayerOp::Conv(conv) => vec![
                ("conv input", &mut conv.in_proj),
                ("conv output", &mut conv.out_proj),
            ],
        };
        let gate = layer.mlp.gate_proj.as_mut().map(|gate| ("MLP gate", gate));
        let of_mlp = [
            ("MLP up", &mut layer.mlp.up_proj),
            ("MLP down", &mut layer.mlp.down_proj),
        ];
        let all = of_op.into_iter().chain(gate).chain(of_mlp);
        linears.extend(all.map(|(name, linear)| (block, name, linear)));
    }
    linears
}

/// `--q4-weights` stores every matrix of every block at 4 bits in every
/// family, `--q4-modules layers.1` those of that block alone, `attn` those
/// of the attention and `mlp` the others, whatever the checkpoint calls its
/// blocks and their parts. The model then computes with the decoded weights,
/// also where a projection has a bias or is stored as `Conv1D`.
#[test]
#[ignore = "needs a GPU"]
fn q4_weights_leave_no_matrix_of_a_block_at_16_bits() {
    let hub = Hub::new("q4-families");
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = Arc::new(ComputeEngine::new(&ctx));
    let mut wrong = Vec::new();
    for &family in ferrotensor_graph::family::SUPPORTED_MODEL_TYPES {
        let dir = hub.path(&format!("model-{family}"));
        std::fs::create_dir(&dir).expect("create model dir");
        write_tiny_family(&dir, family);
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&dir).expect("weights");
        let build = |modules: &str| {
            let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
            Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config)
                .with_f16_weights(true)
                .with_q4_selection(Q4Selection {
                    modules: vec![modules.to_string()],
                    ..Q4Selection::default()
                })
                .build()
        };
        let every = 0..common::LAYERS;
        for (modules, blocks) in [
            ("layers", every.clone()),
            ("layers.1", 1..2),
            ("attn", every.clone()),
            ("mlp", every),
        ] {
            let mut model = match build(modules) {
                Ok(model) => model,
                Err(e) => {
                    wrong.push(format!("{family}, {modules}: {e}"));
                    continue;
                }
            };
            for (block, name, linear) in block_linears(&mut model) {
                let stored = linear.weight.data.dtype;
                let of_part = match modules {
                    // The convolutions of LFM2 are neither.
                    "attn" => !name.starts_with("MLP") && !name.starts_with("conv"),
                    "mlp" => name.starts_with("MLP"),
                    _ => true,
                };
                let want = if blocks.contains(&block) && of_part {
                    DType::Q4
                } else {
                    DType::FP16
                };
                if stored != want {
                    wrong.push(format!(
                        "{family}, {modules}: {name} of block {block}: {stored:?}"
                    ));
                }
            }
        }

        let (Ok(model), Ok(mut decoded)) = (build("layers"), build("layers")) else {
            continue;
        };
        for (_, _, linear) in block_linears(&mut decoded) {
            let stored = &linear.weight.data;
            let Some(group) = stored.q4_group() else {
                continue;
            };
            let words = pollster::block_on(stored.to_vec(&ctx)).expect("read back");
            let words: Vec<u32> = words.iter().map(|w| w.to_bits()).collect();
            let shape = stored.shape.clone();
            let values = q4::dequantize(&words, shape[0], shape[1], group);
            let values = UnifiedTensor::new(&ctx, &values, &shape);
            linear.weight = Tensor::frozen(ctx.clone(), values);
        }
        let logits = |model: &Lfm2Model| {
            let logits = model.forward(&engine, &[5, 9, 14, 7, 30], 0, None, None);
            pollster::block_on(logits.data.to_vec(&ctx)).expect("read back")
        };
        for (i, (a, b)) in logits(&model).iter().zip(logits(&decoded)).enumerate() {
            assert!((a - b).abs() <= 1e-3, "{family}: logit {i}: {a} vs {b}");
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");

    // LoRA training and cached decoding on the families that say `h.N`.
    for family in ["bloom", "gpt2", "gpt_neo"] {
        let (model, out) = (format!("model-{family}"), format!("out-{family}"));
        let args = [
            "train",
            "--model",
            &model,
            "--data",
            "rows.jsonl",
            "--out",
            &out,
        ];
        let extra = [
            "--seq-len",
            "32",
            "--max-steps",
            "2",
            "--q4-weights",
            "--json",
        ];
        let (json, _) = json_of(hub.command(&args).args(extra));
        let stored = &json["q4_weights"]["tensors"];
        assert_eq!(*stored, json!(6 * common::LAYERS), "{family}: {json}");
        let args = ["generate", "--model", &model, "--raw", "--prompt", "w5 w6"];
        let adapter = format!("{out}/lora_adapters.safetensors");
        let extra = [
            "--lora",
            &adapter,
            "--max-new-tokens",
            "8",
            "--q4-weights",
            "--json",
        ];
        let (json, _) = json_of(hub.command(&args).args(extra));
        assert!(json["new_tokens"].as_u64() > Some(0), "{family}: {json}");
    }
}

/// `serve` answers a chat with the text and the token counts of `generate`.
#[test]
#[ignore = "needs a GPU"]
fn serve_gives_every_plain_family_the_reply_of_generate() {
    for family in [
        "bloom",
        "falcon",
        "gpt_neo",
        "gpt_neox",
        "olmo2",
        "opt",
        "phi",
        "stablelm",
        "starcoder2",
    ] {
        let dir = common::TempDir::new(&format!("serve-{family}"));
        write_tiny_family(dir.path(), family);
        let greedy = [
            "--temperature",
            "0",
            "--max-new-tokens",
            "4",
            "--f32-kv-cache",
        ];
        let command = |name: &str| {
            let mut command = Command::new(env!("CARGO_BIN_EXE_ferrotensor"));
            command
                .arg(name)
                .arg("--model")
                .arg(dir.path())
                .args(greedy);
            command
        };
        let (generated, _) = json_of(command("generate").args(["--prompt", "w5 w6", "--json"]));

        let mut server = Serving(
            command("serve")
                .args(["--port", "0"])
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .expect("run serve"),
        );
        let mut log = BufReader::new(server.0.stderr.take().expect("piped stderr"));
        let mut line = String::new();
        let addr = loop {
            line.clear();
            let read = log.read_line(&mut line).expect("read the server log");
            assert_ne!(read, 0, "{family}: the server ended before it listened");
            if let Some(addr) = line.trim_end().strip_prefix("listening on http://") {
                break addr.to_owned();
            }
        };
        let body = json!({"messages": [{"role": "user", "content": "w5 w6"}]}).to_string();
        let mut stream = std::net::TcpStream::connect(&addr).expect("connect");
        write!(
            stream,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .expect("send the request");
        let mut answer = String::new();
        stream.read_to_string(&mut answer).expect("read the answer");
        let (head, body) = answer.split_once("\r\n\r\n").expect("a header");
        assert!(head.starts_with("HTTP/1.1 200"), "{family}: {answer}");
        let reply: Value = serde_json::from_str(body).expect("a JSON body");
        for (got, want) in [
            (&reply["choices"][0]["message"]["content"], "text"),
            (&reply["usage"]["prompt_tokens"], "prompt_tokens"),
            (&reply["usage"]["completion_tokens"], "new_tokens"),
        ] {
            assert!(!got.is_null(), "{family}: {reply}");
            assert_eq!(got, &generated[want], "{family}: {reply} {generated}");
        }
    }
}

/// Scales every f32 tensor in `path` by `factor`, used to make two cached
/// revisions of the same hub model produce unmistakably different losses.
fn scale_f32_safetensors(path: &Path, factor: f32) {
    let bytes = std::fs::read(path).expect("read weights");
    let tensors = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let scaled: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            assert_eq!(view.dtype(), safetensors::Dtype::F32);
            let out: Vec<u8> = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| (f32::from_le_bytes(*c) * factor).to_le_bytes())
                .collect();
            (name, view.shape().to_vec(), out)
        })
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = scaled
        .iter()
        .map(|(n, s, b)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                    .expect("tensor view"),
            )
        })
        .collect();
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(path, data).expect("write scaled weights");
}

/// `--revision` refuses non-hub paths and invalid revision names, selects the
/// requested cached revision when `main` is also cached, and prints follow-up
/// commands targeting that snapshot instead of bare `org/name`.
#[test]
#[ignore = "needs a GPU"]
fn revision_pins_snapshot_and_next_commands_and_refuses_bad_revisions() {
    let hub = Hub::new("finetune-revision");

    // Both refusals in hub_download::HubModel::from_args exit with code 2.
    let err_local = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &hub.text("repo"),
            "--revision",
            "v1",
            "--data",
            &hub.text("rows.jsonl"),
            "--json",
        ]),
    );
    assert!(err_local.contains("is not a hub id"), "{err_local}");

    let err_bad_rev = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            "org/tiny",
            "--revision",
            "../escape",
            "--data",
            &hub.text("rows.jsonl"),
            "--json",
        ]),
    );
    assert!(
        err_bad_rev.contains("is not the name of a branch, a tag or a commit"),
        "{err_bad_rev}"
    );

    // Populate two distinct cached revisions: `main` and `v1`.
    let main_commit = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let v1_commit = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let model_cache = hub.path("cache/models--org--tiny");
    let refs = model_cache.join("refs");
    let main_snap = model_cache.join("snapshots").join(main_commit);
    let v1_snap = model_cache.join("snapshots").join(v1_commit);
    std::fs::create_dir_all(&refs).expect("create refs");
    std::fs::create_dir_all(&main_snap).expect("create main snap");
    std::fs::create_dir_all(&v1_snap).expect("create v1 snap");
    for snap in [&main_snap, &v1_snap] {
        for name in [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "README.md",
            "LICENSE",
        ] {
            std::fs::copy(hub.path("repo").join(name), snap.join(name)).expect("copy model file");
        }
    }
    scale_f32_safetensors(&v1_snap.join("model.safetensors"), 2.0);
    std::fs::write(refs.join("main"), main_commit).expect("write refs/main");
    std::fs::write(refs.join("v1"), v1_commit).expect("write refs/v1");

    // 1. --no-merge without --json must print next commands targeting v1's snapshot.
    let out = run(&mut hub.finetune(&[
        "--revision",
        "v1",
        "--no-merge",
        "--out",
        "run-v1-nomerge",
        "--max-steps",
        "3",
        "--lr",
        "1e-2",
        "--memory-mib",
        "100000",
    ]));
    let stderr = text(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(hub.calls().is_empty(), "cached revision should not call hf");
    let v1_str = v1_snap.to_str().expect("utf-8 v1 snapshot path");
    assert!(
        stderr.contains(&format!(
            "ferrotensor chat --model {v1_str} --lora run-v1-nomerge/lora_adapters.safetensors"
        )),
        "expected chat hint with v1 snapshot:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "ferrotensor merge --model {v1_str} --lora run-v1-nomerge/lora_adapters.safetensors --out run-v1-nomerge-merged"
        )),
        "expected merge hint with v1 snapshot:\n{stderr}"
    );
    assert!(
        !stderr.contains("ferrotensor chat --model org/tiny "),
        "must not print bare org/tiny:\n{stderr}"
    );
    assert!(
        !stderr.contains("ferrotensor merge --model org/tiny "),
        "must not print bare org/tiny:\n{stderr}"
    );

    // Running the printed merge command lands the adapter on v1's weights, not main's.
    let merge_out = run(&mut hub.command(&[
        "merge",
        "--model",
        v1_str,
        "--lora",
        "run-v1-nomerge/lora_adapters.safetensors",
        "--out",
        "run-v1-nomerge-merged",
        "--json",
    ]));
    assert_eq!(
        merge_out.status.code(),
        Some(0),
        "{}",
        text(&merge_out.stderr)
    );
    let eval = |extra: &[&str]| -> f64 {
        let mut args = vec![
            "eval",
            "--data",
            "held_out.jsonl",
            "--seq-len",
            "32",
            "--f32-weights",
            "--json",
        ];
        args.extend_from_slice(extra);
        json_of(&mut hub.command(&args)).0["loss"]
            .as_f64()
            .expect("eval loss")
    };
    let merged_loss = eval(&["--model", "run-v1-nomerge-merged"]);
    let v1_plus_lora = eval(&[
        "--model",
        v1_str,
        "--lora",
        "run-v1-nomerge/lora_adapters.safetensors",
    ]);
    let main_plus_lora = eval(&[
        "--model",
        "org/tiny",
        "--lora",
        "run-v1-nomerge/lora_adapters.safetensors",
    ]);
    assert!(
        (merged_loss - v1_plus_lora).abs() < 1e-5,
        "merged {merged_loss} vs v1+lora {v1_plus_lora}"
    );
    assert!(
        (merged_loss - main_plus_lora).abs() > 1e-2,
        "v1 and main should have distinct losses: {merged_loss} vs {main_plus_lora}"
    );

    // 2. Full finetune --revision v1 merges onto v1 and records v1's commit.
    let (json, _) = json_of(&mut hub.finetune(&[
        "--revision",
        "v1",
        "--out",
        "run-v1-merged",
        "--max-steps",
        "3",
        "--lr",
        "1e-2",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert_eq!(json["revision"], json!(v1_commit), "{json}");
    assert_eq!(json["merged"], json!("run-v1-merged/merged"), "{json}");
    let auto_merged = eval(&["--model", "run-v1-merged/merged"]);
    assert!(
        (auto_merged - v1_plus_lora).abs() < 1e-5,
        "auto merged {auto_merged} vs v1+lora {v1_plus_lora}"
    );

    // 3. When the merge fails under `--revision`, the recovery command must
    // point to v1's snapshot (not bare `org/tiny`) and keep the finished
    // `OUT/merged.partial`.
    let old_merged = hub.path("run-v1-merged/merged");
    std::fs::set_permissions(&old_merged, std::fs::Permissions::from_mode(0o555))
        .expect("make run-v1-merged/merged read-only");
    let fail_out = run(&mut hub.finetune(&[
        "--revision",
        "v1",
        "--out",
        "run-v1-merged",
        "--max-steps",
        "1",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    std::fs::set_permissions(&old_merged, std::fs::Permissions::from_mode(0o755))
        .expect("restore run-v1-merged/merged permissions");
    let fail_stdout = text(&fail_out.stdout);
    assert_eq!(fail_out.status.code(), Some(1), "{fail_stdout}");
    let fail_json: Value = serde_json::from_str(&fail_stdout).expect("fail json");
    let fail_err = fail_json["error"].as_str().expect("error string");
    assert!(
        fail_err.contains(&format!(
            "ferrotensor merge --model {v1_str} --lora run-v1-merged/lora_adapters.safetensors --out DIR"
        )),
        "expected v1 snapshot in merge failure hint:\n{fail_err}"
    );
    assert!(
        !fail_err.contains("--model org/tiny"),
        "merge failure hint must not print bare org/tiny:\n{fail_err}"
    );
    assert!(
        fail_err.contains("run-v1-merged/merged")
            && fail_err.contains("run-v1-merged/merged.partial"),
        "merge failure must name both folders:\n{fail_err}"
    );
    assert!(
        hub.path("run-v1-merged/merged.partial/model.safetensors")
            .is_file(),
        "whole merged.partial must be kept on replacement failure"
    );
}

/// Resuming with a different `--hold-out` count or different held-out rows is
/// refused so rows trained on in an earlier run are never claimed as held out.
#[test]
#[ignore = "needs a GPU"]
fn resume_refuses_mismatched_hold_out_rows() {
    let hub = Hub::new("finetune-resume-holdout");
    let repo = hub.text("repo");

    // Run 1: trained on all rows (no --hold-out).
    let (json, _) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &repo,
        "--data",
        "rows.jsonl",
        "--out",
        "run-all",
        "--seq-len",
        "32",
        "--lora-rank",
        "4",
        "--max-steps",
        "2",
        "--no-merge",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert_eq!(json["steps"], json!(2), "{json}");

    // Resuming with --hold-out 4 must be refused with exit code 2.
    let err = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &repo,
            "--data",
            "rows.jsonl",
            "--out",
            "run-all",
            "--resume",
            "run-all/lora_adapters.safetensors",
            "--hold-out",
            "4",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "4",
            "--memory-mib",
            "100000",
            "--json",
        ]),
    );
    assert!(err.contains("--hold-out"), "{err}");
    assert!(err.contains("may already have been trained on"), "{err}");
    assert!(err.contains("--eval-data"), "{err}");

    // Resuming from the adapter alone (no `.state.json` beside it) with
    // `--hold-out` must get the same exit-code-2 refusal.
    std::fs::remove_file(hub.path("run-all/lora_adapters.safetensors.state.json"))
        .expect("remove state json");
    let err_no_state = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            &repo,
            "--data",
            "rows.jsonl",
            "--out",
            "run-all",
            "--resume",
            "run-all/lora_adapters.safetensors",
            "--hold-out",
            "4",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "4",
            "--memory-mib",
            "100000",
            "--json",
        ]),
    );
    assert!(
        err_no_state.contains("may already have been trained on"),
        "{err_no_state}"
    );
    assert!(err_no_state.contains("--eval-data"), "{err_no_state}");

    // Run 2: trained with --hold-out 4.
    let (json, _) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &repo,
        "--data",
        "rows.jsonl",
        "--out",
        "run-h4",
        "--hold-out",
        "4",
        "--seq-len",
        "32",
        "--lora-rank",
        "4",
        "--max-steps",
        "2",
        "--no-merge",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert_eq!(json["steps"], json!(2), "{json}");

    // Changing count, removing --hold-out, or switching data rows must fail with code 2.
    for (data, extra) in [
        ("rows.jsonl", &["--hold-out", "2"][..]),
        ("rows.jsonl", &[][..]),
        ("held_out.jsonl", &["--hold-out", "4"][..]),
    ] {
        let mut cmd = hub.command(&[
            "finetune",
            "--model",
            &repo,
            "--data",
            data,
            "--out",
            "run-h4",
            "--resume",
            "run-h4/lora_adapters.safetensors",
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "4",
            "--memory-mib",
            "100000",
            "--json",
        ]);
        cmd.args(extra);
        let err = refused(&hub, &mut cmd);
        assert!(err.contains("--hold-out"), "{data} {extra:?}: {err}");
    }

    // Resuming with the same --hold-out 4 and same rows succeeds.
    let (resumed, _) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &repo,
        "--data",
        "rows.jsonl",
        "--out",
        "run-h4",
        "--resume",
        "run-h4/lora_adapters.safetensors",
        "--hold-out",
        "4",
        "--seq-len",
        "32",
        "--lora-rank",
        "4",
        "--max-steps",
        "4",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert_eq!(resumed["steps"], json!(4), "{resumed}");
    assert_eq!(resumed["merged"], json!("run-h4/merged"), "{resumed}");
}

/// With `--world-size 2` sharing `--out`, only rank 0 writes `metrics.jsonl`,
/// so rank 0 reads valid JSONL at the end and writes `OUT/merged`.
#[test]
#[ignore = "needs a GPU"]
fn world_size_two_writes_valid_metrics_and_merges() {
    let hub = Hub::new("finetune-world2");
    let repo = hub.text("repo");
    let spawn_rank = |rank: &str| {
        hub.command(&[
            "finetune",
            "--model",
            &repo,
            "--data",
            "rows.jsonl",
            "--out",
            "run-ddp",
            "--world-size",
            "2",
            "--rank",
            rank,
            "--seq-len",
            "32",
            "--lora-rank",
            "4",
            "--max-steps",
            "3",
            "--log-every",
            "1",
            "--memory-mib",
            "100000",
            "--json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rank")
    };
    let r0 = spawn_rank("0");
    let r1 = spawn_rank("1");
    let out0 = r0.wait_with_output().expect("wait rank 0");
    let out1 = r1.wait_with_output().expect("wait rank 1");
    assert_eq!(
        out0.status.code(),
        Some(0),
        "rank 0:\n{}\n{}",
        text(&out0.stdout),
        text(&out0.stderr)
    );
    assert_eq!(
        out1.status.code(),
        Some(0),
        "rank 1:\n{}\n{}",
        text(&out1.stdout),
        text(&out1.stderr)
    );
    let json0: Value = serde_json::from_slice(&out0.stdout).expect("rank 0 json");
    let json1: Value = serde_json::from_slice(&out1.stdout).expect("rank 1 json");
    assert_eq!(json0["merged"], json!("run-ddp/merged"), "{json0}");
    assert_eq!(
        json0["model_card"],
        json!("run-ddp/merged/README.md"),
        "{json0}"
    );
    assert!(hub.path("run-ddp/merged/README.md").is_file());
    assert_eq!(json1["merged"], Value::Null, "{json1}");
    assert!(
        json1["not_merged"]
            .as_str()
            .is_some_and(|s| s.contains("rank 0 merges")),
        "{json1}"
    );
    let metrics = std::fs::read_to_string(hub.path("run-ddp/metrics.jsonl")).expect("metrics");
    let lines: Vec<Value> = metrics
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str(l).unwrap_or_else(|e| panic!("corrupt metrics line {l:?}: {e}"))
        })
        .collect();
    assert_eq!(lines.len(), 3, "expected 3 rank-0 step lines: {lines:?}");
}

/// Covers plan-chosen `seq_len = 128` without `--seq-len`, `--max-samples`
/// omitting "every row is trained on", empty responses under
/// `--no-chat-template`, and `--task pretrain` not recommending `--hold-out`.
#[test]
#[ignore = "needs a GPU"]
fn plan_chosen_seq_len_max_samples_empty_answers_and_pretrain_advice() {
    let hub = Hub::new("finetune-plan-counts");
    let repo = hub.text("repo");

    // 1. Without --seq-len, prompts of ~150 tokens fit 256 but NOT plan-chosen 128.
    let mid_prompt = vec!["w5"; 150].join(" ");
    let mut mid = rows(0..6);
    mid.push_str(&format!(
        "{}\n{}\n",
        json!({"prompt": mid_prompt, "response": "w6 w7"}),
        json!({"prompt": mid_prompt, "response": "w8 w9"})
    ));
    std::fs::write(hub.path("mid.jsonl"), &mid).expect("write mid.jsonl");

    // --hold-out 6 would pass at 256 (8 rows) but leaves 0 training rows at 128 (6 rows):
    // must be refused before weights are fetched.
    let err_holdout = refused(
        &hub,
        &mut hub.command(&[
            "finetune",
            "--model",
            "org/tiny",
            "--data",
            "mid.jsonl",
            "--hold-out",
            "6",
            "--memory-mib",
            "1",
            "--force",
            "--json",
        ]),
    );
    assert!(
        err_holdout.contains("--hold-out 6 leaves nothing to train on: --data has 6 usable rows"),
        "{err_holdout}"
    );

    // Without --seq-len, plan chooses 128 and reports the 2 rows skipped at 128.
    let (json, stderr) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &repo,
        "--data",
        "mid.jsonl",
        "--out",
        "run-plan128",
        "--max-steps",
        "2",
        "--memory-mib",
        "1",
        "--force",
        "--json",
    ]));
    assert_eq!(json["chosen"]["seq_len"], json!(128), "{json}");
    assert!(
        stderr.contains("2 rows skipped (prompt did not fit --seq-len 128)"),
        "expected plan-chosen seq-len 128 skip count:\n{stderr}"
    );
    assert!(
        !stderr.contains("every row is trained on"),
        "must not claim every row is trained on:\n{stderr}"
    );
    let card = std::fs::read_to_string(hub.path("run-plan128/merged/README.md")).expect("card");
    assert_eq!(
        card_row(&card, "Skipped rows"),
        "2 rows whose prompt did not fit --seq-len"
    );
    assert_eq!(card_row(&card, "Training examples"), "6");

    // 2. --max-samples omits "every row is trained on".
    let (_, max_stderr) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &repo,
        "--data",
        "rows.jsonl",
        "--max-samples",
        "4",
        "--out",
        "run-maxsamples",
        "--seq-len",
        "32",
        "--max-steps",
        "2",
        "--no-merge",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert!(
        !max_stderr.contains("every row is trained on"),
        "--max-samples must not claim every row is trained on:\n{max_stderr}"
    );

    // 3. With --no-chat-template, an empty response and a one-token-each-side
    // row are both counted under their own name.
    let mut with_empty = rows(0..4);
    with_empty.push_str(&format!(
        "{}\n{}\n",
        json!({"prompt": "w5 w6", "response": ""}),
        json!({"prompt": "w5", "response": "w6"})
    ));
    std::fs::write(hub.path("empty_resp.jsonl"), with_empty).expect("write empty_resp.jsonl");
    let (_, empty_stderr) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &repo,
        "--data",
        "empty_resp.jsonl",
        "--no-chat-template",
        "--out",
        "run-empty",
        "--seq-len",
        "32",
        "--max-steps",
        "2",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert!(
        empty_stderr.contains("2 rows skipped (empty, or only one token)"),
        "expected empty/one-token skip note:\n{empty_stderr}"
    );
    assert!(
        !empty_stderr.contains("prompt did not fit --seq-len"),
        "empty/one-token row must not be reported as overlong prompt:\n{empty_stderr}"
    );
    assert!(
        !empty_stderr.contains("every row is trained on"),
        "{empty_stderr}"
    );
    let empty_card =
        std::fs::read_to_string(hub.path("run-empty/merged/README.md")).expect("empty card");
    assert_eq!(
        card_row(&empty_card, "Skipped rows"),
        "2 rows (empty, or only one token)"
    );
    assert_eq!(card_row(&empty_card, "Training examples"), "4");

    // 4. finetune --task pretrain must not suggest --hold-out.
    let corpus = (0..12)
        .map(|_| "w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 w18 w19 w20\n")
        .collect::<String>();
    std::fs::write(hub.path("corpus.txt"), corpus).expect("write corpus.txt");
    let (_, pre_stderr) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        &repo,
        "--task",
        "pretrain",
        "--data",
        "corpus.txt",
        "--out",
        "run-pretrain",
        "--seq-len",
        "16",
        "--max-steps",
        "1",
        "--no-merge",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert!(pre_stderr.contains("--eval-data FILE"), "{pre_stderr}");
    assert!(
        !pre_stderr.contains("--hold-out"),
        "--task pretrain must not recommend --hold-out:\n{pre_stderr}"
    );
}

/// A local sharded model whose shard filenames contain spaces and `+` (and
/// whose config carries `"quantization_config": null`) loads, trains, and
/// merges in `finetune`, matching `train`.
#[test]
#[ignore = "needs a GPU"]
fn local_sharded_model_with_spaces_plus_and_null_quant_config_trains_and_merges() {
    let hub = Hub::new("finetune-local-shards");
    let local = hub.path("local-model");
    std::fs::create_dir_all(&local).expect("create local model");
    for name in ["config.json", "tokenizer.json", "model.safetensors"] {
        std::fs::copy(hub.path("repo").join(name), local.join(name)).expect("copy model file");
    }
    // Add `"quantization_config": null` to verify null quantization config merges.
    let cfg_path = local.join("config.json");
    let mut cfg: Value =
        serde_json::from_slice(&std::fs::read(&cfg_path).expect("read config")).expect("parse");
    cfg["quantization_config"] = Value::Null;
    std::fs::write(&cfg_path, cfg.to_string()).expect("write config");

    // Split into two shards whose filenames contain a space and a `+`.
    shard_with(
        &local,
        &["model shard 1.safetensors", "model+shard2.safetensors"],
    );

    let (json, _) = json_of(&mut hub.command(&[
        "finetune",
        "--model",
        local.to_str().expect("utf-8 local path"),
        "--data",
        "rows.jsonl",
        "--out",
        "run-shards",
        "--seq-len",
        "32",
        "--lora-rank",
        "4",
        "--max-steps",
        "2",
        "--memory-mib",
        "100000",
        "--json",
    ]));
    assert_eq!(json["merged"], json!("run-shards/merged"), "{json}");
    assert!(hub.path("run-shards/merged/model.safetensors").is_file());
    assert!(hub.path("run-shards/merged/README.md").is_file());
}
