//! `ferrotensor plan` for fine-tuning prints what the build before
//! `--task pretrain` printed, apart from the lines that name the GPU, which
//! differ from machine to machine, and what the head memory bound changed
//! since: the logits term of the estimates, the choices that follow from it
//! and the note that describes it.

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use serde_json::Value;
use std::path::Path;
use std::process::Command;

const GOLDEN: &str = include_str!("golden/plan-before-pretrain.json");

/// The `config.json` of the model that the golden calls plan for: the shape of
/// SmolLM2-135M.
const CONFIG: &str = r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":576,"intermediate_size":1536,"num_hidden_layers":30,"num_attention_heads":9,"num_key_value_heads":3,"vocab_size":49152,"max_position_embeddings":8192,"hidden_act":"silu","tie_word_embeddings":true}"#;

fn run(args: &[String]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(args)
        .output()
        .expect("run the ferrotensor binary");
    (
        out.status.code().expect("exit code"),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

fn model_path(dir: &Path) -> &str {
    dir.to_str().expect("utf-8 path")
}

#[test]
fn every_plan_call_that_worked_before_the_pretrain_task_gives_the_same_output() {
    let dir = common::TempDir::new("plan-unchanged");
    let model = dir.path().join("m");
    std::fs::create_dir_all(&model).expect("create model dir");
    std::fs::write(model.join("config.json"), CONFIG).expect("write config");
    let model = model_path(&model).to_string();

    let golden: Value = serde_json::from_str(GOLDEN).expect("golden file");
    let calls = golden.as_object().expect("an object of calls");
    assert_eq!(calls.len(), 9);
    for (name, call) in calls {
        let args: Vec<String> = call["args"]
            .as_array()
            .expect("args")
            .iter()
            .map(|a| a.as_str().expect("text").replace("MODEL", &model))
            .collect();
        let (code, stdout) = run(&args);
        assert_eq!(
            i64::from(code),
            call["exit"].as_i64().expect("exit"),
            "{name}"
        );
        let stdout = stdout.replace(&model, "MODEL");
        if args.iter().any(|a| a == "--json") {
            let mut got: Value = serde_json::from_str(&stdout).expect("one JSON object");
            let fields = got.as_object_mut().expect("an object");
            for key in ["adapter", "backend", "device_type"] {
                fields.remove(key);
            }
            assert_eq!(got, call["stdout"], "{name}");
        } else {
            // The first line names the GPU.
            let rest = stdout.split_once('\n').expect("a line per field").1;
            assert_eq!(rest, call["stdout"].as_str().expect("text"), "{name}");
        }
    }
}

#[test]
fn the_sft_task_named_in_full_gives_the_same_output_as_none() {
    let plain = run(&[
        "plan".into(),
        "--memory-mib".into(),
        "8000".into(),
        "--json".into(),
    ]);
    let named = run(&[
        "plan".into(),
        "--task".into(),
        "sft".into(),
        "--memory-mib".into(),
        "8000".into(),
        "--json".into(),
    ]);
    assert_eq!(plain, named);
}
