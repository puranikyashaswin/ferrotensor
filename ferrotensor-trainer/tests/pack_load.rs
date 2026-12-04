//! A model loaded from a FerroPack file (`ferrotensor pack`) is the model
//! loaded from its directory: the same bytes in every GPU weight buffer and
//! the same logits. A frozen f16 linear takes the tail's `f16_kn` copy
//! as it is, so its buffer must equal the one the directory path builds by
//! rounding and transposing the f32 weight.
//!
//! Needs a GPU: runs only with `FERROTENSOR_RUN_GPU_TESTS=1` (use
//! `--test-threads=1`; creating several wgpu devices at once can fail).

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::pack::PackFile;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::gguf::pack;
use std::collections::HashMap;

fn enabled() -> bool {
    let on = std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() == Ok("1");
    if !on {
        eprintln!("skipping the pack load test; set FERROTENSOR_RUN_GPU_TESTS=1 to enable");
    }
    on
}

/// The tiny model of `write_tiny_llama` with what `pack` needs besides: a
/// byte-level BPE tokenizer of one token per id, and a context length.
fn write_packable(dir: &std::path::Path) {
    write_tiny_llama(dir);
    let config_path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config_path).expect("read config"))
            .expect("parse config");
    config["max_position_embeddings"] = 64.into();
    std::fs::write(&config_path, config.to_string()).expect("write config");
    let vocab: serde_json::Map<String, serde_json::Value> = (0..VOCAB)
        .map(|id| (format!("t{id}"), serde_json::json!(id)))
        .collect();
    let tokenizer = serde_json::json!({
        "added_tokens": [],
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": true },
        "model": { "type": "BPE", "vocab": vocab, "merges": [] }
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).expect("write tokenizer");
}

/// Frozen f16 weights with the default adapters, built from `weights`.
fn build(gpu: &Gpu, config_dir: &std::path::Path, weights: &WeightsContext) -> Lfm2Model {
    let config = ModelLoader::load_config(config_dir.join("config.json")).expect("config");
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), weights, config)
        .with_lora(lora_config())
        .with_f16_weights(true)
        .build()
        .expect("build")
}

fn widened(gpu: &Gpu, model: &Lfm2Model) -> HashMap<String, Vec<u32>> {
    model
        .named_params()
        .into_iter()
        // The adapters start from random draws; only the base is compared.
        .filter(|(name, _)| !name.contains("lora_"))
        .map(|(name, t)| {
            let values = pollster::block_on(t.data.to_vec_widened(&gpu.ctx)).expect("readback");
            (name, values.iter().map(|v| v.to_bits()).collect())
        })
        .collect()
}

#[test]
fn a_pack_builds_the_same_weight_buffers_and_logits_as_its_directory() {
    if !enabled() {
        return;
    }
    let dir = TempDir::new("pack-load-parity");
    write_packable(dir.path());
    let file = dir.path().join("tiny.ft.gguf");
    pack(dir.path(), "tiny", None, &file).expect("pack");

    let gpu = gpu();
    let mut from_dir = WeightsContext::new();
    from_dir.load_model_dir(dir.path()).expect("directory");
    let model_dir = build(&gpu, dir.path(), &from_dir);

    let pack_file = PackFile::open(&file).expect("open pack");
    let mut from_pack = WeightsContext::new();
    from_pack.load_pack(pack_file);
    let model_pack = build(&gpu, dir.path(), &from_pack);

    // Every tensor of the file was read by the build.
    let mut names: Vec<String> = from_pack.tensor_names().map(str::to_string).collect();
    names.sort_unstable();
    assert_eq!(from_pack.tensors_read(), names);
    assert_eq!(names.len(), 2 + 9 * LAYERS);

    let want = widened(&gpu, &model_dir);
    let got = widened(&gpu, &model_pack);
    // The embedding, the final norm, the tied head (one buffer with the
    // embedding) and 9 tensors per layer.
    assert_eq!(want.len(), 3 + 9 * LAYERS);
    let mut keys: Vec<&String> = want.keys().collect();
    keys.sort_unstable();
    for name in keys {
        assert_eq!(got.get(name), Some(&want[name]), "weight buffer of {name}");
    }
    assert_eq!(got.len(), want.len());

    let ids = &pattern_sequence()[..9];
    let logits_dir = host(&gpu, &model_dir.forward(&gpu.engine, ids, 0, None, None));
    let logits_pack = host(&gpu, &model_pack.forward(&gpu.engine, ids, 0, None, None));
    assert_eq!(logits_dir.len(), 9 * VOCAB);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&logits_pack), bits(&logits_dir));
    assert!(logits_dir.iter().any(|v| *v != 0.0));
}
