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

/// `write_packable` as a Qwen3 checkpoint: the same weights, and a norm per
/// head for the queries and the keys.
fn write_packable_qwen3(dir: &std::path::Path) {
    write_packable(dir);
    let config_path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&config_path).expect("read config"))
            .expect("parse config");
    config["model_type"] = "qwen3".into();
    std::fs::write(&config_path, config.to_string()).expect("write config");

    let weights_path = dir.join("model.safetensors");
    let file = std::fs::read(&weights_path).expect("read weights");
    let tensors = safetensors::SafeTensors::deserialize(&file).expect("parse weights");
    let norm: Vec<u8> = pseudo_random(HIDDEN / HEADS, 99, 1.0)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut views = tensors.tensors();
    for layer in 0..LAYERS {
        for name in ["q_norm", "k_norm"] {
            let view = safetensors::tensor::TensorView::new(
                safetensors::Dtype::F32,
                vec![HIDDEN / HEADS],
                &norm,
            )
            .expect("view");
            views.push((
                format!("model.layers.{layer}.self_attn.{name}.weight"),
                view,
            ));
        }
    }
    let out = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(&weights_path, out).expect("write weights");
}

#[test]
fn a_pack_builds_the_same_weight_buffers_and_logits_as_its_directory() {
    if !enabled() {
        return;
    }
    let dir = TempDir::new("pack-load-parity");
    write_packable(dir.path());
    assert_pack_matches_directory(dir.path(), 9);
}

#[test]
fn a_qwen3_pack_builds_the_head_norms_of_its_directory() {
    if !enabled() {
        return;
    }
    let dir = TempDir::new("pack-load-qwen3");
    write_packable_qwen3(dir.path());
    // The 9 tensors of a Llama layer and its two head norms.
    assert_pack_matches_directory(dir.path(), 11);
}

/// The GGUF part ends at the window, which only llama.cpp needs: Ferrotensor
/// reads the window and the positions from `config.json` in the tail.
#[test]
fn a_mistral_pack_keeps_the_sliding_window_of_its_directory() {
    if !enabled() {
        return;
    }
    let dir = TempDir::new("pack-load-mistral");
    write_packable(dir.path());
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read config")).expect("parse config");
    config["model_type"] = "mistral".into();
    // Below the 9 tokens of the comparison, so it hides some.
    config["sliding_window"] = 4.into();
    std::fs::write(&path, config.to_string()).expect("write config");
    assert_pack_matches_directory(dir.path(), 9);
}

/// Packs the model in `dir`, which has `per_layer` tensors in each layer, and
/// compares the model built from the pack with the one built from `dir`.
fn assert_pack_matches_directory(dir: &std::path::Path, per_layer: usize) {
    let file = dir.join("tiny.ft.gguf");
    pack(dir, "tiny", None, &file).expect("pack");

    let gpu = gpu();
    let mut from_dir = WeightsContext::new();
    from_dir.load_model_dir(dir).expect("directory");
    let model_dir = build(&gpu, dir, &from_dir);

    let pack_file = PackFile::open(&file).expect("open pack");
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    pack_file
        .check_config(&config)
        .expect("the pack fits its config");
    let mut from_pack = WeightsContext::new();
    from_pack.load_pack(pack_file);
    let model_pack = build(&gpu, dir, &from_pack);

    // Every tensor of the file was read by the build.
    let mut names: Vec<String> = from_pack.tensor_names().map(str::to_string).collect();
    names.sort_unstable();
    assert_eq!(from_pack.tensors_read(), names);
    assert_eq!(names.len(), 2 + per_layer * LAYERS);

    let want = widened(&gpu, &model_dir);
    let got = widened(&gpu, &model_pack);
    // The embedding, the final norm, the tied head (one buffer with the
    // embedding) and `per_layer` tensors per layer.
    assert_eq!(want.len(), 3 + per_layer * LAYERS);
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
