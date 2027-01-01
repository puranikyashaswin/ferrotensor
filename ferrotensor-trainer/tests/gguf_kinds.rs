//! What a GGUF export relies on, on the tiny checkpoints of every kind
//! (`tests/fixtures/gguf`, written by `scripts/gen_gguf_fixtures.py`): an
//! adapter folded into the weights is the adapter on the model, also where the
//! checkpoint keeps several projections in one tensor, and a sliding window
//! hides nothing up to its own length.

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::checkpoint::{apply_checkpoint, LoraCheckpoint, LoraMetadata};
use ferrotensor_trainer::merge::merge_adapter;
use std::path::{Path, PathBuf};

fn fixture(kind: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/gguf")
        .join(kind)
}

/// The model of `weights_dir` with the config in `config`, in f32.
fn build(gpu: &Gpu, weights_dir: &Path, config: &Path, lora: Option<LoRaConfig>) -> Lfm2Model {
    let config = ModelLoader::load_config(config).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(weights_dir).expect("weights");
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config);
    match lora {
        Some(lora) => builder.with_lora(lora),
        None => builder,
    }
    .build()
    .expect("build")
}

/// The logits after the last of `len` fixed tokens.
fn last_logits(gpu: &Gpu, model: &Lfm2Model, len: usize) -> Vec<f32> {
    let ids: Vec<u32> = (0..len).map(|i| (i * 37 % 290) as u32 + 3).collect();
    let logits = model.forward(&gpu.engine, &ids, 0, None, None);
    let all = host(gpu, &logits);
    all[all.len() - all.len() / len..].to_vec()
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut max = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite logit at index {i}: {x} vs {y}"
        );
        let d = (x - y).abs();
        assert!(
            d.is_finite(),
            "non-finite logit diff at index {i}: {x} - {y}"
        );
        if d > max {
            max = d;
        }
    }
    max
}

#[test]
#[ignore = "needs a GPU"]
fn a_merged_adapter_is_the_adapter_on_the_model_for_every_kind() {
    let gpu = gpu();
    for kind in ["llama", "qwen2", "qwen3", "mistral", "phi3", "gpt2"] {
        let dir = fixture(kind);
        let config = dir.join("config.json");
        let targets: &[&str] = match kind {
            "gpt2" => &["c_attn", "c_proj", "c_fc"],
            _ => &[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        };
        let targets: Vec<String> = targets.iter().map(|t| t.to_string()).collect();
        let lora = LoRaConfig {
            rank: 2,
            alpha: 3.0,
            target_modules: targets.clone(),
        };
        let model = build(&gpu, &dir, &config, Some(lora));
        let named = model.named_lora_params();
        // Two factors for each of the projections of two layers.
        let projections = if kind == "gpt2" { 6 } else { 7 };
        assert_eq!(named.len(), 2 * 2 * projections, "{kind}");
        let mut names: Vec<&String> = named.keys().collect();
        names.sort();
        let tensors = names
            .iter()
            .enumerate()
            .map(|(seed, name)| {
                let shape = named[*name].data.shape.clone();
                let values = pseudo_random(shape.iter().product(), seed as u64 + 1, 0.5);
                (name.to_string(), (shape, values))
            })
            .collect();
        let adapter = LoraCheckpoint {
            tensors,
            metadata: Some(LoraMetadata {
                rank: 2,
                alpha: 3.0,
                target_modules: targets,
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };
        apply_checkpoint(&gpu.ctx, &adapter, &named).expect("apply");
        let adapted = last_logits(&gpu, &model, 12);

        let merged = TempDir::new("merged-kind");
        let out = merged.path().join("model");
        merge_adapter(&dir, &adapter, &out).expect("merge");
        let model = build(&gpu, &out, &out.join("config.json"), None);
        let difference = largest_difference(&adapted, &last_logits(&gpu, &model, 12));
        let base = build(&gpu, &dir, &config, None);
        let effect = largest_difference(&adapted, &last_logits(&gpu, &base, 12));
        println!("{kind}: adapter changes the logits by {effect:.3e}, merging by {difference:.3e}");
        assert!(effect > 0.1, "{kind}: the adapter does nothing");
        // The merged weights keep the type of the base: bf16 and f16 round.
        let rounding = match kind {
            "llama" => 5e-2,
            "qwen3" => 1e-2,
            _ => 1e-4,
        };
        assert!(difference < rounding, "{kind}: {difference}");
    }
}

/// `transformers` counts a token into its own window (`kv_idx > q_idx -
/// sliding_window` in `masking_utils.py`): with a window of 16 its last logits
/// are those of full attention at a total length of 15 and 16, not at 17.
#[test]
#[ignore = "needs a GPU"]
fn a_window_hides_nothing_up_to_its_own_length() {
    const WINDOW: usize = 16;
    let gpu = gpu();
    for kind in ["mistral", "phi3", "qwen2"] {
        let dir = fixture(kind);
        let text = std::fs::read_to_string(dir.join("config.json")).expect("config");
        let mut config: serde_json::Value = serde_json::from_str(&text).expect("JSON");
        config["sliding_window"] = WINDOW.into();
        config["use_sliding_window"] = (kind == "qwen2").into();
        config["max_window_layers"] = 0.into();
        if let Some(object) = config.as_object_mut() {
            object.remove("layer_types");
        }
        let changed = TempDir::new("window");
        let path = changed.path().join("config.json");
        std::fs::write(&path, config.to_string()).expect("write config");
        let windowed = build(&gpu, &dir, &path, None);
        let full = build(&gpu, &dir, &dir.join("config.json"), None);
        for (len, hidden) in [(WINDOW - 1, false), (WINDOW, false), (WINDOW + 1, true)] {
            let difference = largest_difference(
                &last_logits(&gpu, &windowed, len),
                &last_logits(&gpu, &full, len),
            );
            println!("{kind}: window {WINDOW}, total length {len}: {difference:.3e}");
            if hidden {
                assert!(difference > 1e-2, "{kind} at {len}: {difference}");
            } else {
                assert!(difference < 1e-5, "{kind} at {len}: {difference}");
            }
        }
    }
}
