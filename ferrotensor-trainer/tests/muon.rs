//! Muon on tiny Llama-style and Qwen3-style models: which parameters of a
//! small transformer it takes, with a tied and an untied head, and how much
//! optimizer state a training step keeps next to AdamW's when every base
//! weight trains.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test muon -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::{is_muon_param, AdamW, Muon, Optimizer, Tensor};
use ferrotensor_backend::MemoryCategory;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::ClassifierHead;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::Trainer;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// The model in `dir` with every base weight trainable, in f32, built the way
/// `train --train-modules full` builds it: the embedding stays frozen until
/// the selection names it.
fn trainable(gpu: &Gpu, dir: &Path) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_trainable_base(true)
        .with_f16_weights(false)
        .build()
        .expect("build")
        .with_trainable_base_weights(|_| true)
        .expect("train every base weight")
}

/// `model.layers.N.<name>.weight` for every block and every name.
fn per_block(names: &[&str]) -> BTreeSet<String> {
    (0..LAYERS)
        .flat_map(|layer| {
            names
                .iter()
                .map(move |name| format!("model.layers.{layer}.{name}.weight"))
        })
        .collect()
}

/// The hidden projections of a block: the matrices Muon takes.
fn projections() -> BTreeSet<String> {
    per_block(&[
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ])
}

/// What stays with AdamW: the embedding, the output head, the final norm and
/// the norms of each block, `block_norms` among them.
fn kept_on_adamw(block_norms: &[&str]) -> BTreeSet<String> {
    let mut names = per_block(block_norms);
    names.extend(
        [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]
        .map(String::from),
    );
    names
}

/// Checks the split of the model in `dir` between Muon and AdamW.
fn assert_routing(gpu: &Gpu, dir: &Path, adamw: &BTreeSet<String>) {
    let model = trainable(gpu, dir);
    let named: HashMap<String, Tensor> = model.named_params();
    let (muon, rest): (BTreeSet<String>, BTreeSet<String>) = named
        .keys()
        .cloned()
        .partition(|name| is_muon_param(name, &named[name].data.shape));
    assert_eq!(muon, projections(), "Muon");
    assert_eq!(&rest, adamw, "AdamW");
    // The optimizer takes the same tensors.
    let optimizer = Muon::new(gpu.engine.clone(), 1e-3, &named);
    assert_eq!(optimizer.matrix_count(), muon.len());
}

#[test]
#[ignore = "needs a GPU"]
fn routing_of_a_small_transformer_with_a_tied_and_an_untied_head() {
    let gpu = gpu();
    let norms = ["input_layernorm", "post_attention_layernorm"];

    // Tied embeddings in the checkpoint: a model that trains its base weights
    // has a head of its own, which stays with AdamW like the embedding.
    let tied = TempDir::new("muon-routing-tied");
    write_tiny_llama(tied.path());
    assert_routing(&gpu, tied.path(), &kept_on_adamw(&norms));

    // An untied head, and the q and k norms of Qwen3.
    let untied = TempDir::new("muon-routing-untied");
    write_tiny_qwen3(untied.path());
    let qwen_norms = [
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ];
    assert_routing(&gpu, untied.path(), &kept_on_adamw(&qwen_norms));
}

/// The heads of a [`ClassifierHead`] are `[hidden, classes]` matrices, and
/// their names say they are output heads further up than the last module.
#[test]
#[ignore = "needs a GPU"]
fn every_tensor_of_a_classifier_head_stays_with_adamw() {
    let gpu = gpu();
    let head = ClassifierHead::new_seeded(gpu.ctx.clone(), 64, 4, &[1, 5], 7);
    let named = head.named_params();
    assert_eq!(named.len(), 4, "a norm and a head for each of two taps");
    for (name, tensor) in &named {
        assert!(!is_muon_param(name, &tensor.data.shape), "{name}");
    }
    assert_eq!(
        Muon::new(gpu.engine.clone(), 1e-3, &named).matrix_count(),
        0
    );
}

/// Bytes of optimizer state that one training step leaves, with every base
/// weight training, and the number of elements of the matrices and of the
/// rest.
fn state_after_a_step(gpu: &Gpu, dir: &Path, muon: bool) -> (u64, u64, u64) {
    let model = trainable(gpu, dir);
    let named = model.named_params();
    let mut names: Vec<&String> = named.keys().collect();
    names.sort();
    let params: Vec<Tensor> = names.iter().map(|&n| named[n].clone()).collect();
    let (mut matrices, mut rest) = (0, 0);
    for (name, tensor) in &named {
        let elements = tensor.data.shape.iter().product::<usize>() as u64;
        if is_muon_param(name, &tensor.data.shape) {
            matrices += elements;
        } else {
            rest += elements;
        }
    }
    let optimizer: Box<dyn Optimizer> = if muon {
        Box::new(Muon::new(gpu.engine.clone(), 1e-3, &named))
    } else {
        Box::new(AdamW::new(gpu.engine.clone(), 1e-3))
    };
    let mut trainer = Trainer::new(model, optimizer, gpu.ctx.clone(), gpu.engine.clone());
    let state_bytes = || {
        gpu.ctx
            .memory()
            .current()
            .category(MemoryCategory::OptimizerState)
            .logical_bytes
    };
    let before = state_bytes();
    let seq = pattern_sequence();
    let stats = trainer
        .train_step(&seq[..seq.len() - 1], &seq[1..], &params)
        .expect("step");
    assert!(stats.optimizer_step && stats.loss.is_finite());
    (state_bytes() - before, matrices, rest)
}

/// AdamW keeps two moments per element; Muon keeps one momentum buffer per
/// matrix and two moments for the rest.
#[test]
#[ignore = "needs a GPU"]
fn muon_keeps_at_least_a_fifth_less_optimizer_state_than_adamw() {
    let dir = TempDir::new("muon-state");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let (adamw, matrices, rest) = state_after_a_step(&gpu, dir.path(), false);
    let (muon, _, _) = state_after_a_step(&gpu, dir.path(), true);
    eprintln!(
        "optimizer state after a step: AdamW {adamw} bytes, Muon {muon} bytes \
         ({matrices} elements in matrices, {rest} others)"
    );
    // AdamW steps from one packed buffer here, which may be padded.
    assert!(adamw >= 8 * (matrices + rest), "AdamW keeps {adamw} bytes");
    assert_eq!(muon, 4 * matrices + 8 * rest);
    assert!(muon * 5 <= adamw * 4, "Muon {muon}, AdamW {adamw}");
}
