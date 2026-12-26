//! `--precision q8-train` on a whole tiny Llama: every projection and the
//! head are read as int8 copies, and the gradients are those an f32 model
//! that holds the copies' values gets.
//!
//! These need a GPU, so they are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test q8_train -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_autograd::{Int8Weights, Tensor};
use ferrotensor_backend::{q8::packed_words, Q8Train};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::{masked_cross_entropy, Trainer};
use std::path::Path;

/// Every weight trainable in f32, as `pretrain` builds its model.
fn build(gpu: &Gpu, dir: &Path) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_trainable_base(true)
        .with_f16_weights(false)
        .build()
        .expect("build")
}

/// The tensors that train, sorted by name.
fn trainable(model: &Lfm2Model) -> Vec<(String, Tensor)> {
    let mut named: Vec<(String, Tensor)> = model
        .named_params()
        .into_iter()
        .filter(|(_, t)| t.requires_grad)
        .collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    named
}

/// The tiny model with a head of its own, so the embedding table is only
/// looked up.
fn write_untied(dir: &Path) {
    write_tiny_llama(dir);
    let path = dir.join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("config")).expect("json");
    config["tie_word_embeddings"] = false.into();
    std::fs::write(&path, config.to_string()).expect("write config");

    let path = dir.join("model.safetensors");
    let bytes = std::fs::read(&path).expect("weights");
    let file = safetensors::SafeTensors::deserialize(&bytes).expect("parse");
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = file
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            let (words, _) = view.data().as_chunks::<4>();
            let values = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
            (name, view.shape().to_vec(), values)
        })
        .collect();
    tensors.push((
        "lm_head.weight".into(),
        vec![VOCAB, HIDDEN],
        pseudo_random(VOCAB * HIDDEN, 99, 0.2),
    ));
    write_f32_safetensors(&path, tensors);
}

struct Pass {
    loss: f32,
    grads: Vec<Vec<f32>>,
}

/// One forward and backward over `ids`, with the gradient of every trainable
/// tensor in name order.
fn pass(gpu: &Gpu, model: &Lfm2Model, ids: &[u32], targets: &[u32]) -> Pass {
    let mask = vec![1u8; ids.len()];
    let logits = model.forward(&gpu.engine, ids, 0, None, None);
    let loss = masked_cross_entropy(&logits, targets, &mask, &gpu.engine).expect("loss");
    loss.tensor.backward(&gpu.engine);
    let grads = trainable(model)
        .iter()
        .map(|(name, t)| {
            let grad = t.grad.borrow();
            let grad = grad.as_ref().unwrap_or_else(|| panic!("{name}: no grad"));
            pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback")
        })
        .collect();
    Pass {
        loss: loss.value,
        grads,
    }
}

/// The largest gap between `a` and `b`, as a fraction of the largest value
/// of `b`.
fn gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = a
        .iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
    worst / largest.max(f32::MIN_POSITIVE)
}

/// The loss and the gradient of every tensor of a model that reads int8
/// copies equal those of an f32 model that holds the copies' values: the
/// forward and the input gradients read the copies, and the weight gradients
/// go straight through.
#[test]
#[ignore = "needs a GPU"]
fn int8_gradients_are_those_of_the_f32_model_at_the_copies_values() {
    let dir = TempDir::new("q8-train-grads");
    write_untied(dir.path());
    let gpu = gpu();
    let quantized = build(&gpu, dir.path());
    let reference = build(&gpu, dir.path());
    let plain = build(&gpu, dir.path());
    let seq = pattern_sequence();
    let (ids, targets) = (&seq[..seq.len() - 1], &seq[1..]);

    let named = trainable(&quantized);
    let params: Vec<Tensor> = named.iter().map(|(_, t)| t.clone()).collect();
    let int8 = Int8Weights::new(&gpu.ctx, &gpu.engine, 7).expect("kernels");
    let got = {
        let _scope = int8
            .enter(&gpu.ctx, &gpu.engine, &params, 0)
            .expect("enter");
        pass(&gpu, &quantized, ids, targets)
    };
    assert_eq!(int8.take_error(), None);
    // q, k, v, o, gate, up and down in every layer, and the head.
    assert_eq!(int8.report().tensors, LAYERS * 7 + 1);

    let kernels = Q8Train::new(&gpu.ctx, &gpu.engine).expect("kernels");
    let mut replaced = 0;
    for ((name, weight), (other, target)) in named.iter().zip(&trainable(&reference)) {
        assert_eq!(name, other);
        if let Some((codes, order)) = int8.copy_of(weight) {
            kernels
                .dequantize(&gpu.ctx, &gpu.engine, &codes, &target.data, order)
                .expect("dequantize");
            replaced += 1;
        }
    }
    assert_eq!(replaced, LAYERS * 7 + 1);
    let want = pass(&gpu, &reference, ids, targets);
    let f32_weights = pass(&gpu, &plain, ids, targets);

    // Cooperative matmul (Vulkan NVIDIA) stages the f32 products in f16.
    let tolerance = if gpu.engine.coop_matmul_active() {
        5e-3
    } else {
        1e-4
    };
    assert!(
        (got.loss - want.loss).abs() <= tolerance * want.loss,
        "loss {} against {}",
        got.loss,
        want.loss
    );
    let (mut worst, mut moved) = (0.0f32, 0.0f32);
    for (((name, _), a), (b, c)) in named
        .iter()
        .zip(&got.grads)
        .zip(want.grads.iter().zip(&f32_weights.grads))
    {
        let off = gap(a, b);
        assert!(off <= tolerance, "{name}: gradient off by {off:e}");
        worst = worst.max(off);
        moved = moved.max(gap(a, c));
    }
    eprintln!(
        "int8 against f32 at the copies' values: largest gradient gap {worst:e}; \
         against the f32 weights: {moved:e}"
    );
    // The control: the f32 weights give other gradients by far more.
    assert!(
        moved > 1e-3,
        "the copies were not read (largest gap {moved:e})"
    );

    // Gradient checkpointing runs the blocks again during backward, and the
    // replay reads the copies too.
    let checkpointed = build(&gpu, dir.path()).with_block_checkpointing(true);
    let params: Vec<Tensor> = trainable(&checkpointed)
        .into_iter()
        .map(|(_, t)| t)
        .collect();
    let replayed = {
        let _scope = int8
            .enter(&gpu.ctx, &gpu.engine, &params, 0)
            .expect("enter");
        pass(&gpu, &checkpointed, ids, targets)
    };
    assert_eq!(int8.take_error(), None);
    for ((name, _), (a, b)) in named.iter().zip(replayed.grads.iter().zip(&got.grads)) {
        let off = gap(a, b);
        assert!(
            off <= tolerance,
            "{name}: checkpointed gradient off by {off:e}"
        );
    }
}

fn losses(trainer: &mut Trainer, params: &[Tensor], steps: usize) -> Vec<f32> {
    let seq = pattern_sequence();
    (0..steps)
        .map(|_| {
            let stats = trainer
                .train_step(&seq[..seq.len() - 1], &seq[1..], params)
                .expect("step");
            assert!(stats.loss.is_finite(), "loss {}", stats.loss);
            stats.loss
        })
        .collect()
}

/// Through the trainer, with a tied head: every matrix is read as int8, the
/// copies take a little over a quarter of their f32 masters, the model
/// learns, and preference training is refused.
#[test]
#[ignore = "needs a GPU"]
fn the_trainer_reads_every_matrix_as_int8_and_learns() {
    let dir = TempDir::new("q8-train-trainer");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build(&gpu, dir.path());
    let params: Vec<Tensor> = trainable(&model).into_iter().map(|(_, t)| t).collect();
    let mut trainer = trainer(&gpu, model, 3e-3);
    assert!(trainer.int8_report().is_none());
    trainer.enable_int8_weights(7).expect("enable");
    let history = losses(&mut trainer, &params, 60);

    // `[inputs, outputs]` of q, k, v, o, gate, up and down, and of the head,
    // which reads the tied table as `[hidden, vocabulary]`.
    let kv = HIDDEN / HEADS * KV_HEADS;
    let layer = [
        (HIDDEN, HIDDEN),
        (HIDDEN, kv),
        (HIDDEN, kv),
        (HIDDEN, HIDDEN),
        (HIDDEN, FFN),
        (HIDDEN, FFN),
        (FFN, HIDDEN),
    ];
    let matrices: Vec<(usize, usize)> = (0..LAYERS)
        .flat_map(|_| layer)
        .chain([(HIDDEN, VOCAB)])
        .collect();
    let copy_bytes: u64 = matrices
        .iter()
        .map(|&(k, n)| packed_words(k, n) as u64 * 4)
        .sum();
    let master_bytes: u64 = matrices.iter().map(|&(k, n)| (k * n) as u64 * 4).sum();
    let report = trainer.int8_report().expect("on");
    assert_eq!(report.tensors, matrices.len());
    assert_eq!(
        (report.copy_bytes, report.master_bytes),
        (copy_bytes, master_bytes)
    );
    // One byte a weight and an f16 scale per 32: an f16 copy takes half of
    // the masters, this less than a third.
    assert!(
        copy_bytes * 3 < master_bytes,
        "{copy_bytes} of {master_bytes}"
    );

    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    let (first, last) = (mean(&history[..5]), mean(&history[history.len() - 5..]));
    eprintln!(
        "copies {copy_bytes} B, masters {master_bytes} B; loss {first:.4} to {last:.4} in 60 steps"
    );
    assert!(last < 0.5 * first, "loss {first} to {last}");

    let refused = trainer.train_dpo(&[], 0.1, &params);
    assert!(
        refused.is_err_and(|e| e.to_string().contains("preference")),
        "q8-train must refuse preference pairs"
    );
}
