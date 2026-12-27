//! The tied `lm_head` of a frozen f16 model reads the f16 embedding table it
//! already has, as `a @ table^T`, instead of keeping a second copy of the
//! table transposed. The tests check that the two share one buffer, that the
//! logits, the loss and the adapter gradients are those of the copy (the
//! head after `untie_head`), and that every head which trains, is quantized
//! or carries an adapter still gets a copy of its own.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test tied_head -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_backend::memory::wgpu_buffer_size;
use ferrotensor_backend::{DType, UnifiedTensor};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig, Q4Selection};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use std::path::Path;
use std::sync::Arc;

/// The tiny tied model with the settings `configure` picks.
fn build(
    gpu: &Gpu,
    dir: &Path,
    configure: impl FnOnce(Lfm2ModelBuilder<'_>) -> Lfm2ModelBuilder<'_>,
) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    configure(Lfm2ModelBuilder::new(
        gpu.ctx.clone(),
        gpu.engine.clone(),
        &weights,
        config,
    ))
    .build()
    .expect("build")
}

/// Frozen f16 weights and q/k/v/o adapters: the LoRA fine-tune default.
fn frozen_f16(gpu: &Gpu, dir: &Path) -> Lfm2Model {
    build(gpu, dir, |b| {
        b.with_lora(lora_config()).with_f16_weights(true)
    })
}

fn widened(gpu: &Gpu, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec_widened(&gpu.ctx)).expect("GPU readback")
}

fn max_abs(values: &[f32]) -> f32 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Largest difference of `got` and `want` as a share of the largest `want`.
fn relative_gap(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let gap = got
        .iter()
        .zip(want)
        .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
    gap / max_abs(want).max(f32::MIN_POSITIVE)
}

/// Nonzero adapter B matrices, so that the adapters change the logits and
/// the gradients reach every adapter tensor.
fn set_lora_b(gpu: &Gpu, model: &Lfm2Model) {
    let (names, params) = sorted_lora_params(model);
    for (i, (name, t)) in names.iter().zip(&params).enumerate() {
        if !name.ends_with("lora_B.weight") {
            continue;
        }
        let numel = t.data.shape.iter().product();
        let bytes: Vec<u8> = pseudo_random(numel, 1000 + i as u64, 0.1)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        t.data.write_data(&gpu.ctx, &bytes);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_frozen_f16_tied_head_shares_the_table_and_the_copy_costs_its_bytes() {
    let dir = TempDir::new("tied-share");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let mut model = frozen_f16(&gpu, dir.path());

    assert!(model.lm_head.transposed);
    assert!(
        Arc::ptr_eq(&model.lm_head.weight.data, &model.embed_tokens.data),
        "the head must read the embedding table's buffer"
    );
    assert_eq!(model.lm_head.weight.data.dtype, DType::FP16);
    assert!(!model.lm_head.weight.requires_grad);
    assert_eq!(
        (model.lm_head.in_features(), model.lm_head.out_features()),
        (HIDDEN, VOCAB)
    );
    assert_eq!(model.lm_head.weight.data.shape, vec![VOCAB, HIDDEN]);

    // Untying makes the copy the builder used to make, and only that.
    let table_bytes = wgpu_buffer_size((VOCAB * HIDDEN * 2).next_multiple_of(4) as u64);
    let held = |gpu: &Gpu| gpu.ctx.memory().live_bytes() - gpu.ctx.memory().pool_slack_bytes();
    let tied_bytes = held(&gpu);
    model.untie_head().expect("untie");
    assert!(!model.lm_head.transposed);
    assert!(!Arc::ptr_eq(
        &model.lm_head.weight.data,
        &model.embed_tokens.data
    ));
    assert_eq!(model.lm_head.weight.data.shape, vec![HIDDEN, VOCAB]);
    assert_eq!(held(&gpu) - tied_bytes, table_bytes, "bytes of the copy");
    // Untying twice changes nothing.
    model.untie_head().expect("untie again");
    assert_eq!(held(&gpu) - tied_bytes, table_bytes);
}

#[test]
#[ignore = "needs a GPU"]
fn tied_logits_equal_an_f64_head_and_the_copy_path() {
    let dir = TempDir::new("tied-logits");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let tied = frozen_f16(&gpu, dir.path());
    let mut copy = frozen_f16(&gpu, dir.path());
    copy.untie_head().expect("untie");
    assert!(tied.lm_head.transposed && !copy.lm_head.transposed);
    for model in [&tied, &copy] {
        set_lora_b(&gpu, model);
    }
    let ids = &pattern_sequence()[..9];

    let logits_tied = host(&gpu, &tied.forward(&gpu.engine, ids, 0, None, None));
    let logits_copy = host(&gpu, &copy.forward(&gpu.engine, ids, 0, None, None));
    // Both read the same f16 values; only the order of the sums can differ.
    let gap = relative_gap(&logits_tied, &logits_copy);
    assert!(gap <= 1e-6, "tied vs copy logits: {gap:e}");

    // An f64 head on the host: the hidden states the head projects, times the
    // table widened from the GPU.
    let hidden = tied
        .forward_head_input(&gpu.engine, ids, None, None)
        .expect("hidden states");
    let hidden = host(&gpu, &hidden);
    let table = widened(&gpu, &tied.embed_tokens.data);
    let mut want = vec![0.0f32; ids.len() * VOCAB];
    for r in 0..ids.len() {
        for v in 0..VOCAB {
            want[r * VOCAB + v] = (0..HIDDEN)
                .map(|k| f64::from(hidden[r * HIDDEN + k]) * f64::from(table[v * HIDDEN + k]))
                .sum::<f64>() as f32;
        }
    }
    let gap = relative_gap(&logits_tied, &want);
    // The cooperative matmul (on by default for Vulkan NVIDIA and Apple GPUs)
    // stages the hidden states in f16, about 2^-11 relative per value.
    let limit = if gpu.engine.coop_matmul_active() {
        2e-3
    } else {
        1e-5
    };
    assert!(gap <= limit, "tied logits vs an f64 head: {gap:e}");
}

#[test]
#[ignore = "needs a GPU"]
fn lora_gradients_and_training_steps_match_the_copy_path() {
    let dir = TempDir::new("tied-train");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let tied = frozen_f16(&gpu, dir.path());
    let mut copy = frozen_f16(&gpu, dir.path());
    copy.untie_head().expect("untie");
    for model in [&tied, &copy] {
        set_lora_b(&gpu, model);
    }
    let ids = &pattern_sequence()[..9];

    // The same output gradient through both models: the gradient of every
    // adapter tensor must agree.
    let seed_values = pseudo_random(ids.len() * VOCAB, 77, 1.0);
    let mut grads = Vec::new();
    for model in [&tied, &copy] {
        let logits = model.forward(&gpu.engine, ids, 0, None, None);
        let seed = UnifiedTensor::new(&gpu.ctx, &seed_values, &logits.data.shape);
        logits.accumulate_grad(&gpu.engine, &seed);
        logits.backward(&gpu.engine);
        let (names, params) = sorted_lora_params(model);
        let all: Vec<Vec<f32>> = params
            .iter()
            .map(|p| {
                let g = p.grad.borrow();
                let g = g.as_ref().expect("adapter gradient");
                pollster::block_on(g.to_vec(&gpu.ctx)).expect("GPU readback")
            })
            .collect();
        grads.push((names, all));
    }
    assert_eq!(grads[0].0, grads[1].0);
    let mut checked = 0;
    for (i, name) in grads[0].0.iter().enumerate() {
        let gap = relative_gap(&grads[0].1[i], &grads[1].1[i]);
        assert!(gap <= 1e-5, "{name}: gradient gap {gap:e}");
        assert!(max_abs(&grads[1].1[i]) > 0.0, "{name}: gradient is zero");
        checked += 1;
    }
    assert!(checked > 0);

    // Three optimizer steps: the same losses.
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);
    let mut losses = [Vec::new(), Vec::new()];
    for (i, model) in [frozen_f16(&gpu, dir.path()), {
        let mut m = frozen_f16(&gpu, dir.path());
        m.untie_head().expect("untie");
        m
    }]
    .into_iter()
    .enumerate()
    {
        let (_, params) = sorted_lora_params(&model);
        let mut trainer = trainer(&gpu, model, 1e-2);
        for _ in 0..3 {
            let stats = trainer.train_step(input, target, &params).expect("step");
            assert!(stats.loss.is_finite());
            losses[i].push(stats.loss);
        }
    }
    for (step, (a, b)) in losses[0].iter().zip(&losses[1]).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6 * a.abs().max(1.0),
            "step {step}: tied {a} vs copy {b}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_head_that_trains_or_is_quantised_or_has_an_adapter_keeps_its_own_copy() {
    let dir = TempDir::new("tied-untie");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let own = |m: &Lfm2Model, what: &str| {
        assert!(!m.lm_head.transposed, "{what}: head reads the table");
        assert!(
            !Arc::ptr_eq(&m.lm_head.weight.data, &m.embed_tokens.data),
            "{what}: head shares the table"
        );
        assert_eq!(
            (m.lm_head.in_features(), m.lm_head.out_features()),
            (HIDDEN, VOCAB),
            "{what}"
        );
    };

    // Trainable base weights are f32.
    let m = build(&gpu, dir.path(), |b| {
        b.with_f16_weights(true).with_trainable_base(true)
    });
    own(&m, "trainable base");
    assert_eq!(m.lm_head.weight.data.dtype, DType::FP32);

    // f32 frozen weights.
    own(
        &build(&gpu, dir.path(), |b| b.with_lora(lora_config())),
        "f32",
    );

    // 8-bit and 4-bit heads.
    let m = build(&gpu, dir.path(), |b| {
        b.with_f16_weights(true).with_q8_weights(true)
    });
    own(&m, "q8");
    assert_eq!(m.lm_head.weight.data.dtype, DType::Q8);
    let m = build(&gpu, dir.path(), |b| {
        b.with_f16_weights(true).with_q4_selection(Q4Selection {
            modules: vec!["head".to_string()],
            ..Q4Selection::default()
        })
    });
    own(&m, "q4 head");
    assert_eq!(m.lm_head.weight.data.dtype, DType::Q4);
    // The default 4-bit selection leaves the head f16, so it still reads the table.
    let m = build(&gpu, dir.path(), |b| {
        b.with_f16_weights(true).with_q4_weights(true)
    });
    assert!(m.lm_head.transposed, "q4 blocks only");

    // An adapter on the head.
    let m = build(&gpu, dir.path(), |b| {
        b.with_f16_weights(true).with_lora(LoRaConfig {
            rank: 4,
            alpha: 8.0,
            target_modules: vec!["lm_head".into()],
        })
    });
    own(&m, "lm_head adapter");
    assert!(m.lm_head.lora.is_some());

    // Training the head or the table of a built model unties it first, so
    // that the two do not train as one tensor; selecting neither keeps the tie.
    let m = frozen_f16(&gpu, dir.path());
    let m = m
        .with_trainable_base_weights(|name| name.contains("norm"))
        .expect("selection");
    assert!(m.lm_head.transposed, "head and table left frozen");
    for name in ["lm_head.weight", "model.embed_tokens.weight"] {
        let m = frozen_f16(&gpu, dir.path())
            .with_trainable_base_weights(|n| n == name)
            .expect("selection");
        own(&m, name);
        assert_eq!(
            m.lm_head.weight.requires_grad,
            name == "lm_head.weight",
            "{name}: head trains only when selected"
        );
    }
}

/// Fine-tuning every weight of a downloaded tied model unties it, as before
/// there were heads built shared: the head trains as its own tensor.
#[test]
#[ignore = "needs a GPU"]
fn training_a_downloaded_tied_model_copies_the_head_apart() {
    let gpu = gpu();
    let dir = TempDir::new("tied-download-train");
    write_tiny_llama(&dir.0);
    let model = build(&gpu, &dir.0, |b| b.with_trainable_base(true))
        .with_trainable_base_weights(|_| true)
        .expect("every weight trains");
    assert!(!model.lm_head.transposed);
    assert!(!Arc::ptr_eq(
        &model.lm_head.weight.grad,
        &model.embed_tokens.grad
    ));
    assert!(model.lm_head.weight.requires_grad);
    let names = model.named_params();
    assert!(names.contains_key("lm_head.weight"));
    assert!(names.contains_key("model.embed_tokens.weight"));
}

/// A head built shared is one tensor with the table: selecting it for
/// training copies nothing and lists the table alone.
#[test]
#[ignore = "needs a GPU"]
fn a_head_built_shared_is_not_copied_apart_to_train() {
    let gpu = gpu();
    let dir = TempDir::new("tied-shared-train");
    write_tiny_llama(&dir.0);
    let mut model = build(&gpu, &dir.0, |b| {
        b.with_trainable_base(true).with_shared_head(true)
    })
    .with_trainable_base_weights(|_| true)
    .expect("every weight trains");
    model.untie_head().expect("nothing to untie");
    assert!(model.lm_head.transposed);
    assert!(Arc::ptr_eq(
        &model.lm_head.weight.data,
        &model.embed_tokens.data
    ));
    assert!(Arc::ptr_eq(
        &model.lm_head.weight.grad,
        &model.embed_tokens.grad
    ));
    assert!(model.lm_head.weight.requires_grad);
    let names = model.named_params();
    assert!(!names.contains_key("lm_head.weight"));
    assert!(names.contains_key("model.embed_tokens.weight"));
}
