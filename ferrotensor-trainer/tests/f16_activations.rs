//! Training with f16 activations: every way the tiny models can be built
//! gives the loss and gradients of f32 activations, within what f16 storage
//! rounds; a forward overflow skips the step, halves the loss scale and names
//! the op; the precision report counts what f16 would lose; and the memory
//! report shows the activations at half the bytes.
//!
//! Needs a GPU with `SHADER_F16`, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test f16_activations -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_autograd::{watch_stores, Tensor};
use ferrotensor_backend::memory::CategoryBytes;
use ferrotensor_backend::{DType, MemoryCategory};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::{FuseChoice, FusedMode};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::memory::{tag_trainable, MemoryRecorder};
use ferrotensor_trainer::{Batch, GradScaler, TrainError};
use std::cell::Cell;
use std::collections::HashSet;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

/// The loss scale of the f16 runs: large enough to be seen in a gradient that
/// is not divided by it, small enough that the tiny model never overflows.
const SCALE: f32 = 1024.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Build {
    F32Weights,
    F16Weights,
    Q4,
    Q8,
    TrainableBase,
    TrainableEmbedding,
    Fused,
    Qwen3,
    /// The head and the loss run over five rows at a time.
    ChunkedHead,
    /// Each block is recomputed in backward.
    Checkpointed,
    /// Three sequences of unequal length in one packed batch.
    Batched,
    FusedBatched,
}

impl Build {
    fn fused(self) -> bool {
        matches!(self, Self::Fused | Self::FusedBatched)
    }

    fn batched(self) -> bool {
        matches!(self, Self::Batched | Self::FusedBatched)
    }
}

fn build(gpu: &Gpu, dir: &Path, case: Build) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_lora(lora_config());
    let builder = match case {
        // The fused kernels need their frozen weights in 16 bits.
        Build::F16Weights | Build::Fused | Build::FusedBatched => builder.with_f16_weights(true),
        Build::Q4 => builder.with_q4_weights(true),
        Build::Q8 => builder.with_q8_weights(true),
        Build::TrainableBase => builder.with_trainable_base(true),
        _ => builder,
    };
    let mut model = builder.build().expect("build");
    adapters_off_zero(gpu, &model);
    match case {
        Build::TrainableEmbedding => {
            model = model.with_trainable_embedding(true).expect("widen");
        }
        _ if case.fused() => {
            let (qkv, gate_up) = model
                .enable_fused_projections_with(&gpu.engine, FusedMode::Force, FuseChoice::ON, 23)
                .expect("fused groups");
            assert!(qkv > 0 && gate_up > 0, "fused groups {qkv} and {gate_up}");
        }
        Build::Checkpointed => model = model.with_block_checkpointing(true),
        _ => {}
    }
    model
}

/// Three prefixes of `seq` as one batch, right-padded, every position
/// supervised.
fn unequal_batch(seq: &[u32]) -> Batch {
    let lens = [seq.len() - 1, 15, 9];
    let max = seq.len() - 1;
    let pad = |v: &[u32]| {
        let mut p = v.to_vec();
        p.resize(max, 0);
        p
    };
    let mask: Vec<Vec<u8>> = lens
        .iter()
        .map(|&n| (0..max).map(|i| u8::from(i < n)).collect())
        .collect();
    Batch {
        input_ids: lens.iter().map(|&n| seq[..n].to_vec()).collect(),
        target_ids: lens.iter().map(|&n| seq[1..=n].to_vec()).collect(),
        padded_input_ids: lens.iter().map(|&n| pad(&seq[..n])).collect(),
        padded_target_ids: lens.iter().map(|&n| pad(&seq[1..=n])).collect(),
        attention_mask: mask.clone(),
        loss_masks: mask,
        batch_size: lens.len(),
        max_seq_len: max,
    }
}

/// Gives every adapter a nonzero `B`: with the zero `B` of a new adapter, `A`
/// has no gradient to compare.
fn adapters_off_zero(gpu: &Gpu, model: &Lfm2Model) {
    let (names, params) = sorted_lora_params(model);
    for (i, (name, t)) in names.iter().zip(&params).enumerate() {
        if name.ends_with("lora_B.weight") {
            let numel = t.data.shape.iter().product();
            let bytes: Vec<u8> = pseudo_random(numel, 1000 + i as u64, 0.05)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            t.data.write_data(&gpu.ctx, &bytes);
        }
    }
}

/// The trained parameters of `model`, each once, in name order.
fn trained(model: &Lfm2Model) -> (Vec<String>, Vec<Tensor>) {
    let mut named: Vec<(String, Tensor)> = model
        .named_params()
        .into_iter()
        .chain(model.named_lora_params())
        .filter(|(_, t)| t.requires_grad)
        .collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    let mut seen = HashSet::new();
    named.retain(|(_, t)| seen.insert(Arc::as_ptr(&t.data)));
    named.into_iter().unzip()
}

/// The loss and unscaled gradients of one micro-batch of an accumulation
/// window of two (so no step is taken), with f32 or f16 activations.
fn gradients(gpu: &Gpu, dir: &Path, case: Build, f16: bool) -> (f32, Vec<(String, Vec<f32>)>) {
    let mut model = build(gpu, dir, case);
    if f16 && case == Build::TrainableBase {
        // As `--precision f16-mixed` does: the matmuls read f16 copies.
        assert!(model.enable_half_weights(&gpu.engine).expect("copies") > 0);
    }
    let (names, params) = trained(&model);
    assert!(!params.is_empty(), "{case:?}: nothing to train");
    // No step is taken: one call does not fill the window.
    let window: u16 = if case.batched() { 4 } else { 2 };
    let mut trainer = trainer(gpu, model, 1e-3).with_grad_accum_steps(window.into());
    if case == Build::ChunkedHead {
        trainer = trainer.with_head_chunk_rows(5);
    }
    if f16 {
        trainer = trainer
            .with_grad_scaler(GradScaler::with_params(SCALE, 2.0, 0.5, 2000))
            .with_activation_dtype(DType::FP16)
            .expect("f16 activations");
    }
    let seq = pattern_sequence();
    let f16_values = Rc::new(Cell::new(0usize));
    let counted = Rc::clone(&f16_values);
    let (loss, stepped) = watch_stores(
        move |stored| {
            if stored.values.dtype == DType::FP16 {
                counted.set(counted.get() + 1);
            }
        },
        || {
            let stats = if case.batched() {
                trainer.train_batch(&unequal_batch(&seq), &params)?
            } else {
                vec![trainer.train_step(&seq[..seq.len() - 1], &seq[1..], &params)?]
            };
            Ok::<_, TrainError>((
                stats.iter().map(|s| s.loss).sum::<f32>() / stats.len() as f32,
                stats.iter().any(|s| s.optimizer_step),
            ))
        },
    )
    .expect("train step");
    assert!(!stepped);
    assert_eq!(
        f16_values.get() > 0,
        f16,
        "{case:?}: {} f16 values were stored",
        f16_values.get()
    );
    // The gradients hold the mean over the window, times the scale.
    let unscale = f32::from(window) / if f16 { SCALE } else { 1.0 };
    let grads = names
        .into_iter()
        .zip(&params)
        .map(|(name, p)| {
            let grad = p.grad.borrow();
            let grad = grad
                .as_ref()
                .unwrap_or_else(|| panic!("{case:?}: no gradient for {name}"));
            assert_eq!(
                grad.dtype,
                DType::FP32,
                "{name}: parameter gradients are f32"
            );
            let values = pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback");
            (name, values.into_iter().map(|g| g * unscale).collect())
        })
        .collect();
    (loss, grads)
}

#[test]
#[ignore = "needs a GPU"]
fn every_build_of_the_tiny_models_trains_alike_with_f16_activations() {
    let gpu = gpu();
    if !has_f16(&gpu) {
        return;
    }
    let llama = TempDir::new("f16-llama");
    write_tiny_llama(llama.path());
    let qwen3 = TempDir::new("f16-qwen3");
    write_tiny_qwen3(qwen3.path());
    for case in [
        Build::F32Weights,
        Build::F16Weights,
        Build::Q4,
        Build::Q8,
        Build::TrainableBase,
        Build::TrainableEmbedding,
        Build::Fused,
        Build::Qwen3,
        Build::ChunkedHead,
        Build::Checkpointed,
        Build::Batched,
        Build::FusedBatched,
    ] {
        let dir = if case == Build::Qwen3 {
            qwen3.path()
        } else {
            llama.path()
        };
        let (loss32, grads32) = gradients(&gpu, dir, case, false);
        let (loss16, grads16) = gradients(&gpu, dir, case, true);
        assert!(
            (loss16 - loss32).abs() <= 1e-2,
            "{case:?}: loss {loss16} with f16 activations, {loss32} with f32"
        );
        // The worst error of a tensor, as a share of its largest gradient.
        let mut worst = (0.0f32, String::new());
        for ((name, g32), (_, g16)) in grads32.iter().zip(&grads16) {
            let largest = g32.iter().fold(0.0f32, |m, g| m.max(g.abs()));
            let error = g32
                .iter()
                .zip(g16)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(largest > 0.0, "{case:?}: {name} has a zero gradient");
            if error / largest > worst.0 || !error.is_finite() {
                worst = (error / largest, name.clone());
            }
        }
        eprintln!(
            "{case:?}: loss {loss32} f32, {loss16} f16; worst gradient error {:.2e} of the largest ({})",
            worst.0, worst.1
        );
        assert!(
            worst.0 <= 1e-2,
            "{case:?}: {} is {} of its largest gradient away from f32",
            worst.1,
            worst.0
        );
    }
}

/// The tiny model with its first up projection scaled by 2^18, so that the
/// projection's output is past the f16 range and still finite in f32.
fn overflowing(gpu: &Gpu, dir: &Path) -> Lfm2Model {
    let model = build_model(gpu, dir);
    let up = &model.layers[0].mlp.up_proj.weight.data;
    gpu.engine.gradient_scale(&gpu.ctx, up, 262_144.0);
    model
}

fn host_all(gpu: &Gpu, params: &[Tensor]) -> Vec<Vec<f32>> {
    params.iter().map(|p| host(gpu, p)).collect()
}

#[test]
#[ignore = "needs a GPU"]
fn a_forward_overflow_skips_the_step_halves_the_scale_and_names_the_op() {
    let gpu = gpu();
    if !has_f16(&gpu) {
        return;
    }
    let dir = TempDir::new("f16-overflow");
    write_tiny_llama(dir.path());
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);

    let model = overflowing(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let mut f32_run = trainer(&gpu, model, 1e-3);
    let stats = f32_run
        .train_step(input, target, &params)
        .expect("f32 step");
    assert!(stats.loss.is_finite() && stats.optimizer_step, "{stats:?}");

    let model = overflowing(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let before = host_all(&gpu, &params);
    let mut f16_run = trainer(&gpu, model, 1e-3)
        .with_stall_limit(2)
        .with_activation_dtype(DType::FP16)
        .expect("f16 activations");
    let stats = f16_run
        .train_step(input, target, &params)
        .expect("first skip");
    assert!(!stats.loss.is_finite(), "{stats:?}");
    assert!(!stats.optimizer_step, "{stats:?}");
    let scaler = f16_run.scaler.as_ref().expect("f16 adds a scaler");
    assert_eq!(
        (
            scaler.scale_factor(),
            scaler.skipped_steps(),
            scaler.forward_overflow_steps()
        ),
        (32768.0, 1, 1)
    );
    assert_eq!(
        host_all(&gpu, &params),
        before,
        "a skipped step moved a weight"
    );

    let error = f16_run
        .train_step(input, target, &params)
        .expect_err("two skips in a row stop the run")
        .0;
    for part in [
        "not finite",
        "2 optimizer steps",
        "With f16 activations, the first value that was not finite was in the output of",
        "layers.0.mlp.up_proj",
    ] {
        assert!(error.contains(part), "{part:?} missing: {error}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_precision_report_counts_what_f16_would_lose_and_takes_no_step() {
    let gpu = gpu();
    if !has_f16(&gpu) {
        return;
    }
    let dir = TempDir::new("f16-report");
    write_tiny_llama(dir.path());
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);

    let model = build_model(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let before = host_all(&gpu, &params);
    let mut run = trainer(&gpu, model, 1e-3)
        .with_activation_dtype(DType::FP16)
        .expect("f16 activations");
    let report = run
        .precision_report(input, target, None, &params)
        .expect("report");
    assert!(report.values > 1000, "{report}");
    assert_eq!(report.above_range, 0, "{report}");
    assert_eq!(run.model.activation_dtype(), DType::FP16);
    assert_eq!(run.optimizer_steps(), 0);
    assert!(params.iter().all(|p| p.grad.borrow().is_none()));
    assert_eq!(host_all(&gpu, &params), before);

    let model = overflowing(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let mut run = trainer(&gpu, model, 1e-3);
    let report = run
        .precision_report(input, target, None, &params)
        .expect("report");
    assert!(report.above_range > 0, "{report}");
}

/// The activation bytes at the peak of one training step on 256 tokens, and
/// the report's table.
fn activation_bytes(dir: &Path, f16: bool) -> (CategoryBytes, String) {
    let gpu = gpu();
    let mut recorder = MemoryRecorder::start(gpu.ctx.clone());
    let model = build_model(&gpu, dir);
    let (_, params) = sorted_lora_params(&model);
    tag_trainable(&params);
    let mut run = trainer(&gpu, model, 1e-3);
    if f16 {
        run = run
            .with_activation_dtype(DType::FP16)
            .expect("f16 activations");
    }
    let seq: Vec<u32> = (0..257).map(|i| ((i * 7 + 3) % VOCAB) as u32).collect();
    recorder.restart();
    run.train_step(&seq[..256], &seq[1..], &params)
        .expect("train step");
    let report = recorder.record("step");
    (
        *report.peak.category(MemoryCategory::Activations),
        report.to_table(),
    )
}

#[test]
#[ignore = "needs a GPU"]
fn f16_activations_take_half_the_bytes_in_the_memory_report() {
    if !has_f16(&gpu()) {
        return;
    }
    let dir = TempDir::new("f16-memory");
    write_tiny_llama(dir.path());
    let (f32_bytes, f32_table) = activation_bytes(dir.path(), false);
    let (f16_bytes, f16_table) = activation_bytes(dir.path(), true);
    eprintln!("{f32_table}\n{f16_table}");
    eprintln!(
        "activations at the peak: {} bytes with f32, {} with f16 ({} of them f16)",
        f32_bytes.logical_bytes, f16_bytes.logical_bytes, f16_bytes.f16_bytes
    );
    assert_eq!(f32_bytes.f16_bytes, 0);
    assert!(f16_bytes.f16_bytes > 0);
    let ratio = f16_bytes.logical_bytes as f64 / f32_bytes.logical_bytes as f64;
    assert!(
        ratio <= 0.6,
        "f16 activations take {ratio:.2} of the f32 bytes"
    );
    // The base weights always print their own split, so the activations' is
    // read from the rows under their line.
    let split = |table: &str| -> Vec<String> {
        table
            .lines()
            .skip_while(|line| !line.starts_with("  activations "))
            .skip(1)
            .take_while(|line| line.starts_with("    of which "))
            .map(|line| {
                line.split_whitespace()
                    .take(4)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect()
    };
    let mib = |bytes: u64| format!("{:.2}", bytes as f64 / f64::from(1 << 20));
    assert_eq!(split(&f32_table), Vec::<String>::new(), "{f32_table}");
    assert_eq!(
        split(&f16_table),
        [
            format!("of which f16 {}", mib(f16_bytes.f16_bytes)),
            format!(
                "of which f32 {}",
                mib(f16_bytes.allocated_bytes - f16_bytes.f16_bytes)
            ),
        ],
        "{f16_table}"
    );
}
