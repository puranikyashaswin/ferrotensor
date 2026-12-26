//! The trainer with the fused AdamW step against the standard step: the same
//! weights and losses on adapters, on every weight and with f16 copies, what
//! each costs in dispatches and buffers, and what an optimizer without the
//! fused step gets.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test fused_optim -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::{is_muon_param, AdamW, Muon, Optimizer, Tensor};
use ferrotensor_backend::{UnifiedTensor, WgpuContext};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::{GradScaler, Trainer};
use std::path::Path;
use std::sync::Arc;

const LR: f32 = 1e-2;
const STEPS: usize = 5;

/// A clip norm far below the tiny model's gradient norm, so every step clips.
const CLIP: f32 = 1e-3;

/// The first loss scale of [`scaled_trainer`].
const SCALE: f32 = 1024.0;

/// What trains.
#[derive(Clone, Copy)]
enum Weights {
    Adapters,
    All,
    /// Every weight, with the f16 copies of mixed precision.
    AllWithF16Copies,
}

#[derive(Clone, Copy)]
enum Kind {
    AdamW,
    /// AdamW with four times the rate on the LoRA `B` matrices.
    LoraPlus,
    Muon,
}

/// A tiny model in `dir` and its trainable tensors, sorted by name.
fn build(gpu: &Gpu, dir: &Path, weights: Weights) -> (Lfm2Model, Vec<(String, Tensor)>) {
    if let Weights::Adapters = weights {
        let model = build_model(gpu, dir);
        let (names, params) = sorted_lora_params(&model);
        return (model, names.into_iter().zip(params).collect());
    }
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut files = WeightsContext::new();
    files.load_model_dir(dir).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &files, config)
        .with_trainable_base(true)
        .with_f16_weights(false)
        .build()
        .expect("build");
    if let Weights::AllWithF16Copies = weights {
        model
            .enable_half_weights(&gpu.engine)
            .expect("enable f16 copies");
    }
    let mut named: Vec<(String, Tensor)> = model
        .named_params()
        .into_iter()
        .filter(|(_, t)| t.requires_grad)
        .collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    (model, named)
}

/// Muon over `named`, which must hold matrices that Muon steps itself.
fn muon(gpu: &Gpu, named: &[(String, Tensor)]) -> Muon {
    let named = named.iter().cloned().collect();
    let muon = Muon::new(gpu.engine.clone(), LR, &named);
    assert!(muon.matrix_count() > 0, "no matrix here is Muon's");
    muon
}

fn optimizer(gpu: &Gpu, kind: Kind, named: &[(String, Tensor)]) -> Box<dyn Optimizer> {
    if let Kind::Muon = kind {
        return Box::new(muon(gpu, named));
    }
    let mut adamw = AdamW::new(gpu.engine.clone(), LR);
    adamw.weight_decay = 0.1;
    if let Kind::LoraPlus = kind {
        // `B` is [rank, out].
        let b: Vec<Tensor> = named
            .iter()
            .filter(|(_, p)| p.data.shape.first() == Some(&lora_config().rank))
            .map(|(_, p)| p.clone())
            .collect();
        assert_eq!(b.len(), named.len() / 2);
        adamw.set_lr_scale(&b, 4.0).expect("LoRA+ scale");
    }
    Box::new(adamw)
}

struct Run {
    losses: Vec<f32>,
    names: Vec<String>,
    weights: Vec<Vec<f32>>,
}

/// Trains `STEPS` steps on the pattern sequence.
fn run(dir: &Path, what: Weights, kind: Kind, clip: Option<f32>, fused: bool) -> Run {
    let gpu = gpu();
    let (model, named) = build(&gpu, dir, what);
    let optimizer = optimizer(&gpu, kind, &named);
    let (names, params): (Vec<String>, Vec<Tensor>) = named.into_iter().unzip();
    let start: Vec<Vec<f32>> = params.iter().map(|p| host(&gpu, p)).collect();
    let mut trainer =
        Trainer::new(model, optimizer, gpu.ctx.clone(), gpu.engine.clone()).with_fused_optim(fused);
    if let Some(max_norm) = clip {
        trainer = trainer.with_clip_grad_norm(max_norm);
    }
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);
    let losses = (0..STEPS)
        .map(|_| {
            let stats = trainer.train_step(input, target, &params).expect("step");
            assert!(stats.optimizer_step);
            let norm = stats.grad_norm.expect("gradient norm");
            assert!(
                clip.is_none_or(|max_norm| norm > max_norm),
                "{norm} unclipped"
            );
            stats.loss
        })
        .collect();
    let run = finish(&gpu, names, &params, losses);
    let moved = start
        .iter()
        .flatten()
        .zip(run.weights.iter().flatten())
        .any(|(a, b)| (a - b).abs() > 1e-3);
    assert!(moved, "the weights did not move, so equal runs say nothing");
    run
}

/// What `params` hold after the steps that had `losses`.
fn finish(gpu: &Gpu, names: Vec<String>, params: &[Tensor], losses: Vec<f32>) -> Run {
    Run {
        losses,
        names,
        weights: params.iter().map(|p| host(gpu, p)).collect(),
    }
}

/// Every weight and loss of `got` is within `tolerance` of `want`.
fn assert_close(got: &Run, want: &Run, tolerance: f32, label: &str) {
    assert_eq!(got.names, want.names);
    for ((name, a), b) in got.names.iter().zip(&got.weights).zip(&want.weights) {
        let worst = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            worst <= tolerance,
            "{name}, {label}: {worst} from the standard step"
        );
    }
    for (a, b) in got.losses.iter().zip(&want.losses) {
        assert!(
            (a - b).abs() <= tolerance * b.abs().max(1.0),
            "{label}: losses {:?} and {:?}",
            got.losses,
            want.losses
        );
    }
}

/// The fused and the standard step end within `tolerance` of each other in
/// every weight, with and without clipping.
fn compare(what: Weights, kind: Kind, tolerance: f32) {
    let dir = TempDir::new("fused");
    write_tiny_llama(dir.path());
    for clip in [None, Some(CLIP)] {
        let fused = run(dir.path(), what, kind, clip, true);
        let standard = run(dir.path(), what, kind, clip, false);
        assert_close(&fused, &standard, tolerance, &format!("clip {clip:?}"));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn adapters_train_the_same() {
    compare(Weights::Adapters, Kind::AdamW, 1e-5);
}

#[test]
#[ignore = "needs a GPU"]
fn every_weight_trains_the_same() {
    compare(Weights::All, Kind::AdamW, 1e-5);
}

#[test]
#[ignore = "needs a GPU"]
fn every_weight_with_f16_copies_trains_the_same() {
    compare(Weights::AllWithF16Copies, Kind::AdamW, 1e-2);
}

#[test]
#[ignore = "needs a GPU"]
fn lora_plus_rates_train_the_same() {
    compare(Weights::Adapters, Kind::LoraPlus, 1e-5);
}

/// Muon steps its matrices with its own kernels and the other tensors with
/// AdamW.
#[test]
#[ignore = "needs a GPU"]
fn muon_trains_the_same() {
    compare(Weights::All, Kind::Muon, 1e-5);
}

#[test]
#[ignore = "needs a GPU"]
fn the_default_follows_the_accumulation_window() {
    let dir = TempDir::new("fused-default");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let new = || trainer(&gpu, build_model(&gpu, dir.path()), LR);
    assert!(new().uses_fused_optim());
    assert!(!new().with_grad_accum_steps(4).uses_fused_optim());
    assert!(new()
        .with_grad_accum_steps(4)
        .with_fused_optim(true)
        .uses_fused_optim());
    assert!(!new().with_fused_optim(false).uses_fused_optim());
}

/// Dispatches and buffers made by each of the second and third step of the 16
/// adapters with clipping on, with no buffer kept for reuse.
fn counts(dir: &Path, fused: bool) -> Vec<(u64, u64)> {
    let gpu = gpu();
    let model = build_model(&gpu, dir);
    let (_, params) = sorted_lora_params(&model);
    assert_eq!(params.len(), 16);
    let mut trainer = trainer(&gpu, model, LR)
        .with_clip_grad_norm(CLIP)
        .with_fused_optim(fused);
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);
    trainer
        .train_step(input, target, &params)
        .expect("the step that makes the moments");
    gpu.ctx.synchronize();
    gpu.ctx.pool.set_overflow(false);
    gpu.ctx.pool.set_max_pooled_bytes(0);
    (0..2)
        .map(|_| {
            let buffers = gpu.ctx.pool.buffers_created();
            let before = gpu.ctx.gpu_counters();
            trainer.train_step(input, target, &params).expect("step");
            (
                gpu.ctx.gpu_counters().since(&before).dispatches,
                gpu.ctx.pool.buffers_created() - buffers,
            )
        })
        .collect()
}

/// The standard step is one norm, one clip and one AdamW dispatch over packed
/// buffers, and makes the packed gradients and a copy of the weights. The
/// fused step is a norm and an update per adapter and makes neither buffer.
/// Forward and backward are the same in both.
#[test]
#[ignore = "needs a GPU"]
fn a_fused_step_makes_no_temporary_buffers() {
    let dir = TempDir::new("fused-counts");
    write_tiny_llama(dir.path());
    let standard = counts(dir.path(), false);
    let fused = counts(dir.path(), true);
    for (&(standard_dispatches, standard_buffers), &(dispatches, buffers)) in
        standard.iter().zip(&fused)
    {
        assert_eq!(dispatches - standard_dispatches, 2 * 16 - 3, "dispatches");
        assert_eq!(standard_buffers - buffers, 2, "buffers");
    }
}

/// A trainer whose loss scale doubles after every step.
fn scaled_trainer(
    gpu: &Gpu,
    model: Lfm2Model,
    optimizer: Box<dyn Optimizer>,
    fused: bool,
) -> Trainer {
    Trainer::new(model, optimizer, gpu.ctx.clone(), gpu.engine.clone())
        .with_fused_optim(fused)
        .with_grad_scaler(GradScaler::with_params(SCALE, 2.0, 0.5, 1))
}

/// The feed-forward matrices whose f16 copy is not their f32 master rounded.
fn stale_copies(gpu: &Gpu, model: &Lfm2Model) -> Vec<String> {
    let read =
        |t: &UnifiedTensor| pollster::block_on(t.to_vec_widened(&gpu.ctx)).expect("GPU readback");
    let mut stale = Vec::new();
    for (layer, block) in model.layers.iter().enumerate() {
        for (name, linear) in [
            ("up_proj", &block.mlp.up_proj),
            ("down_proj", &block.mlp.down_proj),
        ] {
            let Some(half) = &linear.half else { continue };
            let fresh = UnifiedTensor::zeros_f16(&gpu.ctx, &linear.weight.data.shape);
            gpu.engine
                .kv_store_f16(&gpu.ctx, &linear.weight.data, &fresh, 0)
                .expect("f16 store");
            if read(half) != read(&fresh) {
                stale.push(format!("layers.{layer}.{name}"));
            }
        }
    }
    stale
}

/// One step on the pattern sequence, which must update the weights and leave
/// every f16 copy following them.
fn train_one(gpu: &Gpu, trainer: &mut Trainer, params: &[Tensor]) -> f32 {
    let seq = pattern_sequence();
    let result = trainer.train_step(&seq[..seq.len() - 1], &seq[1..], params);
    let stale = stale_copies(gpu, &trainer.model);
    let stats = result
        .map_err(|error| format!("{}; stale f16 copies: {stale:?}", error.0))
        .expect("step");
    assert!(stats.optimizer_step, "the step was skipped");
    assert!(stale.is_empty(), "stale f16 copies: {stale:?}");
    stats.loss
}

/// The fused step divides a gradient by the loss scale of its own step.
#[test]
#[ignore = "needs a GPU"]
fn a_changing_loss_scale_trains_the_same() {
    let dir = TempDir::new("fused-scaler");
    write_tiny_llama(dir.path());
    // Clipped first: there the factor holds both the unscale and the clip.
    for clip in [Some(CLIP), None] {
        let scaled = |fused| {
            let gpu = gpu();
            let (model, named) = build(&gpu, dir.path(), Weights::All);
            let adamw = optimizer(&gpu, Kind::AdamW, &named);
            let (names, params): (Vec<String>, Vec<Tensor>) = named.into_iter().unzip();
            let mut trainer = scaled_trainer(&gpu, model, adamw, fused);
            if let Some(max_norm) = clip {
                trainer = trainer.with_clip_grad_norm(max_norm);
            }
            let losses = (0..STEPS)
                .map(|_| train_one(&gpu, &mut trainer, &params))
                .collect();
            let scale = trainer.scaler.as_ref().expect("scaler").scale_factor();
            assert_eq!(scale, SCALE * 2f32.powi(STEPS as i32), "one scale per step");
            finish(&gpu, names, &params, losses)
        };
        assert_close(
            &scaled(true),
            &scaled(false),
            1e-5,
            &format!("clip {clip:?}"),
        );
    }
}

/// Muon put in place of AdamW after two fused steps gets gradients that the
/// trainer has unscaled and clipped itself.
#[test]
#[ignore = "needs a GPU"]
fn muon_after_adamw_gets_scaled_and_clipped_gradients() {
    let dir = TempDir::new("fused-swap");
    write_tiny_llama(dir.path());
    let swapped = |fused| {
        let gpu = gpu();
        let (model, named) = build(&gpu, dir.path(), Weights::AllWithF16Copies);
        assert!(
            model.layers[0].mlp.up_proj.half.is_some(),
            "no f16 copy to check"
        );
        let mut next = Some(muon(&gpu, &named));
        let adamw = optimizer(&gpu, Kind::AdamW, &named);
        let (names, params): (Vec<String>, Vec<Tensor>) = named.into_iter().unzip();
        let mut trainer = scaled_trainer(&gpu, model, adamw, fused).with_clip_grad_norm(CLIP);
        let losses = (0..STEPS)
            .map(|step| {
                if step == 2 {
                    trainer.optimizer = Box::new(next.take().expect("one swap"));
                }
                train_one(&gpu, &mut trainer, &params)
            })
            .collect();
        finish(&gpu, names, &params, losses)
    };
    assert_close(&swapped(true), &swapped(false), 1e-6, "swapped");
}

/// Muon's matrices join the parameters after a first step that held only the
/// tensors Muon hands to AdamW.
#[test]
#[ignore = "needs a GPU"]
fn muon_matrices_that_join_later_get_scaled_and_clipped_gradients() {
    let dir = TempDir::new("fused-join");
    write_tiny_llama(dir.path());
    let joined = |fused| {
        let gpu = gpu();
        let (model, named) = build(&gpu, dir.path(), Weights::All);
        let muon = muon(&gpu, &named);
        let others: Vec<Tensor> = named
            .iter()
            .filter(|(name, p)| !is_muon_param(name, &p.data.shape))
            .map(|(_, p)| p.clone())
            .collect();
        assert_eq!(others.len() + muon.matrix_count(), named.len());
        let (names, all): (Vec<String>, Vec<Tensor>) = named.into_iter().unzip();
        let mut trainer =
            scaled_trainer(&gpu, model, Box::new(muon), fused).with_clip_grad_norm(CLIP);
        let losses = (0..STEPS)
            .map(|step| {
                if step == 0 {
                    return train_one(&gpu, &mut trainer, &others);
                }
                if step == 1 {
                    // Backward also filled the slots of the matrices left out.
                    trainer.optimizer.zero_grad(&all);
                }
                train_one(&gpu, &mut trainer, &all)
            })
            .collect();
        finish(&gpu, names, &all, losses)
    };
    assert_close(&joined(true), &joined(false), 1e-6, "joined");
}

/// Clamps every gradient to [-1, 1] and hands the step to AdamW.
struct Clamped {
    ctx: Arc<WgpuContext>,
    adamw: AdamW,
}

impl Optimizer for Clamped {
    fn step(&mut self, params: &[Tensor]) {
        for param in params {
            if let Some(grad) = param.grad.borrow().as_ref() {
                let values: Vec<f32> = pollster::block_on(grad.to_vec(&self.ctx))
                    .expect("GPU readback")
                    .iter()
                    .map(|g| g.clamp(-1.0, 1.0))
                    .collect();
                self.ctx
                    .queue
                    .write_buffer(grad.buffer(), 0, bytemuck::cast_slice(&values));
            }
        }
        self.adamw.step(params);
    }

    fn zero_grad(&mut self, params: &[Tensor]) {
        self.adamw.zero_grad(params);
    }
}

/// A wrapper that works on `param.grad` before AdamW does gets the gradient
/// without the loss scale.
#[test]
#[ignore = "needs a GPU"]
fn a_wrapper_optimizer_gets_unscaled_gradients() {
    let dir = TempDir::new("fused-wrapper");
    write_tiny_llama(dir.path());
    let wrapped = |fused| {
        let gpu = gpu();
        let (model, named) = build(&gpu, dir.path(), Weights::All);
        let (names, params): (Vec<String>, Vec<Tensor>) = named.into_iter().unzip();
        let clamped = Clamped {
            ctx: gpu.ctx.clone(),
            adamw: AdamW::new(gpu.engine.clone(), LR),
        };
        let mut trainer = scaled_trainer(&gpu, model, Box::new(clamped), fused);
        let losses = (0..STEPS)
            .map(|_| train_one(&gpu, &mut trainer, &params))
            .collect();
        finish(&gpu, names, &params, losses)
    };
    assert_close(&wrapped(true), &wrapped(false), 1e-6, "wrapped");
}
