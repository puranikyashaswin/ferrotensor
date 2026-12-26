//! The trainer with the fused AdamW step against the standard step: the same
//! weights and losses on adapters, on every weight and with f16 copies, and
//! what each costs in dispatches and buffers.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test fused_optim -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::{AdamW, Muon, Optimizer, Tensor};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::Trainer;
use std::path::Path;

const LR: f32 = 1e-2;
const STEPS: usize = 5;

/// A clip norm far below the tiny model's gradient norm, so every step clips.
const CLIP: f32 = 1e-3;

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
    let weights: Vec<Vec<f32>> = params.iter().map(|p| host(&gpu, p)).collect();
    let moved = start
        .iter()
        .flatten()
        .zip(weights.iter().flatten())
        .any(|(a, b)| (a - b).abs() > 1e-3);
    assert!(moved, "the weights did not move, so equal runs say nothing");
    Run {
        losses,
        names,
        weights,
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
        assert_eq!(fused.names, standard.names);
        for ((name, got), want) in fused
            .names
            .iter()
            .zip(&fused.weights)
            .zip(&standard.weights)
        {
            let worst = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                worst <= tolerance,
                "{name}, clip {clip:?}: {worst} from the standard step"
            );
        }
        for (got, want) in fused.losses.iter().zip(&standard.losses) {
            assert!(
                (got - want).abs() <= tolerance * want.abs().max(1.0),
                "clip {clip:?}: losses {:?} and {:?}",
                fused.losses,
                standard.losses
            );
        }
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

/// An optimizer put in place of AdamW between two steps gets the clip factor
/// its own kernels never see: the step says so, and the ones after it are
/// standard steps.
#[test]
#[ignore = "needs a GPU"]
fn an_optimizer_replaced_mid_run_is_reported_once() {
    let dir = TempDir::new("fused-swap");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let (model, named) = build(&gpu, dir.path(), Weights::All);
    let muon = muon(&gpu, &named);
    // Muon steps its matrices itself and hands the other tensors to AdamW.
    let through_adamw = named.len() - muon.matrix_count();
    let params: Vec<Tensor> = named.into_iter().map(|(_, p)| p).collect();
    let mut trainer = trainer(&gpu, model, LR).with_clip_grad_norm(CLIP);
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);
    for _ in 0..2 {
        trainer.train_step(input, target, &params).expect("step");
    }
    trainer.optimizer = Box::new(muon);
    let error = trainer
        .train_step(input, target, &params)
        .expect_err("Muon's own updates are not clipped by the fused kernel");
    let want = format!(
        "{through_adamw} of {} gradients through the fused AdamW step",
        params.len()
    );
    assert!(error.0.contains(&want), "{}", error.0);
    trainer
        .train_step(input, target, &params)
        .expect("a standard step");
}
