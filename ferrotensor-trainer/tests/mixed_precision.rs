//! Mixed-precision training: f32 master weights, an f16 copy of each linear
//! weight that the matmuls read, and a dynamic loss scaler, on a tiny
//! Llama-style model.
//!
//! The independent reference is the f16 rounding of `half::f16` (the `half`
//! crate, not the GPU kernel that makes the copies) and f64 arithmetic on the
//! host. The scaler's own state machine has host tests in `src/scaler.rs`.
//!
//! These need a GPU, so they are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test mixed_precision -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::UnifiedTensor;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::{masked_cross_entropy, GradScaler, Trainer};
use half::f16;
use std::path::Path;

/// The tiny model with every base weight trainable and f32 storage, which is
/// how `pretrain` builds its model.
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

/// A model with an f16 copy of every linear weight.
fn build_mixed(gpu: &Gpu, dir: &Path) -> Lfm2Model {
    let mut model = build(gpu, dir);
    model
        .enable_half_weights(&gpu.engine)
        .expect("enable f16 copies");
    model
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

fn tensors(named: &[(String, Tensor)]) -> Vec<Tensor> {
    named.iter().map(|(_, t)| t.clone()).collect()
}

/// A weight a half copy stands in for: the linear projections and the head.
fn has_half_copy(name: &str) -> bool {
    name.ends_with("_proj.weight") || name == "lm_head.weight"
}

fn round_f16(values: &[f32]) -> Vec<f32> {
    values.iter().map(|v| f16::from_f32(*v).to_f32()).collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn norm(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

fn probe_ids() -> Vec<u32> {
    (0..12).map(|i| ((i * 5 + 2) % VOCAB) as u32).collect()
}

fn logits(gpu: &Gpu, model: &Lfm2Model) -> Vec<f32> {
    host(
        gpu,
        &model.forward(&gpu.engine, &probe_ids(), 0, None, None),
    )
}

fn grad_values(gpu: &Gpu, t: &Tensor) -> Option<Vec<f32>> {
    t.grad
        .borrow()
        .as_ref()
        .map(|g| pollster::block_on(g.to_vec(&gpu.ctx)).expect("GPU readback"))
}

fn train_steps(trainer: &mut Trainer, params: &[Tensor], steps: usize) -> Vec<f32> {
    let seq = pattern_sequence();
    (0..steps)
        .map(|_| {
            let stats = trainer
                .train_step(&seq[..seq.len() - 1], &seq[1..], params)
                .expect("step");
            assert!(stats.loss.is_finite());
            stats.loss
        })
        .collect()
}

/// `a @ b` in f64 for row-major `a` `[m, k]` and `b` `[k, n]`.
fn mm(a: &[f64], b: &[f64], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
        }
    }
    out
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; a.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    out
}

fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().map(|v| f64::from(*v)).collect()
}

/// The largest `|actual - expected| - atol - rtol * |expected|`; at most zero
/// when every element passes.
fn excess(actual: &[f32], expected: &[f64], atol: f64, rtol: f64) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (f64::from(*a) - e).abs() - atol - rtol * e.abs())
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The matmul against the f16 copy, its input gradient and its weight
/// gradient equal an f64 product on the f16-rounded weight (for the first
/// two) and on the exact weight (for the weight gradient, which never reads
/// the copy).
///
/// The sums have 16 terms of size at most 1 in f32, so the GPU differs from
/// f64 by about 1e-6; a tolerance of 2e-5 plus 2e-5 relative is an order of
/// magnitude above that. Rounding the weight to f16 moves an output by about
/// 4e-4 (relative error 2^-11 per weight, 16 terms), so the same outputs
/// computed on the unrounded weight would fail the tolerance: the second
/// check proves the copy is read. Cooperative matrices round the f32 inputs
/// to f16 as well, which needs a loose tolerance (5e-3).
#[test]
#[ignore = "needs a GPU"]
fn half_matmul_matches_an_f64_reference_on_rounded_weights() {
    let gpu = gpu();
    let (m, k, n) = (6, 16, 10);
    let xs = pseudo_random(m * k, 11, 1.0);
    let ws = pseudo_random(k * n, 12, 1.0);
    let gs = pseudo_random(m * n, 13, 1.0);
    let x = Tensor::new(gpu.ctx.clone(), UnifiedTensor::new(&gpu.ctx, &xs, &[m, k]));
    let w = Tensor::new(gpu.ctx.clone(), UnifiedTensor::new(&gpu.ctx, &ws, &[k, n]));
    let half = UnifiedTensor::zeros_f16(&gpu.ctx, &[k, n]);
    gpu.engine
        .kv_store_f16(&gpu.ctx, &w.data, &half, 0)
        .expect("f16 copy");

    let y = Tensor::matmul_half(&x, &w, &half, &gpu.engine);
    *y.grad.borrow_mut() = Some(UnifiedTensor::new(&gpu.ctx, &gs, &[m, n]));
    y.backward(&gpu.engine);

    // The cooperative kernel is on by default for Vulkan NVIDIA and stages `a` in f16.
    let (atol, rtol) = if gpu.engine.coop_matmul_active() {
        (5e-3, 5e-3)
    } else {
        (2e-5, 2e-5)
    };
    let rounded = widen(&round_f16(&ws));
    let exact = widen(&ws);
    let (xd, gd) = (widen(&xs), widen(&gs));

    let forward_ref = mm(&xd, &rounded, (m, k, n));
    let forward = host(&gpu, &y);
    let over = excess(&forward, &forward_ref, atol, rtol);
    assert!(over <= 0.0, "forward is off by {over} beyond tolerance");
    let unrounded_ref = mm(&xd, &exact, (m, k, n));
    let moved = forward
        .iter()
        .zip(&unrounded_ref)
        .map(|(a, e)| (f64::from(*a) - e).abs())
        .fold(0.0, f64::max);
    assert!(
        moved > 5e-5,
        "the output equals the unrounded product (largest gap {moved}), so the f16 copy was not read"
    );

    let grad_x_ref = mm(&gd, &transpose(&rounded, k, n), (m, n, k));
    let grad_x = grad_values(&gpu, &x).expect("x gradient");
    let over = excess(&grad_x, &grad_x_ref, atol, rtol);
    assert!(over <= 0.0, "grad x is off by {over} beyond tolerance");

    let grad_w_ref = mm(&transpose(&xd, m, k), &gd, (k, m, n));
    let grad_w = grad_values(&gpu, &w).expect("w gradient");
    assert_eq!(grad_w.len(), k * n);
    let over = excess(&grad_w, &grad_w_ref, atol, rtol);
    assert!(over <= 0.0, "grad w is off by {over} beyond tolerance");
}

/// `enable_half_weights` makes a copy of every linear weight of every layer
/// and of the head, holding the f16 rounding of the master; a frozen model
/// gets none; a second call makes the same copies again.
#[test]
#[ignore = "needs a GPU"]
fn the_f16_copies_cover_every_trainable_linear() {
    let dir = TempDir::new("mixed-coverage");
    write_tiny_llama(dir.path());
    let gpu = gpu();

    let mut model = build(&gpu, dir.path());
    let made = model.enable_half_weights(&gpu.engine).expect("enable");
    // q, k, v, o, gate, up and down in every layer, and the head.
    assert_eq!(made, LAYERS * 7 + 1);
    let head = model.lm_head.half.as_ref().expect("head copy");
    let master = host(&gpu, &model.lm_head.weight);
    let copy = pollster::block_on(head.to_vec_widened(&gpu.ctx)).expect("readback");
    assert_eq!(copy, round_f16(&master), "the copy is the f16 rounding");
    assert_eq!(model.enable_half_weights(&gpu.engine).expect("again"), made);

    let mut frozen = {
        let config = ModelLoader::load_config(dir.path().join("config.json")).expect("config");
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir.path()).expect("weights");
        Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .with_f16_weights(false)
            .build()
            .expect("build")
    };
    assert_eq!(frozen.enable_half_weights(&gpu.engine).expect("frozen"), 0);
    assert!(frozen.lm_head.half.is_none());
}

/// One forward and backward of the f16-mixed model against the f32 model
/// from the same checkpoint.
///
/// The only difference is that the linear weights are read rounded to f16,
/// a relative error of at most 2^-11 (4.9e-4) per weight. Through two layers
/// that moves the loss by well under 1e-2 relative and the gradients by a
/// relative L2 error of about 1e-3, so 1e-2 globally and 5e-2 per tensor
/// (for tensors with at least 1% of the largest norm, where a few elements
/// near zero dominate the ratio) leave a safe margin while a wrong backward
/// (a transposed product, a missing term) is off by order 1. The gradients
/// must also differ somewhere, or the mixed path was not taken.
#[test]
#[ignore = "needs a GPU"]
fn mixed_gradients_match_f32_within_f16_rounding() {
    let dir = TempDir::new("mixed-grads");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let reference = build(&gpu, dir.path());
    let mixed = build_mixed(&gpu, dir.path());
    let seq = pattern_sequence();
    let (ids, targets) = (&seq[..seq.len() - 1], &seq[1..]);
    let mask = vec![1u8; ids.len()];

    let mut values = Vec::new();
    for model in [&reference, &mixed] {
        let logits = model.forward(&gpu.engine, ids, 0, None, None);
        let loss = masked_cross_entropy(&logits, targets, &mask, &gpu.engine).expect("loss");
        loss.tensor.backward(&gpu.engine);
        values.push(loss.value);
    }
    let relative = ((values[0] - values[1]) / values[0]).abs();
    assert!(
        relative < 1e-2,
        "first loss {} against {}",
        values[0],
        values[1]
    );

    let (named_ref, named_mixed) = (trainable(&reference), trainable(&mixed));
    assert_eq!(named_ref.len(), named_mixed.len());
    let mut pairs = Vec::new();
    for ((name, a), (other, b)) in named_ref.iter().zip(&named_mixed) {
        assert_eq!(name, other);
        let (ga, gb) = (grad_values(&gpu, a), grad_values(&gpu, b));
        assert_eq!(ga.is_some(), gb.is_some(), "{name}: a gradient on one side");
        if let (Some(ga), Some(gb)) = (ga, gb) {
            pairs.push((name.clone(), ga, gb));
        }
    }
    assert!(!pairs.is_empty());
    let largest = pairs
        .iter()
        .map(|(_, a, _)| norm(a))
        .fold(0.0_f64, f64::max);
    let (mut diff_sq, mut ref_sq, mut any_difference) = (0.0_f64, 0.0_f64, false);
    for (name, ga, gb) in &pairs {
        let diff: Vec<f32> = ga.iter().zip(gb).map(|(a, b)| a - b).collect();
        if diff.iter().any(|d| *d != 0.0) {
            any_difference = true;
        }
        diff_sq += norm(&diff).powi(2);
        ref_sq += norm(ga).powi(2);
        if norm(ga) >= 0.01 * largest {
            let error = norm(&diff) / norm(ga);
            assert!(error < 5e-2, "{name}: relative gradient error {error}");
        }
    }
    let global = (diff_sq / ref_sq).sqrt();
    assert!(global < 1e-2, "global relative gradient error {global}");
    assert!(
        any_difference,
        "identical gradients: the f16 copies are unused"
    );
}

/// After optimizer steps the f16 copies follow the f32 masters.
///
/// Three AdamW steps at 1e-2 move every weight by about 1e-2, far more than
/// the f16 rounding. The reference is an f32 model whose projection weights
/// are the f16 rounding (by `half::f16`) of the trained masters. It must give
/// the logits of the mixed model, up to f32 summation order (1e-4 on logits
/// of order 1); a copy that was not refreshed would be off by about 1e-2 per
/// weight.
#[test]
#[ignore = "needs a GPU"]
fn the_copies_follow_the_masters_after_each_step() {
    let dir = TempDir::new("mixed-refresh");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let before = logits(&gpu, &build(&gpu, dir.path()));
    let mixed = build_mixed(&gpu, dir.path());
    let named = trainable(&mixed);
    let params = tensors(&named);
    let mut trained = trainer(&gpu, mixed, 1e-2);
    train_steps(&mut trained, &params, 3);

    let reference = build(&gpu, dir.path());
    let by_name = reference.named_params();
    for (name, master) in &named {
        let values = host(&gpu, master);
        let values = if has_half_copy(name) {
            round_f16(&values)
        } else {
            values
        };
        by_name[name].data.write_data(&gpu.ctx, &bytes(&values));
    }
    let after = logits(&gpu, &trained.model);
    assert!(
        max_abs_diff(&after, &before) > 1e-3,
        "training changed nothing"
    );
    let gap = max_abs_diff(&after, &logits(&gpu, &reference));
    // The cooperative matmul (on by default for Vulkan NVIDIA and Apple GPUs)
    // runs the mixed model's f16 projections with activations staged in f16,
    // and the f32 reference does not; that gap was 3.0e-3 on GitHub's Apple
    // runner (4 December 2026).
    let limit = if gpu.engine.coop_matmul_active() {
        1e-2
    } else {
        1e-4
    };
    assert!(
        gap < limit,
        "mixed logits differ from the reference by {gap}"
    );
}

/// Both precisions learn the pattern and end close to each other.
///
/// Thirty AdamW steps at 1e-2 on the pattern sequence. The first losses
/// differ only by the f16 rounding of the weights (within 1%). Each run must
/// lose at least 20% of its first loss, and the final losses must be within
/// 15% of the first loss of each other: the per-step updates (about 1e-2)
/// are far above the rounding (about 5e-4 relative), so the two paths stay
/// together over this many steps.
#[test]
#[ignore = "needs a GPU"]
fn both_precisions_lower_the_loss_and_end_close() {
    let dir = TempDir::new("mixed-curve");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let mut curves = Vec::new();
    for mixed in [false, true] {
        let model = if mixed {
            build_mixed(&gpu, dir.path())
        } else {
            build(&gpu, dir.path())
        };
        let params = tensors(&trainable(&model));
        let mut trained = trainer(&gpu, model, 1e-2);
        curves.push(train_steps(&mut trained, &params, 30));
    }
    let (plain, mixed) = (&curves[0], &curves[1]);
    let first = plain[0];
    assert!(
        ((plain[0] - mixed[0]) / first).abs() < 1e-2,
        "first losses {} and {}",
        plain[0],
        mixed[0]
    );
    for (label, curve) in [("f32", plain), ("f16-mixed", mixed)] {
        let last = curve[curve.len() - 1];
        assert!(
            last < 0.8 * curve[0],
            "{label}: loss {} to {last}",
            curve[0]
        );
    }
    let gap = (plain[29] - mixed[29]).abs();
    assert!(
        gap < 0.15 * first,
        "final losses {} and {}",
        plain[29],
        mixed[29]
    );
}

/// A gradient overflow skips the step, halves the scale and changes no
/// weight; the next step is the one a fresh run would take.
///
/// A scale of 1e30 makes the squared gradient norm overflow f32, which is a
/// deterministic overflow. Halving 1e30 is exact in f32 (5e29). The step
/// after the skip uses the normal scale, and with unchanged weights and
/// optimizer state it must equal the first step of a fresh run (1e-6: both
/// run the same kernels on the same inputs).
#[test]
#[ignore = "needs a GPU"]
fn an_overflow_skips_the_step_and_leaves_the_weights() {
    let dir = TempDir::new("mixed-overflow");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let seq = pattern_sequence();
    let (ids, targets) = (&seq[..seq.len() - 1], &seq[1..]);

    let model = build_mixed(&gpu, dir.path());
    let named = trainable(&model);
    let params = tensors(&named);
    let snapshot = |gpu: &Gpu| -> Vec<Vec<f32>> { params.iter().map(|t| host(gpu, t)).collect() };
    let initial = snapshot(&gpu);
    let mut skipping =
        trainer(&gpu, model, 1e-2).with_grad_scaler(GradScaler::with_params(1e30, 2.0, 0.5, 2000));
    let stats = skipping.train_step(ids, targets, &params).expect("step");
    assert!(
        !stats.optimizer_step,
        "the overflowing step must be skipped"
    );
    let scaler = skipping.scaler.as_ref().expect("scaler");
    assert_eq!(scaler.skipped_steps(), 1);
    assert_eq!(scaler.scale_factor(), 5e29);
    assert_eq!(snapshot(&gpu), initial, "a skipped step changed a weight");
    assert_eq!(skipping.optimizer_steps(), 0);

    skipping.scaler = Some(GradScaler::new());
    let stats = skipping.train_step(ids, targets, &params).expect("step");
    assert!(stats.optimizer_step);

    let fresh_model = build_mixed(&gpu, dir.path());
    let fresh_params = tensors(&trainable(&fresh_model));
    let mut fresh = trainer(&gpu, fresh_model, 1e-2).with_grad_scaler(GradScaler::new());
    let stats = fresh.train_step(ids, targets, &fresh_params).expect("step");
    assert!(stats.optimizer_step);
    for ((name, _), (after_skip, after_fresh)) in named.iter().zip(
        params
            .iter()
            .zip(&fresh_params)
            .map(|(a, b)| (host(&gpu, a), host(&gpu, b))),
    ) {
        let gap = max_abs_diff(&after_skip, &after_fresh);
        assert!(gap <= 1e-6, "{name}: {gap} after a skipped step");
    }
}
