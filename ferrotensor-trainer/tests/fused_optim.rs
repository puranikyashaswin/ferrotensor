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
use ferrotensor_autograd::{
    is_muon_param, muon_scale, AdamW, FlatGrads, Muon, Optimizer, Tensor, MUON_LR, MUON_MOMENTUM,
};
use ferrotensor_backend::{UnifiedTensor, WgpuContext};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::{masked_cross_entropy, GradScaler, Trainer};
use std::fmt::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

const LR: f32 = 1e-2;
const STEPS: usize = 5;

/// A clip norm far below the tiny model's gradient norm, so every step clips.
const CLIP: f32 = 1e-3;

/// The first loss scale of [`scaled_trainer`].
const SCALE: f32 = 1024.0;

/// How far one optimizer step may be from the same step in f64.
const STEP_ERROR: f64 = 1e-6;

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
/// adapters with clipping on, with no buffer kept for reuse. With `split` the
/// fused step keeps two dispatches a tensor.
fn counts(dir: &Path, fused: bool, split: bool) -> Vec<(u64, u64)> {
    let gpu = gpu();
    if split {
        gpu.engine.keep_two_adamw_dispatches();
    }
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
/// fused step is a norm and an update per adapter and makes neither buffer;
/// where it keeps two dispatches, each adapter adds one for the scaled copy of
/// its gradient.
/// Forward and backward are the same in both.
#[test]
#[ignore = "needs a GPU"]
fn a_fused_step_makes_no_temporary_buffers() {
    let dir = TempDir::new("fused-counts");
    write_tiny_llama(dir.path());
    let exact = {
        let gpu = gpu();
        gpu.engine.fused_adamw_is_exact(&gpu.ctx)
    };
    let standard = counts(dir.path(), false, false);
    let fused = counts(dir.path(), true, false);
    let split = counts(dir.path(), true, true);
    for step in 0..2 {
        let (standard_dispatches, standard_buffers) = standard[step];
        let (dispatches, buffers) = fused[step];
        assert_eq!(split[step].0 - standard_dispatches, 3 * 16 - 3, "split");
        if exact {
            assert_eq!(dispatches - standard_dispatches, 2 * 16 - 3, "dispatches");
            assert_eq!(standard_buffers - buffers, 2, "buffers");
        } else {
            assert_eq!(dispatches, split[step].0, "dispatches");
        }
    }
}

/// Where one dispatch does not give the bits of the two, the fused step scales
/// a copy of each gradient in its own dispatch and ends with the bits of the
/// standard step.
#[test]
#[ignore = "needs a GPU"]
fn two_dispatches_a_tensor_give_the_standard_bits() {
    let dir = TempDir::new("fused-split");
    write_tiny_llama(dir.path());
    let train = |fused| {
        let gpu = gpu();
        gpu.engine.keep_two_adamw_dispatches();
        let (model, named) = build(&gpu, dir.path(), Weights::All);
        let adamw = optimizer(&gpu, Kind::AdamW, &named);
        let (names, params): (Vec<String>, Vec<Tensor>) = named.into_iter().unzip();
        let mut trainer = scaled_trainer(&gpu, model, adamw, fused).with_clip_grad_norm(CLIP);
        let losses = (0..STEPS)
            .map(|_| train_one(&gpu, &mut trainer, &params))
            .collect();
        finish(&gpu, names, &params, losses)
    };
    assert_close(&train(true), &train(false), 0.0, "two dispatches a tensor");
}

/// The loss and the gradient norm of a step come back in one readback, so the
/// host waits for the GPU once per optimizer step.
#[test]
#[ignore = "needs a GPU"]
fn an_optimizer_step_reads_back_once() {
    let dir = TempDir::new("fused-readbacks");
    write_tiny_llama(dir.path());
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);
    for fused in [false, true] {
        let gpu = gpu();
        // The probe of the fused kernel reads back too, once per engine.
        gpu.engine.fused_adamw_is_exact(&gpu.ctx);
        let model = build_model(&gpu, dir.path());
        let (_, params) = sorted_lora_params(&model);
        let expected = {
            let logits = model.forward(&gpu.engine, input, 0, None, None);
            masked_cross_entropy(&logits, target, &vec![1; target.len()], &gpu.engine)
                .expect("supervised tokens")
                .value
        };
        let mut trainer = trainer(&gpu, model, LR)
            .with_clip_grad_norm(CLIP)
            .with_fused_optim(fused);
        let before = gpu.ctx.gpu_counters();
        let stats = trainer.train_step(input, target, &params).expect("step");
        let readbacks = gpu.ctx.gpu_counters().since(&before).readbacks;
        assert_eq!(readbacks, 1, "fused {fused}");
        assert!(
            (stats.loss - expected).abs() <= 1e-5 * expected,
            "fused {fused}: loss {} and not {expected}",
            stats.loss
        );
        assert!(stats.grad_norm.is_some_and(|norm| norm > CLIP));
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

/// Weights in f64: per step, per parameter.
type Exact = Vec<Vec<Vec<f64>>>;

/// What one optimizer step read and wrote, one vector per parameter.
struct Seen {
    before: Vec<Vec<f32>>,
    /// `param.grad` at the call.
    grads: Vec<Vec<f32>>,
    /// The packed gradients of a flat step, which it reads instead.
    packed: Option<Vec<Vec<f32>>>,
    after: Vec<Vec<f32>>,
}

/// Hands every call to `inner` and keeps what each step read and wrote.
struct Recorder {
    ctx: Arc<WgpuContext>,
    inner: Box<dyn Optimizer>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Recorder {
    fn read(&self, tensor: &UnifiedTensor) -> Vec<f32> {
        pollster::block_on(tensor.to_vec(&self.ctx)).expect("GPU readback")
    }

    /// The weights and the gradients of `params`.
    fn at_call(&self, params: &[Tensor]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        params
            .iter()
            .map(|p| {
                let grad = p.grad.borrow().clone().expect("a gradient");
                (self.read(&p.data), self.read(&grad))
            })
            .unzip()
    }

    fn keep(&self, params: &[Tensor], mut seen: Seen) {
        seen.after = params.iter().map(|p| self.read(&p.data)).collect();
        self.seen.lock().expect("recorder").push(seen);
    }
}

impl Optimizer for Recorder {
    fn step(&mut self, params: &[Tensor]) {
        self.try_step(params).expect("step");
    }

    fn try_step(&mut self, params: &[Tensor]) -> Result<(), String> {
        let (before, grads) = self.at_call(params);
        self.inner.try_step(params)?;
        let (packed, after) = (None, Vec::new());
        self.keep(
            params,
            Seen {
                before,
                grads,
                packed,
                after,
            },
        );
        Ok(())
    }

    fn step_flat(&mut self, params: &[Tensor], flat: &FlatGrads) -> Result<(), String> {
        let (before, grads) = self.at_call(params);
        let all = self.read(&flat.data);
        let sizes = flat.layout.sizes().iter().enumerate();
        let packed = sizes
            .map(|(i, &n)| all[flat.layout.offset(i)..][..n].to_vec())
            .collect();
        self.inner.step_flat(params, flat)?;
        let (packed, after) = (Some(packed), Vec::new());
        self.keep(
            params,
            Seen {
                before,
                grads,
                packed,
                after,
            },
        );
        Ok(())
    }

    fn zero_grad(&mut self, params: &[Tensor]) {
        self.inner.zero_grad(params);
    }

    fn supports_flat_step(&self) -> bool {
        self.inner.supports_flat_step()
    }

    fn supports_fused_step(&self) -> bool {
        self.inner.supports_fused_step()
    }

    fn set_lr(&mut self, lr: f32) {
        self.inner.set_lr(lr);
    }
}

/// `a` (`rows` by `k`) times `b` (`k` by `cols`), row-major.
fn matmul(a: &[f64], b: &[f64], rows: usize, k: usize, cols: usize) -> Vec<f64> {
    let cell = |i: usize, j: usize| (0..k).map(|p| a[i * k + p] * b[p * cols + j]).sum();
    (0..rows * cols).map(|n| cell(n / cols, n % cols)).collect()
}

/// The transpose of `a` (`rows` by `cols`).
fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|n| a[n % rows * cols + n / rows])
        .collect()
}

/// Muon's update direction for `u` (`rows` by `cols`) in f64: the norm divided
/// out, then five times `X = a X + (b A + c A A) X` with `A = X X^T`, on the
/// short side.
fn newton_schulz(u: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let [a, b, c] = [3.4445f32, -4.775, 2.0315].map(f64::from);
    let norm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x: Vec<f64> = u.iter().map(|v| v / (norm + 1e-7)).collect();
    let (short, long) = (rows.min(cols), rows.max(cols));
    if rows > cols {
        x = transpose(&x, rows, cols);
    }
    for _ in 0..5 {
        let gram = matmul(&x, &transpose(&x, short, long), short, long, short);
        let square = matmul(&gram, &gram, short, short, short);
        let poly: Vec<f64> = gram
            .iter()
            .zip(&square)
            .map(|(g, gg)| b * g + c * gg)
            .collect();
        let step = matmul(&poly, &x, short, short, long);
        x = x.iter().zip(&step).map(|(x, y)| a * x + y).collect();
    }
    if rows > cols {
        x = transpose(&x, short, long);
    }
    x
}

fn norm_of(grads: &[Vec<f64>]) -> f64 {
    grads.iter().flatten().map(|g| g * g).sum::<f64>().sqrt()
}

/// What each step of the swapped run should have written, in f64: two steps of
/// AdamW (decay 0.1), then Muon over its matrices at its own rate and its own
/// AdamW (decay 0.01) over the rest, both new at the swap. A step starts from the weights
/// the run held, so the difference from the run is the error of that step.
/// Also checks that the gradients of each step have the clip norm.
fn reference(seen: &[Seen], params: &[(String, Vec<usize>)], fused: bool) -> Exact {
    let (lr, mu) = (f64::from(LR), f64::from(MUON_MOMENTUM));
    let (beta1, beta2) = (f64::from(0.9f32), f64::from(0.999f32));
    let zeros: Vec<Vec<f64>> = seen[0].before.iter().map(|w| vec![0.0; w.len()]).collect();
    let (mut m, mut v) = (zeros.clone(), zeros.clone());
    let mut all = Vec::new();
    for (step, seen) in seen.iter().enumerate() {
        let swapped = step >= 2;
        if step == 2 {
            (m, v) = (zeros.clone(), zeros.clone());
        }
        let read = seen.packed.as_ref().unwrap_or(&seen.grads);
        let mut grads: Vec<Vec<f64>> = read
            .iter()
            .map(|g| g.iter().copied().map(f64::from).collect())
            .collect();
        if fused && !swapped {
            // The kernel read the raw gradients: the factor it should have had.
            let scale = f64::from(SCALE) * f64::from(1u32 << step);
            let factor = f64::from(CLIP) / (norm_of(&grads) / scale + 1e-6) / scale;
            grads.iter_mut().flatten().for_each(|g| *g *= factor);
        }
        let clipped = norm_of(&grads) / f64::from(CLIP);
        assert!(
            (clipped - 1.0).abs() < 1e-3,
            "step {step}, fused {fused}: the gradient norm is {clipped} times the clip norm"
        );
        let mut after = Vec::new();
        for (i, (name, shape)) in params.iter().enumerate() {
            let weights = seen.before[i].iter().copied().map(f64::from);
            if swapped && is_muon_param(name, shape) {
                for (m, g) in m[i].iter_mut().zip(&grads[i]) {
                    *m = mu * *m + g;
                }
                let nesterov: Vec<f64> = grads[i]
                    .iter()
                    .zip(&m[i])
                    .map(|(g, m)| g + mu * m)
                    .collect();
                // The matrices step at Muon's own rate; no schedule changes it here.
                let muon_lr = f64::from(MUON_LR);
                let rate = muon_lr * f64::from(muon_scale(shape[0], shape[1]));
                let keep = 1.0 - muon_lr * f64::from(0.01f32);
                let update = newton_schulz(&nesterov, shape[0], shape[1]);
                after.push(
                    weights
                        .zip(update)
                        .map(|(w, o)| w * keep - rate * o)
                        .collect(),
                );
                continue;
            }
            let t = if swapped { step - 1 } else { step + 1 } as i32;
            let decay = match (shape.len(), swapped) {
                (1, _) => 0.0,
                (_, false) => f64::from(0.1f32),
                (_, true) => f64::from(0.01f32),
            };
            let moments = m[i].iter_mut().zip(&mut v[i]);
            let stepped = weights.zip(&grads[i]).zip(moments).map(|((w, g), (m, v))| {
                *m = beta1 * *m + (1.0 - beta1) * g;
                *v = beta2 * *v + (1.0 - beta2) * g * g;
                let m_hat = *m / (1.0 - beta1.powi(t));
                let v_hat = *v / (1.0 - beta2.powi(t));
                w - lr * (m_hat / (v_hat.sqrt() + f64::from(1e-8f32)) + decay * w)
            });
            after.push(stepped.collect());
        }
        all.push(after);
    }
    all
}

/// The largest magnitude in `values`.
fn largest(values: impl Iterator<Item = f32>) -> f32 {
    values.fold(0.0, |most, v| most.max(v.abs()))
}

/// The fused and the standard run next to each other and to f64: per step how
/// far apart they are, then per tensor the element where they are furthest
/// apart and each run's largest error. Also the tensors where a step is more
/// than `STEP_ERROR` from f64.
fn side_by_side(
    params: &[(String, Vec<usize>)],
    [fused, standard]: [&[Seen]; 2],
    [f64_fused, f64_standard]: [&Exact; 2],
) -> (String, Vec<String>) {
    let mut table = String::new();
    let difference = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        let pairs = a.iter().flatten().zip(b.iter().flatten());
        largest(pairs.map(|(a, b)| a - b))
    };
    for (step, (a, b)) in fused.iter().zip(standard).enumerate() {
        writeln!(
            table,
            "step {step}: the gradients read are {:.1e} apart (of the largest), \
             the weights written {:.1e}",
            difference(&a.grads, &b.grads) / largest(b.grads.iter().flatten().copied()),
            difference(&a.after, &b.after),
        )
        .expect("write to a string");
    }
    let mut off = Vec::new();
    for (i, (name, _)) in params.iter().enumerate() {
        let elements = fused[0].after[i].len();
        let spots = (0..STEPS).flat_map(|s| (0..elements).map(move |k| (s, k)));
        let pair = |(s, k): (usize, usize)| (fused[s].after[i][k], standard[s].after[i][k]);
        let apart = |spot| (pair(spot).0 - pair(spot).1).abs();
        let relative = spots.clone().fold(0.0f32, |most, spot| {
            let size = pair(spot).1.abs().max(f32::MIN_POSITIVE);
            most.max(apart(spot) / size)
        });
        let worst = |run: &[Seen], want: &Exact| {
            spots
                .clone()
                .fold((0.0, 0.0), |(abs, rel): (f64, f64), (s, k)| {
                    let error = (f64::from(run[s].after[i][k]) - want[s][i][k]).abs();
                    // A weight that is not a number is off too.
                    let error = if error.is_nan() { f64::INFINITY } else { error };
                    let size = want[s][i][k].abs().max(f64::MIN_POSITIVE);
                    (abs.max(error), rel.max(error / size))
                })
        };
        let (s, k) = spots
            .clone()
            .max_by(|&a, &b| apart(a).total_cmp(&apart(b)))
            .expect("elements");
        let (fused_abs, fused_rel) = worst(fused, f64_fused);
        let (standard_abs, standard_rel) = worst(standard, f64_standard);
        writeln!(
            table,
            "{name}: apart {:.1e} ({relative:.1e} relative), most after step {s} at {k}: \
             fused {} (f64 {}), standard {} (f64 {}); from f64 at most: \
             fused {fused_abs:.1e} ({fused_rel:.1e} relative), \
             standard {standard_abs:.1e} ({standard_rel:.1e} relative)",
            apart((s, k)),
            pair((s, k)).0,
            f64_fused[s][i][k],
            pair((s, k)).1,
            f64_standard[s][i][k],
        )
        .expect("write to a string");
        if fused_abs.max(standard_abs) > STEP_ERROR {
            off.push(name.clone());
        }
    }
    (table, off)
}

/// Muon put in place of AdamW after two fused steps gets gradients that the
/// trainer has unscaled and clipped itself, and trains as the standard run
/// does. Each step of both runs is also held against the same step in f64,
/// and the table printed first, which cargo test shows when the test fails,
/// has both runs next to it.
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
        let seen = Arc::new(Mutex::new(Vec::new()));
        let recorded = |inner| -> Box<dyn Optimizer> {
            Box::new(Recorder {
                ctx: gpu.ctx.clone(),
                inner,
                seen: Arc::clone(&seen),
            })
        };
        let mut next = Some(recorded(Box::new(muon(&gpu, &named))));
        let adamw = recorded(optimizer(&gpu, Kind::AdamW, &named));
        let shapes: Vec<(String, Vec<usize>)> = named
            .iter()
            .map(|(name, p)| (name.clone(), p.data.shape.clone()))
            .collect();
        let (names, params): (Vec<String>, Vec<Tensor>) = named.into_iter().unzip();
        let mut trainer = scaled_trainer(&gpu, model, adamw, fused).with_clip_grad_norm(CLIP);
        let losses = (0..STEPS)
            .map(|step| {
                if step == 2 {
                    trainer.optimizer = next.take().expect("one swap");
                }
                train_one(&gpu, &mut trainer, &params)
            })
            .collect();
        let seen = std::mem::take(&mut *seen.lock().expect("recorder"));
        assert_eq!(seen.len(), STEPS);
        (finish(&gpu, names, &params, losses), seen, shapes)
    };
    let (fused, fused_seen, params) = swapped(true);
    let (standard, standard_seen, _) = swapped(false);
    let (table, off) = side_by_side(
        &params,
        [&fused_seen, &standard_seen],
        [
            &reference(&fused_seen, &params, true),
            &reference(&standard_seen, &params, false),
        ],
    );
    println!("{table}");
    assert!(
        off.is_empty(),
        "more than {STEP_ERROR:e} from f64 in one step: {off:?}"
    );
    assert_close(&fused, &standard, 1e-6, "swapped");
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
