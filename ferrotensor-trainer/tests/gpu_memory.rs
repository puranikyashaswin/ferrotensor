//! GPU memory accounting on the tiny model: the report's categories add up,
//! the frozen weights come out at their exact size, turning the report on
//! changes nothing about training, and dropped buffers are counted as
//! awaiting the GPU until the context waits for it.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test gpu_memory -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::memory::{wgpu_buffer_size, MemorySnapshot};
use ferrotensor_backend::pool::DEFAULT_MAX_POOLED_BYTES;
use ferrotensor_backend::{FlatLayout, MemoryCategory, UnifiedTensor};
use ferrotensor_graph::ClassifierHead;
use ferrotensor_trainer::memory::{tag_trainable, MemoryRecorder};
use ferrotensor_trainer::{padded_length, ClassifierTrainer, PreferencePair, TrainError};
use std::io::Write as _;

/// Bytes wgpu allocates for `n` values stored as f32.
fn f32_bytes(n: usize) -> u64 {
    wgpu_buffer_size(n as u64 * 4)
}

/// Bytes wgpu allocates for `n` values stored as f16: packed two per word,
/// padded to whole 32-bit words (`UnifiedTensor::from_f32_as_f16`).
fn f16_bytes(n: usize) -> u64 {
    wgpu_buffer_size((n as u64 * 2).next_multiple_of(4).max(4))
}

/// Frozen weights of `write_tiny_llama` built with f16 weights:
/// `(total, of which f16)`. Linear layers and the frozen
/// embedding are f16; the norms stay f32. The tied head reads the embedding
/// table, so it adds no tensor of its own.
fn tiny_base_weight_bytes() -> (u64, u64) {
    let kv = HIDDEN / HEADS * KV_HEADS;
    let linears = [
        HIDDEN * HIDDEN, // q
        kv * HIDDEN,     // k
        kv * HIDDEN,     // v
        HIDDEN * HIDDEN, // o
        FFN * HIDDEN,    // gate
        FFN * HIDDEN,    // up
        HIDDEN * FFN,    // down
    ];
    let f16: u64 = LAYERS as u64 * linears.iter().map(|&n| f16_bytes(n)).sum::<u64>()
        + f16_bytes(VOCAB * HIDDEN); // embedding, which the tied head reads
    let f32 = LAYERS as u64 * 2 * f32_bytes(HIDDEN) // two norms per layer
        + f32_bytes(HIDDEN); // final norm
    (f16 + f32, f16)
}

/// LoRA A `[in, r]` and B `[r, out]` on q/k/v/o, f32.
fn tiny_lora_bytes() -> u64 {
    let r = lora_config().rank;
    let kv = HIDDEN / HEADS * KV_HEADS;
    let per_layer: u64 = [
        (HIDDEN, HIDDEN),
        (HIDDEN, kv),
        (HIDDEN, kv),
        (HIDDEN, HIDDEN),
    ]
    .iter()
    .map(|&(i, o)| f32_bytes(i * r) + f32_bytes(r * o))
    .sum();
    LAYERS as u64 * per_layer
}

/// The f16 overflow counter of the cooperative-matrix kernels: one u32 on a
/// device that has them, whether or not they are routed.
fn counter_bytes(gpu: &Gpu) -> u64 {
    if gpu.ctx.cooperative_matrix().is_empty() {
        0
    } else {
        4
    }
}

fn assert_consistent(s: &MemorySnapshot) {
    let sum: u64 = s.categories.iter().map(|c| c.allocated_bytes).sum();
    assert_eq!(
        sum + s.pool_slack_bytes,
        s.live_bytes,
        "categories and pool slack must add up to the total"
    );
    assert!(s.logical_bytes <= sum);
}

fn print(text: &str) {
    // Written to the stream directly so it shows in the test log.
    let _ = std::io::stderr().write_all(text.as_bytes());
}

#[test]
#[ignore = "needs a GPU"]
fn memory_report_adds_up_and_does_not_change_training() {
    check_memory_report(false);
}

#[test]
#[ignore = "needs a GPU"]
fn memory_report_adds_up_with_the_fused_step() {
    check_memory_report(true);
}

/// Trains two steps with the report on and two with it off, with the standard
/// or the fused optimizer step.
fn check_memory_report(fused: bool) {
    let dir = TempDir::new("memory");
    write_tiny_llama(dir.path());
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);

    // With the report.
    let gpu_on = gpu();
    let mut recorder = MemoryRecorder::start(gpu_on.ctx.clone());
    let model = {
        let _tag = gpu_on.ctx.memory().scope(MemoryCategory::BaseWeights);
        build_model_with(&gpu_on, dir.path(), true)
    };
    let (_, params) = sorted_lora_params(&model);
    tag_trainable(&params);
    let load = recorder.record("after model load").clone();
    print(&load.to_table());

    let (base, base_f16) = tiny_base_weight_bytes();
    let lora = tiny_lora_bytes();
    for s in [&load.peak, &load.live] {
        assert_consistent(s);
        let b = s.category(MemoryCategory::BaseWeights);
        assert_eq!(b.allocated_bytes, base, "frozen weights");
        assert_eq!(b.f16_bytes, base_f16, "frozen f16 weights");
        assert_eq!(s.category(MemoryCategory::Trainable).allocated_bytes, lora);
    }
    assert_eq!(
        load.live.live_bytes - load.live.pool_slack_bytes,
        base + lora + counter_bytes(&gpu_on)
    );
    assert!(!load.peak.largest.is_empty());

    // The standard step keeps the AdamW moments in two flat buffers with every
    // tensor padded to a chunk boundary (see `FlatLayout`), so they are larger
    // than the adapters; the 16 toy tensors are far smaller than a chunk. The
    // fused step keeps two buffers of each tensor's own size.
    let sizes: Vec<usize> = params
        .iter()
        .map(|p| p.data.shape.iter().product())
        .collect();
    let moments = if fused {
        2 * sizes.iter().map(|&n| f32_bytes(n)).sum::<u64>()
    } else {
        2 * f32_bytes(FlatLayout::new(&sizes).expect("fits one buffer").total())
    };
    let mut trainer_on = trainer(&gpu_on, model, 1e-2).with_fused_optim(fused);
    let mut losses_on = Vec::new();
    for step in 1..=2 {
        gpu_on.ctx.memory().record_lifetimes();
        let stats = trainer_on.train_step(input, target, &params).expect("step");
        let log = gpu_on.ctx.memory().take_lifetimes().expect("a recording");
        assert!(stats.optimizer_step);
        losses_on.push(stats.loss);
        let r = recorder.record(format!("optimizer step {step}")).clone();
        print(&r.to_table());
        for s in [&r.peak, &r.overall_peak, &r.live] {
            assert_consistent(s);
            assert!(s.live_bytes > 0);
        }
        assert!(r.peak.live_bytes >= r.live.live_bytes);
        assert!(r.overall_peak.live_bytes >= r.peak.live_bytes);
        assert!(r.peak_held_bytes >= r.peak.live_bytes);
        assert!(r.overall_peak_held_bytes >= r.peak_held_bytes);
        assert!(r.overall_peak_held_bytes >= r.overall_peak.live_bytes);
        // Every dispatch drops a uniform buffer before the GPU runs it.
        assert!(
            r.peak_awaiting_gpu_bytes > 0,
            "dispatch buffers not counted"
        );
        assert!(r.overall_peak_awaiting_gpu_bytes >= r.peak_awaiting_gpu_bytes);
        assert!(r.peak_total_bytes >= r.peak_held_bytes);
        assert!(
            r.peak_total_bytes
                >= r.peak.live_bytes + r.peak.pool_idle_bytes + r.peak.awaiting_gpu_bytes
        );
        // The breakdown at the total peak is of that moment: it adds up.
        for (at, total) in [
            (&r.at_total_peak, r.peak_total_bytes),
            (&r.overall_at_total_peak, r.overall_peak_total_bytes),
        ] {
            assert_eq!(
                at.live_bytes + at.pool_idle_bytes + at.awaiting_gpu_bytes,
                total
            );
            let tensors: u64 = at.categories.iter().map(|c| c.allocated_bytes).sum();
            assert_eq!(tensors + at.pool_slack_bytes, at.live_bytes);
        }
        assert!(r.overall_peak_total_bytes >= r.peak_total_bytes);
        assert_eq!(r.live.awaiting_gpu_bytes, 0, "record waits for the GPU");
        assert_eq!(r.pool_cap_bytes, DEFAULT_MAX_POOLED_BYTES);
        // Backward released the graph, so the standard step's peak, which falls
        // in the optimizer step, holds nothing of the two passes but the
        // adapters' gradients. The fused step packs no copies and needs less than
        // backward, where its peak falls: in the last layer's MLP, before the
        // first gradient of an adapter.
        let rows = padded_length(input.len(), 1, 0);
        let counter = counter_bytes(&gpu_on);
        for category in MemoryCategory::ALL {
            let expected = match category {
                MemoryCategory::BaseWeights => (base, 9 * LAYERS + 2),
                MemoryCategory::Trainable => (lora, params.len()),
                MemoryCategory::Gradients if fused => (0, 0),
                MemoryCategory::Gradients => (lora, params.len()),
                // Two moments per adapter, which the first step has yet to make.
                MemoryCategory::OptimizerState if fused && step == 1 => (0, 0),
                MemoryCategory::OptimizerState if fused => (moments, 2 * params.len()),
                // Beside the moments the packed gradients and the new
                // weights, in the same padded layout.
                MemoryCategory::OptimizerState => (2 * moments, 4),
                // Unread graph inputs share the untracked one-element stub
                // rather than allocating per-edge pooled activation buffers.
                MemoryCategory::Activations if fused => (88_064, 28),
                // Gradients inside the MLP: one of rows x HIDDEN floats and
                // three of rows x FFN.
                MemoryCategory::BackwardScratch if fused => {
                    (f32_bytes(rows * HIDDEN) + 3 * f32_bytes(rows * FFN), 4)
                }
                // The loss of each position, kept for the stats, and the value
                // of the loss tensor.
                MemoryCategory::Loss if fused => (f32_bytes(input.len()) + f32_bytes(1), 2),
                MemoryCategory::Other => (counter, usize::from(counter > 0)),
                MemoryCategory::Activations
                | MemoryCategory::BackwardScratch
                | MemoryCategory::Loss
                | MemoryCategory::Staging => (0, 0),
            };
            let at_peak = r.peak.category(category);
            assert_eq!(
                (at_peak.allocated_bytes, at_peak.buffers as usize),
                expected,
                "{category:?} at the peak of step {step}"
            );
        }
        // The standard step's peak would look the same if the graph were dropped
        // as a whole after backward. Released, the logits and their gradient are
        // gone before the first gradient of an adapter is there.
        let of = |category| log.buffers.iter().filter(move |b| b.category == category);
        for category in [MemoryCategory::Activations, MemoryCategory::BackwardScratch] {
            assert!(of(category).next().is_some(), "{category:?} in no buffer");
        }
        let logits: Vec<u64> = of(MemoryCategory::Loss)
            .filter(|b| b.requested_bytes == f32_bytes(input.len() * VOCAB))
            .map(|b| b.death.expect("a logits buffer outlived the step").event)
            .collect();
        assert_eq!(logits.len(), 2, "the logits and their gradient");
        let first_gradient = of(MemoryCategory::Gradients)
            .filter_map(|b| b.birth.map(|birth| birth.event))
            .min()
            .expect("adapter gradients");
        assert!(
            logits.iter().all(|&death| death < first_gradient),
            "the logits, dropped at {logits:?}, outlived the birth of a gradient at \
             {first_gradient}"
        );
        // Between steps only the weights, adapters and the AdamW moments stay
        // live.
        let live = &r.live;
        assert_eq!(
            live.category(MemoryCategory::BaseWeights).allocated_bytes,
            base
        );
        assert_eq!(
            live.category(MemoryCategory::Trainable).allocated_bytes,
            lora
        );
        assert_eq!(
            live.category(MemoryCategory::OptimizerState)
                .allocated_bytes,
            moments
        );
        assert_eq!(
            live.live_bytes - live.pool_slack_bytes,
            base + lora + moments + counter_bytes(&gpu_on),
            "something else stayed live"
        );
    }
    let peak = recorder.reports[1].peak.clone();
    let grads = peak.category(MemoryCategory::Gradients).allocated_bytes;
    assert!(
        grads <= lora,
        "parameter gradients {grads} exceed the adapters {lora}"
    );
    print(&format!(
        "{}\n",
        serde_json::to_string(&recorder.to_json()).expect("json")
    ));
    recorder.stop();

    // Without it.
    let gpu_off = gpu();
    let model = build_model_with(&gpu_off, dir.path(), true);
    let (_, params) = sorted_lora_params(&model);
    let mut trainer_off = trainer(&gpu_off, model, 1e-2).with_fused_optim(fused);
    assert!(!gpu_off.ctx.memory().is_detailed());
    let losses_off: Vec<f32> = (0..2)
        .map(|_| {
            trainer_off
                .train_step(input, target, &params)
                .expect("step")
                .loss
        })
        .collect();

    let bits = |l: &[f32]| l.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&losses_on),
        bits(&losses_off),
        "the memory report changed the loss"
    );
}

/// Runs one pass of an accumulation window, first putting the given tensor in
/// the place of a weight.
type Pass<'a> = Box<dyn FnMut(Option<Tensor>) -> Result<(), TrainError> + 'a>;

/// A weight that ops made once, before the window, trains what it was made
/// from like one made anew for each pass, bit for bit.
#[test]
#[ignore = "needs a GPU"]
fn a_weight_made_once_trains_through_every_pass_of_a_window() {
    let dir = TempDir::new("made-weight");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = || build_model(&gpu, dir.path());
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);
    let pairs = &[
        PreferencePair::from_tokens(&seq[..8], &seq[8..14], &seq[14..22], 64)
            .expect("both sides fit"),
    ];

    let supervised = || -> Pass<'_> {
        let mut trainer = trainer(&gpu, model(), 0.0).with_grad_accum_steps(3);
        let (_, params) = sorted_lora_params(&trainer.model);
        Box::new(move |made| {
            if let Some(weight) = made {
                trainer.model.layers[0].operator_norm.weight = weight;
            }
            trainer.train_step(input, target, &params).map(drop)
        })
    };
    let preference = || -> Pass<'_> {
        let mut trainer = trainer(&gpu, model(), 0.0).with_grad_accum_steps(3);
        let (_, params) = sorted_lora_params(&trainer.model);
        Box::new(move |made| {
            if let Some(weight) = made {
                trainer.model.layers[0].operator_norm.weight = weight;
            }
            trainer.train_dpo(pairs, 0.1, &params).map(drop)
        })
    };
    let classifier = |in_head: bool| -> Pass<'_> {
        let (ctx, engine) = (gpu.ctx.clone(), gpu.engine.clone());
        let head = ClassifierHead::new_seeded(ctx.clone(), HIDDEN, 2, &[1, 2], 7);
        let mut trainer =
            ClassifierTrainer::new(model(), head, ctx, engine, 0.0, 0.0).with_grad_accum(3);
        Box::new(move |made| {
            let place = if in_head {
                &mut trainer.head.norms[0]
            } else {
                &mut trainer.model.layers[0].operator_norm.weight
            };
            if let Some(weight) = made {
                *place = weight;
            }
            trainer.train_batch(&[input], &[1]).map(drop)
        })
    };

    // Two passes of the three, so that no optimizer step clears the gradient.
    let gradient = |name: &str, mut pass: Pass<'_>, anew: bool| -> Vec<u32> {
        let ones = UnifiedTensor::new(&gpu.ctx, &[1.0; HIDDEN], &[HIDDEN]);
        let leaf = Tensor::new(gpu.ctx.clone(), ones);
        let make = || Tensor::silu(&leaf, &gpu.engine);
        for (number, made) in [(1, Some(make())), (2, anew.then(make))] {
            let ran = pass(made);
            assert!(ran.is_ok(), "{name}, pass {number}: {ran:?}");
        }
        let grad = leaf.grad.borrow().clone().expect("a gradient");
        let grad = pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback");
        let largest = grad.iter().fold(0.0f32, |m, g| m.max(g.abs()));
        assert!(largest > 1e-4, "{name}: {largest}");
        grad.iter().map(|g| g.to_bits()).collect()
    };
    let compare = |name: &str, [once, anew]: [Pass<'_>; 2]| {
        assert_eq!(
            gradient(name, once, false),
            gradient(name, anew, true),
            "{name}"
        );
    };
    compare("supervised", [supervised(), supervised()]);
    compare("preference", [preference(), preference()]);
    compare("classifier", [classifier(false), classifier(false)]);
    compare("classifier head", [classifier(true), classifier(true)]);
}

/// A pass over a detached copy of a made weight leaves the ops behind it to
/// their owner, who gets silu'(1) from backward through them.
#[test]
#[ignore = "needs a GPU"]
fn a_pass_releases_no_op_behind_a_detached_weight() {
    let dir = TempDir::new("detached-weight");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let mut trainer = trainer(&gpu, build_model(&gpu, dir.path()), 0.0);
    let (_, params) = sorted_lora_params(&trainer.model);
    let ones = UnifiedTensor::new(&gpu.ctx, &[1.0; HIDDEN], &[HIDDEN]);
    let leaf = Tensor::new(gpu.ctx.clone(), ones);
    let made = Tensor::silu(&leaf, &gpu.engine);
    trainer.model.layers[0].operator_norm.weight = Tensor {
        requires_grad: false,
        ..made.clone()
    };
    let seq = pattern_sequence();
    trainer
        .train_step(&seq[..seq.len() - 1], &seq[1..], &params)
        .expect("a pass");
    assert!(leaf.grad.borrow().is_none(), "the pass trained the leaf");
    made.backward(&gpu.engine);
    let grad = leaf.grad.borrow().clone().expect("a gradient");
    let grad = pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback");
    assert!(
        grad.iter().all(|g| (g - 0.927_670_5).abs() < 1e-5),
        "{grad:?}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn dropped_buffers_await_the_gpu_until_synchronize() {
    let gpu = gpu();
    let ctx = &gpu.ctx;
    let mem = ctx.memory();
    let shape = [1024];
    let bytes = f32_bytes(1024);
    // Room in the pool for exactly one buffer of this size, and buffers
    // beyond it dropped at once (pool overflow off).
    ctx.pool.set_overflow(false);
    ctx.pool.clear();
    ctx.pool.set_max_pooled_bytes(bytes);
    ctx.synchronize();
    assert_eq!(mem.awaiting_gpu_bytes(), 0);
    mem.reset_peak();

    let src = UnifiedTensor::new(ctx, &[1.0; 1024], &shape);
    let kept = UnifiedTensor::empty(ctx, &shape);
    let past_cap = UnifiedTensor::empty(ctx, &shape);
    // Work in flight that reads both buffers.
    gpu.engine.copy_tensor(ctx, &src, &kept, 0);
    gpu.engine.copy_tensor(ctx, &src, &past_cap, 0);
    let (live, idle) = (mem.live_bytes(), mem.pool_idle_bytes());

    drop(kept);
    assert_eq!(mem.pool_idle_bytes(), idle + bytes, "kept by the pool");
    assert_eq!(mem.awaiting_gpu_bytes(), 0);
    drop(past_cap);
    assert_eq!(mem.pool_idle_bytes(), idle + bytes);
    assert_eq!(mem.awaiting_gpu_bytes(), bytes, "dropped past the cap");
    assert_eq!(mem.live_bytes(), live - 2 * bytes);

    // A dispatch's uniform buffer is counted from the start. With
    // immediates the scale goes with the dispatch and there is none.
    let uniform = if ctx.uses_immediates() { 0 } else { 4 };
    gpu.engine.gradient_scale(ctx, &src, 1.0);
    assert_eq!(mem.awaiting_gpu_bytes(), bytes + uniform);

    ctx.flush();
    assert_eq!(
        mem.awaiting_gpu_bytes(),
        bytes + uniform,
        "counted until the submission is known to have finished"
    );
    ctx.synchronize();
    assert_eq!(
        mem.awaiting_gpu_bytes(),
        0,
        "synchronize lets wgpu free them"
    );
    assert_eq!(mem.peak_awaiting_gpu_bytes(), bytes + uniform);
    // Live + idle + awaiting stayed at `live + idle` through the drops,
    // then the uniform buffer, if any, added its bytes.
    assert_eq!(mem.peak_total_bytes(), live + idle + uniform);

    // The readback copy is staging while it runs, then awaits the GPU.
    let staging_before = mem.current().category(MemoryCategory::Staging).buffers;
    let values = pollster::block_on(src.to_vec(ctx)).expect("GPU readback");
    assert_eq!(values.len(), 1024);
    assert_eq!(
        mem.current().category(MemoryCategory::Staging).buffers,
        staging_before
    );
    assert_eq!(mem.awaiting_gpu_bytes(), bytes);
    ctx.synchronize();
    assert_eq!(mem.awaiting_gpu_bytes(), 0);

    let s = mem.current();
    assert_consistent(&s);
    assert_eq!(s.live_bytes, mem.live_bytes());
}
