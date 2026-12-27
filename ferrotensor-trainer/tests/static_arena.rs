//! The static arena under training. With
//! [`Trainer::with_static_arena`](ferrotensor_trainer::Trainer::with_static_arena)
//! the losses and the trained weights are those of the buffer pool bit for
//! bit, no tensor comes from the pool after the first step, the slabs are
//! nearly full, and steps of other shapes still train right.
//!
//! These need a GPU, so they are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test static_arena -- --ignored --test-threads=1 --nocapture
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::{ArenaStats, Tensor};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::{Batch, GradScaler, Trainer};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Weights {
    /// LoRA adapters on f32 weights.
    Lora,
    /// LoRA adapters on frozen f16 weights.
    LoraF16,
    /// Every weight trains, in f32.
    Full,
    /// Every weight trains, with f16 copies for the matmuls and a loss scaler.
    Mixed,
}

/// One `train_batch` call: `(sequences, tokens of each)`.
type Call = (usize, usize);

struct Setup<'a> {
    dir: &'a Path,
    vocab: usize,
    weights: Weights,
    accum: usize,
}

/// What a run leaves behind.
struct Run {
    /// The bits of every sequence's loss, in order.
    losses: Vec<u32>,
    /// The bits of every trained weight.
    weights: Vec<Vec<u32>>,
    /// The arena's allocations after the first step, after each call.
    allocations: Vec<u64>,
    /// The buffers the pool had made, after each call.
    buffers: Vec<u64>,
    /// What the arena came to; all zero without one.
    arena: ArenaStats,
    /// The most bytes of GPU memory during each call.
    peaks: Vec<u64>,
}

impl Run {
    /// The most bytes of GPU memory during the steps.
    fn peak_bytes(&self) -> u64 {
        self.peaks.iter().copied().max().unwrap_or(0)
    }

    /// The same, without the first `calls`.
    fn peak_after(&self, calls: usize) -> u64 {
        self.peaks.iter().copied().skip(calls).max().unwrap_or(0)
    }
}

fn model(gpu: &Gpu, dir: &Path, weights: Weights) -> (Lfm2Model, Vec<Tensor>) {
    if matches!(weights, Weights::Lora | Weights::LoraF16) {
        let model = build_model_with(gpu, dir, weights == Weights::LoraF16);
        let params = sorted_lora_params(&model).1;
        return (model, params);
    }
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut loaded = WeightsContext::new();
    loaded.load_model_dir(dir).expect("weights");
    let mut model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &loaded, config)
        .with_trainable_base(true)
        .with_f16_weights(false)
        .build()
        .expect("build");
    if weights == Weights::Mixed {
        let made = model.enable_half_weights(&gpu.engine).expect("f16 copies");
        assert!(made > 0);
    }
    let mut named: Vec<(String, Tensor)> = model
        .named_params()
        .into_iter()
        .filter(|(_, t)| t.requires_grad)
        .collect();
    named.sort_by(|a, b| a.0.cmp(&b.0));
    let params = named.into_iter().map(|(_, t)| t).collect();
    (model, params)
}

/// `sequences` sequences of `tokens` tokens, other ones for every `seed`, with
/// the first targets of each left out of the loss.
fn batch(seed: usize, sequences: usize, tokens: usize, vocab: usize) -> Batch {
    let text = |s: usize| -> Vec<u32> {
        (0..=tokens)
            .map(|i| ((i * (7 + 2 * ((seed + s) % 4)) + seed * 5 + s * 3) % vocab) as u32)
            .collect()
    };
    let texts: Vec<Vec<u32>> = (0..sequences).map(text).collect();
    let inputs: Vec<Vec<u32>> = texts.iter().map(|t| t[..tokens].to_vec()).collect();
    let targets: Vec<Vec<u32>> = texts.iter().map(|t| t[1..].to_vec()).collect();
    let mask: Vec<u8> = (0..tokens).map(|i| u8::from(i >= 4)).collect();
    Batch {
        input_ids: inputs.clone(),
        target_ids: targets.clone(),
        padded_input_ids: inputs,
        padded_target_ids: targets,
        attention_mask: vec![vec![1; tokens]; sequences],
        loss_masks: vec![mask; sequences],
        batch_size: sequences,
        max_seq_len: tokens,
    }
}

/// Trains a fresh model through `calls`, with or without the arena.
fn run(setup: &Setup<'_>, arena: bool, calls: &[Call]) -> Run {
    run_with(setup, arena, calls, &mut |_, _| {})
}

/// [`run`], doing `after` after each call.
fn run_with(
    setup: &Setup<'_>,
    arena: bool,
    calls: &[Call],
    after: &mut dyn FnMut(&mut Trainer, &Gpu),
) -> Run {
    let gpu = gpu();
    let (model, params) = model(&gpu, setup.dir, setup.weights);
    let mut trainer = trainer(&gpu, model, 1e-2)
        .with_grad_accum_steps(setup.accum)
        .with_clip_grad_norm(1.0)
        .with_deferred_loss_readback();
    if setup.weights == Weights::Mixed {
        trainer = trainer.with_grad_scaler(GradScaler::new());
    }
    if arena {
        trainer = trainer.with_static_arena();
    }

    let mut peaks = Vec::new();
    let mut losses = Vec::new();
    let mut allocations = Vec::new();
    let mut buffers = Vec::new();
    let mut trained = 0;
    for (at, &(sequences, tokens)) in calls.iter().enumerate() {
        // Between two steps, stale bytes in every place: a temporary read
        // before it is written would change the run.
        if trained % setup.accum == 0 {
            gpu.ctx.arena_fill(0xFF);
        }
        trained += sequences;
        gpu.ctx.memory().reset_peak();
        let stats = trainer
            .train_batch(&batch(at, sequences, tokens, setup.vocab), &params)
            .expect("train");
        losses.extend(stats.iter().map(|s| s.loss.to_bits()));
        if let Some(stats) = trainer.arena_stats() {
            allocations.push(stats.allocations_after_first_step);
        }
        buffers.push(gpu.ctx.pool.buffers_created());
        peaks.push(gpu.ctx.memory().peak_total_bytes());
        after(&mut trainer, &gpu);
    }
    losses.extend(
        trainer
            .take_deferred_stats()
            .iter()
            .map(|s| s.loss.to_bits()),
    );
    let weights = params
        .iter()
        .map(|p| host(&gpu, p).iter().map(|v| v.to_bits()).collect())
        .collect();
    Run {
        losses,
        weights,
        allocations,
        buffers,
        arena: trainer.arena_stats().unwrap_or_default(),
        peaks,
    }
}

/// Runs `calls` without and with the arena and checks that not one bit of the
/// losses and the weights differs.
fn both(name: &str, setup: &Setup<'_>, calls: &[Call]) -> (Run, Run) {
    let pool = run(setup, false, calls);
    let arena = run(setup, true, calls);
    let sequences: usize = calls.iter().map(|c| c.0).sum();
    assert_eq!(pool.losses.len(), sequences, "{name}");
    assert!(
        pool.losses.iter().all(|&l| f32::from_bits(l).is_finite()),
        "{name}: a loss is not finite"
    );
    assert_eq!(arena.losses, pool.losses, "{name}: losses");
    assert_eq!(arena.weights, pool.weights, "{name}: weights");
    let stats = arena.arena;
    println!(
        "{name}: arena {} B in {} slabs, peak live {} B, utilization {:.3}; {} steps, {} served, \
         {} replans, {} moved, {} allocations after step 1, {} micro-batches left to the pool; pool \
         buffers made after call 1, 2 and the last: {} {} {}",
        stats.arena_bytes,
        stats.slabs,
        stats.peak_live_bytes,
        stats.utilization(),
        stats.steps,
        stats.served,
        stats.replans,
        stats.moved,
        stats.allocations_after_first_step,
        stats.left_to_pool,
        arena.buffers[0],
        arena.buffers[1],
        arena.buffers[arena.buffers.len() - 1],
    );
    (pool, arena)
}

/// Steps of one shape, each `calls_a_step` calls: nothing comes from the pool
/// after the first step, and the slabs are full.
fn steady(name: &str, run: &Run, calls_a_step: usize) {
    let stats = run.arena;
    assert_eq!(
        (
            stats.replans,
            stats.moved,
            stats.allocations_after_first_step
        ),
        (0, 0, 0),
        "{name}: {stats:?}"
    );
    assert!(stats.served > 0, "{name}: {stats:?}");
    assert!(stats.utilization() >= 0.9, "{name}: {stats:?}");
    // The second step makes what the pool gave up when the slabs were made,
    // and no step after it makes a buffer.
    let after_two = run.buffers[2 * calls_a_step - 1];
    let last = run.buffers[run.buffers.len() - 1];
    assert_eq!(after_two, last, "{name}: {:?}", run.buffers);
}

#[test]
#[ignore = "needs a GPU"]
fn twenty_steps_from_the_arena_are_the_pools_bit_for_bit() {
    let dir = TempDir::new("arena-bits");
    write_tiny_llama(dir.path());
    for weights in [
        Weights::Lora,
        Weights::LoraF16,
        Weights::Full,
        Weights::Mixed,
    ] {
        // One sequence a step, then four a step in two micro-batches.
        for (accum, step) in [(1, vec![(1, 24)]), (4, vec![(2, 24), (2, 24)])] {
            let setup = Setup {
                dir: dir.path(),
                vocab: VOCAB,
                weights,
                accum,
            };
            let calls: Vec<Call> = step.iter().copied().cycle().take(20 * step.len()).collect();
            let name = format!("{weights:?}, accumulation {accum}");
            let (_, arena) = both(&name, &setup, &calls);
            assert_eq!(arena.arena.steps, 20, "{name}");
            steady(&name, &arena, step.len());
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn slabs_released_between_steps_are_made_again() {
    let dir = TempDir::new("arena-release");
    write_tiny_llama(dir.path());
    let setup = Setup {
        dir: dir.path(),
        vocab: VOCAB,
        weights: Weights::Lora,
        accum: 4,
    };
    // Four steps of two calls each.
    let calls: Vec<Call> = vec![(2, 24); 8];
    let pool = run(&setup, false, &calls);
    let release = |trainer: &mut Trainer, gpu: &Gpu| {
        trainer.release_arena_slabs();
        assert!(gpu.ctx.arena_slab_bytes().is_empty());
    };
    // Released after the calls that close a step.
    let mut call = 0;
    let between = run_with(&setup, true, &calls, &mut |trainer, gpu| {
        call += 1;
        if call % 2 == 0 {
            release(trainer, gpu);
        }
    });
    // Released after every call, so also inside a window, whose gradients
    // then move out of the slabs.
    let inside = run_with(&setup, true, &calls, &mut |trainer, gpu| {
        release(trainer, gpu);
    });
    for released in [&between, &inside] {
        assert_eq!(released.losses, pool.losses);
        assert_eq!(released.weights, pool.weights);
        let stats = released.arena;
        assert_eq!(stats.steps, 4, "{stats:?}");
        assert!(stats.served > 0 && stats.arena_bytes > 0, "{stats:?}");
    }
    let stats = between.arena;
    assert_eq!(
        (
            stats.replans,
            stats.moved,
            stats.allocations_after_first_step
        ),
        (0, 0, 0),
        "{stats:?}"
    );
    // The rest of a window does not line up with the places of a whole one,
    // so it may be planned again; what moved out of the slabs is counted.
    let stats = inside.arena;
    assert!(stats.allocations_after_first_step > 0, "{stats:?}");
}

#[test]
#[ignore = "needs a GPU"]
fn steps_of_other_shapes_still_train_right() {
    let dir = TempDir::new("arena-shapes");
    write_tiny_llama(dir.path());
    let short: &[Call] = &[(2, 24), (2, 24)];
    let long: &[Call] = &[(2, 56), (2, 56)];
    let mixed: &[Call] = &[(2, 24), (2, 56)];
    // The end of an epoch: batches that do not fill up.
    let tail: &[Call] = &[(2, 24), (1, 24), (1, 56)];
    let calls = [
        short, short, short, long, long, short, tail, mixed, long, short, tail, long, long, short,
    ]
    .concat();
    for weights in [Weights::Lora, Weights::Mixed] {
        let setup = Setup {
            dir: dir.path(),
            vocab: VOCAB,
            weights,
            accum: 4,
        };
        let name = format!("{weights:?}, changing shapes");
        let (_, arena) = both(&name, &setup, &calls);
        println!(
            "{name}: allocations after each call {:?}",
            arena.allocations
        );
        assert!(arena.arena.replans >= 1, "{name}: {:?}", arena.arena);
        // The slabs of the plan before are not left half empty.
        assert!(
            arena.arena.utilization() >= 0.9,
            "{name}: {:?}",
            arena.arena
        );
        // Every shape has been seen: the last three steps add nothing.
        let n = arena.allocations.len();
        assert_eq!(arena.allocations[n - 1], arena.allocations[n - 7], "{name}");
    }
}

/// A run whose first batch is the odd one: after four steps of the other path
/// the arena starts over on that one.
#[test]
#[ignore = "needs a GPU"]
fn a_run_that_changes_its_path_gets_a_new_plan() {
    let dir = TempDir::new("arena-change");
    write_tiny_llama(dir.path());
    let setup = Setup {
        dir: dir.path(),
        vocab: VOCAB,
        weights: Weights::Lora,
        accum: 1,
    };
    let calls: Vec<Call> = std::iter::once((1, 24)).chain([(2, 24); 10]).collect();
    let name = "one sequence first, batches after";
    let (_, arena) = both(name, &setup, &calls);
    // With no accumulation a batch of two is two steps. After the four that
    // strayed the arena starts over, and its counts are still those of the
    // whole run: of the 21 steps the arena ran the first and the last 16, and
    // the four micro-batches between were left to the pool.
    assert_eq!(
        (arena.arena.steps, arena.arena.left_to_pool),
        (17, 4),
        "{:?}",
        arena.arena
    );
    assert!(arena.arena.served > 0, "{:?}", arena.arena);
    assert_eq!(
        (
            arena.arena.replans,
            arena.arena.moved,
            arena.arena.allocations_after_first_step
        ),
        (0, 0, 0),
        "{:?}",
        arena.arena
    );
}

/// A micro-batch longer than any that came at its place of a step is not run
/// next to the slabs: they are freed first, and the step is planned again.
#[test]
#[ignore = "needs a GPU"]
fn a_longer_micro_batch_is_not_held_next_to_the_slabs() {
    let dims = Dims {
        vocab: 512,
        hidden: 256,
        heads: 8,
        kv_heads: 4,
        layers: 4,
        ffn: 1024,
    };
    let dir = TempDir::new("arena-grow");
    write_llama(dir.path(), &dims);
    let setup = Setup {
        dir: dir.path(),
        vocab: dims.vocab,
        weights: Weights::Lora,
        accum: 4,
    };
    let (short, long) = ((2, 64), (2, 192));
    // Two steps with the long micro-batch first, then two with it second:
    // longer than any second one before, though the slabs would hold it.
    let calls = [long, short, long, short, short, long, short, long];
    // The long micro-batch from the pool, with no slabs beside it.
    let alone = run(&setup, true, &[short, long]);
    let pool = run(&setup, false, &calls);
    let mut slabs = Vec::new();
    let arena = run_with(&setup, true, &calls, &mut |trainer, _| {
        slabs.push(trainer.arena_stats().map_or(0, |s| s.arena_bytes));
    });
    assert_eq!(arena.losses, pool.losses);
    assert_eq!(arena.weights, pool.weights);
    println!(
        "longer second micro-batch: peak {} B, alone {} B, slabs {} B; {} B from the pool; \
         allocations after each call {:?}",
        arena.peaks[5], alone.peaks[1], slabs[4], pool.peaks[5], arena.allocations
    );
    assert!(slabs[4] > 0);
    assert!(
        arena.peaks[5] < alone.peaks[1] + slabs[4] / 2,
        "the slabs were held next to the longer micro-batch"
    );
    assert_eq!(arena.arena.replans, 1, "{:?}", arena.arena);
    assert_eq!(arena.allocations[3], 0, "{:?}", arena.allocations);
    // Planned again: the same step once more takes nothing from the pool.
    assert_eq!(
        arena.allocations[7], arena.allocations[5],
        "{:?}",
        arena.allocations
    );
}

/// Batches of two with a batch of one at the end of every epoch, which takes
/// another forward and backward: the full batches stay planned.
#[test]
#[ignore = "needs a GPU"]
fn a_short_last_batch_does_not_undo_the_plan() {
    let dir = TempDir::new("arena-tail");
    write_tiny_llama(dir.path());
    let setup = Setup {
        dir: dir.path(),
        vocab: VOCAB,
        weights: Weights::Lora,
        accum: 1,
    };
    let calls: Vec<Call> = [(2, 24), (1, 24)].repeat(8);
    let name = "a batch of one at the end of every epoch";
    let (pool, arena) = both(name, &setup, &calls);
    println!(
        "{name}: allocations after each call {:?}",
        arena.allocations
    );
    println!(
        "{name}: peak bytes of each call: pool {:?}, arena {:?}",
        pool.peaks, arena.peaks
    );
    // A short batch takes its temporaries in the memory the slabs had, not on
    // top of them: no call holds more than the pool alone holds for it.
    for (call, (&arena_peak, &pool_peak)) in arena.peaks.iter().zip(&pool.peaks).enumerate() {
        assert!(
            arena_peak <= pool_peak,
            "call {call} held {arena_peak} bytes, the pool alone {pool_peak}: {:?}",
            arena.peaks
        );
    }
    assert_eq!(arena.arena.left_to_pool, 8, "{:?}", arena.arena);
    assert_eq!(arena.arena.replans, 0, "{:?}", arena.arena);
    assert!(arena.arena.utilization() >= 0.9, "{:?}", arena.arena);
    for full in (2..calls.len()).step_by(2) {
        assert_eq!(
            arena.allocations[full],
            arena.allocations[full - 1],
            "call {full} took from the pool: {:?}",
            arena.allocations
        );
    }
}

/// The shape of a model for [`write_llama`].
struct Dims {
    vocab: usize,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    layers: usize,
    ffn: usize,
}

/// A random Llama-style f32 checkpoint of any size in `dir`.
fn write_llama(dir: &Path, d: &Dims) {
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": d.hidden,
        "intermediate_size": d.ffn,
        "num_attention_heads": d.heads,
        "num_key_value_heads": d.kv_heads,
        "num_hidden_layers": d.layers,
        "vocab_size": d.vocab,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config");

    let kv = d.hidden / d.heads * d.kv_heads;
    let mut shapes = vec![
        (
            "model.embed_tokens.weight".to_string(),
            vec![d.vocab, d.hidden],
        ),
        ("model.norm.weight".to_string(), vec![d.hidden]),
    ];
    for l in 0..d.layers {
        for (name, shape) in [
            ("self_attn.q_proj", vec![d.hidden, d.hidden]),
            ("self_attn.k_proj", vec![kv, d.hidden]),
            ("self_attn.v_proj", vec![kv, d.hidden]),
            ("self_attn.o_proj", vec![d.hidden, d.hidden]),
            ("mlp.gate_proj", vec![d.ffn, d.hidden]),
            ("mlp.up_proj", vec![d.ffn, d.hidden]),
            ("mlp.down_proj", vec![d.hidden, d.ffn]),
            ("input_layernorm", vec![d.hidden]),
            ("post_attention_layernorm", vec![d.hidden]),
        ] {
            shapes.push((format!("model.layers.{l}.{name}.weight"), shape));
        }
    }
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = shapes
        .into_iter()
        .enumerate()
        .map(|(seed, (name, shape))| {
            let n: usize = shape.iter().product();
            // Norm weights are ones.
            let values = if shape.len() == 1 {
                vec![1.0; n]
            } else {
                pseudo_random(n, seed as u64 + 2, 0.05)
            };
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (name, shape, bytes)
        })
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = bytes
        .iter()
        .map(|(name, shape, data)| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), data)
                    .expect("tensor view");
            (name.clone(), view)
        })
        .collect();
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(dir.join("model.safetensors"), data).expect("write weights");
}

#[test]
#[ignore = "needs a GPU"]
fn a_larger_model_fills_its_slabs() {
    let dims = Dims {
        vocab: 512,
        hidden: 256,
        heads: 8,
        kv_heads: 4,
        layers: 4,
        ffn: 1024,
    };
    let dir = TempDir::new("arena-larger");
    write_llama(dir.path(), &dims);
    for (weights, accum, call) in [
        (Weights::Lora, 4, (4, 128)),
        (Weights::Mixed, 4, (4, 128)),
        (Weights::Lora, 1, (1, 256)),
    ] {
        let setup = Setup {
            dir: dir.path(),
            vocab: dims.vocab,
            weights,
            accum,
        };
        let name = format!("larger model, {weights:?}, {call:?}");
        let (pool, arena) = both(&name, &setup, &[call; 4]);
        steady(&name, &arena, 1);
        let change = |arena: u64, pool: u64| 100.0 * (arena as f64 / pool as f64 - 1.0);
        println!(
            "{name}: peak GPU memory {} B from the pool, {} B from the arena ({:+.1}%); after \
             step 1 {} B and {} B ({:+.1}%)",
            pool.peak_bytes(),
            arena.peak_bytes(),
            change(arena.peak_bytes(), pool.peak_bytes()),
            pool.peak_after(1),
            arena.peak_after(1),
            change(arena.peak_after(1), pool.peak_after(1)),
        );
        println!("{name}: pool peaks {:?}", pool.peaks);
        println!("{name}: arena peaks {:?}", arena.peaks);
    }
}
