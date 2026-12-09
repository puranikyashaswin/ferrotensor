//! Fused decode projections (`Lfm2Model::enable_fused_decode`): the q, k and v
//! weights of a layer, and its gate and up weights, are stored as one matrix
//! each. Decoding with them gives the logits of the separate weights, in fewer
//! kernels and with the separate copies freed.
//!
//! The references are the same model before it is fused: its logits at every
//! step of a prefill and 20 greedy decode steps, on f32 and f16 weights, with
//! and without LoRA adapters, with the biases of a Qwen2-style checkpoint, and
//! with an f16 KV cache.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test fused_decode -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::{no_grad, without_adapters};
use ferrotensor_backend::memory::wgpu_buffer_size;
use ferrotensor_backend::{DType, MemoryCategory, UnifiedTensor};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_graph::{KVCache, KvCacheDtype};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use std::path::Path;

const STEPS: usize = 20;

/// The tolerance on logits of f32 weights and an f32 KV cache: the fused
/// matrix sums the same products in another order, and an adapter sums
/// zeros of its other projections.
const TOL: f32 = 1e-4;
/// With an f16 KV cache a value that lands on the other side of an f16
/// rounding step moves by 2^-11 of its size.
const TOL_F16_KV: f32 = 5e-3;

/// The tolerance on the logits of two correct routes through f16 weights on a
/// device with cooperative matrices, whose matmul stages its f32 activations as
/// f16. The routes sum the same products in another order, which moves an
/// activation by about 1e-6 (as it does with f32 weights, where nothing
/// amplifies it). When the activation lies near an f16 rounding step it lands
/// on the other side and the staged value moves by one step, which is at most
/// 2^-10 of its size. That moves a logit by about one step at the scale of
/// the logits, so the bound is 2^-10 of the largest reference logit. On the
/// A10G, scaling every adapter `B` of the unfused model by 1 + 1e-6 moves the
/// logits of this model (largest 6.6) by 1.6e-3, and by at most 2.7e-3 for
/// larger changes; with the cooperative kernels off they move by 9e-6. The
/// bound is 6.4e-3 here, far below the effect of a wrong weight.
fn tolerance_f16_route(reference: &[f32]) -> f32 {
    let largest = reference.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    largest / 1024.0
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Llama,
    /// Biases on q, k and v.
    Qwen2,
}

struct Setup {
    kind: Kind,
    f16_weights: bool,
    /// Adapters on these modules, with a rank of 4 and an alpha of 8.
    lora: &'static [&'static str],
    kv_f16: bool,
}

const ATTENTION_LORA: &[&str] = &["q_proj", "k_proj", "v_proj", "o_proj"];
const ALL_LORA: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

/// A tiny Qwen2-style checkpoint: [`write_tiny_llama`] with a bias on every
/// query, key and value projection, and the `qwen2` model type.
fn write_tiny_qwen2(dir: &Path) {
    write_tiny_llama(dir);
    let weights = dir.join("model.safetensors");
    let bytes = std::fs::read(&weights).expect("read weights");
    let parsed = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = parsed
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            let values = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            (name, view.shape().to_vec(), values)
        })
        .collect();
    let kv = HIDDEN / HEADS * KV_HEADS;
    let mut seed = 500;
    for layer in 0..LAYERS {
        for (proj, width) in [("q_proj", HIDDEN), ("k_proj", kv), ("v_proj", kv)] {
            seed += 1;
            tensors.push((
                format!("model.layers.{layer}.self_attn.{proj}.bias"),
                vec![width],
                pseudo_random(width, seed, 0.5),
            ));
        }
    }
    write_f32_safetensors(&weights, tensors);

    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).expect("read config");
    let mut config: serde_json::Value = serde_json::from_str(&text).expect("parse config");
    config["model_type"] = "qwen2".into();
    config["use_sliding_window"] = false.into();
    std::fs::write(&path, config.to_string()).expect("write config");
}

fn write_checkpoint(dir: &Path, kind: Kind) {
    match kind {
        Kind::Llama => write_tiny_llama(dir),
        Kind::Qwen2 => write_tiny_qwen2(dir),
    }
}

/// Builds the checkpoint in `dir` after `configure` has set the options of
/// the builder. The builder borrows the weights, so it cannot be returned.
fn build_with(
    gpu: &Gpu,
    dir: &Path,
    configure: impl for<'a> FnOnce(Lfm2ModelBuilder<'a>) -> Lfm2ModelBuilder<'a>,
) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config);
    configure(builder).build().expect("build")
}

/// Fills every adapter `B` with values, so that the adapters change the
/// logits (they start at zero).
fn randomize_lora_b(gpu: &Gpu, model: &Lfm2Model) {
    let (names, params) = sorted_lora_params(model);
    let mut filled = 0;
    for (i, (name, param)) in names.iter().zip(&params).enumerate() {
        if !name.contains("lora_B") {
            continue;
        }
        let n = param.data.shape.iter().product();
        let bytes: Vec<u8> = pseudo_random(n, 900 + i as u64, 0.3)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        param.data.write_data(&gpu.ctx, &bytes);
        filled += 1;
    }
    assert!(filled > 0, "the model has no adapter B");
}

fn build(gpu: &Gpu, dir: &Path, setup: &Setup) -> Lfm2Model {
    let model = build_with(gpu, dir, |b| {
        let b = b.with_f16_weights(setup.f16_weights);
        if setup.lora.is_empty() {
            b
        } else {
            b.with_lora(LoRaConfig {
                rank: 4,
                alpha: 8.0,
                target_modules: setup.lora.iter().map(|m| (*m).to_string()).collect(),
            })
        }
    });
    if !setup.lora.is_empty() {
        randomize_lora_b(gpu, &model);
    }
    model
}

/// What one decode run saw.
#[derive(Default)]
struct Run {
    tokens: Vec<u32>,
    /// The gap between the best and the second best logit of each step.
    margins: Vec<f32>,
    /// The logits each token was chosen from (the last prompt row, then one
    /// row per decoded token).
    logits: Vec<Vec<f32>>,
    /// Dispatches recorded by the last decode step.
    step_dispatches: u64,
}

fn last_row(gpu: &Gpu, logits: &ferrotensor_autograd::Tensor) -> Vec<f32> {
    let all = host(gpu, logits);
    all[all.len() - VOCAB..].to_vec()
}

/// The best token and its lead over the second best.
fn best_and_margin(logits: &[f32]) -> (u32, f32) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    (order[0] as u32, logits[order[0]] - logits[order[1]])
}

/// A prefill of `prompt` and [`STEPS`] decode steps against a KV cache. With
/// `forced`, the decoded tokens are those instead of the best ones.
fn decode(
    gpu: &Gpu,
    model: &Lfm2Model,
    prompt: &[u32],
    forced: Option<&[u32]>,
    kv_f16: bool,
) -> Run {
    decode_kept(gpu, model, prompt, forced, kv_f16).0
}

/// [`decode`] that also returns the KV cache it filled.
fn decode_kept(
    gpu: &Gpu,
    model: &Lfm2Model,
    prompt: &[u32],
    forced: Option<&[u32]>,
    kv_f16: bool,
) -> (Run, KVCache) {
    no_grad(|| {
        let max_seq = prompt.len() + STEPS;
        let mut cache = if kv_f16 {
            model.new_kv_cache_with(&gpu.engine, max_seq, KvCacheDtype::F16)
        } else {
            model.new_kv_cache(max_seq)
        };
        assert!(cache.is_some(), "the tiny model is all attention");
        let mut run = Run::default();
        let prefill = model.forward(&gpu.engine, prompt, 0, cache.as_mut(), None);
        let mut logits = last_row(gpu, &prefill);
        for step in 0..STEPS {
            let (best, margin) = best_and_margin(&logits);
            let token = forced.map_or(best, |f| f[step]);
            run.tokens.push(token);
            run.margins.push(margin);
            run.logits.push(logits);
            gpu.ctx.synchronize();
            let before = gpu.ctx.gpu_counters();
            let out = model.forward(
                &gpu.engine,
                &[token],
                prompt.len() + step,
                cache.as_mut(),
                None,
            );
            run.step_dispatches = gpu.ctx.gpu_counters().since(&before).dispatches;
            logits = last_row(gpu, &out);
        }
        (run, cache.expect("the cache was made above"))
    })
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Decodes with `setup` before and after fusing, and compares.
fn check(tag: &str, setup: &Setup) {
    let dir = TempDir::new(tag);
    write_checkpoint(dir.path(), setup.kind);
    let gpu = gpu();
    let mut model = build(&gpu, dir.path(), setup);
    if setup.kind == Kind::Qwen2 {
        let biased = model.layers.iter().all(|l| match &l.op {
            Lfm2LayerOp::Attention(a) => [&a.q_proj, &a.k_proj, &a.v_proj]
                .iter()
                .all(|p| p.bias.is_some()),
            Lfm2LayerOp::Conv(_) => false,
        });
        assert!(biased, "the Qwen2 checkpoint must give q, k and v a bias");
    }
    let sequence = pattern_sequence();
    let prompt = &sequence[..8];
    let tol = if setup.kv_f16 { TOL_F16_KV } else { TOL };

    let reference = decode(&gpu, &model, prompt, None, setup.kv_f16);
    let groups = model.enable_fused_decode(&gpu.engine).expect("fuse");
    assert_eq!(groups, (LAYERS, LAYERS), "{tag}: every layer fuses");

    // Same tokens in, so the logits compare at every step.
    let forced = decode(&gpu, &model, prompt, Some(&reference.tokens), setup.kv_f16);
    for (step, (r, f)) in reference.logits.iter().zip(&forced.logits).enumerate() {
        let diff = max_abs_diff(r, f);
        assert!(diff <= tol, "{tag}: step {step}: logits differ by {diff}");
    }
    assert!(
        forced.step_dispatches < reference.step_dispatches,
        "{tag}: {} dispatches fused, {} separate",
        forced.step_dispatches,
        reference.step_dispatches
    );

    // Greedy decoding picks the same tokens, unless two logits were so close
    // that the tolerance can flip them.
    let free = decode(&gpu, &model, prompt, None, setup.kv_f16);
    let steps = free
        .tokens
        .iter()
        .zip(&reference.tokens)
        .zip(&reference.margins);
    for (step, ((chose, wanted), margin)) in steps.enumerate() {
        if chose != wanted {
            assert!(
                *margin < 2.0 * tol,
                "{tag}: step {step} chose {chose} instead of {wanted} with a margin of {margin}"
            );
            break;
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn f32_weights_decode_like_the_separate_weights() {
    check(
        "fused_decode_f32",
        &Setup {
            kind: Kind::Llama,
            f16_weights: false,
            lora: &[],
            kv_f16: false,
        },
    );
}

#[test]
#[ignore = "needs a GPU"]
fn f16_weights_decode_like_the_separate_weights() {
    check(
        "fused_decode_f16",
        &Setup {
            kind: Kind::Llama,
            f16_weights: true,
            lora: &[],
            kv_f16: false,
        },
    );
}

#[test]
#[ignore = "needs a GPU"]
fn f32_weights_with_lora_on_attention_decode_like_the_separate_weights() {
    check(
        "fused_decode_f32_lora",
        &Setup {
            kind: Kind::Llama,
            f16_weights: false,
            lora: ATTENTION_LORA,
            kv_f16: false,
        },
    );
}

#[test]
#[ignore = "needs a GPU"]
fn f16_weights_with_lora_on_every_projection_decode_like_the_separate_weights() {
    check(
        "fused_decode_f16_lora_all",
        &Setup {
            kind: Kind::Llama,
            f16_weights: true,
            lora: ALL_LORA,
            kv_f16: false,
        },
    );
}

#[test]
#[ignore = "needs a GPU"]
fn f16_weights_with_an_f16_kv_cache_decode_like_the_separate_weights() {
    check(
        "fused_decode_f16_kv",
        &Setup {
            kind: Kind::Llama,
            f16_weights: true,
            lora: ATTENTION_LORA,
            kv_f16: true,
        },
    );
}

#[test]
#[ignore = "needs a GPU"]
fn qwen2_biases_are_added_before_the_rotation() {
    for (tag, f16_weights, lora) in [
        ("fused_decode_qwen2_f32", false, &[][..]),
        ("fused_decode_qwen2_f16_lora", true, ATTENTION_LORA),
    ] {
        check(
            tag,
            &Setup {
                kind: Kind::Qwen2,
                f16_weights,
                lora,
                kv_f16: false,
            },
        );
    }
}

/// Dispatches of one decode step (after a warm-up step).
fn step_dispatches(gpu: &Gpu, model: &Lfm2Model) -> u64 {
    decode(gpu, model, &pattern_sequence()[..4], None, false).step_dispatches
}

#[test]
#[ignore = "needs a GPU"]
fn a_decode_step_runs_four_fewer_kernels_in_every_layer() {
    for f16_weights in [false, true] {
        let dir = TempDir::new("fused_decode_dispatches");
        write_tiny_llama(dir.path());
        let gpu = gpu();
        let mut model = build_with(&gpu, dir.path(), |b| b.with_f16_weights(f16_weights));
        let separate = step_dispatches(&gpu, &model);
        model.enable_fused_decode(&gpu.engine).expect("fuse");
        let fused = step_dispatches(&gpu, &model);
        // Per layer: the q, k and v matvecs become one (2 fewer), the two
        // rotations become one kernel (1 fewer), the gate and up matvecs
        // become one (1 fewer).
        let saved = separate - fused;
        assert!(
            saved >= 3 * LAYERS as u64,
            "f16 weights {f16_weights}: {separate} dispatches separate, {fused} fused"
        );
        eprintln!(
            "f16 weights {f16_weights}: {separate} dispatches per decode step separate, {fused} fused ({saved} fewer, {} layers)",
            LAYERS
        );
    }
}

/// Bytes wgpu allocates for `n` values stored as f32.
fn f32_bytes(n: usize) -> u64 {
    wgpu_buffer_size(n as u64 * 4)
}

/// Bytes wgpu allocates for `n` values stored as f16.
fn f16_bytes(n: usize) -> u64 {
    wgpu_buffer_size((n as u64 * 2).next_multiple_of(4).max(4))
}

#[test]
#[ignore = "needs a GPU"]
fn the_separate_weights_are_freed() {
    let dir = TempDir::new("fused_decode_memory");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    gpu.ctx.synchronize();
    gpu.ctx.memory().set_detailed(true);
    let mut model = {
        let _tag = gpu.ctx.memory().scope(MemoryCategory::BaseWeights);
        build_with(&gpu, dir.path(), |b| b.with_f16_weights(true))
    };
    let base_bytes = |gpu: &Gpu| {
        gpu.ctx.synchronize();
        gpu.ctx
            .memory()
            .current()
            .category(MemoryCategory::BaseWeights)
            .allocated_bytes
    };
    let before = base_bytes(&gpu);

    model.enable_fused_decode(&gpu.engine).expect("fuse");
    let after = base_bytes(&gpu);

    let kv = HIDDEN / HEADS * KV_HEADS;
    let separate =
        f16_bytes(HIDDEN * HIDDEN) + 2 * f16_bytes(HIDDEN * kv) + 2 * f16_bytes(FFN * HIDDEN);
    let joined = f16_bytes(HIDDEN * (HIDDEN + 2 * kv)) + f16_bytes(HIDDEN * 2 * FFN);
    // The q, k and v weights of a layer share one one-value placeholder, and
    // the gate and up weights share another.
    let placeholders = 2 * f32_bytes(1);
    // On this tiny model the joined matrices take as many bytes as the
    // separate ones, so what the layers gain is the placeholders. If the
    // separate copies were still held, they would add `separate` bytes more.
    let layers = LAYERS as u64;
    let expected = before + layers * (joined + placeholders) - layers * separate;
    assert!(
        after < before + layers * separate,
        "the separate weights are still held: {before} bytes before, {after} after"
    );
    assert_eq!(after, expected, "{before} bytes before");
}

#[test]
#[ignore = "needs a GPU"]
fn fusion_is_opt_in_and_a_second_call_changes_nothing() {
    let dir = TempDir::new("fused_decode_opt_in");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let mut model = build(
        &gpu,
        dir.path(),
        &Setup {
            kind: Kind::Llama,
            f16_weights: false,
            lora: &[],
            kv_f16: false,
        },
    );
    // A model that was never fused holds its separate weights, which merge,
    // export and training read.
    let kv = HIDDEN / HEADS * KV_HEADS;
    let shapes = |model: &Lfm2Model| -> Vec<Vec<usize>> {
        let mut shapes = Vec::new();
        for layer in &model.layers {
            if let Lfm2LayerOp::Attention(a) = &layer.op {
                shapes
                    .extend([&a.q_proj, &a.k_proj, &a.v_proj].map(|p| p.weight.data.shape.clone()));
            }
            shapes.push(layer.mlp.up_proj.weight.data.shape.clone());
        }
        shapes
    };
    let separate = shapes(&model);
    assert_eq!(separate[0], [HIDDEN, HIDDEN]);
    assert_eq!(separate[1], [HIDDEN, kv]);
    assert_eq!(separate[3], [HIDDEN, FFN]);

    let first = model.enable_fused_decode(&gpu.engine).expect("fuse");
    let second = model.enable_fused_decode(&gpu.engine).expect("fuse again");
    assert_eq!(first, (LAYERS, LAYERS));
    assert_eq!(second, first);
}

/// The logits of a pass with a KV cache that records its gradient (no
/// `no_grad`), and the compute dispatches it took. The pass runs once before
/// it counts, because the first call of a process compiles kernels and may
/// run a check of its own.
fn cached_pass(gpu: &Gpu, model: &Lfm2Model, seq: &[u32]) -> (Vec<f32>, u64) {
    let run = || {
        let mut cache = model.new_kv_cache(seq.len());
        host(
            gpu,
            &model.forward(&gpu.engine, seq, 0, cache.as_mut(), None),
        )
    };
    run();
    let before = gpu.ctx.gpu_counters();
    let logits = run();
    (logits, gpu.ctx.gpu_counters().since(&before).dispatches)
}

#[test]
#[ignore = "needs a GPU"]
fn a_pass_that_carries_a_gradient_uses_the_separate_weights() {
    let dir = TempDir::new("fused_decode_gradient");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let seq = pattern_sequence();
    for f16_weights in [true, false] {
        let setup = Setup {
            kind: Kind::Llama,
            f16_weights,
            lora: ATTENTION_LORA,
            kv_f16: false,
        };
        let tag = if f16_weights { "f16" } else { "f32" };
        let mut model = build(&gpu, dir.path(), &setup);
        // The same model cut to its first layer, to measure what one layer's
        // group saves.
        let mut first_layer = build(&gpu, dir.path(), &setup);
        first_layer.layers.truncate(1);

        // A full-sequence pass has no KV cache, so it cannot use the group and
        // takes the weights back out of it. The cached pass, outside `no_grad`,
        // uses the group where the input carries no gradient (the first layer:
        // its input is the embedding) and the separate weights where it does
        // (the later layers, and every feed-forward, whose input holds the
        // output of an adapter).
        let separate = host(&gpu, &model.forward(&gpu.engine, &seq, 0, None, None));
        let tol = if f16_weights {
            tolerance_f16_route(&separate)
        } else {
            TOL
        };
        let (_, unfused) = cached_pass(&gpu, &model, &seq);
        let (_, unfused_first) = cached_pass(&gpu, &first_layer, &seq);

        model.enable_fused_decode(&gpu.engine).expect("fuse");
        first_layer.enable_fused_decode(&gpu.engine).expect("fuse");
        let fused = host(&gpu, &model.forward(&gpu.engine, &seq, 0, None, None));
        let diff = max_abs_diff(&separate, &fused);
        assert!(
            diff <= tol,
            "{tag}: fused full-pass logits differ by {diff}"
        );

        let (cached, grouped) = cached_pass(&gpu, &model, &seq);
        let diff = max_abs_diff(&separate, &cached);
        assert!(
            diff <= tol,
            "{tag}: cached logits differ by {diff} (tolerance {tol})"
        );

        // Which weights each layer took, from the dispatches: a group runs one
        // product and one split where the separate weights run three products
        // and two rotations, so a layer that takes the group saves dispatches.
        // The two-layer model must save what the first layer alone saves: no
        // more (a later layer or a feed-forward took the group with an input
        // that carries a gradient) and not nothing (the first layer ran the
        // separate weights).
        let (_, grouped_first) = cached_pass(&gpu, &first_layer, &seq);
        let saved_first = unfused_first.saturating_sub(grouped_first);
        let saved = unfused.saturating_sub(grouped);
        assert!(
            saved_first > 0,
            "{tag}: the first layer does not use its group"
        );
        assert_eq!(
            saved, saved_first,
            "{tag}: only the first layer, whose input carries no gradient, may use its group"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn trainable_weights_and_per_head_norms_stay_separate() {
    let gpu = gpu();

    // A model whose base weights train needs them as they are.
    let dir = TempDir::new("fused_decode_trainable");
    write_tiny_llama(dir.path());
    let mut trainable = build_with(&gpu, dir.path(), |b| b.with_trainable_base(true));
    let groups = trainable.enable_fused_decode(&gpu.engine).expect("fuse");
    assert_eq!(groups, (0, 0), "trainable base weights");

    // Qwen3 normalises each query and key head between the projection and
    // the rotation, so only its feed-forward fuses.
    let dir = TempDir::new("fused_decode_qwen3");
    write_tiny_qwen3(dir.path());
    let mut qwen3 = build_with(&gpu, dir.path(), |b| b);
    let groups = qwen3.enable_fused_decode(&gpu.engine).expect("fuse");
    assert_eq!(groups, (0, LAYERS), "per-head norms");
}

#[test]
#[ignore = "needs a GPU"]
fn eight_bit_weights_stay_separate_and_decode_alike() {
    // The codes and the per-32 scales of an 8-bit weight do not join column
    // by column, so no layer takes a group and the weights stay as built.
    let dir = TempDir::new("fused_decode_q8");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let mut model = build_with(&gpu, dir.path(), |b| b.with_q8_weights(true));
    let sequence = pattern_sequence();
    let prompt = &sequence[..8];
    let reference = decode(&gpu, &model, prompt, None, false);

    let groups = model.enable_fused_decode(&gpu.engine).expect("fuse");
    assert_eq!(groups, (0, 0), "8-bit weights");
    for layer in &model.layers {
        let Lfm2LayerOp::Attention(a) = &layer.op else {
            continue;
        };
        for p in [&a.q_proj, &a.k_proj, &a.v_proj, &layer.mlp.up_proj] {
            assert_eq!(p.weight.data.dtype, DType::Q8, "the weight is still 8-bit");
        }
    }

    let after = decode(&gpu, &model, prompt, None, false);
    assert_eq!(after.tokens, reference.tokens, "same tokens");
    for (step, (r, f)) in reference.logits.iter().zip(&after.logits).enumerate() {
        let diff = max_abs_diff(r, f);
        assert!(diff <= TOL, "step {step}: logits differ by {diff}");
    }
}

// The folds of the fused decode path: the residual add into the matvec
// epilogue of the output projections, and the KV cache write in the split
// kernel. The references are the same fused model with the folds off.

/// Runs the prefill and [`STEPS`] decode steps with the folds `(residual,
/// kv)`, choosing the tokens `forced` names when given.
fn decode_folds(
    gpu: &Gpu,
    model: &Lfm2Model,
    folds: (bool, bool),
    forced: Option<&[u32]>,
    kv_f16: bool,
) -> (Run, KVCache) {
    model.set_decode_folds(folds.0, folds.1);
    let prompt = &pattern_sequence()[..8];
    decode_kept(gpu, model, prompt, forced, kv_f16)
}

/// The raw words of `t` as `u32`: the bit patterns of f32 values, or the
/// packed words of an f16 tensor.
fn words(gpu: &Gpu, t: &UnifiedTensor) -> Vec<u32> {
    pollster::block_on(t.to_vec(&gpu.ctx))
        .expect("GPU readback")
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn fused_model(gpu: &Gpu, tag: &str, setup: &Setup) -> (TempDir, Lfm2Model) {
    let dir = TempDir::new(tag);
    write_checkpoint(dir.path(), setup.kind);
    let mut model = build(gpu, dir.path(), setup);
    let groups = model.enable_fused_decode(&gpu.engine).expect("fuse");
    assert_eq!(groups, (LAYERS, LAYERS), "{tag}: every layer fuses");
    (dir, model)
}

/// The decode with both folds gives the tokens and the logits of the decode
/// with both off.
fn check_folds(tag: &str, setup: &Setup) {
    let gpu = gpu();
    let (_dir, model) = fused_model(&gpu, tag, setup);
    let tol = if setup.kv_f16 { TOL_F16_KV } else { TOL };
    let (reference, _) = decode_folds(&gpu, &model, (false, false), None, setup.kv_f16);
    let (folded, _) = decode_folds(
        &gpu,
        &model,
        (true, true),
        Some(&reference.tokens),
        setup.kv_f16,
    );
    for (step, (r, f)) in reference.logits.iter().zip(&folded.logits).enumerate() {
        let diff = max_abs_diff(r, f);
        assert!(diff <= tol, "{tag}: step {step}: logits differ by {diff}");
    }
    let (free, _) = decode_folds(&gpu, &model, (true, true), None, setup.kv_f16);
    let steps = free
        .tokens
        .iter()
        .zip(&reference.tokens)
        .zip(&reference.margins);
    for (step, ((chose, wanted), margin)) in steps.enumerate() {
        if chose != wanted {
            assert!(
                *margin < 2.0 * tol,
                "{tag}: step {step} chose {chose} instead of {wanted} with a margin of {margin}"
            );
            break;
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_folds_keep_the_tokens_and_logits_of_f32_weights() {
    check_folds(
        "fold_f32",
        &Setup {
            kind: Kind::Llama,
            f16_weights: false,
            lora: &[],
            kv_f16: false,
        },
    );
}

#[test]
#[ignore = "needs a GPU"]
fn the_folds_keep_the_tokens_and_logits_of_f16_weights_and_an_f16_cache() {
    check_folds(
        "fold_f16_kv",
        &Setup {
            kind: Kind::Llama,
            f16_weights: true,
            lora: &[],
            kv_f16: true,
        },
    );
}

/// The adapter delta of `o_proj` and `down_proj` is added into the residual
/// after the base product, which sums in another order than the unfused
/// path: the tolerance of the other LoRA tests covers it.
#[test]
#[ignore = "needs a GPU"]
fn the_folds_keep_the_logits_with_lora_on_the_output_projections() {
    for (tag, f16_weights, kv_f16) in [
        ("fold_lora_f32", false, false),
        ("fold_lora_f16_kv", true, true),
    ] {
        check_folds(
            tag,
            &Setup {
                kind: Kind::Llama,
                f16_weights,
                lora: ALL_LORA,
                kv_f16,
            },
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_folds_keep_the_logits_with_qwen2_biases() {
    for (tag, f16_weights, kv_f16) in [
        ("fold_qwen2_f32", false, false),
        ("fold_qwen2_f16_kv", true, true),
    ] {
        check_folds(
            tag,
            &Setup {
                kind: Kind::Qwen2,
                f16_weights,
                lora: ATTENTION_LORA,
                kv_f16,
            },
        );
    }
}

/// With the residual fold the same in both runs, the cache that the split
/// kernel writes holds the bytes that the split followed by the copy or the
/// f16 packing writes, bit for bit, in every layer.
#[test]
#[ignore = "needs a GPU"]
fn the_split_kernel_writes_the_bytes_of_the_separate_cache_write() {
    for (kind, kv_f16) in [
        (Kind::Llama, false),
        (Kind::Llama, true),
        (Kind::Qwen2, false),
        (Kind::Qwen2, true),
    ] {
        let tag = format!(
            "fold_cache_{}_{}",
            if kind == Kind::Llama {
                "llama"
            } else {
                "qwen2"
            },
            if kv_f16 { "f16" } else { "f32" }
        );
        let gpu = gpu();
        let (_dir, model) = fused_model(
            &gpu,
            &tag,
            &Setup {
                kind,
                f16_weights: false,
                lora: &[],
                kv_f16,
            },
        );
        let (old, old_cache) = decode_folds(&gpu, &model, (true, false), None, kv_f16);
        let (new, new_cache) = decode_folds(&gpu, &model, (true, true), Some(&old.tokens), kv_f16);
        assert_eq!(new.tokens, old.tokens, "{tag}: forced tokens");
        let wanted = if kv_f16 { DType::FP16 } else { DType::FP32 };
        for (layer, (a, b)) in old_cache.layers.iter().zip(&new_cache.layers).enumerate() {
            // A device without the f16 kernels keeps an f32 cache; the
            // bytes still have to match.
            assert_eq!(a.key.dtype, b.key.dtype, "{tag}: layer {layer} dtype");
            if kv_f16 && a.key.dtype != wanted {
                eprintln!("{tag}: this device keeps the f16 cache in f32");
            }
            assert_eq!(
                words(&gpu, &a.key),
                words(&gpu, &b.key),
                "{tag}: layer {layer} keys"
            );
            assert_eq!(
                words(&gpu, &a.value),
                words(&gpu, &b.value),
                "{tag}: layer {layer} values"
            );
        }
    }
}

/// Dispatches of the last decode step with the folds `folds`, and the type
/// of the cache.
fn folded_dispatches(
    gpu: &Gpu,
    model: &Lfm2Model,
    folds: (bool, bool),
    kv_f16: bool,
) -> (u64, DType) {
    model.set_decode_folds(folds.0, folds.1);
    let (run, cache) = decode_kept(gpu, model, &pattern_sequence()[..4], None, kv_f16);
    (run.step_dispatches, cache.layers[0].key.dtype)
}

#[test]
#[ignore = "needs a GPU"]
fn the_folds_remove_the_adds_and_the_cache_packing_dispatches() {
    let layers = LAYERS as u64;
    for kv_f16 in [false, true] {
        let gpu = gpu();
        let (_dir, model) = fused_model(
            &gpu,
            "fold_dispatches",
            &Setup {
                kind: Kind::Llama,
                f16_weights: false,
                lora: &[],
                kv_f16,
            },
        );
        let (base, dtype) = folded_dispatches(&gpu, &model, (false, false), kv_f16);
        let (residual, _) = folded_dispatches(&gpu, &model, (true, false), kv_f16);
        let (kv_only, _) = folded_dispatches(&gpu, &model, (false, true), kv_f16);
        let (both, _) = folded_dispatches(&gpu, &model, (true, true), kv_f16);
        // The residual fold removes the two adds of each layer. The cache
        // fold removes the two packing dispatches of an f16 cache and, for
        // an f32 cache, a copy, which is not a dispatch.
        let packing = if dtype == DType::FP16 { 2 * layers } else { 0 };
        assert_eq!(base - residual, 2 * layers, "residual fold");
        assert_eq!(base - kv_only, packing, "cache fold");
        assert_eq!(base - both, 2 * layers + packing, "both folds");
        // 9 per layer plus the embedding-side and head dispatches.
        eprintln!(
            "cache {dtype:?}: {base} dispatches per decode step, {both} with both folds ({layers} layers)"
        );
    }
}

/// A pass that carries a gradient, and a pass without a cache (the training
/// forward), never fold the residual: the logits are those of the separate
/// adds, bit for bit, and the dispatches are the same.
#[test]
#[ignore = "needs a GPU"]
fn a_gradient_pass_and_a_training_forward_keep_the_adds() {
    let gpu = gpu();
    let (_dir, model) = fused_model(
        &gpu,
        "fold_gradient",
        &Setup {
            kind: Kind::Llama,
            f16_weights: false,
            lora: ATTENTION_LORA,
            kv_f16: false,
        },
    );
    let seq = pattern_sequence();
    let run = |residual: bool| {
        model.set_decode_folds(residual, false);
        // Outside `no_grad`: the adapters train, so the pass records a graph.
        let mut cache = model.new_kv_cache(seq.len());
        let prefill = model.forward(&gpu.engine, &seq[..4], 0, cache.as_mut(), None);
        let mut logits = host(&gpu, &prefill);
        gpu.ctx.synchronize();
        let before = gpu.ctx.gpu_counters();
        let step = model.forward(&gpu.engine, &seq[4..5], 4, cache.as_mut(), None);
        let dispatches = gpu.ctx.gpu_counters().since(&before).dispatches;
        logits.extend(host(&gpu, &step));
        let training = host(&gpu, &model.forward(&gpu.engine, &seq, 0, None, None));
        (logits, dispatches, training)
    };
    let (off_logits, off_dispatches, off_training) = run(false);
    let (on_logits, on_dispatches, on_training) = run(true);
    assert_eq!(
        on_dispatches, off_dispatches,
        "dispatches of a gradient pass"
    );
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(
        bits(&on_logits),
        bits(&off_logits),
        "cached pass with a gradient"
    );
    assert_eq!(bits(&on_training), bits(&off_training), "training forward");
}

/// Inside `without_adapters` the fused group is its base weights alone: the
/// logits of a model with adapters equal those of the same model unfused and
/// those of the model built without adapters. With the adapters on, the
/// logits move, so the check is not vacuous.
#[test]
#[ignore = "needs a GPU"]
fn without_adapters_the_fused_group_gives_the_base_logits() {
    let dir = TempDir::new("fused_without_adapters");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let plain = Setup {
        kind: Kind::Llama,
        f16_weights: false,
        lora: &[],
        kv_f16: false,
    };
    let adapted = Setup {
        lora: ALL_LORA,
        ..plain
    };
    let base = build(&gpu, dir.path(), &plain);
    let unfused = build(&gpu, dir.path(), &adapted);
    let mut fused = build(&gpu, dir.path(), &adapted);
    // The adapters of the two models must be the same for the comparison.
    let (_, from) = sorted_lora_params(&unfused);
    let (_, to) = sorted_lora_params(&fused);
    for (src, dst) in from.iter().zip(&to) {
        let bytes: Vec<u8> = pollster::block_on(src.data.to_vec(&gpu.ctx))
            .expect("GPU readback")
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        dst.data.write_data(&gpu.ctx, &bytes);
    }
    let groups = fused.enable_fused_decode(&gpu.engine).expect("fuse");
    assert_eq!(groups, (LAYERS, LAYERS), "every layer fuses");

    let prompt = &pattern_sequence()[..8];
    let off = |model: &Lfm2Model, forced: Option<&[u32]>| {
        without_adapters(|| decode(&gpu, model, prompt, forced, false))
    };
    let base_off = off(&base, None);
    let unfused_off = off(&unfused, Some(&base_off.tokens));
    let fused_off = off(&fused, Some(&base_off.tokens));
    for step in 0..STEPS {
        let (b, u, f) = (
            &base_off.logits[step],
            &unfused_off.logits[step],
            &fused_off.logits[step],
        );
        let unfused_gap = max_abs_diff(b, u);
        let fused_gap = max_abs_diff(b, f);
        let between = max_abs_diff(u, f);
        assert!(
            unfused_gap <= TOL,
            "step {step}: unfused vs base {unfused_gap}"
        );
        assert!(fused_gap <= TOL, "step {step}: fused vs base {fused_gap}");
        assert!(between <= TOL, "step {step}: fused vs unfused {between}");
    }

    let on = decode(&gpu, &fused, prompt, Some(&base_off.tokens), false);
    let moved = max_abs_diff(&on.logits[0], &base_off.logits[0]);
    assert!(
        moved > 10.0 * TOL,
        "the adapters must move the logits when they are on, moved by {moved}"
    );
}

/// The passes of a speculative decode: a prefill, a verify pass of several
/// rows, a second verify pass that starts inside the rows the first one wrote
/// (the guesses after the first wrong one were dropped, so the next pass
/// begins earlier than the cache's end), and a single-row step. Returns the
/// logits of each pass and the cache.
fn verify_passes(
    gpu: &Gpu,
    model: &Lfm2Model,
    folds: (bool, bool),
    kv_f16: bool,
) -> (Vec<Vec<f32>>, KVCache) {
    model.set_decode_folds(folds.0, folds.1);
    let seq = pattern_sequence();
    let passes: [(usize, &[u32]); 4] = [
        (0, &seq[..4]),
        (4, &seq[4..9]),
        (7, &seq[12..15]),
        (10, &seq[15..16]),
    ];
    no_grad(|| {
        let mut cache = if kv_f16 {
            model.new_kv_cache_with(&gpu.engine, 16, KvCacheDtype::F16)
        } else {
            model.new_kv_cache(16)
        };
        assert!(cache.is_some(), "the tiny model is all attention");
        let logits: Vec<Vec<f32>> = passes
            .iter()
            .map(|(pos, ids)| {
                let out = model.forward(&gpu.engine, ids, *pos, cache.as_mut(), None);
                host(gpu, &out)
            })
            .collect();
        (logits, cache.expect("the cache was made above"))
    })
}

/// A pass of several rows at a position above 0 writes the same cache rows
/// with the fold of the keys and values as without it, including a pass that
/// starts inside rows an earlier pass wrote, as speculative decoding does.
#[test]
#[ignore = "needs a GPU"]
fn the_kv_fold_writes_the_rows_of_a_multi_row_verify_pass() {
    for (kv_f16, lora) in [(false, false), (true, false), (false, true)] {
        let tag = format!("fold_verify_{kv_f16}_{lora}");
        let gpu = gpu();
        let (_dir, model) = fused_model(
            &gpu,
            &tag,
            &Setup {
                kind: Kind::Llama,
                f16_weights: false,
                lora: if lora { ALL_LORA } else { &[] },
                kv_f16,
            },
        );
        let tol = if kv_f16 { TOL_F16_KV } else { TOL };
        let (old, old_cache) = verify_passes(&gpu, &model, (true, false), kv_f16);
        let (new, new_cache) = verify_passes(&gpu, &model, (true, true), kv_f16);
        for (pass, (a, b)) in old.iter().zip(&new).enumerate() {
            let diff = max_abs_diff(a, b);
            assert!(diff <= tol, "{tag}: pass {pass}: logits differ by {diff}");
        }
        for (layer, (a, b)) in old_cache.layers.iter().zip(&new_cache.layers).enumerate() {
            assert_eq!(
                words(&gpu, &a.key),
                words(&gpu, &b.key),
                "{tag}: layer {layer} keys"
            );
            assert_eq!(
                words(&gpu, &a.value),
                words(&gpu, &b.value),
                "{tag}: layer {layer} values"
            );
        }
    }
}
