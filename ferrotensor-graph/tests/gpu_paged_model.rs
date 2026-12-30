//! Steps over a key-value cache in pages: a sequence gets the logits it would get
//! alone, whatever runs beside it and however much of its prompt was kept.
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_paged_model -- --ignored --test-threads=1
//! ```
//!
//! The models are the small Llama of the other tests, made into the variants of the
//! other families (sliding window on all or some layers, per-head QK norms, learned
//! positions). The logits to match are those of one pass over the whole sequence
//! without a cache. With `FERROTENSOR_QWEN35_TINY_FIXTURE` the reduced models of
//! `gpu_qwen35.rs` run too.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use common::{
    pseudo_random, Gpu, Weights, EPS, FFN, HEADS, HEAD_DIM, HIDDEN, KV_HEADS, LAYERS, THETA, VOCAB,
};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, DType, Epilogue, UnifiedTensor, WgpuContext, PAGE};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, LayerShape, PagedModel, Part, Refused, Sequence, Step, Wanted,
};
use ferrotensor_graph::{Alibi, Attention, Linear, RMSNorm, ALIBI_DEFAULT_POSITIONS};
use ferrotensor_loader::qwen35_config::load_qwen35_config;
use ferrotensor_loader::WeightsContext;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// The logits of the last of some ids, from one pass without a cache.
type Whole<'a> = &'a dyn Fn(&[u32]) -> Vec<f32>;

fn read(gpu: &Gpu, t: &Tensor) -> Vec<f32> {
    pollster::block_on(t.data.to_vec(&gpu.ctx)).unwrap()
}

/// Largest difference over the largest expected magnitude (NaN-safe).
fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    let want_f64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
    let err = support::max_rel_diff_f64(got, &want_f64, 1e-12);
    assert!(err.is_finite(), "non-finite logits in rel_err comparison");
    err
}

fn best(logits: &[f32]) -> u32 {
    let top = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    top.map_or(0, |(i, _)| i as u32)
}

/// A conversation in the test: its sequence, all its ids so far, how many of them
/// are its prompt, and how many it shall have.
struct Chat {
    sequence: Sequence,
    ids: Vec<u32>,
    prompt: usize,
    end: usize,
}

/// Runs `prompts` side by side until each has 3 new tokens, a prompt in parts of at
/// most `chunk`, and holds every logits row against `whole`. Returns the ids of each
/// conversation, how many prompt tokens were kept, and the largest error.
fn side_by_side(
    (gpu, model, whole): (&Gpu, &dyn PagedModel, Whole<'_>),
    cache: &mut Conversations,
    prompts: &[Vec<u32>],
    chunk: usize,
) -> (Vec<Vec<u32>>, usize, f64) {
    let (mut kept, mut worst) = (0, 0f64);
    let mut chats: Vec<Chat> = prompts
        .iter()
        .map(|prompt| {
            let end = prompt.len() + 3;
            let begin = cache.begin(&gpu.engine, prompt, end).expect("room");
            kept += begin.sequence.len();
            Chat {
                sequence: begin.sequence,
                ids: prompt.clone(),
                prompt: prompt.len(),
                end,
            }
        })
        .collect();
    let vocab = whole(&prompts[0]).len();
    while chats.iter().any(|c| c.ids.len() < c.end) {
        // Sequences that wait for a part of their prompt and ones that decode share
        // the step.
        let mut parts = Vec::new();
        let mut who = Vec::new();
        for (i, chat) in chats.iter_mut().enumerate() {
            let at = chat.sequence.len();
            if chat.ids.len() == chat.end {
                continue;
            }
            let to = chat.ids.len().min(at + chunk);
            let logits = if to == chat.ids.len() {
                who.push(i);
                Wanted::Last
            } else {
                Wanted::None
            };
            parts.push(Part {
                sequence: &mut chat.sequence,
                ids: &chat.ids[at..to],
                logits,
            });
        }
        let mut logits = cache.run(model, &gpu.engine, &mut parts).unwrap();
        if parts.len() == 3 {
            // A step can run again until its tokens are taken.
            logits = cache.run(model, &gpu.engine, &mut parts).unwrap();
        }
        for part in parts {
            cache.advance(part.sequence, part.ids).unwrap();
        }
        let rows = logits.map_or(Vec::new(), |t| read(gpu, &t));
        assert_eq!(rows.len(), who.len() * vocab);
        for (row, &i) in rows.chunks(vocab).zip(&who) {
            let chat = &mut chats[i];
            worst = worst.max(rel_err(row, &whole(&chat.ids)));
            if chat.ids.len() == chat.prompt {
                cache.keep(&gpu.engine, &chat.sequence);
            }
            chat.ids.push(best(row));
        }
    }
    let ids = chats
        .into_iter()
        .map(|chat| {
            cache.keep(&gpu.engine, &chat.sequence);
            cache.finish(chat.sequence);
            chat.ids
        })
        .collect();
    (ids, kept, worst)
}

fn ids(n: usize, seed: u64, vocab: usize) -> Vec<u32> {
    pseudo_random(n, seed, 1.0)
        .iter()
        .map(|x| ((x + 1.0) / 2.0 * vocab as f32) as u32 % vocab as u32)
        .collect()
}

/// Runs `prompts` across FP32 (whole and chunked) and FP16 KV caches against `whole`.
/// `fp32_bound` is the relative error limit for the FP32 KV cache passes; `check_chunk_parity`
/// controls whether greedy tokens from chunk=1000 and chunk=77 must be bit-identical.
fn check_with(
    what: &str,
    gpu: &Gpu,
    model: &dyn PagedModel,
    whole: Whole<'_>,
    vocab: usize,
    fp32_bound: f64,
    check_chunk_parity: bool,
) {
    // The runs below ask for the same passes.
    let known = RefCell::new(HashMap::<Vec<u32>, Vec<f32>>::new());
    let whole = |ids: &[u32]| {
        let had = known.borrow().get(ids).cloned();
        had.unwrap_or_else(|| {
            let logits = whole(ids);
            known.borrow_mut().insert(ids.to_vec(), logits.clone());
            logits
        })
    };
    let system = ids(150, 1, vocab);
    let prompts: Vec<Vec<u32>> = [1, 130, 45, 260]
        .iter()
        .enumerate()
        .map(|(i, &n)| [&system[..], &ids(n, 2 + i as u64, vocab)[..]].concat())
        .collect();
    let mut first: Option<Vec<Vec<u32>>> = None;
    for (dtype, chunk, bound) in [
        (DType::FP32, 1000, fp32_bound),
        (DType::FP32, 77, fp32_bound),
        // An f16 keeps 11 bits of every key and value.
        (DType::FP16, 128, 1e-2),
    ] {
        let limits = CacheLimits {
            bytes: 64 << 20,
            context: 600,
            chunk,
            dtype,
            max_states: None,
        };
        let mut cache = Conversations::new(model, &gpu.engine, limits).unwrap();
        assert_eq!(
            cache.limits().dtype,
            dtype,
            "{what}: requested {dtype:?} cache fell back to {:?}",
            cache.limits().dtype
        );
        let on = (gpu, model, &whole as Whole<'_>);
        let (one, kept, a) = side_by_side(on, &mut cache, &prompts, chunk);
        assert_eq!(kept, 0, "nothing is kept yet");
        // The next turn: the reply and a few more tokens. A prompt parts from the
        // state of the turn before it at the last token, which was not run.
        let next: Vec<Vec<u32>> = one
            .iter()
            .enumerate()
            .map(|(i, c)| [&c[..], &ids(9, 20 + i as u64, vocab)[..]].concat())
            .collect();
        let (two, kept, b) = side_by_side(on, &mut cache, &next, chunk);
        let had: usize = one.iter().map(|c| c.len() - 1).sum();
        assert_eq!(kept, had, "{what}: the turn before is kept whole");
        let worst = a.max(b);
        eprintln!("{what}, {dtype:?}, parts of {chunk}: within {worst:.2e} of a whole pass");
        assert!(worst < bound, "{what}, {dtype:?}, {chunk}: {worst}");
        // The same tokens, read whole and in parts.
        if dtype == DType::FP32 && check_chunk_parity {
            assert_eq!(*first.get_or_insert_with(|| two.clone()), two, "{what}");
        }
    }
}

fn check(what: &str, gpu: &Gpu, model: &dyn PagedModel, whole: Whole<'_>, vocab: usize) {
    check_with(what, gpu, model, whole, vocab, 2e-5, true);
}

/// The attention of every layer.
fn attentions(model: &mut Lfm2Model) -> impl Iterator<Item = &mut Attention> {
    model.layers.iter_mut().filter_map(|l| match &mut l.op {
        Lfm2LayerOp::Attention(attn) => Some(attn),
        Lfm2LayerOp::Conv(_) => None,
    })
}

/// Exact `f64` forward reference for the tiny Llama fixture (`common::tiny_llama_weights`),
/// rounding 2-D weights through `f16` when `f16_weights` is true (matching how the builder
/// stores frozen f16 linear weights while keeping embeddings and RMSNorm weights in f32).
fn llama_f64_last_logits(
    weights: &Weights,
    ids: &[u32],
    f16_weights: bool,
    f16_embed: bool,
) -> Vec<f32> {
    let f16_round = |v: &[f32]| -> Vec<f64> {
        let mut buf = v.to_vec();
        if f16_weights {
            UnifiedTensor::round_through_f16(&mut buf);
        }
        buf.into_iter().map(f64::from).collect()
    };
    let get = |name: &str, round: bool| -> Vec<f64> {
        let v = &weights[name].1;
        if round {
            f16_round(v)
        } else {
            v.iter().map(|&x| f64::from(x)).collect()
        }
    };
    let rms_norm = |x: &[f64], w: &[f64], rows: usize, dim: usize| -> Vec<f64> {
        let mut out = vec![0.0f64; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ms: f64 = row.iter().map(|&v| v * v).sum::<f64>() / dim as f64;
            let inv = (ms + f64::from(EPS)).sqrt().recip();
            for c in 0..dim {
                out[r * dim + c] = row[c] * inv * w[c];
            }
        }
        out
    };
    let linear = |x: &[f64], w: &[f64], rows: usize, k: usize, n: usize| -> Vec<f64> {
        let mut out = vec![0.0f64; rows * n];
        for r in 0..rows {
            for c in 0..n {
                let mut acc = 0.0f64;
                for p in 0..k {
                    acc += x[r * k + p] * w[c * k + p];
                }
                out[r * n + c] = acc;
            }
        }
        out
    };
    let rope = |x: &mut [f64], rows: usize, heads: usize| {
        let half = HEAD_DIM / 2;
        for pos in 0..rows {
            for h in 0..heads {
                let base = (pos * heads + h) * HEAD_DIM;
                for i in 0..half {
                    let freq = f64::from(THETA).powf(-2.0 * i as f64 / HEAD_DIM as f64);
                    let (s, c) = (pos as f64 * freq).sin_cos();
                    let a = x[base + i];
                    let b = x[base + half + i];
                    x[base + i] = a * c - b * s;
                    x[base + half + i] = a * s + b * c;
                }
            }
        }
    };
    let rows = ids.len();
    // Builder stores `embed_tokens` in f16 when `use_f16` is true (widened on lookup).
    let emb = get("model.embed_tokens.weight", f16_embed);
    let mut x = vec![0.0f64; rows * HIDDEN];
    for (r, &id) in ids.iter().enumerate() {
        let src = &emb[id as usize * HIDDEN..(id as usize + 1) * HIDDEN];
        x[r * HIDDEN..(r + 1) * HIDDEN].copy_from_slice(src);
    }
    let scale = (HEAD_DIM as f64).sqrt().recip();
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let n1 = rms_norm(
            &x,
            &get(&format!("{p}.input_layernorm.weight"), false),
            rows,
            HIDDEN,
        );
        let mut q = linear(
            &n1,
            &get(&format!("{p}.self_attn.q_proj.weight"), f16_weights),
            rows,
            HIDDEN,
            HEADS * HEAD_DIM,
        );
        let mut k = linear(
            &n1,
            &get(&format!("{p}.self_attn.k_proj.weight"), f16_weights),
            rows,
            HIDDEN,
            KV_HEADS * HEAD_DIM,
        );
        let v = linear(
            &n1,
            &get(&format!("{p}.self_attn.v_proj.weight"), f16_weights),
            rows,
            HIDDEN,
            KV_HEADS * HEAD_DIM,
        );
        rope(&mut q, rows, HEADS);
        rope(&mut k, rows, KV_HEADS);
        let mut attn_out = vec![0.0f64; rows * HEADS * HEAD_DIM];
        let ratio = HEADS / KV_HEADS;
        for r in 0..rows {
            for h in 0..HEADS {
                let kvh = h / ratio;
                let qh = &q[(r * HEADS + h) * HEAD_DIM..][..HEAD_DIM];
                let mut scores = Vec::with_capacity(r + 1);
                let mut max_s = f64::NEG_INFINITY;
                for t in 0..=r {
                    let kt = &k[(t * KV_HEADS + kvh) * HEAD_DIM..][..HEAD_DIM];
                    let s: f64 = qh.iter().zip(kt).map(|(&a, &b)| a * b).sum::<f64>() * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0f64;
                let out_slice = &mut attn_out[(r * HEADS + h) * HEAD_DIM..][..HEAD_DIM];
                for (t, &s) in scores.iter().enumerate() {
                    let w = (s - max_s).exp();
                    denom += w;
                    let vt = &v[(t * KV_HEADS + kvh) * HEAD_DIM..][..HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        out_slice[d] += w * vt[d];
                    }
                }
                for v in out_slice.iter_mut() {
                    *v /= denom;
                }
            }
        }
        let o = linear(
            &attn_out,
            &get(&format!("{p}.self_attn.o_proj.weight"), f16_weights),
            rows,
            HEADS * HEAD_DIM,
            HIDDEN,
        );
        for (xi, oi) in x.iter_mut().zip(&o) {
            *xi += oi;
        }
        let n2 = rms_norm(
            &x,
            &get(&format!("{p}.post_attention_layernorm.weight"), false),
            rows,
            HIDDEN,
        );
        let gate = linear(
            &n2,
            &get(&format!("{p}.mlp.gate_proj.weight"), f16_weights),
            rows,
            HIDDEN,
            FFN,
        );
        let up = linear(
            &n2,
            &get(&format!("{p}.mlp.up_proj.weight"), f16_weights),
            rows,
            HIDDEN,
            FFN,
        );
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = linear(
            &act,
            &get(&format!("{p}.mlp.down_proj.weight"), f16_weights),
            rows,
            FFN,
            HIDDEN,
        );
        for (xi, di) in x.iter_mut().zip(&down) {
            *xi += di;
        }
    }
    let last_x = &x[(rows - 1) * HIDDEN..rows * HIDDEN];
    let normed = rms_norm(last_x, &get("model.norm.weight", false), 1, HIDDEN);
    linear(
        &normed,
        &get("lm_head.weight", f16_weights),
        1,
        HIDDEN,
        VOCAB,
    )
    .into_iter()
    .map(|v| v as f32)
    .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn sequences_side_by_side_get_the_logits_they_get_alone() {
    let dir = common::TempDir::new("paged");
    let weights = common::tiny_llama_weights();
    common::write_tiny_llama(dir.path(), &weights);
    let gpu = common::gpu();
    let build = || common::build_model(&gpu, dir.path(), None, false);
    let norm = |seed: u64| {
        let weight: Vec<f32> = pseudo_random(HEAD_DIM, seed, 0.25)
            .iter()
            .map(|v| v + 1.0)
            .collect();
        let weight = UnifiedTensor::new(&gpu.ctx, &weight, &[HEAD_DIM]);
        RMSNorm::new(Tensor::frozen(gpu.ctx.clone(), weight), 1e-6)
    };
    let llama = build();
    let mut mistral = build();
    attentions(&mut mistral).for_each(|a| a.window = Some(40));
    // Qwen2 windows some of its layers, so there are two groups of them.
    let mut qwen2 = build();
    attentions(&mut qwen2)
        .skip(1)
        .for_each(|a| a.window = Some(130));
    let mut qwen3 = build();
    attentions(&mut qwen3).for_each(|a| (a.q_norm, a.k_norm) = (Some(norm(3)), Some(norm(4))));
    let mut smollm3 = build();
    attentions(&mut smollm3)
        .skip(1)
        .for_each(|a| a.rope = false);
    let mut gpt2 = build();
    attentions(&mut gpt2).for_each(|a| a.rope = false);
    let table = pseudo_random(700 * HIDDEN, 5, 0.5);
    let table = UnifiedTensor::new(&gpu.ctx, &table, &[700, HIDDEN]);
    let gpt2 = gpt2.with_learned_positions(Tensor::frozen(gpu.ctx.clone(), table));
    let mut opt = build();
    attentions(&mut opt).for_each(|a| a.rope = false);
    let table = pseudo_random(702 * HIDDEN, 6, 0.5);
    let table = UnifiedTensor::new(&gpu.ctx, &table, &[702, HIDDEN]);
    let opt = opt.with_learned_positions_offset(Tensor::frozen(gpu.ctx.clone(), table), 2);
    assert_eq!(opt.max_positions(), Some(700));
    for (what, model) in [
        ("Llama", &llama),
        ("a window on every layer, as Mistral", &mistral),
        ("a window on some layers, as Qwen2", &qwen2),
        ("norms of the heads, as Qwen3", &qwen3),
        ("no RoPE in some layers, as SmolLM3", &smollm3),
        ("learned positions, as GPT-2", &gpt2),
        ("learned positions from the third row on, as OPT", &opt),
    ] {
        let whole = |ids: &[u32]| read(&gpu, &model.forward_last_row(&gpu.engine, ids, 0, None));
        check(what, &gpu, model, &whole, VOCAB);
    }

    // Paged model with f16 weights checked against an exact f64 reference:
    // (a) With cooperative matmul disabled, all rows run on f32-input kernels, matching
    //     the exact f64 reference within 2e-5 with bit-identical chunk parity.
    // (b) With default cooperative routing active, M >= 2 runs linear/head projections on
    //     cooperative matrices that stage activations in f16 across layers and the head,
    //     whereas M = 1 uses f32-input matvec. The limit is strictly twice the ordinary
    //     whole-pass path's largest error against the exact f64 reference on the same
    //     turn-1 and turn-2 sequences (no arbitrary floor).
    //     Measured on NVIDIA H100 NVL (Vulkan 620.70.10): ordinary_vs_f64 = 7.365e-4,
    //     ours_vs_f64 = 6.74e-4 (parts of 1000) / 7.37e-4 (parts of 77), 2 * ordinary = 1.473e-3.
    let llama_f16 = common::build_model(&gpu, dir.path(), None, true);
    let f16_embed = llama_f16.embed_tokens.data.dtype == DType::FP16;
    let whole_f64 = |ids: &[u32]| llama_f64_last_logits(&weights, ids, true, f16_embed);
    let prev_coop = gpu.engine.coop_matmul_active();
    gpu.engine.set_coop_routed(false);
    check_with(
        "Llama (f16 weights, scalar matmul)",
        &gpu,
        &llama_f16,
        &whole_f64,
        VOCAB,
        2e-5,
        true,
    );
    gpu.engine.set_coop_routed(prev_coop);
    if prev_coop {
        let system = ids(150, 1, VOCAB);
        let turn1_prompts: Vec<Vec<u32>> = [1, 130, 45, 260]
            .iter()
            .enumerate()
            .map(|(i, &n)| [&system[..], &ids(n, 2 + i as u64, VOCAB)[..]].concat())
            .collect();
        let mut ordinary_worst = 0.0f64;
        for (i, p) in turn1_prompts.iter().enumerate() {
            // Measure ordinary whole-pass forward_last_row against exact f64 across turn-1
            // (prompt + 3 greedy decode steps) and turn-2 (+ 9 follow-up tokens + 3 steps),
            // matching the exact sequence lengths tested by check_with.
            let mut seq = p.clone();
            for _ in 0..3 {
                let ref_logits = whole_f64(&seq);
                let got = read(
                    &gpu,
                    &llama_f16.forward_last_row(&gpu.engine, &seq, 0, None),
                );
                ordinary_worst = ordinary_worst.max(rel_err(&got, &ref_logits));
                seq.push(best(&ref_logits));
            }
            seq.extend_from_slice(&ids(9, 20 + i as u64, VOCAB));
            for _ in 0..3 {
                let ref_logits = whole_f64(&seq);
                let got = read(
                    &gpu,
                    &llama_f16.forward_last_row(&gpu.engine, &seq, 0, None),
                );
                ordinary_worst = ordinary_worst.max(rel_err(&got, &ref_logits));
                seq.push(best(&ref_logits));
            }
        }
        assert!(
            ordinary_worst > 0.0,
            "expected positive f16 cooperative difference against f64"
        );
        let limit = 2.0 * ordinary_worst;
        eprintln!(
            "Llama (f16 weights, default routing): ordinary_vs_f64={ordinary_worst:.3e}, limit={limit:.3e}"
        );
        check_with(
            "Llama (f16 weights, default routing)",
            &gpu,
            &llama_f16,
            &whole_f64,
            VOCAB,
            limit,
            false,
        );
    } else {
        eprintln!(
            "note: cooperative matmul inactive on this adapter; skipping duplicate f16 cooperative routing check"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_model_that_the_page_path_does_not_model_is_refused_by_name() {
    let dir = common::TempDir::new("paged_multipliers");
    common::write_tiny_llama(dir.path(), &common::tiny_llama_weights());
    let gpu = common::gpu();
    let build = || common::build_model(&gpu, dir.path(), None, false);
    assert_eq!(build().layer_shapes().unwrap().len(), LAYERS);

    let mut residual = build();
    residual.layers[LAYERS - 1].residual_scale = 0.22;
    let mut attention = build();
    attentions(&mut attention)
        .skip(LAYERS - 1)
        .for_each(|a| a.attention_scale = Some(0.015625));
    let mut parallel = build();
    parallel.layers[LAYERS - 1].parallel_residual = true;
    let mut partial = build();
    attentions(&mut partial)
        .skip(LAYERS - 1)
        .for_each(|a| a.rotary_dim = a.head_dim / 2);
    let mut alibi = build();
    let table = Alibi::new(&gpu.ctx, HEADS, ALIBI_DEFAULT_POSITIONS);
    attentions(&mut alibi).for_each(|a| {
        a.rope = false;
        a.alibi = Some(table.clone());
    });
    for (name, model) in [
        ("embedding_multiplier", build().with_embedding_scale(12.0)),
        ("logits_scaling", build().with_logits_scale(0.125)),
        ("residual_multiplier", residual),
        ("attention_multiplier", attention),
        ("use_parallel_residual", parallel),
        ("rotary_pct", partial),
        ("ALiBi position biases", alibi),
    ] {
        let limits = CacheLimits {
            bytes: 1 << 20,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        };
        let error = Conversations::new(&model, &gpu.engine, limits)
            .err()
            .expect("the model must be refused");
        assert!(error.contains(name), "{name}: {error}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn conversations_enforces_limits_ownership_growth_full_cache_and_overflow_isolation() {
    let dir = common::TempDir::new("paged_guards");
    common::write_tiny_llama(dir.path(), &common::tiny_llama_weights());
    let gpu = common::gpu();
    let llama = common::build_model(&gpu, dir.path(), None, false);

    // 1. Oversized request is refused before growing the GPU cache.
    let limits = CacheLimits {
        bytes: 64 << 20,
        context: 128,
        chunk: 64,
        dtype: DType::FP32,
        max_states: None,
    };
    let mut cache = Conversations::new(&llama, &gpu.engine, limits).unwrap();
    assert_eq!(cache.bytes(), 0);
    assert!(matches!(
        cache.begin(&gpu.engine, &ids(10, 1, VOCAB), 256),
        Err(Refused::TooLong(_))
    ));
    assert_eq!(
        cache.bytes(),
        0,
        "refused TooLong request must not grow the cache"
    );

    // 2. Sequence past its reserved `total` returns Err.
    let mut seq = cache
        .begin(&gpu.engine, &ids(4, 2, VOCAB), 6)
        .expect("fits")
        .sequence;
    let p_ok = ids(6, 2, VOCAB);
    let _ = cache
        .run(
            &llama,
            &gpu.engine,
            &mut [Part {
                sequence: &mut seq,
                ids: &p_ok,
                logits: Wanted::Last,
            }],
        )
        .expect("within total");
    cache.advance(&mut seq, &p_ok).unwrap();
    let past_err = cache.run(
        &llama,
        &gpu.engine,
        &mut [Part {
            sequence: &mut seq,
            ids: &[1],
            logits: Wanted::Last,
        }],
    );
    assert!(
        past_err.is_err(),
        "running past reserved total must return Err"
    );
    assert!(
        cache.advance(&mut seq, &[1]).is_err(),
        "advance after a failed run must return Err"
    );

    // 3. Foreign sequence from cache B is rejected by cache A.
    let mut cache_b = Conversations::new(&llama, &gpu.engine, limits).unwrap();
    let mut foreign = cache_b
        .begin(&gpu.engine, &ids(4, 3, VOCAB), 10)
        .expect("fits b")
        .sequence;
    let foreign_err = cache.run(
        &llama,
        &gpu.engine,
        &mut [Part {
            sequence: &mut foreign,
            ids: &[1, 2],
            logits: Wanted::Last,
        }],
    );
    assert!(
        foreign_err.is_err(),
        "sequence from another cache must return Err"
    );
    cache.finish(seq);
    cache_b.finish(foreign);

    // 4. GPT-2 past its learned position table returns Err (never panics).
    let mut gpt2 = common::build_model(&gpu, dir.path(), None, false);
    attentions(&mut gpt2).for_each(|a| a.rope = false);
    let pos_table =
        UnifiedTensor::new(&gpu.ctx, &pseudo_random(32 * HIDDEN, 9, 0.5), &[32, HIDDEN]);
    let gpt2 = gpt2.with_learned_positions(Tensor::frozen(gpu.ctx.clone(), pos_table));
    let mut gpt2_cache = Conversations::new(
        &gpt2,
        &gpu.engine,
        CacheLimits {
            bytes: 64 << 20,
            context: 100,
            chunk: 64,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    assert_eq!(gpt2_cache.limits().context, 32);
    assert!(matches!(
        gpt2_cache.begin(&gpu.engine, &ids(33, 4, VOCAB), 33),
        Err(Refused::TooLong(_))
    ));
    let mut gseq = gpt2_cache
        .begin(&gpu.engine, &ids(30, 4, VOCAB), 32)
        .expect("fits 32")
        .sequence;
    let g_ids = ids(32, 4, VOCAB);
    let _ = gpt2_cache
        .run(
            &gpt2,
            &gpu.engine,
            &mut [Part {
                sequence: &mut gseq,
                ids: &g_ids,
                logits: Wanted::Last,
            }],
        )
        .expect("32 tokens fit");
    gpt2_cache.advance(&mut gseq, &g_ids).unwrap();
    assert!(
        gpt2_cache
            .run(
                &gpt2,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut gseq,
                    ids: &[1],
                    logits: Wanted::Last,
                }],
            )
            .is_err(),
        "token 33 past 32-entry GPT-2 position table must return Err"
    );
    gpt2_cache.finish(gseq);

    // 5. Full 1-page cache partial-prefix reuse on GPU.
    let one_page_bytes = {
        let shapes = llama.layer_shapes().unwrap();
        let per_layer = 2 * PAGE * shapes[0].kv_heads * shapes[0].head_dim * 4;
        (per_layer * shapes.len()) as u64
    };
    let mut full_cache = Conversations::new(
        &llama,
        &gpu.engine,
        CacheLimits {
            bytes: one_page_bytes,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let p100 = ids(100, 11, VOCAB);
    let mut s1 = full_cache
        .begin(&gpu.engine, &p100, PAGE)
        .expect("1st begin")
        .sequence;
    let logits1 = full_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s1,
                ids: &p100,
                logits: Wanted::Last,
            }],
        )
        .unwrap()
        .unwrap();
    full_cache.advance(&mut s1, &p100).unwrap();
    full_cache.keep(&gpu.engine, &s1);
    full_cache.finish(s1);

    let b2 = full_cache
        .begin(&gpu.engine, &p100, PAGE)
        .expect("2nd begin on 1-page full cache must succeed");
    assert_eq!(b2.sequence.len(), 99);
    let mut s2 = b2.sequence;
    let logits2 = full_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s2,
                ids: &p100[99..],
                logits: Wanted::Last,
            }],
        )
        .unwrap()
        .unwrap();
    full_cache.advance(&mut s2, &p100[99..]).unwrap();
    full_cache.finish(s2);
    assert!(rel_err(&read(&gpu, &logits2), &read(&gpu, &logits1)) < 2e-5);

    // 6. Cache growth while pages are actively in use preserves live keys/values.
    let mut grow_cache = Conversations::new(
        &llama,
        &gpu.engine,
        CacheLimits {
            bytes: one_page_bytes * 6,
            context: PAGE * 3,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let pa = ids(20, 12, VOCAB);
    let mut sa = grow_cache
        .begin(&gpu.engine, &pa, 30)
        .expect("begin a")
        .sequence;
    let _ = grow_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [Part {
                sequence: &mut sa,
                ids: &pa,
                logits: Wanted::Last,
            }],
        )
        .unwrap();
    grow_cache.advance(&mut sa, &pa).unwrap();
    let pages_before = grow_cache.book().pages();
    // Begin conversation B requiring more pages, forcing GPU cache.grow() while A's pages are live.
    let pb = ids(150, 13, VOCAB);
    let mut sb = grow_cache
        .begin(&gpu.engine, &pb, 200)
        .expect("begin b triggers grow")
        .sequence;
    assert!(
        grow_cache.book().pages()[0] > pages_before[0],
        "expected cache growth with live pages"
    );
    let next_a = ids(3, 14, VOCAB);
    let out_grow = grow_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [
                Part {
                    sequence: &mut sa,
                    ids: &next_a,
                    logits: Wanted::Last,
                },
                Part {
                    sequence: &mut sb,
                    ids: &pb[..PAGE],
                    logits: Wanted::None,
                },
            ],
        )
        .unwrap()
        .unwrap();
    grow_cache.advance(&mut sa, &next_a).unwrap();
    let full_a = [&pa[..], &next_a[..]].concat();
    let want_a = read(&gpu, &llama.forward_last_row(&gpu.engine, &full_a, 0, None));
    assert!(rel_err(&read(&gpu, &out_grow), &want_a) < 2e-5);
    grow_cache.finish(sa);
    grow_cache.finish(sb);

    // 7. Two-conversation overflow retry and freed-page NaN isolation.
    // Keep `embed_tokens` finite in f16 (token 1 has [1.0, 0.0, ...], other tokens have 0.0
    // in dim 0) and set f32 `input_layernorm.weight[0] = 20_000.0`, so token 1's post-RMSNorm
    // dim 0 is `sqrt(HIDDEN) * 20_000.0 ~= 113,137.0 > 65,504.0` (finite in f32, overflows f16
    // cooperative-matrix staging in layer 0 projections) while clean tokens stay 0.0 in dim 0.
    let mut weights_ov = common::tiny_llama_weights();
    {
        let emb = weights_ov
            .get_mut("model.embed_tokens.weight")
            .expect("embed_tokens");
        for t in 0..VOCAB {
            if t == 1 {
                for d in 0..HIDDEN {
                    emb.1[t * HIDDEN + d] = if d == 0 { 1.0 } else { 0.0 };
                }
            } else {
                emb.1[t * HIDDEN] = 0.0;
            }
        }
        let norm0 = weights_ov
            .get_mut("model.layers.0.input_layernorm.weight")
            .expect("layer 0 input_layernorm");
        norm0.1[0] = 20_000.0;
    }
    let dir_ov = common::TempDir::new("paged_ov");
    common::write_tiny_llama(dir_ov.path(), &weights_ov);
    let model_ov = common::build_model(&gpu, dir_ov.path(), None, true);
    let mut ov_cache = Conversations::new(
        &model_ov,
        &gpu.engine,
        CacheLimits {
            bytes: one_page_bytes * 2,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    // 16 + 16 = 32 rows guarantees `ids.len() >= COOP_MIN_ROWS` so cooperative matmuls run.
    let clean_prompt: Vec<u32> = (2..18).collect();
    let mut bad_prompt: Vec<u32> = (2..18).collect();
    bad_prompt[1] = 1; // token 1 triggers f32-finite post-RMSNorm value > 65,504
    let mut s_clean = ov_cache
        .begin(&gpu.engine, &clean_prompt, 32)
        .expect("clean")
        .sequence;
    let mut s_bad = ov_cache
        .begin(&gpu.engine, &bad_prompt, 32)
        .expect("bad")
        .sequence;
    let coop_was_active = gpu.engine.coop_matmul_active();
    let flash_was_active = gpu.engine.flash_coop_active();
    let ov_before = pollster::block_on(gpu.engine.coop_f16_overflows(&gpu.ctx)).unwrap();
    let logits_pair = ov_cache
        .run(
            &model_ov,
            &gpu.engine,
            &mut [
                Part {
                    sequence: &mut s_clean,
                    ids: &clean_prompt,
                    logits: Wanted::Last,
                },
                Part {
                    sequence: &mut s_bad,
                    ids: &bad_prompt,
                    logits: Wanted::Last,
                },
            ],
        )
        .unwrap()
        .unwrap();
    if coop_was_active {
        let ov_after = pollster::block_on(gpu.engine.coop_f16_overflows(&gpu.ctx)).unwrap();
        assert!(
            ov_after > ov_before,
            "expected cooperative f16 overflow to trigger and be counted (before={ov_before}, after={ov_after})"
        );
        assert!(
            !gpu.engine.coop_matmul_active(),
            "overflowing paged step must permanently disable cooperative routing on the engine"
        );
    } else {
        eprintln!(
            "note: cooperative matmul inactive on this adapter; f16 overflow retry assertion skipped"
        );
    }
    let pair_vec = read(&gpu, &logits_pair);
    let clean_got = &pair_vec[..VOCAB];
    let bad_got = &pair_vec[VOCAB..2 * VOCAB];
    // Compare clean and overflowing conversations against exact single-pass f32 reference.
    gpu.engine.set_coop_routed(false);
    let clean_want = read(
        &gpu,
        &model_ov.forward_last_row(&gpu.engine, &clean_prompt, 0, None),
    );
    let bad_want = read(
        &gpu,
        &model_ov.forward_last_row(&gpu.engine, &bad_prompt, 0, None),
    );
    assert!(
        rel_err(clean_got, &clean_want) < 2e-5,
        "overflow in sibling conversation must not spoil clean conversation"
    );
    assert!(
        rel_err(bad_got, &bad_want) < 2e-5,
        "overflowing conversation must recover via f32 retry"
    );
    ov_cache.advance(&mut s_clean, &clean_prompt).unwrap();
    ov_cache.advance(&mut s_bad, &bad_prompt).unwrap();
    ov_cache.finish(s_clean);
    ov_cache.finish(s_bad);

    // 8. Freed-page NaN isolation: poison every KV slot (0..128) of the sole page in a
    // 1-page pool with actual NaN values via a NaN token embedding, free that page, then
    // reuse it for 3 finite tokens so slots 3..128 still hold NaN in GPU memory.
    let mut weights_nan = common::tiny_llama_weights();
    {
        let emb = weights_nan
            .get_mut("model.embed_tokens.weight")
            .expect("embed_tokens");
        emb.1[..HIDDEN].fill(f32::NAN); // token 0 writes NaN into every layer's K and V
    }
    let dir_nan = common::TempDir::new("paged_nan_reuse");
    common::write_tiny_llama(dir_nan.path(), &weights_nan);
    let model_nan = common::build_model(&gpu, dir_nan.path(), None, false);
    let mut nan_cache = Conversations::new(
        &model_nan,
        &gpu.engine,
        CacheLimits {
            bytes: one_page_bytes,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let poison_ids = vec![0u32; PAGE];
    let mut s_poison = nan_cache
        .begin(&gpu.engine, &poison_ids, PAGE)
        .expect("begin poison")
        .sequence;
    let poison_logits = nan_cache
        .run(
            &model_nan,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s_poison,
                ids: &poison_ids,
                logits: Wanted::Last,
            }],
        )
        .unwrap()
        .unwrap();
    assert!(
        read(&gpu, &poison_logits).iter().all(|v| v.is_nan()),
        "poison pass must write NaNs into page 0"
    );
    nan_cache.advance(&mut s_poison, &poison_ids).unwrap();
    nan_cache.finish(s_poison);
    // Reuse the freed NaN-filled page 0 for 3 finite tokens; unseen slots 3..128 stay NaN.
    let p_next = vec![6u32, 7, 8];
    let mut s_next = nan_cache
        .begin(&gpu.engine, &p_next, 16)
        .expect("reuse freed NaN page")
        .sequence;
    let logits_next = nan_cache
        .run(
            &model_nan,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s_next,
                ids: &p_next,
                logits: Wanted::Last,
            }],
        )
        .unwrap()
        .unwrap();
    let next_want = read(
        &gpu,
        &model_nan.forward_last_row(&gpu.engine, &p_next, 0, None),
    );
    assert!(
        rel_err(&read(&gpu, &logits_next), &next_want) < 2e-5,
        "reused freed page with NaNs in unseen slots must stay exact and finite"
    );
    // Restore shared engine cooperative state so test order stays independent.
    gpu.engine.set_coop_routed(coop_was_active);
    gpu.engine.set_flash_coop(flash_was_active);
    nan_cache.finish(s_next);
}

#[test]
#[ignore = "needs a GPU"]
fn ffn_widest_row_binding_limit_errors_before_wgpu_panic() {
    let dir = common::TempDir::new("paged_ffn_limit");
    common::write_tiny_llama(dir.path(), &common::tiny_llama_weights());
    let gpu = common::gpu();
    let mut wide_model = common::build_model(&gpu, dir.path(), None, false);
    wide_model.layers.truncate(1);
    const WIDE_FFN: usize = 65_536;
    wide_model.layers[0].mlp.gate_proj = Some(Linear::new(Tensor::frozen(
        gpu.ctx.clone(),
        UnifiedTensor::zeros(&gpu.ctx, &[HIDDEN, WIDE_FFN]),
    )));
    wide_model.layers[0].mlp.up_proj = Linear::new(Tensor::frozen(
        gpu.ctx.clone(),
        UnifiedTensor::zeros(&gpu.ctx, &[HIDDEN, WIDE_FFN]),
    ));
    wide_model.layers[0].mlp.down_proj = Linear::new(Tensor::frozen(
        gpu.ctx.clone(),
        UnifiedTensor::zeros(&gpu.ctx, &[WIDE_FFN, HIDDEN]),
    ));
    assert_eq!(wide_model.widest_row(), Some(WIDE_FFN));

    let limit = ComputeEngine::storage_binding_limit(&gpu.ctx);
    let max_fit = (limit / (WIDE_FFN as u64 * 4)) as usize;
    let rows = max_fit + 1;
    if limit == (128u64 << 20) {
        assert_eq!(
            rows, 513,
            "128 MiB limit with inner width 65,536 fits 512 rows"
        );
    }
    let mut cache = Conversations::new(
        &wide_model,
        &gpu.engine,
        CacheLimits {
            bytes: 32 << 20,
            context: rows,
            chunk: rows,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .expect("cache");
    let prompt = vec![1u32; rows];
    let mut seq = cache
        .begin(&gpu.engine, &prompt, rows)
        .expect("begin")
        .sequence;
    let err = cache
        .run(
            &wide_model,
            &gpu.engine,
            &mut [Part {
                sequence: &mut seq,
                ids: &prompt,
                logits: Wanted::Last,
            }],
        )
        .expect_err(
            "FFN rows exceeding storage binding limit must return Err instead of panicking",
        );
    let expected = format!("at most {max_fit} rows fit");
    assert!(
        err.contains(&expected),
        "error must name how many rows fit ({expected}), got: {err}"
    );
    cache.finish(seq);
}

#[test]
#[ignore = "needs a GPU"]
fn paged_run_guards_vocab_drop_chunk_precheck_and_wanted_all() {
    let dir = common::TempDir::new("paged_l4_guards");
    common::write_tiny_llama(dir.path(), &common::tiny_llama_weights());
    let gpu = common::gpu();
    let llama = common::build_model(&gpu, dir.path(), None, false);
    let one_page_bytes = {
        let shapes = llama.layer_shapes().unwrap();
        let per_layer = 2 * PAGE * shapes[0].kv_heads * shapes[0].head_dim * 4;
        (per_layer * shapes.len()) as u64
    };

    // 1. chunk == 0 is refused where the cache is constructed.
    assert!(
        Conversations::new(
            &llama,
            &gpu.engine,
            CacheLimits {
                bytes: one_page_bytes * 2,
                context: PAGE,
                chunk: 0,
                dtype: DType::FP32,
                max_states: None,
            },
        )
        .is_err(),
        "Conversations::new must refuse chunk == 0"
    );

    // 2. Dropping a Sequence without finish returns its reserved and held pages.
    let mut one_page_cache = Conversations::new(
        &llama,
        &gpu.engine,
        CacheLimits {
            bytes: one_page_bytes,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let p_drop = ids(6, 31, VOCAB);
    let mut s_drop = one_page_cache
        .begin(&gpu.engine, &p_drop, PAGE)
        .expect("first begin")
        .sequence;
    assert_eq!(
        one_page_cache
            .begin(&gpu.engine, &p_drop, PAGE)
            .unwrap_err(),
        Refused::Later
    );
    let _ = one_page_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s_drop,
                ids: &p_drop,
                logits: Wanted::Last,
            }],
        )
        .unwrap();
    one_page_cache.advance(&mut s_drop, &p_drop).unwrap();
    // Drop without calling finish (simulating `?` or client disconnect).
    drop(s_drop);
    let p_after = ids(5, 32, VOCAB);
    let mut s_after = one_page_cache
        .begin(&gpu.engine, &p_after, PAGE)
        .expect("begin after dropping sequence must succeed")
        .sequence;
    let out_after = one_page_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s_after,
                ids: &p_after,
                logits: Wanted::Last,
            }],
        )
        .unwrap()
        .unwrap();
    let want_after = read(
        &gpu,
        &llama.forward_last_row(&gpu.engine, &p_after, 0, None),
    );
    assert!(rel_err(&read(&gpu, &out_after), &want_after) < 2e-5);
    one_page_cache.finish(s_after);

    // 3. Out-of-vocab token ids are refused naming token id and place, and a second
    //    part failing pre-checks never drops kept states for the first part.
    let mut two_page_cache = Conversations::new(
        &llama,
        &gpu.engine,
        CacheLimits {
            bytes: one_page_bytes * 2,
            context: PAGE * 2,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let kept1: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let kept2: Vec<u32> = vec![11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
    for prompt in [&kept1, &kept2] {
        let mut s = two_page_cache
            .begin(&gpu.engine, prompt, PAGE)
            .expect("begin kept")
            .sequence;
        let _ = two_page_cache
            .run(
                &llama,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut s,
                    ids: prompt,
                    logits: Wanted::None,
                }],
            )
            .unwrap();
        two_page_cache.advance(&mut s, prompt).unwrap();
        two_page_cache.keep(&gpu.engine, &s);
        two_page_cache.finish(s);
    }
    // Both pages are now held by kept1 and kept2; zero pages are free.
    // Begin two fresh sequences (no pages allocated yet, only reserved).
    let mut sa = two_page_cache
        .begin(&gpu.engine, &[21, 22], PAGE)
        .expect("begin sa")
        .sequence;
    let mut sb = two_page_cache
        .begin(&gpu.engine, &[23, 24], 4)
        .expect("begin sb")
        .sequence;
    // Out-of-vocab id in part 1 index 2 must be refused naming token id and place.
    let bad_id = VOCAB as u32 + 5;
    let vocab_err = two_page_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [
                Part {
                    sequence: &mut sa,
                    ids: &[21, 22],
                    logits: Wanted::None,
                },
                Part {
                    sequence: &mut sb,
                    ids: &[23, 24, bad_id],
                    logits: Wanted::Last,
                },
            ],
        )
        .expect_err("token id outside vocab must return Err");
    assert!(
        vocab_err.contains(&bad_id.to_string())
            && vocab_err.contains("part 1")
            && vocab_err.contains("index 2"),
        "vocab error must name token id and place, got: {vocab_err}"
    );
    // Part 0 is valid and would evict a kept state if extend ran first; part 1 exceeds
    // its reserved total of 4, so the pre-check loop must refuse before extend drops kept states.
    let precheck_err = two_page_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [
                Part {
                    sequence: &mut sa,
                    ids: &[21, 22],
                    logits: Wanted::None,
                },
                Part {
                    sequence: &mut sb,
                    ids: &[23, 24, 25, 26, 27],
                    logits: Wanted::Last,
                },
            ],
        )
        .expect_err("part 1 past reserved total must return Err");
    assert!(
        precheck_err.contains("cannot go on"),
        "unexpected pre-check error: {precheck_err}"
    );
    two_page_cache.finish(sa);
    two_page_cache.finish(sb);
    // Both kept states must still be intact (2 pages held by kept1 and kept2),
    // and the oldest kept state (kept1, which extend(sa) would have evicted first)
    // must still reuse its prefix.
    assert_eq!(
        two_page_cache.book().held(),
        vec![2],
        "refused step must not have evicted any kept state"
    );
    let b1 = two_page_cache
        .begin(&gpu.engine, &kept1, PAGE)
        .expect("re-begin kept1");
    assert_eq!(
        b1.sequence.len(),
        kept1.len() - 1,
        "refused step must not have evicted the oldest kept state"
    );
    two_page_cache.finish(b1.sequence);

    // 4. Wanted::All runs on GPU both alone ([1, n, vocab]) and alongside a Wanted::None
    //    part ([n, vocab]), matching exact single-pass logits on every row.
    let mut all_cache = Conversations::new(
        &llama,
        &gpu.engine,
        CacheLimits {
            bytes: 16 << 20,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let p_all = ids(5, 41, VOCAB);
    let mut s_all = all_cache
        .begin(&gpu.engine, &p_all, 16)
        .expect("begin all")
        .sequence;
    let all_logits = all_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s_all,
                ids: &p_all,
                logits: Wanted::All,
            }],
        )
        .unwrap()
        .unwrap();
    assert_eq!(all_logits.data.shape, [1, p_all.len(), VOCAB]);
    let all_vec = read(&gpu, &all_logits);
    for (r, row) in all_vec.chunks(VOCAB).enumerate() {
        let want = read(
            &gpu,
            &llama.forward_last_row(&gpu.engine, &p_all[..=r], 0, None),
        );
        assert!(
            rel_err(row, &want) < 2e-5,
            "Wanted::All solo row {r} drifted from single-pass reference"
        );
    }
    all_cache.advance(&mut s_all, &p_all).unwrap();
    all_cache.finish(s_all);

    let p_other = ids(3, 42, VOCAB);
    let mut s1 = all_cache
        .begin(&gpu.engine, &p_all, 16)
        .expect("begin s1")
        .sequence;
    let mut s2 = all_cache
        .begin(&gpu.engine, &p_other, 16)
        .expect("begin s2")
        .sequence;
    let mixed_logits = all_cache
        .run(
            &llama,
            &gpu.engine,
            &mut [
                Part {
                    sequence: &mut s1,
                    ids: &p_all,
                    logits: Wanted::All,
                },
                Part {
                    sequence: &mut s2,
                    ids: &p_other,
                    logits: Wanted::None,
                },
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(mixed_logits.data.shape, [p_all.len(), VOCAB]);
    let mixed_vec = read(&gpu, &mixed_logits);
    for (r, row) in mixed_vec.chunks(VOCAB).enumerate() {
        let want = read(
            &gpu,
            &llama.forward_last_row(&gpu.engine, &p_all[..=r], 0, None),
        );
        assert!(
            rel_err(row, &want) < 2e-5,
            "Wanted::All mixed row {r} drifted from single-pass reference"
        );
    }
    all_cache.finish(s1);
    all_cache.finish(s2);

    // 5. Embedding table with more rows (64) than lm_head (32): token id 40 must
    //    run cleanly and match forward_last_row while token id 64 is refused.
    let mut wide_embed = common::build_model(&gpu, dir.path(), None, false);
    let extra_emb = UnifiedTensor::new(
        &gpu.ctx,
        &pseudo_random(64 * HIDDEN, 71, 0.5),
        &[64, HIDDEN],
    );
    wide_embed.embed_tokens = Tensor::frozen(gpu.ctx.clone(), extra_emb);
    wide_embed.clear_host_embeddings();
    assert_eq!(wide_embed.vocab_size(), Some(64));
    assert_eq!(wide_embed.logits_width(), Some(VOCAB));
    let mut we_cache = Conversations::new(
        &wide_embed,
        &gpu.engine,
        CacheLimits {
            bytes: one_page_bytes * 2,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();
    let extra_ids = [1u32, 40, 63];
    let mut s_extra = we_cache
        .begin(&gpu.engine, &extra_ids, 16)
        .expect("begin extra")
        .sequence;
    let out_extra = we_cache
        .run(
            &wide_embed,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s_extra,
                ids: &extra_ids,
                logits: Wanted::Last,
            }],
        )
        .expect("token id 40 inside 64-row embed_tokens must succeed")
        .unwrap();
    assert_eq!(out_extra.data.shape, [1, VOCAB]);
    let want_extra = read(
        &gpu,
        &wide_embed.forward_last_row(&gpu.engine, &extra_ids, 0, None),
    );
    assert!(rel_err(&read(&gpu, &out_extra), &want_extra) < 2e-5);
    assert!(
        we_cache
            .run(
                &wide_embed,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut s_extra,
                    ids: &[64],
                    logits: Wanted::Last,
                }],
            )
            .is_err(),
        "token id 64 outside 64-row embed_tokens must be refused"
    );
    we_cache.finish(s_extra);
}

struct CountingModel<'a> {
    inner: &'a Lfm2Model,
    calls: Cell<usize>,
}

impl PagedModel for CountingModel<'_> {
    fn device(&self) -> &Arc<WgpuContext> {
        self.inner.device()
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        self.inner.layer_shapes()
    }

    fn max_positions(&self) -> Option<usize> {
        self.inner.max_positions()
    }

    fn vocab_size(&self) -> Option<usize> {
        self.inner.vocab_size()
    }

    fn logits_width(&self) -> Option<usize> {
        self.inner.logits_width()
    }

    fn widest_row(&self) -> Option<usize> {
        self.inner.widest_row()
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        self.calls.set(self.calls.get() + 1);
        self.inner.forward_step(engine, ids, step, outputs)
    }
}

#[test]
#[ignore = "needs a GPU"]
fn external_engine_coop_overflow_does_not_taint_next_paged_step() {
    let dir = common::TempDir::new("paged_coop_scope");
    let weights = common::tiny_llama_weights();
    common::write_tiny_llama(dir.path(), &weights);
    let gpu = common::gpu();
    if !gpu.engine.coop_matmul_active() {
        eprintln!("skipped: adapter does not support cooperative matrices");
        return;
    }
    let llama_f16 = common::build_model(&gpu, dir.path(), None, true);
    let model = CountingModel {
        inner: &llama_f16,
        calls: Cell::new(0),
    };
    let mut cache = Conversations::new(
        &model,
        &gpu.engine,
        CacheLimits {
            bytes: 16 << 20,
            context: PAGE,
            chunk: PAGE,
            dtype: DType::FP32,
            max_states: None,
        },
    )
    .unwrap();

    // Step 1: clean 16-token paged step (M=16 >= COOP_MIN_ROWS so cooperative matmuls run).
    let p1 = ids(16, 51, VOCAB);
    let mut s1 = cache
        .begin(&gpu.engine, &p1, 32)
        .expect("begin s1")
        .sequence;
    let _ = cache
        .run(
            &model,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s1,
                ids: &p1,
                logits: Wanted::Last,
            }],
        )
        .unwrap()
        .unwrap();
    cache.advance(&mut s1, &p1).unwrap();
    assert_eq!(model.calls.get(), 1);
    assert!(gpu.engine.coop_matmul_active());

    // External job on the same engine overflows f16 between two paged steps.
    let ov_before = pollster::block_on(gpu.engine.coop_f16_overflows(&gpu.ctx)).unwrap();
    let a = UnifiedTensor::new(&gpu.ctx, &vec![100_000.0f32; 16 * 16], &[16, 16]);
    let b = UnifiedTensor::from_f32_as_f16(&gpu.ctx, &vec![1.0f32; 16 * 16], &[16, 16]);
    let c = UnifiedTensor::zeros(&gpu.ctx, &[16, 16]);
    gpu.engine
        .matmul_coop_into(&gpu.ctx, false, [&a, &b, &c], Epilogue::STORE)
        .expect("external cooperative matmul");
    let ov_after = pollster::block_on(gpu.engine.coop_f16_overflows(&gpu.ctx)).unwrap();
    assert!(
        ov_after > ov_before,
        "external cooperative job must trigger an f16 overflow (before={ov_before}, after={ov_after})"
    );
    assert!(gpu.engine.coop_matmul_active());

    // Step 2: clean 16-token paged step must answer only for itself (1 forward_step call,
    // no spurious warning/retry, cooperative kernels stay active).
    let p2 = ids(16, 52, VOCAB);
    let mut s2 = cache
        .begin(&gpu.engine, &p2, 32)
        .expect("begin s2")
        .sequence;
    let out2 = cache
        .run(
            &model,
            &gpu.engine,
            &mut [Part {
                sequence: &mut s2,
                ids: &p2,
                logits: Wanted::Last,
            }],
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        model.calls.get(),
        2,
        "clean paged step after external overflow must not rerun forward_step"
    );
    assert!(
        gpu.engine.coop_matmul_active(),
        "clean paged step after external overflow must not disable cooperative kernels"
    );
    let f16_embed = llama_f16.embed_tokens.data.dtype == DType::FP16;
    let want2 = llama_f64_last_logits(&weights, &p2, true, f16_embed);
    assert!(rel_err(&read(&gpu, &out2), &want2) < 5e-3);
    cache.finish(s1);
    cache.finish(s2);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn conversations_with_qwen35_side_by_side_get_the_logits_they_get_alone() {
    let Some(dirs) = support::fixture_dirs("FERROTENSOR_QWEN35_TINY_FIXTURE") else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        qwen35_side_by_side(&gpu, &dir);
    }
}

fn qwen35_side_by_side(gpu: &Gpu, dir: &Path) {
    let (config, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    let model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_qwen35(&text)
        .unwrap();
    let limits = |bytes: u64| CacheLimits {
        bytes,
        context: 600,
        chunk: 1000,
        dtype: DType::FP32,
        max_states: None,
    };
    let whole = |ids: &[u32]| {
        let mut cache = Conversations::new(&model, &gpu.engine, limits(64 << 20)).unwrap();
        let begin = cache.begin(&gpu.engine, ids, ids.len()).unwrap();
        let mut sequence = begin.sequence;
        let mut parts = [Part {
            sequence: &mut sequence,
            ids,
            logits: Wanted::Last,
        }];
        let logits = cache.run(&model, &gpu.engine, &mut parts).unwrap();
        read(gpu, &logits.unwrap())
    };
    check(&dir.display().to_string(), gpu, &model, &whole, 300);
    if model.state_shapes().is_empty() {
        return;
    }

    // A state cannot go back: a prompt that parts from the turn before it starts at the
    // state where they part, or anew.
    let mut cache = Conversations::new(&model, &gpu.engine, limits(64 << 20)).unwrap();
    let start = ids(300, 40, 300);
    let prompt = |seed: u64| [&start[..], &ids(20, seed, 300)[..]].concat();
    let on = (gpu, &model as &dyn PagedModel, &whole as Whole<'_>);
    let (_, kept, _) = side_by_side(on, &mut cache, &[prompt(41)], 1000);
    assert_eq!(kept, 0);
    // The first prompt that parts from it runs whole, and says where.
    let begin = cache.begin(&gpu.engine, &prompt(42), 400).unwrap();
    assert_eq!((begin.sequence.len(), begin.branch), (0, Some(300)));
    let mut sequence = begin.sequence;
    let mut parts = [Part {
        sequence: &mut sequence,
        ids: &start,
        logits: Wanted::None,
    }];
    cache.run(&model, &gpu.engine, &mut parts).unwrap();
    cache.advance(&mut sequence, &start).unwrap();
    cache.keep_branch(&gpu.engine, &sequence);
    // A step can run again, but when it is not taken as it ran none can follow.
    let more = ids(5, 43, 300);
    let mut parts = [Part {
        sequence: &mut sequence,
        ids: &more,
        logits: Wanted::None,
    }];
    cache.run(&model, &gpu.engine, &mut parts).unwrap();
    cache.run(&model, &gpu.engine, &mut parts).unwrap();
    cache.advance(&mut sequence, &more[..3]).unwrap();
    let mut parts = [Part {
        sequence: &mut sequence,
        ids: &more[3..],
        logits: Wanted::None,
    }];
    assert!(cache.run(&model, &gpu.engine, &mut parts).is_err());
    cache.finish(sequence);
    // The next ones go on from the state that was kept there.
    let next = [prompt(44), prompt(45)];
    let (_, kept, worst) = side_by_side(on, &mut cache, &next, 1000);
    assert_eq!(kept, 600);
    assert!(worst < 2e-5, "{worst}");
}
