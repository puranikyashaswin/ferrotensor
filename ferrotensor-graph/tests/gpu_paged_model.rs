//! Steps over a key-value cache in pages: a sequence gets the logits it would get
//! alone, whatever runs beside it and however much of its prompt was kept.
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_paged_model -- --ignored --test-threads=1
//! ```
//!
//! The models are the small Llama of the other tests, made into the variants of the
//! other families, and with `FERROTENSOR_MUSE_TINY_FIXTURE` the reduced Muse Glimmer
//! of `gpu_muse_tiny.rs`, and with `FERROTENSOR_QWEN35_TINY_FIXTURE` the small Qwen3.5 of
//! `gpu_qwen35.rs`. The logits to match are those of one pass over the whole sequence,
//! without a cache or in one step, which other tests hold against references. With
//! `FERROTENSOR_MUSE_DRAFT_FIXTURE` too, the last of those Muses also runs with the
//! reduced draft heads that `scripts/muse_draft_reference.py` wrote for it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::{pseudo_random, Gpu, HEAD_DIM, HIDDEN, VOCAB};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, TopRow, UnifiedTensor};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::muse_draft::DraftedMuse;
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, Drafter, PagedModel, Part, Proposal, Sequence, Wanted,
};
use ferrotensor_graph::{Attention, RMSNorm};
use ferrotensor_loader::draft_config::load_draft_config;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::qwen35_config::load_qwen35_config;
use ferrotensor_loader::WeightsContext;
use safetensors::SafeTensors;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

/// The logits of the last of some ids, from one pass without a cache.
type Whole<'a> = &'a dyn Fn(&[u32]) -> Vec<f32>;

fn read(gpu: &Gpu, t: &Tensor) -> Vec<f32> {
    pollster::block_on(t.data.to_vec(&gpu.ctx)).unwrap()
}

/// Largest difference over the largest expected magnitude.
fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-12f64, |m, v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max)
        / scale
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
            cache.advance(part.sequence, part.ids);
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

/// Four conversations with a common start, each of two turns, over an f32 and an f16
/// cache, read whole and in parts.
fn check(what: &str, gpu: &Gpu, model: &dyn PagedModel, whole: Whole<'_>, vocab: usize) {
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
        (DType::FP32, 1000, 2e-5),
        (DType::FP32, 77, 2e-5),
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
        if dtype == DType::FP32 {
            assert_eq!(*first.get_or_insert_with(|| two.clone()), two, "{what}");
        }
    }
}

/// The tiny Llama with the heads of Qwen2.5-7B, 28 on 4 with 128 values each.
fn write_seven_to_one(dir: &Path) {
    let (heads, kv_heads, head_dim) = (28, 4, 128);
    let mut weights = common::tiny_llama_weights();
    for l in 0..common::LAYERS {
        for (i, (name, shape)) in [
            ("q_proj", [heads * head_dim, HIDDEN]),
            ("k_proj", [kv_heads * head_dim, HIDDEN]),
            ("v_proj", [kv_heads * head_dim, HIDDEN]),
            ("o_proj", [HIDDEN, heads * head_dim]),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 900 + (10 * l + i) as u64;
            let values = pseudo_random(shape[0] * shape[1], seed, 0.2);
            let name = format!("model.layers.{l}.self_attn.{name}.weight");
            weights.insert(name, (shape.to_vec(), values));
        }
    }
    common::write_tiny_llama(dir, &weights);
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(&text).unwrap();
    config["num_attention_heads"] = heads.into();
    config["num_key_value_heads"] = kv_heads.into();
    config["head_dim"] = head_dim.into();
    std::fs::write(path, config.to_string()).unwrap();
}

/// MEASURING ONLY: the logits of a model with 7 query heads on a KV head, read with the
/// block kernel (or its emulated form), against a whole pass on a plain engine. Run it
/// alone: it sets FERROTENSOR_PAGED_BLOCKS.
#[test]
#[ignore = "needs a GPU"]
fn seven_heads_on_one_get_the_logits_of_a_whole_pass() {
    let dir = common::TempDir::new("paged-seven");
    write_seven_to_one(dir.path());
    let plain = common::gpu();
    let engine = ferrotensor_backend::ComputeEngine::new_coop_sixteen_or_emulated(&plain.ctx);
    let coop = Gpu {
        ctx: plain.ctx.clone(),
        engine: std::sync::Arc::new(engine.expect("cooperative matrices or their emulation")),
    };
    let model = common::build_model(&plain, dir.path(), None, false);
    let whole = |ids: &[u32]| read(&plain, &model.forward_last_row(&plain.engine, ids, 0, None));
    let prompts: Vec<Vec<u32>> = [201, 330, 67, 518]
        .iter()
        .enumerate()
        .map(|(i, &n)| ids(n, 60 + i as u64, VOCAB))
        .collect();
    for chunk in [256, 77, 5] {
        let mut errors = Vec::new();
        let mut replies = Vec::new();
        for blocks in ["0", "1"] {
            std::env::set_var("FERROTENSOR_PAGED_BLOCKS", blocks);
            let limits = CacheLimits {
                bytes: 256 << 20,
                context: 600,
                chunk,
                dtype: DType::FP16,
                max_states: None,
            };
            let mut cache = Conversations::new(&model, &coop.engine, limits).unwrap();
            let on = (&coop, &model as &dyn PagedModel, &whole as Whole<'_>);
            let (got, _, worst) = side_by_side(on, &mut cache, &prompts, chunk);
            eprintln!(
                "7 to 1, parts of {chunk}, blocks {blocks}: within {worst:.3e} of a whole pass"
            );
            assert!(worst < 1e-2, "parts of {chunk}, blocks {blocks}: {worst}");
            errors.push(worst);
            replies.push(got);
        }
        // Another kernel rounds in another way: an equal error means that it did not run.
        assert_ne!(errors[0], errors[1], "the block kernel did not run");
        assert_eq!(replies[0], replies[1]);
    }
}

/// The attention of every layer.
fn attentions(model: &mut Lfm2Model) -> impl Iterator<Item = &mut Attention> {
    model.layers.iter_mut().filter_map(|l| match &mut l.op {
        Lfm2LayerOp::Attention(attn) => Some(attn),
        Lfm2LayerOp::Conv(_) => None,
    })
}

#[test]
#[ignore = "needs a GPU"]
fn sequences_side_by_side_get_the_logits_they_get_alone() {
    let dir = common::TempDir::new("paged");
    common::write_tiny_llama(dir.path(), &common::tiny_llama_weights());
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
    let mut gpt2 = build();
    attentions(&mut gpt2).for_each(|a| a.rope = false);
    let table = pseudo_random(700 * HIDDEN, 5, 0.5);
    let table = UnifiedTensor::new(&gpu.ctx, &table, &[700, HIDDEN]);
    let gpt2 = gpt2.with_learned_positions(Tensor::frozen(gpu.ctx.clone(), table));
    for (what, model) in [
        ("Llama", &llama),
        ("a window on every layer, as Mistral", &mistral),
        ("a window on some layers, as Qwen2", &qwen2),
        ("norms of the heads, as Qwen3", &qwen3),
        ("learned positions, as GPT-2", &gpt2),
    ] {
        let whole = |ids: &[u32]| read(&gpu, &model.forward_last_row(&gpu.engine, ids, 0, None));
        check(what, &gpu, model, &whole, VOCAB);
    }
}

fn muse(gpu: &Gpu, dir: &Path) -> MuseModel {
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse(&muse)
        .unwrap()
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_MUSE_TINY_FIXTURE"]
fn conversations_with_muse_side_by_side_get_the_logits_they_get_alone() {
    let gpu = common::gpu();
    // Products of several rows round to f16 on the cooperative kernels, and those
    // of one row do not.
    gpu.engine.set_coop_routed(false);
    let fixtures = std::env::var("FERROTENSOR_MUSE_TINY_FIXTURE").unwrap_or_default();
    for dir in fixtures.split(':').filter(|d| !d.is_empty()) {
        let model = muse(&gpu, Path::new(dir));
        let vocab = 300;
        let whole = |ids: &[u32]| {
            let logits = model.forward_last_row(&gpu.ctx, &gpu.engine, ids, 0, None);
            read(&gpu, &logits)
        };
        check(dir, &gpu, &model, &whole, vocab);
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn conversations_with_qwen35_side_by_side_get_the_logits_they_get_alone() {
    let dirs = std::env::var("FERROTENSOR_QWEN35_TINY_FIXTURE").unwrap_or_default();
    let gpu = common::gpu();
    for dir in dirs.split(':').filter(|dir| !dir.is_empty()) {
        qwen35_side_by_side(&gpu, Path::new(dir));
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
    cache.advance(&mut sequence, &start);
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
    cache.advance(&mut sequence, &more[..3]);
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

/// The last of the reduced Muses, each with the reduced heads that
/// `scripts/muse_draft_reference.py` wrote for it.
fn drafted_muses(gpu: &Gpu) -> Vec<(String, DraftedMuse)> {
    let read = |name: &str| std::env::var(name).unwrap_or_default();
    let muses = read("FERROTENSOR_MUSE_TINY_FIXTURE");
    let heads = read("FERROTENSOR_MUSE_DRAFT_FIXTURE");
    let Some(dir) = muses.split(':').rfind(|d| !d.is_empty()) else {
        return Vec::new();
    };
    heads
        .split(':')
        .filter(|head| Path::new(head).join("expected.safetensors").exists())
        .map(|head| {
            let path = Path::new(head);
            let (config, draft) = load_draft_config(&path.join("config.json")).unwrap();
            let mut weights = WeightsContext::new();
            let file = path.join("model.safetensors");
            weights.load_file(file.to_str().unwrap()).unwrap();
            let draft =
                Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
                    .build_muse_draft(&draft)
                    .unwrap();
            let muse = muse(gpu, Path::new(dir));
            (head.to_string(), DraftedMuse::new(muse, draft).unwrap())
        })
        .collect()
}

/// The f32 values of a tensor of a file, and its shape.
fn tensor(bytes: &[u8], name: &str) -> (Vec<f32>, Vec<usize>) {
    let file = SafeTensors::deserialize(bytes).unwrap();
    let t = file.tensor(name).unwrap();
    let (quads, _) = t.data().as_chunks::<4>();
    let values = quads.iter().map(|q| f32::from_le_bytes(*q)).collect();
    (values, t.shape().to_vec())
}

fn draft_cache(gpu: &Gpu, model: &DraftedMuse, dtype: DType) -> Conversations {
    let limits = CacheLimits {
        bytes: 32 << 20,
        context: 400,
        chunk: 256,
        dtype,
        max_states: None,
    };
    Conversations::new(model, &gpu.engine, limits).unwrap()
}

/// The pass of the head of `model` for `blocks`, read back.
fn draft_values(
    gpu: &Gpu,
    cache: &mut Conversations,
    model: &DraftedMuse,
    blocks: &mut [(&mut Sequence, u32)],
) -> Vec<Vec<f32>> {
    let out = cache.draft(model, &gpu.engine, blocks).unwrap();
    let out: Vec<&UnifiedTensor> = out.iter().collect();
    pollster::block_on(UnifiedTensor::read_many(&gpu.ctx, &out)).unwrap()
}

/// The ids that `model` proposes from what [`draft_values`] read.
fn proposed(model: &DraftedMuse, last: &[u32], values: &[Vec<f32>]) -> Vec<Vec<u32>> {
    let blocks = model.choose(last, values);
    let sure = |p: &Proposal| p.sure > 0.0 && p.sure <= 1.0;
    assert!(blocks.iter().flatten().all(sure));
    let ids = |block: &Vec<Proposal>| block.iter().map(|p| p.id).collect();
    blocks.iter().map(ids).collect()
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_MUSE_TINY_FIXTURE and FERROTENSOR_MUSE_DRAFT_FIXTURE"]
fn a_draft_head_proposes_what_the_reference_proposes() {
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    for (what, model) in drafted_muses(&gpu) {
        let bytes = std::fs::read(Path::new(&what).join("expected.safetensors")).unwrap();
        let read = |name: &str| tensor(&bytes, name);
        let ids = |name: &str| -> Vec<u32> { read(name).0.iter().map(|v| *v as u32).collect() };
        let (tokens, at, drafted) = (ids("tokens"), ids("at"), ids("drafted"));
        let (candidates, (want, shape)) = (ids("candidates"), read("logits"));
        let (rows, top) = (shape[1], shape[2]);
        for dtype in [DType::FP32, DType::FP16] {
            let mut cache = draft_cache(&gpu, &model, dtype);
            // Every block at once, each after its own part of the tokens.
            let mut sequences: Vec<Sequence> = at
                .iter()
                .map(|&at| {
                    let ids = &tokens[..at as usize];
                    let begin = cache.begin(&gpu.engine, ids, ids.len() + model.block());
                    begin.expect("room").sequence
                })
                .collect();
            let mut parts: Vec<Part<'_>> = sequences
                .iter_mut()
                .zip(&at)
                .map(|(sequence, &at)| Part {
                    sequence,
                    ids: &tokens[..at as usize],
                    logits: Wanted::None,
                })
                .collect();
            assert!(cache
                .run(&model, &gpu.engine, &mut parts)
                .unwrap()
                .is_none());
            for part in parts {
                cache.advance(part.sequence, part.ids);
            }
            let last: Vec<u32> = at.iter().map(|&at| tokens[at as usize]).collect();
            let mut blocks: Vec<_> = sequences.iter_mut().zip(last.iter().copied()).collect();
            let values = draft_values(&gpu, &mut cache, &model, &mut blocks);
            let mut worst = 0f64;
            for (row, best) in TopRow::parse(&values[0]).iter().enumerate() {
                let best = &best.as_ref().unwrap().entries;
                let at = row * top..(row + 1) * top;
                let got: Vec<f32> = best.iter().map(|e| e.1).collect();
                worst = worst.max(rel_err(&got, &want[at.clone()]));
                let got: Vec<u32> = best.iter().map(|e| e.0).collect();
                assert_eq!(got, candidates[at], "{what}: row {row}");
            }
            eprintln!("{what}, {dtype:?}: the best logits within {worst:.2e}");
            assert!(
                worst < if dtype == DType::FP32 { 1e-5 } else { 1e-2 },
                "{worst}"
            );
            let got = proposed(&model, &last, &values);
            let want: Vec<Vec<u32>> = drafted.chunks(rows).map(<[u32]>::to_vec).collect();
            assert_eq!(got, want, "{what}");
        }
    }
}

/// Greedy replies up to `end` ids, where a round proposes for every conversation at
/// once and a step checks the proposals. Of what the head proposes in round `r` the
/// first `r % 5` ids are replaced by those of `right`, so that some are taken.
/// Returns the ids and the rounds.
fn drafted_replies(
    (gpu, model): (&Gpu, &DraftedMuse),
    cache: &mut Conversations,
    prompts: &[Vec<u32>],
    right: &[Vec<u32>],
) -> (Vec<Vec<u32>>, usize) {
    let block = model.block();
    let mut chats: Vec<Chat> = prompts
        .iter()
        .zip(right)
        .map(|(prompt, right)| {
            let begin = cache.begin(&gpu.engine, prompt, right.len() + block);
            Chat {
                sequence: begin.expect("room").sequence,
                ids: prompt.clone(),
                prompt: prompt.len(),
                end: right.len(),
            }
        })
        .collect();
    let mut rounds = 0;
    while chats.iter().any(|c| c.ids.len() < c.end) {
        let writes = |c: &Chat| c.ids.len() > c.prompt && c.ids.len() < c.end;
        let mut blocks: Vec<(&mut Sequence, u32)> = Vec::new();
        for chat in chats.iter_mut().filter(|c| writes(c)) {
            let last = *chat.ids.last().unwrap();
            blocks.push((&mut chat.sequence, last));
        }
        let drafts = if blocks.is_empty() {
            Vec::new()
        } else {
            let values = draft_values(gpu, cache, model, &mut blocks);
            let last: Vec<u32> = blocks.iter().map(|(_, id)| *id).collect();
            proposed(model, &last, &values)
        };
        let mut drafts = drafts.into_iter();
        // The ids each conversation runs: the rest of its prompt, or the last id and
        // the proposals.
        let ids: Vec<Vec<u32>> = chats
            .iter()
            .zip(right)
            .map(|(chat, right)| {
                let at = chat.sequence.len();
                let mut ids = chat.ids[at..].to_vec();
                if writes(chat) {
                    let mut draft = drafts.next().unwrap();
                    assert_eq!(draft.len(), block - 1);
                    let known = right[chat.ids.len()..].iter().take(rounds % 5);
                    draft.iter_mut().zip(known).for_each(|(d, k)| *d = *k);
                    draft.truncate(chat.end - chat.ids.len() - 1);
                    ids.extend(draft);
                }
                ids
            })
            .collect();
        let mut parts: Vec<Part<'_>> = chats
            .iter_mut()
            .zip(&ids)
            .filter(|(chat, _)| chat.ids.len() < chat.end)
            .map(|(chat, ids)| Part {
                logits: if chat.ids.len() > chat.prompt {
                    Wanted::All
                } else {
                    Wanted::Last
                },
                sequence: &mut chat.sequence,
                ids,
            })
            .collect();
        let logits = cache.run(model, &gpu.engine, &mut parts).unwrap().unwrap();
        let logits = read(gpu, &logits);
        let mut rows = logits.chunks(300);
        for (chat, ids) in chats.iter_mut().zip(&ids) {
            if chat.ids.len() == chat.end {
                continue;
            }
            if chat.ids.len() == chat.prompt {
                chat.ids.push(best(rows.next().unwrap()));
                cache.advance(&mut chat.sequence, ids);
                continue;
            }
            let given: Vec<u32> = rows.by_ref().take(ids.len()).map(best).collect();
            let taken = given.iter().zip(&ids[1..]).take_while(|(a, b)| a == b);
            let taken = taken.count();
            chat.ids.extend(&given[..=taken]);
            cache.advance(&mut chat.sequence, &ids[..=taken]);
        }
        rounds += 1;
    }
    let ids = chats
        .into_iter()
        .map(|chat| {
            cache.keep(&gpu.engine, &chat.sequence);
            cache.finish(chat.sequence);
            chat.ids
        })
        .collect();
    (ids, rounds)
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_MUSE_TINY_FIXTURE and FERROTENSOR_MUSE_DRAFT_FIXTURE"]
fn replies_with_a_draft_head_are_those_without_one() {
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    for (what, model) in drafted_muses(&gpu) {
        let whole = |ids: &[u32]| {
            let logits = model
                .muse
                .forward_last_row(&gpu.ctx, &gpu.engine, ids, 0, None);
            read(&gpu, &logits)
        };
        // One prompt that fills most of a page, one longer than the head's window, and
        // a short one.
        let prompts: Vec<Vec<u32>> = [(120, 3), (40, 5), (3, 7)]
            .iter()
            .map(|&(n, seed)| pseudo_random(n, seed, 1.0))
            .map(|v| v.iter().map(|v| ((v.abs() * 1e4) as u32) % 256).collect())
            .collect();
        let right: Vec<Vec<u32>> = prompts
            .iter()
            .map(|prompt| {
                let mut ids = prompt.clone();
                while ids.len() < prompt.len() + 24 {
                    ids.push(best(&whole(&ids)));
                }
                ids
            })
            .collect();
        let mut cache = draft_cache(&gpu, &model, DType::FP32);
        let (got, rounds) = drafted_replies((&gpu, &model), &mut cache, &prompts, &right);
        assert_eq!(got, right, "{what}");
        // Some proposals were taken and some were not.
        assert!((8..20).contains(&rounds), "{what}: {rounds} rounds");
        eprintln!("{what}: 24 ids each in {rounds} rounds");

        // What the head proposes next does not depend on how the ids came into the
        // cache: in rounds with tokens taken back, from a kept state, or as one prompt.
        let next = |cache: &mut Conversations, ids: &[u32]| {
            let (last, before) = ids.split_last().unwrap();
            let begin = cache.begin(&gpu.engine, before, ids.len() + model.block());
            let mut sequence = begin.expect("room").sequence;
            let kept = sequence.len();
            let mut part = [Part {
                sequence: &mut sequence,
                ids: &before[kept..],
                logits: Wanted::None,
            }];
            cache.run(&model, &gpu.engine, &mut part).unwrap();
            cache.advance(&mut sequence, &before[kept..]);
            let values = draft_values(&gpu, cache, &model, &mut [(&mut sequence, *last)]);
            cache.finish(sequence);
            (values, kept)
        };
        for ids in &got {
            let (warm, kept) = next(&mut cache, ids);
            let mut fresh = draft_cache(&gpu, &model, DType::FP32);
            let (cold, none) = next(&mut fresh, ids);
            assert!(kept > ids.len() - 24 && none == 0, "{what}: {kept} kept");
            let err = rel_err(&warm[1], &cold[1]);
            assert!(err < 2e-5, "{what}: {err}");
            let last = [*ids.last().unwrap()];
            let warm = proposed(&model, &last, &warm);
            assert_eq!(warm, proposed(&model, &last, &cold));
        }
    }
}
