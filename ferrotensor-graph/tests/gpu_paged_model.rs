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
//! of `gpu_muse_tiny.rs`. The logits to match are those of one pass over the whole
//! sequence without a cache, which other tests hold against references.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::{pseudo_random, Gpu, HEAD_DIM, HIDDEN, VOCAB};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, UnifiedTensor};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::paged::{CacheLimits, Conversations, PagedModel, Part, Sequence};
use ferrotensor_graph::{Attention, RMSNorm};
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::WeightsContext;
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
            let logits = to == chat.ids.len();
            if logits {
                who.push(i);
            }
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
        cache.advance(&mut parts);
        drop(parts);
        let rows = logits.map_or(Vec::new(), |t| read(gpu, &t));
        assert_eq!(rows.len(), who.len() * vocab);
        for (row, &i) in rows.chunks(vocab).zip(&who) {
            let chat = &mut chats[i];
            worst = worst.max(rel_err(row, &whole(&chat.ids)));
            if chat.ids.len() == chat.prompt {
                cache.keep(&chat.sequence);
            }
            chat.ids.push(best(row));
        }
    }
    let ids = chats
        .into_iter()
        .map(|chat| {
            cache.keep(&chat.sequence);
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
