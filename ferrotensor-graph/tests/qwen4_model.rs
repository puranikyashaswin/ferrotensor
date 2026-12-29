//! The whole `qwen4_moe` model against a tiny random Qwen4 checkpoint run by
//! transformers 5.26.0: logits for every position of two 16-token prompts and
//! the hyper-connection streams after layers 0 to 2.
//!
//! The GPU tests are `#[ignore]`d and need `FERROTENSOR_QWEN4_TINY_FIXTURE` to name a
//! directory with `config.json`, `model.safetensors` and one `.npy` file per
//! array of the reference (`tokens`, `logits_<run>`, `hidden_<run>_<n>`). The
//! pack test also needs `FERROTENSOR_QWEN4_TINY_PACK` to name the fixture packed with
//! `ferrotensor pack`. Run them with
//! `cargo test -p ferrotensor-graph --test qwen4_model -- --ignored --nocapture`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ferrotensor_backend::{ComputeEngine, ExpertEncoding, WgpuContext};
use ferrotensor_graph::qwen4::{
    DirSource, PackSource, Qwen4Model, Qwen4Options, Qwen4Source, ReadAheadMode,
};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Npy {
    shape: Vec<usize>,
    data: Vec<f64>,
}

/// Reads a version 1 or 2 `.npy` file of f32, i32, i64 or u8 values.
fn read_npy(path: &std::path::Path) -> Npy {
    let bytes = std::fs::read(path).expect("npy file");
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let (header_len, start) = if bytes[6] == 1 {
        (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let header = std::str::from_utf8(&bytes[start..start + header_len]).expect("header");
    let descr = header
        .split("'descr': '")
        .nth(1)
        .and_then(|s| s.split('\'').next())
        .expect("descr");
    assert!(!header.contains("'fortran_order': True"));
    let shape_text = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .expect("shape");
    let shape: Vec<usize> = shape_text
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let body = &bytes[start + header_len..];
    let data: Vec<f64> = match descr {
        "<f4" => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        "<i4" => body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(i32::from_le_bytes(*b)))
            .collect(),
        "<i8" => body
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect(),
        "|u1" => body.iter().map(|&b| f64::from(b)).collect(),
        other => panic!("unsupported npy type {other}"),
    };
    assert_eq!(data.len(), shape.iter().product::<usize>());
    Npy { shape, data }
}

fn fixture(var: &str) -> Option<PathBuf> {
    let required = matches!(
        std::env::var("FERROTENSOR_CI_QWEN4_SUITE").as_deref(),
        Ok("parity" | "fast")
    ) && matches!(
        var,
        "FERROTENSOR_QWEN4_TINY_FIXTURE" | "FERROTENSOR_QWEN4_TINY_PACK"
    );
    match std::env::var(var) {
        Ok(dir) => {
            let trimmed = dir.trim();
            assert!(!trimmed.is_empty(), "{var} is set but empty");
            let path = PathBuf::from(trimmed);
            assert!(
                path.exists(),
                "{var} points to missing path {}",
                path.display()
            );
            Some(path)
        }
        Err(_) if required => panic!("CI requires {var} to be set, but it is missing"),
        Err(_) => {
            eprintln!("skipping: set {var}");
            None
        }
    }
}

fn config(dir: &Path) -> Qwen4Config {
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    Qwen4Config::from_json(&text).expect("config")
}

struct Measured {
    /// Largest |logit - reference| over all positions of all runs.
    logit_diff: f64,
    /// Largest |reference logit| for scale.
    logit_scale: f64,
    top1_agree: usize,
    positions: usize,
    /// Per layer 0..3: (largest |stream - reference|, largest |reference|).
    hidden: Vec<(f64, f64)>,
    /// Logits of every position, for comparing two runs of the model.
    logits: Vec<Vec<f32>>,
}

fn run_model(
    dir: &Path,
    source: Arc<dyn Qwen4Source>,
    options: Qwen4Options,
) -> (Measured, String) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let cfg = config(dir);
    let vocab = cfg.vocab;
    let hidden_total = cfg.hidden * cfg.hc_streams;
    let mut model = Qwen4Model::build(&ctx, cfg, source, options).expect("build");
    let tokens = read_npy(&dir.join("tokens.npy"));
    let (runs, seq) = (tokens.shape[0], tokens.shape[1]);
    let mut m = Measured {
        logit_diff: 0.0,
        logit_scale: 0.0,
        top1_agree: 0,
        positions: 0,
        hidden: vec![(0.0, 0.0); 3],
        logits: Vec::new(),
    };
    for run in 0..runs {
        let want_logits = read_npy(&dir.join(format!("logits_{run}.npy")));
        let want_hidden: Vec<Npy> = (1..=3)
            .map(|l| read_npy(&dir.join(format!("hidden_{run}_{l}.npy"))))
            .collect();
        model.reset(&ctx);
        for t in 0..seq {
            let token = tokens.data[run * seq + t] as u32;
            let mut streams: Vec<Vec<f32>> = Vec::new();
            let got = model
                .step_probe(&ctx, &engine, token, &mut |layer, x| {
                    if layer < 3 {
                        streams.push(pollster::block_on(x.to_vec(&ctx)).expect("readback"));
                    }
                })
                .expect("step");
            let want = &want_logits.data[t * vocab..(t + 1) * vocab];
            for (g, w) in got.iter().zip(want) {
                m.logit_diff = m.logit_diff.max((f64::from(*g) - w).abs());
                m.logit_scale = m.logit_scale.max(w.abs());
            }
            let top = |v: &mut dyn Iterator<Item = f64>| {
                v.enumerate()
                    .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                    .unwrap()
                    .0
            };
            if top(&mut got.iter().map(|v| f64::from(*v))) == top(&mut want.iter().copied()) {
                m.top1_agree += 1;
            }
            m.positions += 1;
            for (l, s) in streams.iter().enumerate() {
                let w = &want_hidden[l].data[t * hidden_total..(t + 1) * hidden_total];
                for (g, w) in s.iter().zip(w) {
                    m.hidden[l].0 = m.hidden[l].0.max((f64::from(*g) - w).abs());
                    m.hidden[l].1 = m.hidden[l].1.max(w.abs());
                }
            }
            m.logits.push(got);
        }
    }
    let stats = model.expert_stats();
    (
        m,
        format!("expert hits {} misses {}", stats.hits, stats.misses),
    )
}

fn report(what: &str, m: &Measured, stats: &str) {
    eprintln!(
        "{what}: logits max abs diff {:e} (largest logit {:.3}), top-1 agrees {}/{}, {stats}",
        m.logit_diff, m.logit_scale, m.top1_agree, m.positions
    );
    for (l, (d, s)) in m.hidden.iter().enumerate() {
        eprintln!("{what}: streams after layer {l}: max abs diff {d:e} of largest {s:.3}");
    }
}

fn check(m: &Measured) {
    assert_eq!(m.top1_agree, m.positions, "top-1 differs from transformers");
    assert!(
        m.logit_diff <= 1e-3,
        "logits differ from transformers by {:e}",
        m.logit_diff
    );
    for (l, (d, s)) in m.hidden.iter().enumerate() {
        assert!(*d <= 1e-3 * s.max(1.0), "layer {l}: {d:e} of {s}");
    }
}

fn exact() -> Qwen4Options {
    Qwen4Options {
        f16_weights: false,
        positions: 64,
        expert_slots: 0,
        q4_experts: false,
        ..Qwen4Options::default()
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn tiny_model_matches_transformers() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let (m, stats) = run_model(&dir, source, exact());
    report("tiny checkpoint, all experts resident", &m, &stats);
    check(&m);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn three_expert_slots_give_the_same_logits() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let (full, _) = run_model(&dir, source.clone(), exact());
    let slots = Qwen4Options {
        expert_slots: 3,
        ..exact()
    };
    let (small, stats) = run_model(&dir, source, slots);
    report("tiny checkpoint, 3 expert slots of 8", &small, &stats);
    assert!(stats.contains("misses"), "{stats}");
    let diff = full
        .logits
        .iter()
        .zip(&small.logits)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0f32, f32::max);
    eprintln!("3 slots against all resident: max logit diff {diff:e}");
    assert!(diff <= 1e-6, "{diff:e}");
    check(&small);
}

/// The logits of every position of the first fixture sequence, from a loop
/// of steps that all run the head.
fn step_logits(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    model: &mut Qwen4Model,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    model.reset(ctx);
    tokens
        .iter()
        .map(|&t| model.step(ctx, engine, t).expect("step"))
        .collect()
}

/// Positions of `got` whose bits differ from `want`.
fn differing(want: &[f32], got: &[f32]) -> usize {
    assert_eq!(want.len(), got.len());
    want.iter()
        .zip(got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

fn first_sequence(dir: &Path) -> Vec<u32> {
    let tokens = read_npy(&dir.join("tokens.npy"));
    tokens.data[..tokens.shape[1]]
        .iter()
        .map(|&t| t as u32)
        .collect()
}

/// A prompt whose tokens before the last skip the head and the last expert
/// block leaves the same state: the logits after it, and after every token
/// that follows, equal those of a loop of full steps bit for bit.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn a_prompt_without_the_head_gives_the_logits_of_a_loop_of_steps() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let options = Qwen4Options {
        expert_slots: 3,
        ..exact()
    };
    let mut model = Qwen4Model::build(&ctx, config(&dir), source, options).expect("build");
    let tokens = first_sequence(&dir);
    let want = step_logits(&ctx, &engine, &mut model, &tokens);
    let full_blocks = model.expert_stats().layer_tokens;
    assert_eq!(full_blocks, 16 * 4);

    model.reset(&ctx);
    let before = model.expert_stats();
    let got = model
        .prefill(&ctx, &engine, &tokens[..12])
        .expect("prefill");
    assert_eq!(differing(&want[11], &got), 0);
    // 11 tokens left out the expert block of the last of the 4 layers.
    let ran = model.expert_stats().since(before).layer_tokens;
    assert_eq!(ran, 12 * 4 - 11);
    for (t, &token) in tokens.iter().enumerate().skip(12) {
        let got = model.step(&ctx, &engine, token).expect("step");
        assert_eq!(differing(&want[t], &got), 0, "token {t}");
    }
    assert!(model.prefill(&ctx, &engine, &[]).is_err());
}

fn argmax(logits: &[f32]) -> u32 {
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    best.0 as u32
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// The largest difference a chunked prompt may have from the loop of steps
/// on the tiny fixture, whose largest logit is 0.408: a chunk sums the
/// experts of a token wave by wave and runs the dense layers as matmuls of
/// several rows, so the last bits differ. The largest differences measured
/// on an Apple M2 are 9.9e-7 with f32 slots and 4.9e-6 with q4 slots.
const CHUNK_TOLERANCE: f32 = 2e-5;

/// The first 12 tokens of a fixture sequence as a chunked prompt, then
/// `more` greedy tokens: returns the logits after the prompt and the tokens.
fn chunked_then_greedy(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    model: &mut Qwen4Model,
    prompt: &[u32],
    chunk: usize,
    more: usize,
) -> (Vec<f32>, Vec<u32>) {
    model.reset(ctx);
    let after = model
        .prefill_chunked(ctx, engine, prompt, chunk)
        .expect("prefill");
    let mut logits = after.clone();
    let mut tokens = Vec::new();
    for _ in 0..more {
        let next = argmax(&logits);
        tokens.push(next);
        logits = model.step(ctx, engine, next).expect("step");
    }
    (after, tokens)
}

/// Checks that a chunk of one token gives the logits of a step bit for bit,
/// with `source` and `options`: it takes every branch of the chunk code with
/// the arithmetic of a step.
fn check_one_token_chunks(dir: &Path, source: Arc<dyn Qwen4Source>, options: Qwen4Options) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mut model = Qwen4Model::build(&ctx, config(dir), source, options).expect("build");
    let tokens = first_sequence(dir);
    let before = model.expert_stats();
    let want = step_logits(&ctx, &engine, &mut model, &tokens);
    let steps = model.expert_stats().since(before);

    model.reset(&ctx);
    let before = model.expert_stats();
    for (t, &token) in tokens.iter().enumerate() {
        // A chunk size of 2 with one token: the chunk code, one row.
        let got = model
            .prefill_chunked(&ctx, &engine, &[token], 2)
            .expect("chunk");
        assert_eq!(differing(&want[t], &got), 0, "token {t}");
    }
    assert_eq!(model.position(), 16);
    // The same picks in the same layers. The loads differ, since the second
    // run starts with the experts the first one left in the slots.
    let chunks = model.expert_stats().since(before);
    assert_eq!(chunks.layer_tokens, steps.layer_tokens);
    assert_eq!(chunks.hits + chunks.misses, steps.hits + steps.misses);
}

/// One-token chunks in a pool of 3 f32 slots that loads experts on the way.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn a_chunk_of_one_token_gives_the_logits_of_a_step() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let options = Qwen4Options {
        expert_slots: 3,
        ..exact()
    };
    check_one_token_chunks(&dir, source, options);
}

/// Checks a prompt run in chunks of 2, 5 (a part chunk at the end), 12 and
/// 16 against the loop of steps of the same model: the logits after the
/// prompt within `tolerance`, the same 8 greedy tokens after it, fewer loads,
/// and, with `reference`, the transformers logits of the last position of
/// the whole 16-token sequence within the 1e-3 of the step tests.
fn check_chunks(
    dir: &Path,
    source: Arc<dyn Qwen4Source>,
    options: Qwen4Options,
    tolerance: f32,
    reference: bool,
) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let cfg = config(dir);
    let vocab = cfg.vocab;
    let mut model = Qwen4Model::build(&ctx, cfg, source, options).expect("build");
    let tokens = first_sequence(dir);
    let transformers = read_npy(&dir.join("logits_0.npy"));
    let transformers: Vec<f32> = transformers.data[15 * vocab..16 * vocab]
        .iter()
        .map(|&v| v as f32)
        .collect();

    let before = model.expert_stats();
    let (want, want_tokens) = chunked_then_greedy(&ctx, &engine, &mut model, &tokens[..12], 1, 8);
    let loop_stats = model.expert_stats().since(before);
    for chunk in [2, 5, 12, 16] {
        let before = model.expert_stats();
        let (got, got_tokens) =
            chunked_then_greedy(&ctx, &engine, &mut model, &tokens[..12], chunk, 8);
        let stats = model.expert_stats().since(before);
        let diff = max_abs_diff(&want, &got);
        eprintln!(
            "chunk {chunk}: max logit diff {diff:e} after the prompt, misses {} against {} of the loop, greedy {got_tokens:?}",
            stats.misses, loop_stats.misses
        );
        assert!(diff <= tolerance, "chunk {chunk}: {diff:e}");
        assert_eq!(got_tokens, want_tokens, "chunk {chunk}");
        // An expert that several tokens of a chunk pick is loaded once.
        assert!(stats.misses < loop_stats.misses, "chunk {chunk}");

        model.reset(&ctx);
        let last = model
            .prefill_chunked(&ctx, &engine, &tokens, chunk)
            .expect("prefill");
        if reference {
            let diff = max_abs_diff(&transformers, &last);
            eprintln!("chunk {chunk}: max logit diff {diff:e} from transformers at position 15");
            assert!(diff <= 1e-3, "chunk {chunk}: {diff:e}");
            assert_eq!(argmax(&last), argmax(&transformers), "chunk {chunk}");
        }
    }

    // 12 tokens in chunks of 5, 5 and 2 over 4 layers: every token runs the
    // expert blocks of 3 layers, and the last one that of the last layer.
    model.reset(&ctx);
    let before = model.expert_stats();
    model
        .prefill_chunked(&ctx, &engine, &tokens[..12], 5)
        .expect("prefill");
    assert_eq!(model.position(), 12);
    assert_eq!(model.expert_stats().since(before).layer_tokens, 12 * 3 + 1);

    // Without logits: 11 tokens in chunks, then the step of the twelfth.
    model.reset(&ctx);
    model
        .advance_chunked(&ctx, &engine, &tokens[..11], 4)
        .expect("advance");
    let got = model.step(&ctx, &engine, tokens[11]).expect("step");
    assert!(max_abs_diff(&want, &got) <= tolerance);
    assert!(model.prefill_chunked(&ctx, &engine, &[], 4).is_err());
    model
        .advance_chunked(&ctx, &engine, &[], 4)
        .expect("no tokens");
}

/// Chunked prompts in a pool of 3 f32 slots, also against transformers.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn a_chunked_prompt_gives_the_logits_and_the_greedy_tokens_of_a_loop_of_steps() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let options = Qwen4Options {
        expert_slots: 3,
        ..exact()
    };
    check_chunks(&dir, source, options, CHUNK_TOLERANCE, true);
}

/// Chunked prompts on the packed model with 3 q4 slots and each way of
/// reading: on the step's thread, by the reader pool per wave, and with the
/// guesses of the steps before and after a chunk.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_chunked_prompt_on_a_q4_pack_gives_the_greedy_tokens_of_a_loop_of_steps() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    for read_ahead in [
        ReadAheadMode::Off,
        ReadAheadMode::Layer,
        ReadAheadMode::Predict,
    ] {
        eprintln!("read-ahead {read_ahead:?}");
        let options = Qwen4Options {
            q4_experts: true,
            expert_slots: 3,
            read_ahead,
            read_threads: 2,
            ..exact()
        };
        let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
        check_one_token_chunks(&dir, source.clone(), options);
        check_chunks(&dir, source, options, CHUNK_TOLERANCE, false);
    }
}

/// A prompt of `n` token ids below `vocab` from a linear congruential
/// generator, for the runs that need more tokens than a fixture holds.
fn long_prompt(vocab: usize, n: usize) -> Vec<u32> {
    let mut state = 12_345u64;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u32::try_from((state >> 33) % vocab as u64).expect("a token id")
        })
        .collect()
}

/// A prompt of 2,090 tokens, past the 2,051 where the sparse indexer starts to
/// select, in chunks of 8 (one chunk holds the first selecting token after
/// three dense ones) and in chunks of 64: the logits after it are those of the
/// loop of steps within `tolerance`, the 8 greedy tokens after it are the
/// same, and the state saved after a chunked prompt of 2,070 tokens gives the
/// logits of the model it came from, bit for bit, in a fresh model.
fn check_chunks_past_the_dense_limit(dir: &Path, tolerance: f32) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let tokens = long_prompt(config(dir).vocab, 2090);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(dir).expect("checkpoint"));
    let options = Qwen4Options {
        positions: 2200,
        expert_slots: 3,
        ..exact()
    };
    let mut model = Qwen4Model::build(&ctx, config(dir), source.clone(), options).expect("build");
    // The reference is the loop of steps, which also selects past the limit.
    let mut steps = Vec::new();
    for &t in &tokens {
        steps = model.step(&ctx, &engine, t).expect("step");
    }
    let want = steps;
    let mut want_tokens = Vec::new();
    let mut logits = want.clone();
    for _ in 0..8 {
        let next = argmax(&logits);
        want_tokens.push(next);
        logits = model.step(&ctx, &engine, next).expect("step");
    }
    for chunk in [8, 64] {
        let (got, got_tokens) = chunked_then_greedy(&ctx, &engine, &mut model, &tokens, chunk, 8);
        let diff = max_abs_diff(&want, &got);
        eprintln!(
            "chunk {chunk}: max logit diff {diff:e} after 2,090 tokens, greedy {got_tokens:?}"
        );
        assert!(diff <= tolerance, "chunk {chunk}: {diff:e}");
        assert_eq!(got_tokens, want_tokens, "chunk {chunk}");
    }

    model.reset(&ctx);
    model
        .advance_chunked(&ctx, &engine, &tokens[..2070], 8)
        .expect("advance");
    let mut saved = Vec::new();
    model.save_state(&ctx, &mut saved).expect("save");
    let mut loaded = Qwen4Model::build(&ctx, config(dir), source, options).expect("build");
    let pos = loaded
        .load_state(&ctx, &mut saved.as_slice())
        .expect("load");
    assert_eq!(pos, 2070);
    for (i, &t) in tokens[2070..2078].iter().enumerate() {
        let want = model.step(&ctx, &engine, t).expect("step");
        let got = loaded.step(&ctx, &engine, t).expect("step");
        assert_eq!(differing(&want, &got), 0, "token {}", 2070 + i);
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn chunked_prompts_past_the_dense_limit_give_the_logits_of_a_loop_of_steps() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    check_chunks_past_the_dense_limit(&dir, CHUNK_TOLERANCE);
}

/// Runs the first sequence of the fixture in `dir` through a pool of 4 slots
/// and through one that goes to 8, 3 and 6 slots on the way, and checks that
/// the logits agree bit for bit and that a resize keeps the experts in the
/// slots: the token after it hits what it would have hit.
fn check_resizes(dir: &Path, source: Arc<dyn Qwen4Source>, options: Qwen4Options) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let tokens = read_npy(&dir.join("tokens.npy"));
    let seq = tokens.shape[1];
    assert_eq!(seq, 16);
    let four = Qwen4Options {
        expert_slots: 4,
        ..options
    };
    let mut fixed = Qwen4Model::build(&ctx, config(dir), source.clone(), four).expect("build");
    let mut elastic = Qwen4Model::build(&ctx, config(dir), source, four).expect("build");
    let mut sizes = Vec::new();
    for (t, &value) in tokens.data.iter().enumerate().take(seq) {
        let token = value as u32;
        // Up to every expert, down to under the start, and up again.
        let resize = match t {
            4 => Some(8),
            8 => Some(3),
            12 => Some(6),
            _ => None,
        };
        if let Some(slots) = resize {
            elastic.resize_expert_slots(&ctx, slots).expect("resize");
            assert_eq!(elastic.expert_slots(), slots);
        }
        let before = (fixed.expert_stats(), elastic.expert_stats());
        let want = fixed.step(&ctx, &engine, token).expect("step");
        let got = elastic.step(&ctx, &engine, token).expect("step");
        assert_eq!(want.len(), got.len());
        let differ = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differ, 0, "token {t}: {differ} logits differ");
        let (was, now) = (
            fixed.expert_stats().since(before.0),
            elastic.expert_stats().since(before.1),
        );
        sizes.push((t, elastic.expert_slots(), now.hits, now.misses));
        match t {
            // Both pools held the same experts before this token, and the
            // larger one kept them all: it hits exactly what the other hits.
            4 => {
                assert!(was.hits > 0, "the token after the grow hits nothing");
                assert_eq!((now.hits, now.misses), (was.hits, was.misses));
            }
            // The experts that moved to lower slots are found there.
            8 => assert!(now.hits > 0, "the token after the shrink hits nothing"),
            _ => {}
        }
    }
    eprintln!("(token, slots, hits, misses) of the resized pool: {sizes:?}");
    // With every expert in a slot from token 4 to 7 the resized pool misses less.
    assert!(elastic.expert_stats().misses < fixed.expert_stats().misses);
    assert!(elastic.resize_expert_slots(&ctx, 1).is_err());
    assert!(elastic.resize_expert_slots(&ctx, 9).is_err());
    // The same size again changes nothing.
    elastic.resize_expert_slots(&ctx, 6).expect("resize");
    assert_eq!(elastic.expert_slots(), 6);
}

/// Runs the first 10 tokens of the first fixture sequence through one model,
/// saves its state, loads that into a second model that has run other tokens,
/// and checks that both give the same logits, bit for bit, for the next six.
/// Returns the saved bytes.
fn check_state_roundtrip(dir: &Path, positions: usize) -> Vec<u8> {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let tokens = read_npy(&dir.join("tokens.npy"));
    let seq = tokens.shape[1];
    let run0: Vec<u32> = (0..seq).map(|t| tokens.data[t] as u32).collect();
    let run1: Vec<u32> = (0..seq).map(|t| tokens.data[seq + t] as u32).collect();
    let options = Qwen4Options {
        positions,
        ..exact()
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(dir).expect("checkpoint"));
    let build = || Qwen4Model::build(&ctx, config(dir), source.clone(), options).expect("build");
    let mut straight = build();
    for &t in &run0[..10] {
        straight.step(&ctx, &engine, t).expect("step");
    }
    let mut saved = Vec::new();
    straight.save_state(&ctx, &mut saved).expect("save");

    // A model with a sequence of its own in it: loading must replace all of it.
    let mut loaded = build();
    for &t in &run1 {
        loaded.step(&ctx, &engine, t).expect("step");
    }
    let pos = loaded
        .load_state(&ctx, &mut saved.as_slice())
        .expect("load");
    assert_eq!((pos, loaded.position()), (10, 10));
    for (i, &t) in run0[10..].iter().enumerate() {
        let want = straight.step(&ctx, &engine, t).expect("step");
        let got = loaded.step(&ctx, &engine, t).expect("step");
        let differ = want
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differ, 0, "token {}: {differ} logits differ", 10 + i);
    }

    // After the same six tokens both models save the same bytes, and a cut
    // file is refused.
    let (mut a, mut b) = (Vec::new(), Vec::new());
    straight.save_state(&ctx, &mut a).expect("save");
    loaded.save_state(&ctx, &mut b).expect("save");
    assert!(a == b, "the two models save different states");
    let cut = &saved[..saved.len() - 9];
    assert!(build().load_state(&ctx, &mut &cut[..]).is_err());
    saved
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn a_saved_state_gives_the_logits_of_the_run_it_came_from() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    // 64 positions keep the attention dense; 2,100 are past the 2,051 where
    // the sparse indexer starts, so its keys are part of the state.
    let dense = check_state_roundtrip(&dir, 64);
    let sparse = check_state_roundtrip(&dir, 2100);
    eprintln!(
        "state bytes: dense {}, with the indexer {}",
        dense.len(),
        sparse.len()
    );
    // A state of a model without the indexer does not fit one with it.
    let ctx = pollster::block_on(WgpuContext::new());
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let options = Qwen4Options {
        positions: 2100,
        ..exact()
    };
    let mut model = Qwen4Model::build(&ctx, config(&dir), source, options).expect("build");
    assert!(model.load_state(&ctx, &mut dense.as_slice()).is_err());
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn resizing_the_pool_mid_sequence_keeps_the_logits_and_the_cache() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    check_resizes(&dir, source, exact());
}

/// The same with the 4-bit slots of a pack, filled by the reader threads
/// that guess the experts of the next layer.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn resizing_a_q4_pool_with_read_ahead_keeps_the_logits_and_the_cache() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let options = Qwen4Options {
        q4_experts: true,
        read_ahead: ReadAheadMode::Predict,
        read_threads: 2,
        ..exact()
    };
    check_resizes(&dir, source, options);
}

/// Root mean square of `a - b` over the root mean square of `b`.
fn relative_error(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let diff: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let norm: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (diff / norm).sqrt()
}

/// The pack holds the experts at 4 bits, so its logits are not the
/// checkpoint's. The test checks that the pack path itself is exact (the
/// slots of the store give the logits of an all-resident run on the same
/// pack), measures the 4-bit error of every expert, and bounds how far the
/// logits move.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn the_packed_tiny_model_stays_close_to_the_checkpoint() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let dir_source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let packed: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let config = Qwen4Config::from_json(
        &std::fs::read_to_string(dir.join("config.json")).expect("config.json"),
    )
    .expect("config");
    let mut worst = 0.0f64;
    for layer in 0..config.layers {
        for expert in 0..config.experts {
            let (gate_up, down) = dir_source.expert(layer, expert).expect("checkpoint expert");
            let (q_gate_up, q_down) = packed.expert(layer, expert).expect("packed expert");
            worst = worst
                .max(relative_error(&q_gate_up, &gate_up))
                .max(relative_error(&q_down, &down));
        }
    }
    eprintln!("4-bit error of the experts: worst relative RMS {worst:.4}");
    assert!(worst < 0.15, "{worst}");

    let (resident, _) = run_model(&dir, packed.clone(), exact());
    let slots = Qwen4Options {
        expert_slots: 4,
        ..exact()
    };
    let (m, stats) = run_model(&dir, packed, slots);
    report("tiny pack, 4 expert slots of 8", &m, &stats);
    let slot_diff = resident
        .logits
        .iter()
        .zip(&m.logits)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0f32, f32::max);
    eprintln!("pack, 4 slots against the pack all resident: max logit diff {slot_diff:e}");
    assert!(slot_diff <= 1e-6, "{slot_diff:e}");

    let (full, _) = run_model(&dir, dir_source, exact());
    let largest = full
        .logits
        .iter()
        .flatten()
        .fold(0.0f32, |acc, x| acc.max(x.abs()));
    let diff = full
        .logits
        .iter()
        .zip(&resident.logits)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0.0f32, f32::max);
    eprintln!("pack against the checkpoint: max logit diff {diff:e} (largest logit {largest})");
    assert!(diff < 0.5 * largest, "{diff:e}");
}

/// Experts that stay 4-bit in the slots give the logits of the pack decoded on
/// the host. The host path rounds every decoded weight to f16 before it is
/// multiplied, the GPU path decodes in f32 registers, so the two differ by
/// that rounding and nothing else.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn q4_slots_give_the_logits_of_the_host_decoded_pack() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let packed: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let raw = packed.raw_experts().expect("a q4 pack has raw experts");
    {
        let ctx = pollster::block_on(WgpuContext::new());
        let q4 = Qwen4Options {
            q4_experts: true,
            ..exact()
        };
        let model = Qwen4Model::build(&ctx, config(&dir), packed.clone(), q4).expect("build");
        let cfg = model.config();
        let f16_bytes = ExpertEncoding::F16.slot_bytes(cfg.hidden, cfg.moe_inter);
        eprintln!(
            "slot of {}: {} bytes as q4 (group {}), {} as f16",
            cfg.layers, raw.entry_bytes, raw.group, f16_bytes
        );
        assert_eq!(
            model.expert_encoding(),
            ExpertEncoding::Q4 {
                group: raw.group as u32
            }
        );
        assert_eq!(
            model
                .expert_encoding()
                .slot_bytes(cfg.hidden, cfg.moe_inter),
            raw.entry_bytes
        );
        assert!(raw.entry_bytes < f16_bytes / 2);
    }
    let (host, _) = run_model(&dir, packed.clone(), exact());
    let q4_resident = Qwen4Options {
        q4_experts: true,
        ..exact()
    };
    let (gpu, _) = run_model(&dir, packed.clone(), q4_resident);
    let q4_slots = Qwen4Options {
        q4_experts: true,
        expert_slots: 3,
        ..exact()
    };
    let (small, stats) = run_model(&dir, packed, q4_slots);
    report("tiny pack, q4 slots, 3 of 8", &small, &stats);
    let diff = |a: &Measured, b: &Measured| {
        a.logits
            .iter()
            .zip(&b.logits)
            .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs()))
            .fold(0.0f32, f32::max)
    };
    let largest = host
        .logits
        .iter()
        .flatten()
        .fold(0.0f32, |acc, x| acc.max(x.abs()));
    let against_host = diff(&gpu, &host);
    let slots_vs_resident = diff(&small, &gpu);
    eprintln!(
        "q4 slots against the host-decoded pack: max logit diff {against_host:e} (largest logit {largest}); 3 slots against all resident: {slots_vs_resident:e}"
    );
    assert!(slots_vs_resident <= 1e-6, "{slots_vs_resident:e}");
    assert!(stats.contains("misses"), "{stats}");
    // f16 rounding of the weights moves a logit by about 1e-4 of its size.
    assert!(against_host <= 2e-4 * largest, "{against_host:e}");
    assert_eq!(gpu.top1_agree, host.top1_agree);
}
