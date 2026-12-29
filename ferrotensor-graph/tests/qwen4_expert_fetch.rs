//! The expert fetch of a Qwen4 step on the tiny 4-bit pack: the token ids and
//! the logits do not depend on how the experts reach their slots. The reads
//! of the reader threads, the guess of the next layer and the one readback
//! per layer move bytes and decisions in time only, so every mode must give
//! the same bits as the plain one-read-at-a-time path.
//!
//! Needs a GPU, `FERROTENSOR_QWEN4_TINY_FIXTURE` and
//! `FERROTENSOR_QWEN4_TINY_PACK`. Run with `--ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{PackSource, Qwen4Model, Qwen4Options, Qwen4Source, ReadAheadMode};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::PathBuf;
use std::sync::Arc;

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

/// What a run gives: the token ids of the greedy loop and the bits of every
/// logit.
struct Run {
    ids: Vec<u32>,
    logits: Vec<Vec<u32>>,
    /// GPU-to-host readbacks of the steps (the model build is not counted).
    readbacks: u64,
}

impl Run {
    /// FNV-1a of the ids and the logit bits, to compare runs across builds.
    fn digest(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |v: u32| {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        self.ids.iter().for_each(|&v| eat(v));
        self.logits.iter().flatten().for_each(|&v| eat(v));
        h
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// A prompt of 10 tokens and 14 greedy tokens after it, every step with the
/// head, on a pool of `slots` slots.
fn run(
    cfg: &Qwen4Config,
    pack: &std::path::Path,
    mode: ReadAheadMode,
    threads: usize,
    slots: usize,
) -> Run {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(pack).expect("pack"));
    let options = Qwen4Options {
        f16_weights: false,
        positions: 64,
        expert_slots: slots,
        q4_experts: true,
        read_ahead: mode,
        read_threads: threads,
        ..Qwen4Options::default()
    };
    let mut model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
    let prompt: Vec<u32> = (0..10).map(|i| (i * 37 + 5) % cfg.vocab as u32).collect();
    let mut ids = Vec::new();
    let mut logits = Vec::new();
    let mut next = 0;
    let before = ctx.gpu_counters().readbacks;
    for step in 0..24 {
        let token = if step < prompt.len() {
            prompt[step]
        } else {
            next
        };
        let out = model.step(&ctx, &engine, token).expect("step");
        next = argmax(&out);
        ids.push(next);
        logits.push(out.iter().map(|v| v.to_bits()).collect());
    }
    let readbacks = ctx.gpu_counters().readbacks - before;
    Run {
        ids,
        logits,
        readbacks,
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn every_read_ahead_mode_gives_the_ids_and_logits_of_the_plain_fetch() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = Qwen4Config::from_json(&text).expect("config");
    for slots in [3, 5] {
        let plain = run(&cfg, &pack, ReadAheadMode::Off, 1, slots);
        eprintln!("slots {slots} off digest {:016x}", plain.digest());
        // One readback per layer: the guess of the next layer comes back with
        // the router logits, so a run that guesses reads back as often as a
        // run that does not.
        let layer_only = run(&cfg, &pack, ReadAheadMode::Layer, 2, slots);
        let guessing = run(&cfg, &pack, ReadAheadMode::Predict, 2, slots);
        eprintln!(
            "slots {slots} readbacks: off {} layer {} predict {}",
            plain.readbacks, layer_only.readbacks, guessing.readbacks
        );
        assert_eq!(guessing.readbacks, layer_only.readbacks);
        assert_eq!(layer_only.readbacks, plain.readbacks);
        for (mode, threads) in [
            (ReadAheadMode::Layer, 1),
            (ReadAheadMode::Layer, 3),
            (ReadAheadMode::Predict, 1),
            (ReadAheadMode::Predict, 3),
        ] {
            let got = run(&cfg, &pack, mode, threads, slots);
            eprintln!(
                "slots {slots} {mode:?} x{threads} digest {:016x}",
                got.digest()
            );
            assert_eq!(
                got.ids, plain.ids,
                "ids: {mode:?} x{threads}, {slots} slots"
            );
            for (i, (a, b)) in plain.logits.iter().zip(&got.logits).enumerate() {
                assert_eq!(
                    a, b,
                    "logits of step {i}: {mode:?} x{threads}, {slots} slots"
                );
            }
        }
    }
}
