//! What one decode step of a Qwen4 model costs in counts, on the tiny 4-layer
//! 4-bit pack: GPU dispatches, submits, readbacks and the host time of the
//! readbacks per step. The counts of the real model scale with the layers (40
//! against 4 here), so a change to the step shows its effect here without the
//! big model. The ids and the bits of every logit are digested too: a change of
//! the step that moves a bit shows as another digest.
//!
//! Needs a GPU, `FERROTENSOR_QWEN4_TINY_FIXTURE` and
//! `FERROTENSOR_QWEN4_TINY_PACK`. Run with `--ignored --nocapture`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{PackSource, Qwen4Model, Qwen4Options, Qwen4Source, ReadAheadMode};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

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

/// What the steady steps of a run cost, summed over the steps.
#[derive(Default, Debug)]
struct Counts {
    steps: u64,
    dispatches: u64,
    submits: u64,
    readbacks: u64,
    compute_passes: u64,
    readback_ns: u128,
    gpu_wait_ns: u128,
    wall_ns: u128,
}

impl Counts {
    fn per_step(&self, n: u64) -> f64 {
        n as f64 / self.steps as f64
    }

    fn report(&self, label: &str) {
        eprintln!(
            "{label}: per step over {} steps: dispatches {:.1}, submits {:.1}, \
             readbacks {:.1}, passes {:.1}; readback {:.3} ms, \
             gpu wait {:.3} ms, wall {:.3} ms",
            self.steps,
            self.per_step(self.dispatches),
            self.per_step(self.submits),
            self.per_step(self.readbacks),
            self.per_step(self.compute_passes),
            self.readback_ns as f64 / 1e6 / self.steps as f64,
            self.gpu_wait_ns as f64 / 1e6 / self.steps as f64,
            self.wall_ns as f64 / 1e6 / self.steps as f64,
        );
    }
}

struct Run {
    /// FNV-1a of the ids and the logit bits of every step.
    digest: u64,
    counts: Counts,
    layers: usize,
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
/// head. The counts are those of the steps after the prompt.
fn run(
    cfg: &Qwen4Config,
    pack: &std::path::Path,
    mode: ReadAheadMode,
    threads: usize,
    slots: usize,
    head_chunk_bytes: usize,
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
        head_chunk_bytes,
        ..Qwen4Options::default()
    };
    let mut model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
    let prompt: Vec<u32> = (0..10).map(|i| (i * 37 + 5) % cfg.vocab as u32).collect();
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |v: u32| {
        for b in v.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut counts = Counts::default();
    let mut next = 0;
    for step in 0..24 {
        let token = if step < prompt.len() {
            prompt[step]
        } else {
            next
        };
        let (before, started) = (ctx.gpu_counters(), Instant::now());
        let out = model.step(&ctx, &engine, token).expect("step");
        let wall = started.elapsed();
        let gpu = ctx.gpu_counters().since(&before);
        next = argmax(&out);
        eat(next);
        out.iter().for_each(|v| eat(v.to_bits()));
        if step >= prompt.len() {
            counts.steps += 1;
            counts.dispatches += gpu.dispatches;
            counts.submits += gpu.submits;
            counts.readbacks += gpu.readbacks;
            counts.compute_passes += gpu.compute_passes;
            counts.readback_ns += gpu.readback_time.as_nanos();
            counts.gpu_wait_ns += gpu.gpu_wait.as_nanos();
            counts.wall_ns += wall.as_nanos();
        }
    }
    Run {
        digest: hash,
        counts,
        layers: cfg.layers,
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_decode_step_counts_its_dispatches_submits_and_readbacks() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg = Qwen4Config::from_json(&text).expect("config");
    for slots in [3, 5] {
        for (label, mode, threads) in [
            ("off", ReadAheadMode::Off, 1),
            ("predict x2", ReadAheadMode::Predict, 2),
        ] {
            let got = run(
                &cfg,
                &pack,
                mode,
                threads,
                slots,
                Qwen4Options::default().head_chunk_bytes,
            );
            got.counts
                .report(&format!("{} layers, {slots} slots, {label}", got.layers));
            eprintln!("digest {:016x}", got.digest);
            // A head cut into four matrices gives the same bits and the same
            // readbacks: its chunks come back together.
            let rows = cfg.vocab / 4;
            let cut = run(&cfg, &pack, mode, threads, slots, 2 * cfg.hidden * rows);
            assert_eq!(cut.digest, got.digest, "a chunked head moved a bit");
            assert_eq!(
                cut.counts.readbacks, got.counts.readbacks,
                "a chunked head read back more than once"
            );
            // One readback per layer for the router, and the head's own.
            let per_step = got.counts.readbacks / got.counts.steps;
            assert!(
                per_step >= got.layers as u64,
                "{per_step} readbacks per step for {} layers",
                got.layers
            );
        }
    }
}
