//! The whole `qwen4_moe` model against a tiny random Qwen4 checkpoint run by
//! transformers 5.26.0: logits for every position of two 16-token prompts and
//! the hyper-connection streams after layers 0 to 2.
//!
//! The GPU tests are `#[ignore]`d and need `QWEN4_TINY_FIXTURE` to name a
//! directory with `config.json`, `model.safetensors` and one `.npy` file per
//! array of the reference (`tokens`, `logits_<run>`, `hidden_<run>_<n>`). The
//! pack test also needs `QWEN4_TINY_PACK` to name the fixture packed with
//! `ferrotensor pack`. Run them with
//! `cargo test -p ferrotensor-graph --test qwen4_model -- --ignored --nocapture`.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ferrotensor_backend::{ComputeEngine, ExpertEncoding, WgpuContext};
use ferrotensor_graph::qwen4::{DirSource, PackSource, Qwen4Model, Qwen4Options, Qwen4Source};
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
    let Ok(dir) = std::env::var(var) else {
        eprintln!("skipping: set {var}");
        return None;
    };
    Some(PathBuf::from(dir))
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
#[ignore = "needs a GPU and QWEN4_TINY_FIXTURE"]
fn tiny_model_matches_transformers() {
    let Some(dir) = fixture("QWEN4_TINY_FIXTURE") else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let (m, stats) = run_model(&dir, source, exact());
    report("tiny checkpoint, all experts resident", &m, &stats);
    check(&m);
}

#[test]
#[ignore = "needs a GPU and QWEN4_TINY_FIXTURE"]
fn three_expert_slots_give_the_same_logits() {
    let Some(dir) = fixture("QWEN4_TINY_FIXTURE") else {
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

/// Giving slots back in the middle of a sequence leaves the logits alone: the
/// emptied slots fill from the source on the next picks.
#[test]
#[ignore = "needs a GPU and QWEN4_TINY_FIXTURE"]
fn shrinking_the_pool_mid_sequence_keeps_the_logits() {
    let Some(dir) = fixture("QWEN4_TINY_FIXTURE") else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let tokens = read_npy(&dir.join("tokens.npy"));
    let seq = tokens.shape[1];
    let mut steady = Qwen4Model::build(&ctx, config(&dir), source.clone(), exact()).expect("build");
    let start = Qwen4Options {
        expert_slots: 6,
        ..exact()
    };
    let mut shrunk = Qwen4Model::build(&ctx, config(&dir), source, start).expect("build");
    assert_eq!(shrunk.expert_slots(), 6);
    let mut worst = 0.0f32;
    for t in 0..seq {
        let token = tokens.data[t] as u32;
        if t == seq / 2 {
            shrunk.resize_expert_slots(&ctx, 3).expect("resize");
            assert_eq!(shrunk.expert_slots(), 3);
        }
        let want = steady.step(&ctx, &engine, token).expect("step");
        let got = shrunk.step(&ctx, &engine, token).expect("step");
        for (a, b) in want.iter().zip(&got) {
            worst = worst.max((a - b).abs());
        }
    }
    eprintln!(
        "6 slots shrunk to 3 at token {}: max logit diff {worst:e}",
        seq / 2
    );
    assert!(worst <= 1e-6, "{worst:e}");
    assert!(shrunk.expert_stats().misses > 0);
    assert!(shrunk.resize_expert_slots(&ctx, 1).is_err());
    assert!(shrunk.resize_expert_slots(&ctx, 9).is_err());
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
#[ignore = "needs a GPU, QWEN4_TINY_FIXTURE and QWEN4_TINY_PACK"]
fn the_packed_tiny_model_stays_close_to_the_checkpoint() {
    let (Some(dir), Some(pack)) = (fixture("QWEN4_TINY_FIXTURE"), fixture("QWEN4_TINY_PACK"))
    else {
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
#[ignore = "needs a GPU, QWEN4_TINY_FIXTURE and QWEN4_TINY_PACK"]
fn q4_slots_give_the_logits_of_the_host_decoded_pack() {
    let (Some(dir), Some(pack)) = (fixture("QWEN4_TINY_FIXTURE"), fixture("QWEN4_TINY_PACK"))
    else {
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
