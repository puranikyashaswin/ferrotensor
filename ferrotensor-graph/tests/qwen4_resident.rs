//! Resident routing on the tiny 4-bit pack. With every expert in a slot it is
//! the exact decode, bit for bit. With few slots a step reads back the routes
//! of each layer and the logits, and the experts that it keeps are the right
//! ones.
//!
//! Needs a GPU, `FERROTENSOR_QWEN4_TINY_FIXTURE` and
//! `FERROTENSOR_QWEN4_TINY_PACK`. Run with `--ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{
    read_trace, Layout, PackSource, Qwen4Model, Qwen4Options, ReadAheadMode, Record,
    ResidentOptions, SystemSample, Trace, TraceConfig,
};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const PROMPT: u32 = 10;
const DECODE: usize = 14;

struct Rig {
    ctx: WgpuContext,
    engine: ComputeEngine,
    model: Qwen4Model,
    prompt: Vec<u32>,
    layers: usize,
}

fn config() -> Option<(Qwen4Config, PathBuf)> {
    let required = matches!(
        std::env::var("FERROTENSOR_CI_QWEN4_SUITE").as_deref(),
        Ok("parity" | "fast")
    );
    let (Ok(dir), Ok(pack)) = (
        std::env::var("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        std::env::var("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        if required {
            panic!("CI requires FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK");
        }
        eprintln!("skipping: set FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK");
        return None;
    };
    assert!(
        std::path::Path::new(&dir).exists() && std::path::Path::new(&pack).exists(),
        "missing fixture path: dir={dir} pack={pack}"
    );
    let text = std::fs::read_to_string(PathBuf::from(dir).join("config.json")).expect("config");
    Some((
        Qwen4Config::from_json(&text).expect("config"),
        PathBuf::from(pack),
    ))
}

fn rig(cfg: &Qwen4Config, pack: &Path, slots: usize) -> Rig {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let options = Qwen4Options {
        f16_weights: false,
        positions: 256,
        expert_slots: slots,
        read_ahead: ReadAheadMode::Predict,
        read_threads: 2,
        resident: Some(ResidentOptions::default()),
        ..Qwen4Options::default()
    };
    let source = Arc::new(PackSource::open(pack).expect("pack"));
    let model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
    Rig {
        ctx,
        engine,
        model,
        prompt: (0..PROMPT)
            .map(|i| (i * 37 + 5) % cfg.vocab as u32)
            .collect(),
        layers: cfg.layers,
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

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

impl Rig {
    fn prefill(&mut self) -> Vec<f32> {
        self.model
            .prefill(&self.ctx, &self.engine, &self.prompt)
            .expect("prompt")
    }

    fn step(&mut self, token: u32) -> Vec<f32> {
        self.model
            .step(&self.ctx, &self.engine, token)
            .expect("step")
    }

    /// The experts in the slots of every layer.
    fn slots(&self) -> Vec<Vec<u32>> {
        (0..self.layers)
            .map(|l| self.model.resident_experts(l))
            .collect()
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn with_every_expert_in_a_slot_resident_routing_is_the_exact_decode() {
    let Some((cfg, pack)) = config() else { return };
    let mut exact = rig(&cfg, &pack, cfg.experts);
    let mut resident = rig(&cfg, &pack, cfg.experts);
    let mut token = argmax(&exact.prefill());
    assert_eq!(argmax(&resident.prefill()), token);
    resident
        .model
        .start_resident_routing(&resident.ctx)
        .expect("mode");
    for i in 0..DECODE {
        let want = exact.step(token);
        assert!(exact.model.resident_token().is_none());
        assert_eq!(bits(&resident.step(token)), bits(&want), "logits {i}");
        let counters = resident.model.resident_token().expect("counters");
        assert_eq!((counters.substituted, counters.loaded_bytes), (0, 0));
        assert_eq!(counters.picks as usize, cfg.layers * cfg.top_k);
        token = argmax(&want);
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_step_reads_back_once_a_layer_and_keeps_the_right_experts() {
    let Some((cfg, pack)) = config() else { return };
    let mut rig = rig(&cfg, &pack, 3);
    let before = rig.prefill();
    rig.model.start_resident_routing(&rig.ctx).expect("mode");
    let mut token = argmax(&before);
    let mut fresh = 0;
    for _ in 0..DECODE {
        let held = rig.slots();
        let counters = rig.ctx.gpu_counters();
        token = argmax(&rig.step(token));
        // What each layer wanted, and the logits.
        let readbacks = rig.ctx.gpu_counters().since(&counters).readbacks;
        assert_eq!(readbacks as usize, rig.layers + 1);
        for (now, held) in rig.slots().iter().zip(&held) {
            assert_eq!(now.len(), 3);
            fresh += now.iter().filter(|e| !held.contains(e)).count();
        }
    }
    assert!(fresh > 0, "no late expert got a slot");
    // Exact again, on the slots that late experts have filled: a slot with
    // the wrong bytes would change the logits.
    rig.model.reset(&rig.ctx);
    assert!(rig.model.resident_token().is_none());
    assert_eq!(bits(&rig.prefill()), bits(&before));
}

#[derive(Clone, Default)]
struct Mem(Arc<Mutex<Vec<u8>>>);

impl Write for Mem {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn start_trace(layout: Layout, sink: Mem) -> Arc<Trace> {
    let config = TraceConfig {
        header_json: "{}".to_string(),
        layout,
        ring_records: 1024,
        sample_every: Duration::from_secs(1),
    };
    let sampler = Box::new(|| Some(SystemSample::default()));
    Arc::new(Trace::start(config, Box::new(sink), sampler).expect("trace"))
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn the_trace_of_a_resident_decode_has_the_experts_that_ran_from_slots() {
    let Some((cfg, pack)) = config() else { return };
    let mut rig = rig(&cfg, &pack, 3);
    let mut token = argmax(&rig.prefill());
    rig.model.start_resident_routing(&rig.ctx).expect("mode");
    let mem = Mem::default();
    let layout = Layout::new(cfg.layers, cfg.top_k, cfg.experts);
    let trace = start_trace(layout, mem.clone());
    rig.model.set_trace(Some(trace.clone()));
    let mut want = Vec::new();
    for _ in 0..DECODE {
        let held = rig.slots();
        let next = argmax(&rig.step(token));
        let counters = rig.model.resident_token().expect("counters");
        want.push((token, held, counters));
        token = next;
    }
    trace.finish().expect("finish");
    let (_, records) = read_trace(&mem.0.lock().unwrap(), &layout).expect("read");
    let tokens: Vec<_> = records
        .into_iter()
        .filter_map(|record| match record {
            Record::Token(event, ids) => Some((event, ids)),
            _ => None,
        })
        .collect();
    assert_eq!(tokens.len(), DECODE);
    for ((event, ids), (token, held, counters)) in tokens.iter().zip(&want) {
        assert_eq!(event.token, *token);
        assert_eq!(event.misses, counters.substituted);
        assert_eq!(event.hits + event.misses, counters.picks);
        let mut ran = 0;
        for (picks, held) in ids.chunks(cfg.top_k).zip(held) {
            // An expert that did not run repeats the one before it, and a
            // layer that ran none has the id of no expert.
            let is_expert = |e: &u16| usize::from(*e) < cfg.experts;
            let mut picks: Vec<u16> = picks.iter().copied().filter(is_expert).collect();
            picks.dedup();
            assert!(picks.iter().all(|&e| held.contains(&u32::from(e))));
            ran += picks.len() as u32;
        }
        assert_eq!(ran, event.hits);
    }
}
