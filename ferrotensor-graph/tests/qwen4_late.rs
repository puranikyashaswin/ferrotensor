//! Missing experts that arrive late inside the pass: the output follows from
//! the tokens alone, and with nothing delayed it is that of the exact model.
//!
//! Needs a GPU, `FERROTENSOR_QWEN4_TINY_FIXTURE` and
//! `FERROTENSOR_QWEN4_TINY_PACK`. Run with `--ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{
    LateStats, PackSource, Qwen4Model, Qwen4Options, ReadAheadMode, ResidentOptions,
};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::PathBuf;
use std::sync::Arc;

const PROMPT: usize = 17;
const SLOTS: usize = 3;
const STEPS: usize = 40;

fn tiny() -> Option<(Qwen4Config, PathBuf)> {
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
    let mut cfg = Qwen4Config::from_json(&text).expect("config");
    // A budget of four groups: the indexer selects from the twentieth token.
    cfg.indexer.budget = 4 * cfg.indexer.group;
    Some((cfg, PathBuf::from(pack)))
}

/// Reads up to `late` missing experts a layer, however light.
fn late(late: usize, late_delay: usize) -> ResidentOptions {
    ResidentOptions {
        late,
        late_floor: 0.0,
        late_delay,
        ..ResidentOptions::default()
    }
}

/// What one decode gave.
struct Run {
    /// The token fed and the logits after it.
    steps: Vec<(u32, Vec<f32>)>,
    /// The experts in the slots of every layer after each step.
    slots: Vec<Vec<Vec<u32>>>,
    /// The routing weight that no slot held, summed over steps and layers.
    missing: f64,
    /// The part of it that came late.
    late: f64,
    stats: LateStats,
}

/// The tiny model after a prompt.
struct Rig {
    ctx: WgpuContext,
    engine: ComputeEngine,
    model: Qwen4Model,
    /// The best token after the prompt.
    first: u32,
    vocab: u32,
    layers: usize,
}

fn start(resident: Option<ResidentOptions>, slots: usize) -> Option<Rig> {
    let (cfg, pack) = tiny()?;
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let source = Arc::new(PackSource::open(&pack).expect("pack"));
    let options = Qwen4Options {
        f16_weights: false,
        positions: 256,
        expert_slots: slots,
        read_ahead: ReadAheadMode::Predict,
        read_threads: 2,
        resident,
        ..Qwen4Options::default()
    };
    let vocab = cfg.vocab as u32;
    let layers = cfg.layers;
    let mut model = Qwen4Model::build(&ctx, cfg, source, options).expect("build");
    let ids: Vec<u32> = (0..PROMPT as u32).map(|i| (i * 37 + 5) % vocab).collect();
    let first = argmax(&model.prefill(&ctx, &engine, &ids).expect("prompt"));
    if resident.is_some() {
        model.start_resident_routing(&ctx).expect("mode");
    }
    Some(Rig {
        ctx,
        engine,
        model,
        first,
        vocab,
        layers,
    })
}

impl Rig {
    fn step(&mut self, token: u32) -> Vec<f32> {
        self.model
            .step(&self.ctx, &self.engine, token)
            .expect("step")
    }

    /// Runs `tokens` in one pass and keeps the first `kept`.
    fn pass(&mut self, tokens: &[u32], kept: usize) -> Vec<Vec<f32>> {
        let logits = self
            .model
            .wide_step(&self.ctx, &self.engine, tokens)
            .expect("pass");
        assert_eq!(logits.len(), tokens.len());
        self.model
            .keep_rows(&self.ctx, &self.engine, kept)
            .expect("keep");
        logits
    }

    /// The experts in the slots of every layer.
    fn slots(&self) -> Vec<Vec<u32>> {
        let layers = 0..self.layers;
        layers.map(|l| self.model.resident_experts(l)).collect()
    }
}

/// Decodes `STEPS` tokens after a prompt, greedily, or feeding `forced`.
fn decode(
    resident: Option<ResidentOptions>,
    slots: usize,
    forced: Option<&[(u32, Vec<f32>)]>,
) -> Option<Run> {
    let mut rig = start(resident, slots)?;
    let mut token = rig.first;
    let mut run = Run {
        steps: Vec::new(),
        slots: Vec::new(),
        missing: 0.0,
        late: 0.0,
        stats: LateStats::default(),
    };
    for i in 0..STEPS {
        let fed = forced.map_or(token, |steps| steps[i].0);
        let logits = rig.step(fed);
        token = argmax(&logits);
        run.steps.push((fed, logits));
        run.slots.push(rig.slots());
        if let Some(t) = rig.model.resident_token() {
            run.missing += t.missing_share;
            run.late += t.late_share;
        }
    }
    run.stats = rig.model.late_stats();
    Some(run)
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

/// The largest difference between the logits of two runs over the largest
/// logit.
fn distance(a: &Run, b: &Run) -> f32 {
    let (mut far, mut top) = (0.0f32, 0.0f32);
    for ((_, a), (_, b)) in a.steps.iter().zip(&b.steps) {
        for (a, b) in a.iter().zip(b) {
            far = far.max((a - b).abs());
            top = top.max(b.abs());
        }
    }
    far / top
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn all_experts_added_before_the_next_layer_are_the_exact_model() {
    let Some(exact) = decode(None, SLOTS, None) else {
        return;
    };
    let got = decode(Some(late(usize::MAX, 0)), SLOTS, Some(&exact.steps)).expect("run");
    assert!(got.stats.reads > 0, "no expert was missing");
    // Everything that was missing came.
    assert!((got.late - got.missing).abs() < 1e-3);
    let far = distance(&got, &exact);
    println!("{} reads, logits off by {far:e}", got.stats.reads);
    // The sum of an expert block is split in two, so the last bits differ.
    assert!(far < 1e-4, "logits off by {far}");
    let free = decode(Some(late(usize::MAX, 0)), SLOTS, None).expect("run");
    let ids = |run: &Run| run.steps.iter().map(|s| s.0).collect::<Vec<_>>();
    assert_eq!(ids(&free), ids(&exact));
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn three_runs_in_a_row_are_the_same_whatever_the_readers_do() {
    // A layer wants two experts here.
    for (count, delay) in [(1, 1), (2, 1), (2, 2)] {
        let run = |readers| {
            let options = ResidentOptions {
                readers,
                ..late(count, delay)
            };
            decode(Some(options), SLOTS, None)
        };
        let Some(first) = run(4) else {
            return;
        };
        assert!(first.stats.reads > 0 && first.stats.kept > 0);
        assert!(first.stats.reads as usize <= STEPS * first.slots[0].len() * count);
        for readers in [4, 1] {
            let again = run(readers).expect("run");
            assert!(again.steps == first.steps, "{count} a layer");
            assert_eq!(again.slots, first.slots);
            assert_eq!(again.stats.reads, first.stats.reads);
        }
        println!(
            "{count} a layer, {delay} layers late: {} reads, {} kept, {} copied, weight missing {:.3} late {:.3}",
            first.stats.reads, first.stats.kept, first.stats.copied, first.missing, first.late
        );
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_higher_floor_reads_fewer_experts() {
    let mut reads = Vec::new();
    // Two experts share a layer here, so the heavier has at least a half.
    for floor in [0.0, 0.5, 1.0] {
        let options = ResidentOptions {
            late_floor: floor,
            ..late(usize::MAX, 1)
        };
        let Some(run) = decode(Some(options), SLOTS, None) else {
            return;
        };
        println!("floor {floor}: {} reads", run.stats.reads);
        assert!(floor > 0.0 || (run.missing - run.late).abs() < 1e-3);
        reads.push(run.stats.reads);
    }
    assert!(reads[0] > reads[1] && reads[1] > reads[2], "{reads:?}");
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn late_experts_refuse_the_options_they_do_not_run_with() {
    let Some((cfg, pack)) = tiny() else {
        return;
    };
    let ctx = pollster::block_on(WgpuContext::new());
    let build = |resident| {
        let options = Qwen4Options {
            positions: 64,
            expert_slots: SLOTS,
            read_ahead: ReadAheadMode::Predict,
            read_threads: 2,
            resident: Some(resident),
            ..Qwen4Options::default()
        };
        let source = Arc::new(PackSource::open(&pack).expect("pack"));
        Qwen4Model::build(&ctx, cfg.clone(), source, options)
    };
    let good = late(5, 1);
    for bad in [
        ResidentOptions { late: 0, ..good },
        ResidentOptions {
            late_floor: -0.1,
            ..good
        },
        ResidentOptions {
            late_floor: f32::NAN,
            ..good
        },
    ] {
        assert!(build(bad).is_err());
    }
    assert!(build(good).is_ok());
}

/// The largest difference between two rows of logits over the largest logit.
fn off(a: &[f32], b: &[f32]) -> f32 {
    let top = b.iter().fold(0.0f32, |top, v| top.max(v.abs()));
    let far = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    far.fold(0.0, f32::max) / top
}

/// What a decode in passes gave: the fed tokens with the logits after them,
/// the slots after each pass, and the counters.
type Passes = (Vec<(u32, Vec<f32>)>, Vec<Vec<Vec<u32>>>, LateStats);

/// Greedy decode of `STEPS` tokens in passes of up to `rows`. Its guesses come
/// from `guide`; every third is wrong.
fn drafted(
    resident: ResidentOptions,
    slots: usize,
    rows: usize,
    guide: &[(u32, Vec<f32>)],
) -> Option<Passes> {
    let mut rig = start(Some(resident), slots)?;
    let (mut token, mut steps, mut held) = (rig.first, Vec::new(), Vec::new());
    while steps.len() < STEPS {
        let at = steps.len();
        let mut tokens = vec![token];
        for (i, step) in guide.iter().enumerate().take(at + rows).skip(at + 1) {
            let wrong = u32::from(i % 3 == 0);
            tokens.push((step.0 + wrong) % rig.vocab);
        }
        let logits = rig
            .model
            .wide_step(&rig.ctx, &rig.engine, &tokens)
            .expect("pass");
        let mut kept = 1;
        while kept < tokens.len() && argmax(&logits[kept - 1]) == tokens[kept] {
            kept += 1;
        }
        rig.model
            .keep_rows(&rig.ctx, &rig.engine, kept)
            .expect("keep");
        token = argmax(&logits[kept - 1]);
        steps.extend(tokens.into_iter().zip(logits).take(kept));
        held.push(rig.slots());
    }
    Some((steps, held, rig.model.late_stats()))
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn passes_that_miss_nothing_have_the_logits_of_the_steps() {
    let Some((cfg, _)) = tiny() else {
        return;
    };
    let steps = decode(Some(late(5, 1)), cfg.experts, None).expect("run");
    for rows in [1, 2, 4, 8] {
        let (got, _, stats) = drafted(late(5, 1), cfg.experts, rows, &steps.steps).expect("run");
        // 2 to 4 rows share their products, which rounds them in another way.
        // So do the last passes of a longer run, which have fewer rows.
        if !(2..=4).contains(&rows) {
            let full = STEPS + 1 - rows;
            assert!(got[..full] == steps.steps[..full], "{rows} rows");
        }
        assert_eq!(got.len(), steps.steps.len());
        for ((fed, got), (want_fed, want)) in got.iter().zip(&steps.steps) {
            assert_eq!(fed, want_fed, "{rows} rows");
            assert!(off(got, want) < 1e-4, "{rows} rows");
        }
        assert_eq!((stats.reads, stats.tokens as usize), (0, STEPS));
        assert!(rows == 1 || (stats.passes as usize) < STEPS);
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn passes_with_all_experts_before_the_next_layer_are_the_exact_model() {
    let Some(exact) = decode(None, SLOTS, None) else {
        return;
    };
    let all = late(usize::MAX, 0);
    for rows in [2, 4, 8] {
        let (got, _, stats) = drafted(all, SLOTS, rows, &exact.steps).expect("run");
        assert!(stats.reads > 0 && (stats.passes as usize) < STEPS);
        assert_eq!(got.len(), exact.steps.len());
        for (i, ((fed, got), (want_fed, want))) in got.iter().zip(&exact.steps).enumerate() {
            assert_eq!(fed, want_fed, "{rows} rows, token {i}");
            let far = off(got, want);
            assert!(far < 1e-4, "{rows} rows, token {i} off by {far}");
        }
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn three_runs_in_passes_are_the_same_whatever_the_readers_do() {
    for count in [2, usize::MAX] {
        let options = late(count, 1);
        let Some(guide) = decode(Some(options), SLOTS, None) else {
            return;
        };
        let run = |readers| {
            let options = ResidentOptions { readers, ..options };
            drafted(options, SLOTS, 4, &guide.steps).expect("run")
        };
        let first = run(4);
        assert!(first.2.reads > 0 && first.2.kept > 0);
        assert!((first.2.passes as usize) < STEPS, "no guess was right");
        for readers in [4, 1] {
            let again = run(readers);
            assert!(again.0 == first.0, "{count} a layer");
            assert_eq!(again.1, first.1);
            assert_eq!(again.2.reads, first.2.reads);
        }
        println!(
            "{count} a layer: {} reads, {} kept in {} passes",
            first.2.reads, first.2.kept, first.2.passes
        );
    }
}

/// When every missing expert is read, the drafts change neither the kept rows
/// nor anything after them. (A limit on the reads is shared by the rows, so
/// there the drafts do have a say in what the kept rows get.)
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn rejected_rows_leave_no_trace_in_slots_states_or_values() {
    let options = late(usize::MAX, 1);
    let Some(guide) = decode(Some(options), SLOTS, None) else {
        return;
    };
    for kept in 1..=3 {
        let run = |bad: Option<u32>| {
            let mut rig = start(Some(options), SLOTS).expect("rig");
            let (mut out, mut held) = (Vec::new(), Vec::new());
            for part in guide.steps.chunks(8) {
                let fed: Vec<u32> = part.iter().map(|s| s.0).collect();
                let (good, after) = fed.split_at(kept);
                let mut pass = good.to_vec();
                if let Some(bad) = bad {
                    pass.extend((kept..4).map(|r| (fed[r] + bad + r as u32) % rig.vocab));
                }
                out.extend(rig.pass(&pass, kept).into_iter().take(kept));
                held.push(rig.slots());
                for &token in after {
                    out.push(rig.step(token));
                    held.push(rig.slots());
                }
            }
            (out, held, rig.model.position())
        };
        let clean = run(None);
        for bad in [3, 90] {
            let got = run(Some(bad));
            assert_eq!(got.1, clean.1, "slots, {kept} kept");
            assert_eq!(got.2, clean.2);
            for (i, (got, want)) in got.0.iter().zip(&clean.0).enumerate() {
                // Rows that share an expert can get it in another order, and
                // the clean pass has fewer rows to a product.
                let far = off(got, want);
                assert!(far < 1e-4, "{kept} kept, token {i} off by {far}");
            }
        }
    }
}
