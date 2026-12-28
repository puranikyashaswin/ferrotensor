//! The runtime trace of a Qwen4 run against counters worked out by an
//! independent replay, and its cost on the tiny fixture.
//!
//! Needs a GPU and `FERROTENSOR_QWEN4_TINY_FIXTURE` (the checkpoint directory); the
//! 4-bit tests also need `FERROTENSOR_QWEN4_TINY_PACK`. Run with `--ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{
    read_trace, DirSource, Layout, PackSource, Qwen4Model, Qwen4Options, Qwen4Source,
    ReadAheadMode, Record, SystemSample, TokenEvent, Trace, TraceConfig,
};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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

fn start_trace(cfg: &Qwen4Config, sink: Box<dyn Write + Send>, real_sampler: bool) -> Arc<Trace> {
    Arc::new(
        Trace::start(
            TraceConfig {
                header_json: "{}".to_string(),
                layout: Layout::new(cfg.layers, cfg.top_k, cfg.experts),
                ring_records: 1024,
                sample_every: Duration::from_secs(1),
            },
            sink,
            if real_sampler {
                ferrotensor_graph::qwen4::system_sampler()
            } else {
                Box::new(|| {
                    Some(SystemSample {
                        ..SystemSample::default()
                    })
                })
            },
        )
        .expect("trace"),
    )
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |m, (i, x)| if *x > m.1 { (i, *x) } else { m },
        )
        .0 as u32
}

/// Least-recently-used slots of one layer, written from the rule alone: a
/// pick takes its slot when it holds the expert; else the slot that is empty
/// or was used longest ago, never one that another pick of the same token
/// holds or touched.
struct Replay {
    slots: Vec<Option<(u32, u64)>>,
    tick: u64,
}

impl Replay {
    fn new(n: usize) -> Self {
        Self {
            slots: vec![None; n],
            tick: 0,
        }
    }

    /// (hits, misses) of one token's picks.
    fn token(&mut self, picks: &[u32]) -> (u32, u32) {
        self.tick += 1;
        let (mut hits, mut misses) = (0, 0);
        for &p in picks {
            if let Some(s) = self.slots.iter_mut().flatten().find(|s| s.0 == p) {
                s.1 = self.tick;
                hits += 1;
                continue;
            }
            let victim = (0..self.slots.len())
                .filter(|&i| match self.slots[i] {
                    None => true,
                    Some((e, used)) => !picks.contains(&e) && used != self.tick,
                })
                .min_by_key(|&i| self.slots[i].map(|(_, used)| used + 1).unwrap_or(0))
                .expect("a slot is free");
            self.slots[victim] = Some((p, self.tick));
            misses += 1;
        }
        (hits, misses)
    }
}

/// Runs `steps` greedy tokens through a model with 3 slots per layer and a
/// trace, and checks every record against the replay.
fn check_counters(dir: &Path, source: Arc<dyn Qwen4Source>, options: Qwen4Options, entry: u64) {
    let cfg = config(dir);
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mem = Mem::default();
    let trace = start_trace(&cfg, Box::new(mem.clone()), false);
    let mut model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
    model.set_trace(Some(trace.clone()));
    let mut token = 1u32;
    let steps = 20;
    let mut fed = Vec::new();
    for _ in 0..steps {
        fed.push(token);
        let logits = model.step(&ctx, &engine, token).expect("step");
        token = argmax(&logits);
    }
    let stats = model.expert_stats();
    let summary = trace.finish().expect("finish");
    let layout = Layout::new(cfg.layers, cfg.top_k, cfg.experts);
    let (_, records) = read_trace(&mem.0.lock().unwrap(), &layout).expect("read");
    let tokens: Vec<(TokenEvent<'static>, Vec<u16>)> = records
        .into_iter()
        .filter_map(|r| match r {
            Record::Token(e, ids) => Some((e, ids)),
            _ => None,
        })
        .collect();
    assert_eq!(tokens.len(), steps);
    let mut replays: Vec<Replay> = (0..cfg.layers)
        .map(|_| Replay::new(options.expert_slots))
        .collect();
    let (mut hits, mut misses) = (0u64, 0u64);
    let mut prefetch = (0u64, 0u64);
    for (i, (event, ids)) in tokens.iter().enumerate() {
        assert_eq!(event.pos as usize, i);
        let (mut h, mut m) = (0, 0);
        for (l, replay) in replays.iter_mut().enumerate() {
            let picks: Vec<u32> = ids[l * cfg.top_k..(l + 1) * cfg.top_k]
                .iter()
                .map(|&x| u32::from(x))
                .collect();
            let mut distinct = picks.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), cfg.top_k, "token {i} layer {l}: {picks:?}");
            assert!(picks.iter().all(|&p| (p as usize) < cfg.experts));
            let (dh, dm) = replay.token(&picks);
            h += dh;
            m += dm;
        }
        assert_eq!((event.hits, event.misses), (h, m), "token {i}");
        assert_eq!(event.ssd_reads, m, "token {i}");
        assert_eq!(event.ssd_bytes, u64::from(m) * entry, "token {i}");
        assert_eq!(event.hits + event.misses, (cfg.layers * cfg.top_k) as u32);
        assert!(event.wall_ns > 0);
        assert!(event.gpu_wait_ns <= event.wall_ns);
        assert!(event.ssd_ns <= event.wall_ns);
        assert_eq!(event.ssd_max_ns == 0, m == 0);
        assert_eq!(event.token, fed[i]);
        match (options.read_ahead, event.prefetch) {
            (ReadAheadMode::Predict, Some((issued, used))) => {
                assert!(used <= issued, "token {i}: used {used} of {issued}");
                assert!(used <= m, "token {i}: used {used} of {m} misses");
                prefetch.0 += u64::from(issued);
                prefetch.1 += u64::from(used);
            }
            (ReadAheadMode::Predict, None) => panic!("token {i} has no prefetch counters"),
            (_, p) => assert!(p.is_none(), "token {i}: prefetch without predict"),
        }
        hits += u64::from(h);
        misses += u64::from(m);
    }
    assert_eq!((summary.totals.hits, summary.totals.misses), (hits, misses));
    assert_eq!((stats.hits, stats.misses), (hits, misses));
    assert_eq!(summary.totals.ssd_bytes, misses * entry);
    assert_eq!(summary.totals.dropped, 0);
    if options.read_ahead == ReadAheadMode::Predict {
        assert_eq!(summary.totals.prefetch_tokens, steps as u64);
        assert_eq!(
            (summary.totals.prefetch_issued, summary.totals.prefetch_used),
            prefetch
        );
        eprintln!("prefetch: issued {}, used {}", prefetch.0, prefetch.1);
    }
    eprintln!(
        "trace: {steps} tokens, {hits} hits, {misses} misses, hit rate {:.3}, {:.4} MB read per token, split {:?}",
        summary.hit_rate().unwrap(),
        summary.mb_read_per_token().unwrap(),
        summary.split().unwrap()
    );
    assert!(misses > 0 && hits > 0, "the run must exercise both");
}

fn slots3(q4: bool) -> Qwen4Options {
    Qwen4Options {
        f16_weights: false,
        positions: 64,
        expert_slots: 3,
        q4_experts: q4,
        ..Qwen4Options::default()
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn trace_counters_of_f16_slots_match_the_replay() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let cfg = config(&dir);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("source"));
    let entry = (3 * cfg.moe_inter * cfg.hidden * 2) as u64;
    check_counters(&dir, source, slots3(false), entry);
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn trace_counters_of_q4_slots_match_the_replay() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let entry = source.raw_experts().expect("raw").entry_bytes as u64;
    check_counters(&dir, source, slots3(true), entry);
}

/// The token records of a traced run of `tokens`, in chunks of `chunk`
/// (1 is the loop of steps), with the expert counters of the model.
fn traced_prompt(
    dir: &Path,
    source: Arc<dyn Qwen4Source>,
    options: Qwen4Options,
    tokens: &[u32],
    chunk: usize,
) -> (Vec<(TokenEvent<'static>, Vec<u16>)>, u64, u64) {
    let cfg = config(dir);
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mem = Mem::default();
    let trace = start_trace(&cfg, Box::new(mem.clone()), false);
    let mut model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
    model.set_trace(Some(trace.clone()));
    model
        .prefill_chunked(&ctx, &engine, tokens, chunk)
        .expect("prefill");
    let stats = model.expert_stats();
    trace.finish().expect("finish");
    let layout = Layout::new(cfg.layers, cfg.top_k, cfg.experts);
    let (_, records) = read_trace(&mem.0.lock().unwrap(), &layout).expect("read");
    let records = records
        .into_iter()
        .filter_map(|r| match r {
            Record::Token(e, ids) => Some((e, ids)),
            _ => None,
        })
        .collect();
    (records, stats.hits, stats.misses)
}

/// A traced chunked prompt writes one record per token, with the picks that
/// the loop of steps records for it in every layer, and counters that add up
/// to the loads of the chunks: each load is one read of one pack entry.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_traced_chunked_prompt_records_the_picks_of_the_steps_and_its_own_reads() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let cfg = config(&dir);
    let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let entry = source.raw_experts().expect("raw").entry_bytes as u64;
    let tokens: Vec<u32> = (0..12).map(|i| (i * 37 + 5) % cfg.vocab as u32).collect();
    let options = q4_with(ReadAheadMode::Predict, 2);
    let (steps, _, step_misses) = traced_prompt(&dir, source.clone(), options, &tokens, 1);
    let (chunks, hits, misses) = traced_prompt(&dir, source, options, &tokens, 5);
    assert_eq!(steps.len(), 12);
    assert_eq!(chunks.len(), 12);
    let (mut sum_hits, mut sum_misses, mut reads, mut bytes) = (0u64, 0u64, 0u64, 0u64);
    for (i, ((step, step_ids), (event, ids))) in steps.iter().zip(&chunks).enumerate() {
        assert_eq!(event.pos as usize, i);
        assert_eq!(event.token, tokens[i]);
        assert_eq!(event.token, step.token);
        assert_eq!(ids, step_ids, "token {i}");
        assert!(event.wall_ns > 0);
        assert!(event.prefetch.is_none());
        sum_hits += u64::from(event.hits);
        sum_misses += u64::from(event.misses);
        reads += u64::from(event.ssd_reads);
        bytes += event.ssd_bytes;
    }
    assert_eq!((sum_hits, sum_misses), (hits, misses));
    assert_eq!(sum_hits + sum_misses, (12 * cfg.layers * cfg.top_k) as u64);
    assert_eq!(reads, misses);
    assert_eq!(bytes, misses * entry);
    eprintln!("12 tokens: {misses} loads in chunks of 5, {step_misses} in steps");
    assert!(misses < step_misses);
}

fn q4_with(read_ahead: ReadAheadMode, threads: usize) -> Qwen4Options {
    Qwen4Options {
        read_ahead,
        read_threads: threads,
        ..slots3(true)
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn trace_counters_with_read_ahead_match_the_replay() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    for (mode, threads) in [
        (ReadAheadMode::Layer, 1),
        (ReadAheadMode::Layer, 4),
        (ReadAheadMode::Predict, 4),
    ] {
        let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
        let entry = source.raw_experts().expect("raw").entry_bytes as u64;
        check_counters(&dir, source, q4_with(mode, threads), entry);
    }
}

/// Read-ahead moves bytes earlier and never changes which experts run, so
/// the logits of every step are bit for bit those of the serial reads.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn logits_with_read_ahead_equal_the_serial_reads() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let cfg = config(&dir);
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let run = |options: Qwen4Options| -> Vec<Vec<f32>> {
        let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
        let mut model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
        let mut token = 1u32;
        let mut all = Vec::new();
        for _ in 0..24 {
            let logits = model.step(&ctx, &engine, token).expect("step");
            token = argmax(&logits);
            all.push(logits);
        }
        all
    };
    let serial = run(q4_with(ReadAheadMode::Off, 4));
    for (mode, threads) in [
        (ReadAheadMode::Layer, 1),
        (ReadAheadMode::Layer, 4),
        (ReadAheadMode::Predict, 4),
    ] {
        let got = run(q4_with(mode, threads));
        for (i, (a, b)) in serial.iter().zip(&got).enumerate() {
            let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{mode:?} x{threads}: logits of step {i} differ");
        }
    }
}

/// Skipping drops experts before anything is read: every mode reads exactly
/// the experts that missed, runs the same kept experts (so the logits are
/// bit for bit those of the serial reads), and the experts per token fall
/// below `top_k`. With a threshold of 0 every token uses `top_k` experts.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn skipped_experts_are_not_read_and_every_mode_runs_the_same_ones() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let cfg = config(&dir);
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let steps = 24usize;
    let run = |options: Qwen4Options| -> (Vec<Vec<f32>>, f64, u64, u64) {
        let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
        let entry = source.raw_experts().expect("raw").entry_bytes as u64;
        let mem = Mem::default();
        let trace = start_trace(&cfg, Box::new(mem.clone()), false);
        let mut model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
        model.set_trace(Some(trace.clone()));
        let mut token = 1u32;
        let mut all = Vec::new();
        for _ in 0..steps {
            let logits = model.step(&ctx, &engine, token).expect("step");
            token = argmax(&logits);
            all.push(logits);
        }
        let stats = model.expert_stats();
        let summary = trace.finish().expect("finish");
        assert_eq!(summary.totals.ssd_bytes, stats.misses * entry);
        assert_eq!(summary.totals.ssd_reads, stats.misses);
        (
            all,
            stats.experts_per_token().expect("tokens ran"),
            stats.hits + stats.misses,
            stats.misses,
        )
    };
    let with = |skip: f32, mode, threads| Qwen4Options {
        skip_experts: skip,
        ..q4_with(mode, threads)
    };
    let (_, full, picks_full, misses_full) = run(with(0.0, ReadAheadMode::Layer, 4));
    assert!((full - cfg.top_k as f64).abs() < 1e-12, "{full}");
    assert_eq!(picks_full, (steps * cfg.layers * cfg.top_k) as u64);
    let (serial, per_token, picks, misses) = run(with(0.9, ReadAheadMode::Off, 4));
    eprintln!(
        "beta 0.9: {per_token:.3} experts per token of {}, {picks} picks of {picks_full}, {misses} misses of {misses_full}",
        cfg.top_k
    );
    assert!(per_token < cfg.top_k as f64 && per_token >= 1.0);
    assert!(misses < misses_full);
    for (mode, threads) in [(ReadAheadMode::Layer, 4), (ReadAheadMode::Predict, 4)] {
        let (got, same_per_token, same_picks, _) = run(with(0.9, mode, threads));
        assert_eq!(
            (same_per_token.to_bits(), same_picks),
            (per_token.to_bits(), picks)
        );
        for (i, (a, b)) in serial.iter().zip(&got).enumerate() {
            let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{mode:?} x{threads}: logits of step {i} differ");
        }
    }
}

/// A lower bound of the median of 30 paired differences, which must be sorted:
/// the 10th smallest is above the true median in 2.1 percent of the runs.
/// The rounds of a shared machine differ by several percent, so the sample
/// median alone goes over a small limit by chance.
fn median_at_least(sorted: &[f64]) -> f64 {
    assert_eq!(sorted.len(), 30, "the rank is worked out for 30 rounds");
    sorted[9]
}

#[test]
fn a_cost_above_the_limit_is_told_from_the_noise_of_the_rounds() {
    // Rounds spread evenly from -3 to 3 percent around the cost.
    let rounds = |cost: f64| -> Vec<f64> {
        (0..30)
            .map(|i| cost - 3.0 + 6.0 * f64::from(i) / 29.0)
            .collect()
    };
    assert!(median_at_least(&rounds(0.0)) < 1.0);
    assert!(median_at_least(&rounds(1.14)) < 1.0);
    assert!(median_at_least(&rounds(3.0)) > 1.0);
}

/// The cost of the always-on trace: 20 tokens with the trace off and on,
/// alternating, 30 rounds. It fails when the median of the paired differences
/// is shown to be over 1 percent, or when the pushes alone cost that much.
#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn always_on_trace_costs_under_one_percent_of_the_token_time() {
    let (Some(dir), Some(pack)) = (
        fixture("FERROTENSOR_QWEN4_TINY_FIXTURE"),
        fixture("FERROTENSOR_QWEN4_TINY_PACK"),
    ) else {
        return;
    };
    let cfg = config(&dir);
    let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mut model = Qwen4Model::build(&ctx, cfg.clone(), source, slots3(true)).expect("build");
    let trace = start_trace(&cfg, Box::new(std::io::sink()), true);
    let steps = 20usize;
    let round = |model: &mut Qwen4Model, on: bool| -> f64 {
        model.set_trace(on.then(|| trace.clone()));
        model.reset(&ctx);
        let mut token = 1u32;
        let start = Instant::now();
        for _ in 0..steps {
            token = argmax(&model.step(&ctx, &engine, token).expect("step"));
        }
        start.elapsed().as_secs_f64() * 1e3 / steps as f64
    };
    round(&mut model, false);
    round(&mut model, true);
    let (mut off, mut diff) = (Vec::new(), Vec::new());
    for r in 0..30 {
        // Alternate which comes first so that drift cancels.
        let (a, b) = if r % 2 == 0 {
            let a = round(&mut model, false);
            (a, round(&mut model, true))
        } else {
            let b = round(&mut model, true);
            (round(&mut model, false), b)
        };
        off.push(a);
        diff.push((b - a) / a * 100.0);
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let off_ms = median(&mut off);
    let overhead = median(&mut diff);
    let at_least = median_at_least(&diff);
    let (lo, hi) = (diff[0], diff[diff.len() - 1]);

    // The pushes alone, into a ring big enough that nothing drops.
    let push_trace = Arc::new(
        Trace::start(
            TraceConfig {
                header_json: "{}".to_string(),
                layout: Layout::new(cfg.layers, cfg.top_k, cfg.experts),
                ring_records: 1 << 18,
                sample_every: Duration::from_secs(3600),
            },
            Box::new(std::io::sink()),
            Box::new(|| None),
        )
        .expect("trace"),
    );
    let ids = vec![3u16; cfg.layers * cfg.top_k];
    let event = TokenEvent {
        hits: 10,
        misses: 2,
        ssd_reads: 2,
        ssd_bytes: 9216,
        wall_ns: 1_000_000,
        experts: &ids,
        ..TokenEvent::default()
    };
    let n = 100_000u32;
    let start = Instant::now();
    for _ in 0..n {
        push_trace.token(&event);
    }
    let push_us = start.elapsed().as_secs_f64() * 1e6 / f64::from(n);
    let pushed = push_trace.finish().expect("finish");
    assert_eq!(pushed.totals.dropped, 0);
    eprintln!(
        "token time off {off_ms:.3} ms; paired difference of the trace on: median {overhead:.2}%, at least {at_least:.2}% (range of rounds {lo:.2}% to {hi:.2}%); one push {push_us:.3} us = {:.5}% of a token",
        push_us / 1e3 / off_ms * 100.0,
    );
    assert!(push_us / 1e3 < 0.01 * off_ms, "the push alone is over 1%");
    assert!(
        at_least < 1.0,
        "the trace costs at least {at_least:.2}% of a token"
    );
}
