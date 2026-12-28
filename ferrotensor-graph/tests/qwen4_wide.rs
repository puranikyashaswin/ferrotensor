//! A pass of several rows and its undo: the last accepted token and drafts
//! run together, and the rows that were wrong leave no trace. Every missing
//! expert is read and added before the next layer, so a pass and the steps it
//! stands for run the same experts. The reference is the one-row decode, with
//! exact routing or with the same late experts.
//!
//! Needs a GPU, `FERROTENSOR_QWEN4_TINY_FIXTURE` and
//! `FERROTENSOR_QWEN4_TINY_PACK`. Run with `--ignored`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{
    PackSource, Qwen4Model, Qwen4Options, ReadAheadMode, ResidentOptions, WIDE_ROWS,
};
use ferrotensor_loader::q4pack::Q4Pack;
use ferrotensor_loader::qwen4_config::Qwen4Config;
use ferrotensor_loader::Tokenizer;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

struct Rig {
    ctx: WgpuContext,
    engine: ComputeEngine,
    model: Qwen4Model,
    vocab: u32,
    layers: usize,
}

/// Every row runs all experts it wanted, whatever the slots hold: with this
/// many reads a layer no row of a pass goes without.
fn all_experts(cfg: &Qwen4Config) -> ResidentOptions {
    ResidentOptions {
        late: cfg.top_k * WIDE_ROWS,
        late_floor: 0.0,
        late_delay: 0,
        ..ResidentOptions::default()
    }
}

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
    // A budget of four groups: the indexer keeps state from the first token
    // and selects from the twentieth on.
    cfg.indexer.budget = 4 * cfg.indexer.group;
    Some((cfg, PathBuf::from(pack)))
}

impl Rig {
    fn new(cfg: &Qwen4Config, pack: &Path, options: Qwen4Options) -> Self {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        let source = Arc::new(PackSource::open(pack).expect("pack"));
        let model = Qwen4Model::build(&ctx, cfg.clone(), source, options).expect("build");
        Self {
            ctx,
            engine,
            model,
            vocab: cfg.vocab as u32,
            layers: cfg.layers,
        }
    }

    /// The tiny model after a prompt of `prompt` tokens on 3 slots a layer,
    /// with the logits after the prompt. It routes with
    /// [`all_experts`], or exactly without `resident`.
    fn tiny(prompt: usize, resident: bool) -> Option<(Self, Vec<f32>)> {
        let (cfg, pack) = tiny()?;
        let options = Qwen4Options {
            f16_weights: false,
            positions: 256,
            expert_slots: 3,
            read_ahead: ReadAheadMode::Predict,
            read_threads: 2,
            resident: resident.then(|| all_experts(&cfg)),
            ..Qwen4Options::default()
        };
        let mut rig = Self::new(&cfg, &pack, options);
        let ids: Vec<u32> = (0..prompt as u32)
            .map(|i| (i * 37 + 5) % rig.vocab)
            .collect();
        let logits = rig
            .model
            .prefill(&rig.ctx, &rig.engine, &ids)
            .expect("prompt");
        if resident {
            rig.model.start_resident_routing(&rig.ctx).expect("mode");
        }
        Some((rig, logits))
    }

    fn step(&mut self, token: u32) -> Vec<f32> {
        self.model
            .step(&self.ctx, &self.engine, token)
            .expect("step")
    }

    fn wide(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let before = self.ctx.gpu_counters();
        let logits = self
            .model
            .wide_step(&self.ctx, &self.engine, tokens)
            .expect("pass");
        // What each layer wanted, and the logits.
        let readbacks = self.ctx.gpu_counters().since(&before).readbacks;
        assert_eq!(readbacks as usize, self.layers + 1);
        assert_eq!(logits.len(), tokens.len());
        logits
    }

    fn keep(&mut self, n: usize) {
        let before = self.ctx.gpu_counters();
        self.model
            .keep_rows(&self.ctx, &self.engine, n)
            .expect("keep");
        assert_eq!(self.ctx.gpu_counters().since(&before).readbacks, 0);
    }

    /// The token fed and the logits after it for `steps` greedy steps.
    fn greedy(&mut self, first: u32, steps: usize) -> Vec<(u32, Vec<f32>)> {
        let mut token = first;
        (0..steps)
            .map(|_| {
                let fed = token;
                let logits = self.step(fed);
                token = argmax(&logits);
                (fed, logits)
            })
            .collect()
    }

    /// Decodes until `truth.len()` tokens are fed, `rows(i)` rows in the pass
    /// that begins with token `i`; a draft of token `i` is right when
    /// `right(i)`. Checks each accepted row against `truth` with `check` and
    /// returns the number of passes.
    fn drafted(
        &mut self,
        truth: &[(u32, Vec<f32>)],
        mut rows: impl FnMut(usize) -> usize,
        mut right: impl FnMut(usize) -> bool,
        mut check: impl FnMut(usize, &[f32], &[f32]),
    ) -> usize {
        let mut token = truth[0].0;
        let (mut at, mut passes) = (0, 0);
        while at < truth.len() {
            let count = rows(at).clamp(1, WIDE_ROWS.min(truth.len() - at));
            let mut tokens = vec![token];
            for (i, step) in truth.iter().enumerate().take(at + count).skip(at + 1) {
                let id = step.0;
                tokens.push(if right(i) { id } else { (id + 1) % self.vocab });
            }
            let logits = self.wide(&tokens);
            // The rule of a drafted decode: a row counts when the row before
            // it predicts its token.
            let mut kept = 1;
            while kept < count && argmax(&logits[kept - 1]) == tokens[kept] {
                kept += 1;
            }
            self.keep(kept);
            for (r, logits) in logits.iter().enumerate().take(kept) {
                assert_eq!(tokens[r], truth[at + r].0, "id {}", at + r);
                check(at + r, logits, &truth[at + r].1);
            }
            token = argmax(&logits[kept - 1]);
            at += kept;
            passes += 1;
        }
        passes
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

/// Checks a row of a pass against the step it stands for. They add the experts
/// of a layer in another order, so the last bits differ.
fn same_row(at: usize, got: &[f32], want: &[f32]) {
    assert_eq!(argmax(got), argmax(want), "the next id after token {at}");
    let top = want.iter().fold(0.0f32, |top, v| top.max(v.abs()));
    for (got, want) in got.iter().zip(want) {
        let far = (got - want).abs() / top;
        assert!(far < 1e-4, "a logit of token {at} is off by {far}");
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_pass_of_right_tokens_has_the_logits_of_the_steps() {
    let Some((mut exact, logits)) = Rig::tiny(17, false) else {
        return;
    };
    let truth = exact.greedy(argmax(&logits), 2 * WIDE_ROWS);
    for rows in 1..=WIDE_ROWS {
        let (mut wide, _) = Rig::tiny(17, true).expect("rig");
        // The second pass runs on the slots and states that the first left.
        for (pass, truth) in truth.chunks(rows).take(2).enumerate() {
            let tokens: Vec<u32> = truth.iter().map(|t| t.0).collect();
            for (r, got) in wide.wide(&tokens).iter().enumerate() {
                same_row(pass * rows + r, got, &truth[r].1);
            }
            wide.keep(rows);
        }
        assert_eq!(wide.model.position(), 17 + 2 * rows);
        assert!(wide.model.late_stats().reads > 0, "nothing was missing");
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn rows_that_are_not_kept_leave_no_trace() {
    // Prompts that end in every place of a group of the indexer, before and
    // after it begins to select.
    for prompt in [5, 6, 7, 8, 21, 22, 23, 24] {
        let Some((mut one, logits)) = Rig::tiny(prompt, true) else {
            return;
        };
        let (mut wide, _) = Rig::tiny(prompt, true).expect("rig");
        let mut token = argmax(&logits);
        for (rows, kept) in [
            (4, 1),
            (4, 2),
            (4, 3),
            (4, 4),
            (8, 1),
            (8, 2),
            (8, 6),
            (2, 1),
        ] {
            // More steps than any state looks back: 9 inputs for the n-gram
            // layer, a group for the indexer.
            let truth = one.greedy(token, kept + 11);
            let tokens: Vec<u32> = (0..rows)
                .map(|r| match r < kept {
                    true => truth[r].0,
                    false => (truth[r].0 + 3) % one.vocab,
                })
                .collect();
            let logits = wide.wide(&tokens);
            wide.keep(kept);
            for (r, logits) in logits.iter().enumerate().take(kept) {
                same_row(r, logits, &truth[r].1);
            }
            for (i, (fed, want)) in truth.iter().enumerate().skip(kept) {
                same_row(100 * prompt + i, &wide.step(*fed), want);
            }
            token = argmax(&truth[truth.len() - 1].1);
        }
        assert_eq!(wide.model.position(), one.model.position());
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_drafted_decode_is_the_decode_of_the_steps() {
    let Some((mut exact, logits)) = Rig::tiny(10, false) else {
        return;
    };
    let truth = exact.greedy(argmax(&logits), 64);
    for seed in 1..=2u64 {
        let mut state = seed;
        let mut random = move |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % n
        };
        let sizes: Vec<usize> = (0..64).map(|_| 1 + random(8) as usize).collect();
        let good: Vec<bool> = (0..64).map(|_| random(4) != 0).collect();
        let (mut wide, _) = Rig::tiny(10, true).expect("rig");
        let passes = wide.drafted(&truth, |i| sizes[i], |i| good[i], same_row);
        assert!(passes < 64 && passes > 64 / WIDE_ROWS, "{passes} passes");
        assert_eq!(wide.model.position(), exact.model.position());
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_pass_refuses_what_it_cannot_run_and_blocks_other_calls_until_it_ends() {
    let Some((mut rig, logits)) = Rig::tiny(5, true) else {
        return;
    };
    let first = argmax(&logits);
    let Rig {
        ctx, engine, model, ..
    } = &mut rig;
    assert!(model.keep_rows(ctx, engine, 1).is_err());
    assert!(model.wide_step(ctx, engine, &[]).is_err());
    assert!(model.wide_step(ctx, engine, &[0; WIDE_ROWS + 1]).is_err());
    assert!(model.wide_step(ctx, engine, &[first, u32::MAX]).is_err());
    model.wide_step(ctx, engine, &[first, 1]).expect("pass");
    assert!(model.wide_step(ctx, engine, &[first]).is_err());
    assert!(model.step(ctx, engine, first).is_err());
    assert!(model.prefill_chunked(ctx, engine, &[1, 2], 2).is_err());
    assert!(model.save_state(ctx, &mut Vec::new()).is_err());
    assert!(model.keep_rows(ctx, engine, 3).is_err());
    model.keep_rows(ctx, engine, 1).expect("keep");
    assert_eq!(model.position(), 6);
    model.stop_resident_routing();
    assert!(model.wide_step(ctx, engine, &[first]).is_err());
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN4_TINY_FIXTURE and FERROTENSOR_QWEN4_TINY_PACK"]
fn a_pass_taken_back_whole_never_happened() {
    for rows in [1, 3, 8] {
        let Some((mut one, logits)) = Rig::tiny(22, true) else {
            return;
        };
        let (mut wide, _) = Rig::tiny(22, true).expect("rig");
        let mut token = argmax(&logits);
        for round in 0..4 {
            wide.wide(&vec![(token + 1) % one.vocab; rows]);
            wide.keep(0);
            assert_eq!(wide.model.position(), one.model.position());
            for (i, (fed, want)) in one.greedy(token, 11).into_iter().enumerate() {
                let got = wide.step(fed);
                same_row(100 * round + i, &got, &want);
                token = argmax(&got);
            }
        }
        let (wide, one) = (wide.model.expert_stats(), one.model.expert_stats());
        // Its rows count for nothing, but the experts it read may keep the
        // slots they got, so later steps can find more or fewer in place.
        assert_eq!(wide.hits + wide.misses, one.hits + one.misses);
    }
}

/// The real model on 24 slots a layer: `FERROTENSOR_QWEN4_PACK` names its 4-bit
/// pack and `FERROTENSOR_QWEN4_PROMPT` the prompt, special tokens included.
/// `FERROTENSOR_QWEN4_DRAFTS` is `right`, `wrong` or `half`, one per process,
/// and `FERROTENSOR_QWEN4_ROWS` the rows of a pass (4 when unset).
#[test]
#[ignore = "needs a GPU, 4 GB of memory and FERROTENSOR_QWEN4_{PACK,PROMPT}"]
fn on_the_real_pack_a_drafted_decode_has_the_ids_of_the_steps() {
    let var = |name: &str| std::env::var(format!("FERROTENSOR_QWEN4_{name}")).ok();
    let (Some(pack), Some(prompt)) = (var("PACK"), var("PROMPT")) else {
        eprintln!("skipping: set FERROTENSOR_QWEN4_PACK and _PROMPT");
        return;
    };
    let drafts = var("DRAFTS").unwrap_or_else(|| "right".to_string());
    let rows: usize = var("ROWS").map_or(4, |v| v.parse().expect("rows"));
    let pack = PathBuf::from(pack);
    let file = Q4Pack::open(&pack).expect("pack");
    let text = |name: &str| {
        let beside = PathBuf::from(format!("{}.tokenizer", pack.display())).join(name);
        file.blob(name).expect(name).map_or_else(
            || std::fs::read_to_string(beside).ok(),
            |b| Some(String::from_utf8(b.to_vec()).expect(name)),
        )
    };
    let cfg = Qwen4Config::from_json(&text("config.json").expect("config.json")).expect("config");
    let json = text("tokenizer.json").expect("tokenizer.json");
    let tokenizer = Tokenizer::from_json_text(&pack, &json, None).expect("tokenizer");
    let prompt = tokenizer.encode(&prompt).expect("prompt");
    drop(file);
    // The memory settings of the chat.
    let options = Qwen4Options {
        f16_weights: true,
        positions: 256,
        expert_slots: 24,
        read_ahead: ReadAheadMode::Predict,
        read_threads: 2,
        q4_hyper: true,
        resident: Some(all_experts(&cfg)),
        ..Qwen4Options::default()
    };
    let mut rig = Rig::new(&cfg, &pack, options);
    let logits = rig
        .model
        .prefill(&rig.ctx, &rig.engine, &prompt)
        .expect("prompt");
    rig.model.start_resident_routing(&rig.ctx).expect("mode");
    let mut state = Vec::new();
    rig.model.save_state(&rig.ctx, &mut state).expect("save");
    let started = Instant::now();
    let truth = rig.greedy(argmax(&logits), 64);
    let steps = started.elapsed().as_secs_f64() * 1e3 / 64.0;
    rig.model
        .load_state(&rig.ctx, &mut state.as_slice())
        .expect("load");
    let right = |i: usize| match drafts.as_str() {
        "right" => true,
        "wrong" => false,
        "half" => i.is_multiple_of(2),
        other => panic!("drafts {other}"),
    };
    let mut worst = 0.0_f32;
    let mut margin = f32::INFINITY;
    let started = Instant::now();
    let passes = rig.drafted(
        &truth,
        |_| rows,
        right,
        |_, got, want| {
            for (a, b) in got.iter().zip(want) {
                worst = worst.max((a - b).abs());
            }
            let best = argmax(want) as usize;
            let next = want
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != best)
                .fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
            margin = margin.min(want[best] - next);
        },
    );
    let pass = started.elapsed().as_secs_f64() * 1e3 / passes as f64;
    let ids: Vec<u32> = truth.iter().map(|t| t.0).collect();
    eprintln!(
        "{drafts}, {rows} rows: 64 ids equal in {passes} passes of {pass:.1} ms, a step {steps:.1} ms; \
         logits within {worst:e}, smallest lead of a best id {margin:e}: {:?}",
        tokenizer.decode(&ids).expect("text")
    );
}
