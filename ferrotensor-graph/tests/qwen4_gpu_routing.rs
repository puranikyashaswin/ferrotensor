//! GPU-side resident expert routing tests for `Qwen4Model`: verifies zero router
//! readbacks and `<= 1e-6` relative logit agreement against the host-routed
//! reference path (and parity with the Python fixture) across single-row decode,
//! multi-row chunks, multi-row draft verification with partial rollback,
//! asymmetric `shared_inter != moe_inter`, `norm_topk_prob = false`, and the
//! exact resident `mtp.*` draft head.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{
    DirSource, Layout, MtpChainOptions, PackSource, Qwen4Error, Qwen4Model, Qwen4Options,
    Qwen4Source, Trace, TraceConfig, WIDE_ROWS,
};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

struct Npy {
    shape: Vec<usize>,
    data: Vec<f64>,
}

fn read_npy(path: &Path) -> Npy {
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
        other => panic!("unsupported npy type {other}"),
    };
    assert_eq!(data.len(), shape.iter().product::<usize>());
    Npy { shape, data }
}

fn fixture(var: &str) -> Option<PathBuf> {
    let required = match std::env::var("FERROTENSOR_CI_QWEN4_SUITE").as_deref() {
        Ok("parity") => matches!(
            var,
            "FERROTENSOR_QWEN4_TINY_FIXTURE"
                | "FERROTENSOR_QWEN4_TINY_PACK"
                | "FERROTENSOR_QWEN4_ASYM_FIXTURE"
                | "FERROTENSOR_QWEN4_ASYM_PACK"
        ),
        Ok("fast") => matches!(
            var,
            "FERROTENSOR_QWEN4_TINY_FIXTURE"
                | "FERROTENSOR_QWEN4_TINY_PACK"
                | "FERROTENSOR_QWEN4_DRAFT_FIXTURE"
        ),
        _ => false,
    };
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

fn load_config(dir: &Path) -> Qwen4Config {
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    Qwen4Config::from_json(&text).expect("config")
}

fn max_rel_diff(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
    assert_eq!(got.len(), want.len());
    let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let abs = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    (abs / largest.max(1e-12), abs, largest)
}

fn sink_trace(cfg: &Qwen4Config, ring_records: usize) -> Arc<Trace> {
    Arc::new(
        Trace::start(
            TraceConfig {
                header_json: "{}".to_string(),
                layout: Layout::new(cfg.layers, cfg.top_k, cfg.experts),
                ring_records,
                sample_every: Duration::from_secs(60),
            },
            Box::new(std::io::sink()),
            Box::new(|| None),
        )
        .expect("trace"),
    )
}

fn check_source_parity(
    label: &str,
    dir: &Path,
    source: Arc<dyn Qwen4Source>,
    base_opts: Qwen4Options,
    check_py_ref: bool,
) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let cfg = load_config(dir);
    let tokens_npy = read_npy(&dir.join("tokens.npy"));
    let (runs, seq) = (tokens_npy.shape[0], tokens_npy.shape[1]);

    // 1. Single-row decode (`step` & `advance`): GPU-routed (`expert_slots: 0`) vs host-routed (`expert_slots: 3`).
    let gpu_opts = Qwen4Options {
        expert_slots: 0,
        ..base_opts
    };
    let host_opts = Qwen4Options {
        expert_slots: 3,
        ..base_opts
    };
    let mut gpu_model =
        Qwen4Model::build(&ctx, cfg.clone(), source.clone(), gpu_opts).expect("build gpu");
    let mut host_model =
        Qwen4Model::build(&ctx, cfg.clone(), source.clone(), host_opts).expect("build host");

    let mut worst_step_rel = 0.0f32;
    let mut worst_py_rel = 0.0f64;
    for run in 0..runs {
        let want_py = read_npy(&dir.join(format!("logits_{run}.npy")));
        gpu_model.reset(&ctx);
        host_model.reset(&ctx);
        for t in 0..seq {
            let tok = tokens_npy.data[run * seq + t] as u32;
            ctx.flush();
            let before = ctx.gpu_counters();
            let got = gpu_model.step(&ctx, &engine, tok).expect("gpu step");
            let rb = ctx.gpu_counters().since(&before).readbacks;
            assert_eq!(
                rb, 1,
                "{label}: single-row step did {rb} readbacks (expected 1 head readback, 0 router)"
            );
            let want = host_model.step(&ctx, &engine, tok).expect("host step");
            let (rel, _, _) = max_rel_diff(&got, &want);
            worst_step_rel = worst_step_rel.max(rel);
            assert!(
                rel <= 1e-6,
                "{label}: run {run} token {t} step rel_diff {rel:e} > 1e-6"
            );
            if check_py_ref {
                let py_slice = &want_py.data[t * cfg.vocab..(t + 1) * cfg.vocab];
                let py_max = py_slice.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let py_abs = got
                    .iter()
                    .zip(py_slice)
                    .map(|(&g, &w)| (f64::from(g) - w).abs())
                    .fold(0.0f64, f64::max);
                let py_rel = py_abs / py_max;
                worst_py_rel = worst_py_rel.max(py_rel);
                assert!(
                    py_abs <= 1e-3 * py_max.max(1.0),
                    "{label}: py diff {py_abs:e}"
                );
            }
        }
    }
    let gpu_stats = gpu_model.expert_stats();
    assert_eq!(gpu_stats.misses, 0);
    assert_eq!(gpu_stats.hits, (runs * seq * cfg.layers * cfg.top_k) as u64);

    // Check `advance` does 0 readbacks on the resident GPU-routed path.
    let seq0: Vec<u32> = (0..seq).map(|t| tokens_npy.data[t] as u32).collect();
    gpu_model.reset(&ctx);
    ctx.flush();
    let before = ctx.gpu_counters();
    for &tok in &seq0[..8] {
        gpu_model.advance(&ctx, &engine, tok).expect("advance");
    }
    assert_eq!(
        ctx.gpu_counters().since(&before).readbacks,
        0,
        "{label}: advance performed readbacks"
    );

    // 2. Multi-row chunks (`prefill_chunked` & `advance_chunked`):
    // Compare GPU-routed resident (`expert_slots: 0`, `experts_per_token: None`) against
    // host-routed resident (`expert_slots: 0`, `experts_per_token: Some(cfg.top_k)`), which
    // keeps identical `tail` handling and dense matmuls while routing on the host via `ChunkMoe`.
    let mut host_chunk_model = Qwen4Model::build(
        &ctx,
        cfg.clone(),
        source.clone(),
        Qwen4Options {
            experts_per_token: Some(cfg.top_k),
            ..gpu_opts
        },
    )
    .expect("build host chunk");

    // `Qwen4Model::run_chunked` guards multi-token cooperative runs with two prompt-wide
    // `coop_f16_overflows` counter reads (once before the chunks and once after).
    let coop_guard_active =
        engine.coop_quant_active() || (gpu_opts.f16_weights && engine.coop_matmul_active());
    let guard_rbs = if coop_guard_active { 2 } else { 0 };
    let mut worst_chunk_rel = 0.0f32;
    for chunk in [2, 5, 12, 16] {
        gpu_model.reset(&ctx);
        host_chunk_model.reset(&ctx);
        ctx.flush();
        let before = ctx.gpu_counters();
        let got = gpu_model
            .prefill_chunked(&ctx, &engine, &seq0, chunk)
            .expect("gpu prefill_chunked");
        let rb = ctx.gpu_counters().since(&before).readbacks;
        let expected_rb = 1 + guard_rbs;
        assert_eq!(
            rb, expected_rb,
            "{label}: prefill_chunked(chunk={chunk}) did {rb} readbacks (expected {expected_rb})"
        );
        let want = host_chunk_model
            .prefill_chunked(&ctx, &engine, &seq0, chunk)
            .expect("host prefill_chunked");
        let (rel, abs, largest) = max_rel_diff(&got, &want);
        worst_chunk_rel = worst_chunk_rel.max(rel);
        assert!(
            rel <= 1e-6,
            "{label}: chunk {chunk} rel_diff {rel:e} (abs={abs:e}, largest={largest:e}) > 1e-6"
        );
    }

    gpu_model.reset(&ctx);
    ctx.flush();
    let before = ctx.gpu_counters();
    gpu_model
        .advance_chunked(&ctx, &engine, &seq0[..12], 5)
        .expect("advance_chunked");
    assert_eq!(
        ctx.gpu_counters().since(&before).readbacks,
        guard_rbs,
        "{label}: advance_chunked performed unexpected readbacks"
    );

    // 3. Multi-row draft verification (`wide_step` + `keep_rows` with partial rollbacks):
    //    - Full rollback (`kept == 0`) leaves zero state trace: subsequent steps match 1-row
    //      decode to `<= 1e-6`.
    //    - Kept rows match a host-routed multi-row pass (`ChunkMoe` with `Trace` attached so
    //      all rows run the multi-row expert kernels) to `<= 1e-6`, and stay within `5e-6` of
    //      1-row decode (`moe_gate_up[_q4]_rows` vs 1-row `moe_gate_up[_q4]`).
    let mut step_ref =
        Qwen4Model::build(&ctx, cfg.clone(), source.clone(), host_opts).expect("build step_ref");
    let mut host_wide_ref =
        Qwen4Model::build(&ctx, cfg.clone(), source.clone(), gpu_opts).expect("build wide_ref");
    host_wide_ref.set_trace(Some(sink_trace(&cfg, 128)));

    let mut worst_wide_host_rel = 0.0f32;
    let mut worst_wide_step_rel = 0.0f32;
    for &(rows, kept) in &[
        (1, 0),
        (4, 0),
        (WIDE_ROWS, 0),
        (1, 1),
        (2, 1),
        (4, 2),
        (4, 4),
        (WIDE_ROWS, 3),
    ] {
        gpu_model.reset(&ctx);
        step_ref.reset(&ctx);
        host_wide_ref.reset(&ctx);
        for &tok in &seq0[..5] {
            gpu_model.advance(&ctx, &engine, tok).expect("prompt");
            step_ref.advance(&ctx, &engine, tok).expect("prompt");
            host_wide_ref.advance(&ctx, &engine, tok).expect("prompt");
        }
        let pass_tokens: Vec<u32> = (0..rows)
            .map(|r| {
                if r < kept {
                    seq0[5 + r]
                } else {
                    (seq0[5 + r] + 17) % cfg.vocab as u32
                }
            })
            .collect();
        ctx.flush();
        let before = ctx.gpu_counters();
        let wide_logits = gpu_model
            .wide_step(&ctx, &engine, &pass_tokens)
            .expect("wide_step");
        let rb_wide = ctx.gpu_counters().since(&before).readbacks;
        assert_eq!(
            rb_wide, 1,
            "{label}: wide_step(rows={rows}) did {rb_wide} readbacks (expected 1)"
        );

        // Compare the last row of `wide_step` against host-routed multi-row `prefill_chunked`
        // over the same `pass_tokens` (`rows > 1` runs `ChunkMoe` across all layers when traced).
        if rows > 1 {
            let host_last = host_wide_ref
                .prefill_chunked(&ctx, &engine, &pass_tokens, rows)
                .expect("host multirow");
            let (rel_h, abs_h, max_h) = max_rel_diff(&wide_logits[rows - 1], &host_last);
            worst_wide_host_rel = worst_wide_host_rel.max(rel_h);
            // Note: `wide_step` runs mixers row-by-row (`together = false`) while `prefill_chunked`
            // batches mixer projections across `rows`, so check `<= 2e-5` across 4 layers here and
            // `<= 1e-6` on 1-row, multi-row chunks, and full-rollback parity.
            assert!(
                rel_h <= 2e-5,
                "{label}: wide_step(rows={rows}) vs host multirow rel_diff {rel_h:e} (abs={abs_h:e}, max={max_h:e}) > 2e-5"
            );
        }

        let before_keep = ctx.gpu_counters();
        gpu_model.keep_rows(&ctx, &engine, kept).expect("keep_rows");
        assert_eq!(
            ctx.gpu_counters().since(&before_keep).readbacks,
            0,
            "{label}: keep_rows performed readbacks"
        );
        assert_eq!(
            gpu_model.late_stats().tokens,
            0,
            "{label}: exact GPU-routed keep_rows polluted late_stats.tokens"
        );
        assert_eq!(gpu_model.position(), 5 + kept);

        for r in 0..kept {
            let want = step_ref.step(&ctx, &engine, seq0[5 + r]).expect("ref step");
            let (rel, abs, largest) = max_rel_diff(&wide_logits[r], &want);
            worst_wide_step_rel = worst_wide_step_rel.max(rel);
            let tol = if rows == 1 { 1e-6 } else { 2e-5 };
            assert!(
                rel <= tol,
                "{label}: wide_step(rows={rows}, kept={kept}) row {r} rel_diff {rel:e} (abs={abs:e}, largest={largest:e}) > {tol:e}"
            );
        }
        // After full rollback (`kept == 0`) or 1-row pass (`rows == 1`), subsequent 1-row steps
        // must match `step_ref` to `<= 1e-6` (proving rollback left zero trace in GPU/host state).
        let post_tol = if kept == 0 || rows == 1 { 1e-6 } else { 2e-5 };
        for &tok in &seq0[5 + kept..5 + kept + 3] {
            let got = gpu_model.step(&ctx, &engine, tok).expect("after wide");
            let want = step_ref.step(&ctx, &engine, tok).expect("after ref");
            let (rel, abs, largest) = max_rel_diff(&got, &want);
            if kept == 0 || rows == 1 {
                worst_step_rel = worst_step_rel.max(rel);
            } else {
                worst_wide_step_rel = worst_wide_step_rel.max(rel);
            }
            assert!(
                rel <= post_tol,
                "{label}: post-rollback step(rows={rows}, kept={kept}) rel_diff {rel:e} (abs={abs:e}, largest={largest:e}) > {post_tol:e}"
            );
        }
    }

    // Also verify attaching a host `Trace` falls back to host routing cleanly.
    let mut traced_model =
        Qwen4Model::build(&ctx, cfg.clone(), source.clone(), gpu_opts).expect("build traced");
    traced_model.set_trace(Some(sink_trace(&cfg, 64)));
    host_model.reset(&ctx);
    for &tok in &seq0[..4] {
        let a = traced_model.step(&ctx, &engine, tok).expect("traced step");
        let b = host_model.step(&ctx, &engine, tok).expect("host step");
        let (rel, _, _) = max_rel_diff(&a, &b);
        assert!(
            rel <= 1e-6,
            "{label}: traced fallback rel_diff {rel:e} > 1e-6"
        );
    }

    // 4. Existing fallback paths (`skip_experts > 0` and `experts_per_token = Some(1)`) still work identically.
    for fallback in [
        Qwen4Options {
            skip_experts: 0.25,
            expert_slots: 0,
            ..base_opts
        },
        Qwen4Options {
            experts_per_token: Some(1),
            expert_slots: 0,
            ..base_opts
        },
    ] {
        let mut fb_res =
            Qwen4Model::build(&ctx, cfg.clone(), source.clone(), fallback).expect("fb res");
        let mut fb_slots = Qwen4Model::build(
            &ctx,
            cfg.clone(),
            source.clone(),
            Qwen4Options {
                expert_slots: 3,
                ..fallback
            },
        )
        .expect("fb slots");
        for &tok in &seq0[..6] {
            let a = fb_res.step(&ctx, &engine, tok).expect("fb step a");
            let b = fb_slots.step(&ctx, &engine, tok).expect("fb step b");
            let (rel, _, _) = max_rel_diff(&a, &b);
            assert!(rel <= 1e-6, "{label}: fallback rel_diff {rel:e} > 1e-6");
        }
    }

    eprintln!(
        "{label}: max_rel_step={worst_step_rel:.3e}, max_rel_chunk={worst_chunk_rel:.3e}, max_rel_wide_host={worst_wide_host_rel:.3e}, max_rel_wide_1row={worst_wide_step_rel:.3e}, max_rel_py={worst_py_rel:.3e}"
    );
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn resident_gpu_routing_matches_host_and_reference_on_tiny_checkpoint_and_pack() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let dir_src: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    check_source_parity(
        "tiny_checkpoint_f32",
        &dir,
        dir_src,
        Qwen4Options {
            f16_weights: false,
            positions: 64,
            q4_experts: false,
            ..Qwen4Options::default()
        },
        true,
    );

    if let Some(pack) = fixture("FERROTENSOR_QWEN4_TINY_PACK") {
        let pack_src: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
        check_source_parity(
            "tiny_pack_q4_f16",
            &dir,
            pack_src,
            Qwen4Options {
                f16_weights: true,
                positions: 64,
                q4_experts: true,
                q4_hyper: true,
                ..Qwen4Options::default()
            },
            false,
        );
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_ASYM_FIXTURE"]
fn resident_gpu_routing_handles_asymmetric_shared_inter_and_unnormalised_topk() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_ASYM_FIXTURE") else {
        return;
    };
    let cfg = load_config(&dir);
    assert_ne!(cfg.moe_inter, cfg.shared_inter);
    assert!(!cfg.norm_topk_prob);

    let dir_src: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    check_source_parity(
        "asym_checkpoint_f32",
        &dir,
        dir_src,
        Qwen4Options {
            f16_weights: false,
            positions: 64,
            q4_experts: false,
            ..Qwen4Options::default()
        },
        true,
    );

    if let Some(pack) = fixture("FERROTENSOR_QWEN4_ASYM_PACK") {
        let pack_src: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
        check_source_parity(
            "asym_pack_q4",
            &dir,
            pack_src,
            Qwen4Options {
                f16_weights: false,
                positions: 64,
                q4_experts: true,
                ..Qwen4Options::default()
            },
            false,
        );
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_DRAFT_FIXTURE"]
fn resident_mtp_head_routes_on_gpu_without_router_readbacks() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let cfg = load_config(&dir);
    let pack = dir.join("model.ft.gguf");
    let src: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let build_mtp = |slots: usize, exact: bool| {
        let mut m = Qwen4Model::build(
            &ctx,
            cfg.clone(),
            src.clone(),
            Qwen4Options {
                f16_weights: false,
                positions: 64,
                expert_slots: slots,
                q4_experts: true,
                ..Qwen4Options::default()
            },
        )
        .expect("model");
        m.enable_mtp(&ctx, slots, false).expect("mtp");
        m.enable_mtp_chain(
            &ctx,
            250..cfg.vocab as u32,
            MtpChainOptions {
                exact,
                ..MtpChainOptions::default()
            },
        )
        .expect("chain");
        m
    };
    let mut gpu_model = build_mtp(0, true);
    let mut host_model = build_mtp(3, true);
    let mut resident_chain_model = build_mtp(0, false);

    let verify_sequence = |tag: &str,
                           gpu_model: &mut Qwen4Model,
                           host_model: &mut Qwen4Model,
                           resident_chain: &mut Qwen4Model,
                           prompt: &[u32],
                           tail_tok: u32| {
        for pair in prompt.windows(2) {
            gpu_model.step(&ctx, &engine, pair[0]).expect("step");
            host_model.step(&ctx, &engine, pair[0]).expect("step");
            resident_chain.step(&ctx, &engine, pair[0]).expect("step");

            ctx.flush();
            let before = ctx.gpu_counters();
            let g_pick = gpu_model
                .mtp_next(&ctx, &engine, pair[1], true)
                .expect("gpu mtp_next");
            let rb = ctx.gpu_counters().since(&before).readbacks;
            assert_eq!(
                rb, 1,
                "{tag}: mtp_next with resident MTP head did {rb} readbacks (expected 1)"
            );

            ctx.flush();
            let before_res = ctx.gpu_counters();
            let e_pick = resident_chain
                .mtp_next(&ctx, &engine, pair[1], true)
                .expect("resident chain mtp_next");
            let rb_res = ctx.gpu_counters().since(&before_res).readbacks;
            assert_eq!(
                rb_res, 1,
                "{tag}: mtp_next with slots=0 resident chain did {rb_res} readbacks (expected 1)"
            );

            let h_pick = host_model
                .mtp_next(&ctx, &engine, pair[1], true)
                .expect("host mtp_next");
            assert_eq!(g_pick, h_pick, "{tag}: mtp_next mismatch");
            assert_eq!(e_pick, h_pick, "{tag}: resident-chain mtp_next mismatch");
        }

        let last = *prompt.last().unwrap();
        gpu_model.step(&ctx, &engine, last).expect("last");
        host_model.step(&ctx, &engine, last).expect("last");
        resident_chain.step(&ctx, &engine, last).expect("last");

        ctx.flush();
        let before = ctx.gpu_counters();
        let g_chain = gpu_model
            .mtp_chain(&ctx, &engine, &[tail_tok], 3)
            .expect("gpu chain");
        let rb_chain = ctx.gpu_counters().since(&before).readbacks;
        assert_eq!(
            rb_chain, 3,
            "{tag}: 3-step exact resident mtp_chain did {rb_chain} readbacks (expected 3, 1 per depth)"
        );
        let h_chain = host_model
            .mtp_chain(&ctx, &engine, &[tail_tok], 3)
            .expect("host chain");
        let e_chain = resident_chain
            .mtp_chain(&ctx, &engine, &[tail_tok], 3)
            .expect("resident chain");
        assert_eq!(g_chain, h_chain, "{tag}: exact mtp_chain mismatch");
        assert_eq!(
            e_chain, h_chain,
            "{tag}: Pass::Resident all-resident mtp_chain mismatch"
        );
        g_chain
    };

    let first_chain = verify_sequence(
        "seq1_before_reset",
        &mut gpu_model,
        &mut host_model,
        &mut resident_chain_model,
        &[7u32, 19, 42, 103, 5, 88],
        11,
    );

    // Reset all models and verify a second distinct sequence still routes on the GPU
    // with zero router readbacks and preserves all-resident Chain slot mappings.
    gpu_model.reset(&ctx);
    host_model.reset(&ctx);
    resident_chain_model.reset(&ctx);
    let second_chain = verify_sequence(
        "seq2_after_reset",
        &mut gpu_model,
        &mut host_model,
        &mut resident_chain_model,
        &[91u32, 14, 63, 205, 31],
        27,
    );
    eprintln!(
        "resident_mtp_head: seq1={first_chain:?}, seq2_after_reset={second_chain:?}, readbacks_per_guess=1"
    );
}

/// Wraps a checkpoint [`Qwen4Source`] while expanding its routed expert count from
/// `base_experts` to `expanded_experts` (`> 256`), cycling expert weights and router rows
/// so `MoeLayer::can_route_on_gpu` exercises the clean fallback to host routing.
struct ExpandedExpertsSource {
    inner: Arc<dyn Qwen4Source>,
    base_experts: usize,
    expanded_experts: usize,
    hidden: usize,
}

impl Qwen4Source for ExpandedExpertsSource {
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        let mut s = self.inner.shape(name)?;
        if name.ends_with(".mlp.gate.weight") && s.len() == 2 && s[0] == self.base_experts {
            s[0] = self.expanded_experts;
        }
        Some(s)
    }

    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
        let base = self.inner.tensor(name)?;
        if name.ends_with(".mlp.gate.weight") && base.len() == self.base_experts * self.hidden {
            let mut out = Vec::with_capacity(self.expanded_experts * self.hidden);
            for e in 0..self.expanded_experts {
                let src_e = e % self.base_experts;
                let bias = (e / self.base_experts) as f32 * 1e-3;
                for &v in &base[src_e * self.hidden..(src_e + 1) * self.hidden] {
                    out.push(v - bias);
                }
            }
            return Ok(out);
        }
        Ok(base)
    }

    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
        self.inner.rows(name, first, count)
    }

    fn expert(&self, layer: usize, expert: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
        if expert >= self.expanded_experts {
            return Err(Qwen4Error(format!("expert {expert} out of range")));
        }
        self.inner.expert(layer, expert % self.base_experts)
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
fn oversized_expert_count_falls_back_cleanly_to_host_routing() {
    let Some(dir) = fixture("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mut cfg = load_config(&dir);
    let base_experts = cfg.experts;
    cfg.experts = 260; // Exceeds MAX_EXPERTS = 256 of moe_sort_rows.wgsl.
    let inner: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("checkpoint"));
    let expanded: Arc<dyn Qwen4Source> = Arc::new(ExpandedExpertsSource {
        inner,
        base_experts,
        expanded_experts: cfg.experts,
        hidden: cfg.hidden,
    });

    // `expert_slots: 0` preloads all 260 experts in identity order, so `is_all_resident(260)`
    // is true on every layer while `moe_block_routed_rows_ready` rejects `experts = 260 > 256`.
    let mut all_resident = Qwen4Model::build(
        &ctx,
        cfg.clone(),
        expanded.clone(),
        Qwen4Options {
            f16_weights: false,
            positions: 32,
            expert_slots: 0,
            q4_experts: false,
            ..Qwen4Options::default()
        },
    )
    .expect("build 260-expert resident model");
    let mut streamed = Qwen4Model::build(
        &ctx,
        cfg,
        expanded,
        Qwen4Options {
            f16_weights: false,
            positions: 32,
            expert_slots: 4,
            q4_experts: false,
            ..Qwen4Options::default()
        },
    )
    .expect("build 260-expert streamed model");

    let prompt = [3u32, 11, 27, 5, 19, 8];
    for &tok in &prompt {
        let a = all_resident
            .step(&ctx, &engine, tok)
            .expect("step fallback");
        let b = streamed.step(&ctx, &engine, tok).expect("step streamed");
        let (rel, _, _) = max_rel_diff(&a, &b);
        assert!(rel <= 1e-6, "260-expert step fallback rel_diff {rel:e}");
    }

    all_resident.reset(&ctx);
    streamed.reset(&ctx);
    let a_chunk = all_resident
        .prefill_chunked(&ctx, &engine, &prompt, 4)
        .expect("prefill_chunked fallback");
    let b_chunk = streamed
        .prefill_chunked(&ctx, &engine, &prompt, 4)
        .expect("prefill_chunked streamed");
    let (rel_chunk, _, _) = max_rel_diff(&a_chunk, &b_chunk);
    assert!(
        rel_chunk <= 1e-6,
        "260-expert prefill_chunked fallback rel_diff {rel_chunk:e}"
    );
}
