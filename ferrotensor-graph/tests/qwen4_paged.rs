//! GPU integration tests for `Qwen4PagedModel` and its autoregressive MTP `Drafter`.
//!
//! All tests are `#[ignore]`d and read fixtures from environment variables:
//! - `FERROTENSOR_QWEN4_TINY_FIXTURE`
//! - `FERROTENSOR_QWEN4_TINY_PACK`
//! - `FERROTENSOR_QWEN4_ASYM_FIXTURE`
//! - `FERROTENSOR_QWEN4_DRAFT_FIXTURE`

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext, PAGE};
use ferrotensor_graph::paged::{CacheLimits, Conversations, Drafter, PagedModel, Part, Wanted};
use ferrotensor_graph::qwen4::{
    reject_nan_logits, DirSource, PackSource, Qwen4Model, Qwen4Options, Qwen4PagedModel,
    Qwen4PagedOptions, Qwen4Source,
};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn env_path(var: &str) -> Option<PathBuf> {
    match std::env::var(var) {
        Ok(val) if !val.trim().is_empty() => Some(PathBuf::from(val)),
        _ => {
            eprintln!("skipping: {var} is not set");
            None
        }
    }
}

fn load_config(dir: &Path) -> Qwen4Config {
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    Qwen4Config::from_json(&text).expect("config")
}

fn load_pack_config(pack: &Path) -> Qwen4Config {
    let source = PackSource::open(pack).expect("pack");
    let bytes = source
        .pack()
        .blob("config.json")
        .expect("blob")
        .expect("config.json in pack");
    let text = std::str::from_utf8(bytes).expect("utf8 config");
    Qwen4Config::from_json(text).expect("config")
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(a.0.cmp(&b.0)))
        .expect("non-empty logits")
        .0
}

fn max_rel_diff(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-12f64, |m, v| m.max(f64::from(v.abs())));
    let diff = got
        .iter()
        .zip(want)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0f64, f64::max);
    diff / scale
}

fn ref_logits(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    config: &Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    positions: usize,
    tokens: &[u32],
) -> Vec<Vec<f32>> {
    let options = Qwen4Options {
        f16_weights: false,
        positions,
        expert_slots: 0,
        q4_experts: true,
        ..Qwen4Options::default()
    };
    let mut model = Qwen4Model::build(ctx, config.clone(), source, options).expect("build ref");
    let mut out = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        out.push(model.step(ctx, engine, tok).expect("ref step"));
    }
    out
}

fn paged_logits_seq(
    engine: &ComputeEngine,
    model: &Qwen4PagedModel,
    cache: &mut Conversations,
    tokens: &[u32],
    chunk: usize,
    keep_at: Option<usize>,
) -> (Vec<Vec<f32>>, usize) {
    let begin = cache
        .begin(engine, tokens, tokens.len() + 8)
        .expect("begin");
    let reused = begin.sequence.len();
    let mut seq = begin.sequence;
    let mut out = Vec::new();
    let mut cursor = reused;
    while cursor < tokens.len() {
        let mut take = chunk.min(tokens.len() - cursor);
        if let Some(k) = keep_at {
            if cursor < k && cursor + take > k {
                take = k - cursor;
            }
        }
        let slice = &tokens[cursor..cursor + take];
        let mut parts = [Part {
            sequence: &mut seq,
            ids: slice,
            logits: Wanted::All,
        }];
        let logits = cache
            .run(model, engine, &mut parts)
            .expect("run")
            .expect("logits");
        let flat = model.read_logits(&logits).expect("read logits");
        let vocab = model.config().vocab;
        for r in 0..slice.len() {
            out.push(flat[r * vocab..(r + 1) * vocab].to_vec());
        }
        cache
            .advance_model(model, engine, &mut seq, slice)
            .expect("advance_model");
        model.clear_verification_scratch();
        cursor += take;
        if keep_at == Some(cursor) {
            cache.keep(engine, &seq);
        }
    }
    cache.keep(engine, &seq);
    cache.finish(seq);
    (out, reused)
}

fn check_single_parity(
    label: &str,
    config: &Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    tokens: &[u32],
) {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 256;
    let want = ref_logits(&ctx, &engine, config, source.clone(), positions, tokens);
    let paged = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: config.mtp_layers == 1,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load paged");
    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };

    // Cache off: fresh prefill (whole sequence) and single-token steps.
    for chunk in [tokens.len(), 5, 1] {
        let mut cache = Conversations::new(&paged, &engine, limits).expect("cache");
        let (got, reused) = paged_logits_seq(&engine, &paged, &mut cache, tokens, chunk, None);
        assert_eq!(reused, 0);
        for (t, (g, w)) in got.iter().zip(&want).enumerate() {
            let rel = max_rel_diff(g, w);
            assert!(
                rel <= 2e-5,
                "{label} chunk={chunk} cache=off pos={t}: rel_diff={rel:e}"
            );
            assert_eq!(
                argmax(g),
                argmax(w),
                "{label} chunk={chunk} cache=off pos={t}: argmax mismatch"
            );
        }
    }

    // Cache on: keep prefix halfway, then resume with same prefix + tail.
    let mut cache = Conversations::new(&paged, &engine, limits).expect("cache");
    let split = 9;
    let (_warm, reused0) = paged_logits_seq(&engine, &paged, &mut cache, &tokens[..split], 4, None);
    assert_eq!(reused0, 0);
    let (got_tail, reused1) = paged_logits_seq(&engine, &paged, &mut cache, tokens, 3, Some(split));
    assert_eq!(reused1, split);
    for (i, g) in got_tail.iter().enumerate() {
        let t = split + i;
        let rel = max_rel_diff(g, &want[t]);
        assert!(rel <= 2e-5, "{label} cache=on pos={t}: rel_diff={rel:e}");
        assert_eq!(
            argmax(g),
            argmax(&want[t]),
            "{label} cache=on pos={t}: argmax mismatch"
        );
    }
    eprintln!(
        "{label}: parity passed across {} positions (<= 2e-5, cache on/off)",
        tokens.len()
    );
}

#[test]
#[ignore = "needs GPU and fixture env vars"]
fn single_sequence_parity_vs_qwen4_model() {
    let tokens: Vec<u32> = (0..18).map(|i| (i * 13 + 7) % 256).collect();
    let Some(tiny) = env_path("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    check_single_parity(
        "tiny",
        &load_config(&tiny),
        Arc::new(DirSource::open(&tiny).expect("tiny dir")),
        &tokens,
    );
    let Some(asym) = env_path("FERROTENSOR_QWEN4_ASYM_FIXTURE") else {
        return;
    };
    check_single_parity(
        "tiny_asym",
        &load_config(&asym),
        Arc::new(DirSource::open(&asym).expect("asym dir")),
        &tokens,
    );
    let Some(pack) = env_path("FERROTENSOR_QWEN4_TINY_PACK") else {
        return;
    };
    check_single_parity(
        "tiny.ft.gguf",
        &load_pack_config(&pack),
        Arc::new(PackSource::open(&pack).expect("tiny pack")),
        &tokens,
    );
}

#[test]
#[ignore = "needs GPU and draft fixture"]
fn concurrent_four_sequences_prefix_cache_and_page_boundary() {
    let Some(draft) = env_path("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let config = load_config(&draft);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 256;
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config,
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 2,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load draft paged");
    assert!(model.has_mtp());
    let shapes = model.layer_shapes().expect("shapes");
    assert_eq!(shapes.len(), 2);
    assert!(!shapes[0].draft && shapes[1].draft);

    let limits = CacheLimits {
        bytes: 256 << 20,
        context: positions,
        chunk: 256,
        dtype: DType::FP32,
        max_states: Some(16),
    };

    // T1: exact page boundary T = PAGE (128). Keep a 128-token prefix, then branch two
    // sibling sequences from it and verify group 1 (draft) copies partial page 0 while
    // group 0 (main) shares full page 0 in place.
    let prefix: Vec<u32> = (0..PAGE).map(|i| (i * 5 + 3) as u32 % 256).collect();
    let mut prompts: Vec<Vec<u32>> = (0..4)
        .map(|s| {
            let mut p = prefix.clone();
            p.extend((0..4).map(|j| ((s * 31 + j * 11 + 19) % 256) as u32));
            p
        })
        .collect();
    prompts[3].truncate(24);
    prompts[3].extend((0..6).map(|j| (90 + j) as u32));

    // Independent baseline tokens (8 greedy decode steps per prompt).
    let decode_steps = 6;
    let mut solo_cache = Conversations::new(&model, &engine, limits).expect("solo cache");
    let mut solo_tokens = Vec::new();
    for prompt in &prompts {
        let begin = solo_cache
            .begin(&engine, prompt, prompt.len() + decode_steps + 4)
            .expect("solo begin");
        let mut seq = begin.sequence;
        let rem = &prompt[seq.len()..];
        let mut parts = [Part {
            sequence: &mut seq,
            ids: rem,
            logits: Wanted::Last,
        }];
        let mut last = argmax(
            &model
                .read_logits(
                    &solo_cache
                        .run(&model, &engine, &mut parts)
                        .expect("solo prefill")
                        .expect("logits"),
                )
                .expect("read"),
        ) as u32;
        solo_cache
            .advance_model(&model, &engine, &mut seq, rem)
            .expect("advance");
        let mut gen = vec![last];
        for _ in 1..decode_steps {
            let mut parts = [Part {
                sequence: &mut seq,
                ids: std::slice::from_ref(&last),
                logits: Wanted::Last,
            }];
            let next = argmax(
                &model
                    .read_logits(
                        &solo_cache
                            .run(&model, &engine, &mut parts)
                            .expect("solo step")
                            .expect("logits"),
                    )
                    .expect("read"),
            ) as u32;
            solo_cache
                .advance_model(&model, &engine, &mut seq, std::slice::from_ref(&last))
                .expect("advance");
            gen.push(next);
            last = next;
        }
        solo_cache.finish(seq);
        solo_tokens.push(gen);
    }

    // Concurrent batch with shared exact-boundary prefix kept at T = PAGE.
    let mut batch_cache = Conversations::new(&model, &engine, limits).expect("batch cache");
    {
        let b0 = batch_cache
            .begin(&engine, &prefix, PAGE + 16)
            .expect("prefix begin");
        let mut s0 = b0.sequence;
        let mut parts = [Part {
            sequence: &mut s0,
            ids: &prefix,
            logits: Wanted::Last,
        }];
        let _ = batch_cache
            .run(&model, &engine, &mut parts)
            .expect("prefix run");
        batch_cache
            .advance_model(&model, &engine, &mut s0, &prefix)
            .expect("prefix adv");
        batch_cache.keep(&engine, &s0);
        batch_cache.finish(s0);
    }

    let mut seqs = Vec::new();
    let mut reused = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let begin = batch_cache
            .begin(&engine, prompt, prompt.len() + decode_steps + 4)
            .expect("batch begin");
        if i < 3 {
            assert_eq!(begin.sequence.len(), PAGE, "seq {i} reuses exact page");
            assert_eq!(begin.copies.len(), 1, "seq {i} copies draft partial page");
            assert_eq!(begin.copies[0].group, 1);
        }
        reused.push(begin.sequence.len());
        seqs.push(begin.sequence);
    }
    let mut gen_lists: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let mut last_ids: Vec<Option<u32>> = vec![None; 4];

    // Step 0: mixed prefill of all 4 sequences (3 short tails + 1 longer prompt).
    {
        let rems: Vec<&[u32]> = prompts
            .iter()
            .zip(&seqs)
            .map(|(p, s)| &p[s.len()..])
            .collect();
        let mut parts: Vec<Part<'_>> = seqs
            .iter_mut()
            .zip(&rems)
            .map(|(seq, rem)| Part {
                sequence: seq,
                ids: rem,
                logits: Wanted::Last,
            })
            .collect();
        let flat = model
            .read_logits(
                &batch_cache
                    .run(&model, &engine, &mut parts)
                    .expect("batch prefill")
                    .expect("logits"),
            )
            .expect("read");
        let vocab = model.config().vocab;
        for (i, rem) in rems.iter().enumerate() {
            let id = argmax(&flat[i * vocab..(i + 1) * vocab]) as u32;
            batch_cache
                .advance_model(&model, &engine, &mut seqs[i], rem)
                .expect("adv");
            gen_lists[i].push(id);
            last_ids[i] = Some(id);
        }
    }

    // Exercise MTP draft across the 3 sequences at T = 132 (past the exact boundary)
    // to confirm draft writes do not corrupt sibling caches.
    {
        let mut blocks: Vec<_> = seqs
            .iter_mut()
            .take(3)
            .zip(&last_ids)
            .map(|(s, l)| (s, l.unwrap()))
            .collect();
        let draft_out = batch_cache
            .draft(&model, &engine, &mut blocks)
            .expect("draft past page boundary");
        assert_eq!(draft_out.len(), 2);
    }

    // Decode steps 1..decode_steps in one batch across all 4 sequences.
    for _ in 1..decode_steps {
        let cur: Vec<u32> = last_ids.iter().map(|id| id.unwrap()).collect();
        let mut parts: Vec<Part<'_>> = seqs
            .iter_mut()
            .zip(&cur)
            .map(|(seq, id)| Part {
                sequence: seq,
                ids: std::slice::from_ref(id),
                logits: Wanted::Last,
            })
            .collect();
        let flat = model
            .read_logits(
                &batch_cache
                    .run(&model, &engine, &mut parts)
                    .expect("batch decode")
                    .expect("logits"),
            )
            .expect("read");
        let vocab = model.config().vocab;
        for (i, &prev) in cur.iter().enumerate() {
            let next = argmax(&flat[i * vocab..(i + 1) * vocab]) as u32;
            batch_cache
                .advance_model(&model, &engine, &mut seqs[i], std::slice::from_ref(&prev))
                .expect("adv");
            gen_lists[i].push(next);
            last_ids[i] = Some(next);
        }
    }
    for seq in seqs {
        batch_cache.finish(seq);
    }
    assert_eq!(gen_lists, solo_tokens, "reused={reused:?}");
    eprintln!("concurrent N=4 + T1 page boundary passed (reused={reused:?})");
}

#[test]
#[ignore = "needs GPU and draft fixture"]
fn drafter_partial_acceptance_all_counts_and_empty_guard() {
    let Some(draft) = env_path("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let config = load_config(&draft);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 128;
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 4,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load draft");
    let block = model.block();
    assert_eq!(block, 5);
    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };

    // T2: len == 0 guard must return empty proposals safely.
    {
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let mut empty = cache.begin(&engine, &[1, 2], 32).expect("begin").sequence;
        assert!(empty.is_empty());
        let out = cache
            .draft(&model, &engine, &mut [(&mut empty, 1)])
            .expect("empty draft");
        assert!(out.is_empty());
        cache.finish(empty);
    }

    // Batched drafter check over 2 sequences returns K=4 tensors in one submission.
    {
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let mut s0 = cache.begin(&engine, &[5, 6], 32).expect("b0").sequence;
        let mut s1 = cache.begin(&engine, &[9, 10, 11], 32).expect("b1").sequence;
        let mut parts = [
            Part {
                sequence: &mut s0,
                ids: &[5, 6],
                logits: Wanted::Last,
            },
            Part {
                sequence: &mut s1,
                ids: &[9, 10, 11],
                logits: Wanted::Last,
            },
        ];
        let _ = cache.run(&model, &engine, &mut parts).expect("prefill");
        cache
            .advance_model(&model, &engine, &mut s0, &[5, 6])
            .expect("adv0");
        cache
            .advance_model(&model, &engine, &mut s1, &[9, 10, 11])
            .expect("adv1");
        let last = [7u32, 12u32];
        let mut blocks = [(&mut s0, last[0]), (&mut s1, last[1])];
        let tensors = cache.draft(&model, &engine, &mut blocks).expect("draft");
        assert_eq!(tensors.len(), 4);
        let refs: Vec<&UnifiedTensor> = tensors.iter().collect();
        let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).expect("read");
        let proposals = model.choose(&last, &read);
        assert_eq!(proposals.len(), 2);
        for p in &proposals {
            assert_eq!(p.len(), 4);
            for item in p {
                assert!(item.id < config.vocab as u32);
                assert!((0.0..=1.0).contains(&item.sure));
            }
        }
        cache.finish(s0);
        cache.finish(s1);
    }

    // All partial acceptance counts 1..=block from both start_pos == 0 and start_pos > 0,
    // plus retry safety (calling run twice before advance_model).
    let prefix: Vec<u32> = vec![1, 4, 9, 16];
    let verify_block: Vec<u32> = vec![20, 21, 22, 23, 24];
    let follow: Vec<u32> = vec![31, 32, 33];

    for accepted in 1..=block {
        let seq_tokens = [&prefix[..], &verify_block[..accepted], &follow[..]].concat();
        let ref_seq = ref_logits(
            &ctx,
            &engine,
            &config,
            source.clone(),
            positions,
            &seq_tokens,
        );
        let base_len = prefix.len();
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let mut seq = cache.begin(&engine, &[0], 64).expect("begin").sequence;
        let mut parts = [Part {
            sequence: &mut seq,
            ids: &prefix,
            logits: Wanted::Last,
        }];
        let _ = cache.run(&model, &engine, &mut parts).expect("prefix");
        cache
            .advance_model(&model, &engine, &mut seq, &prefix)
            .expect("adv prefix");
        // Run drafter so MTP KV and krows match real serving flow.
        let mut blocks = [(&mut seq, verify_block[0])];
        let _ = cache
            .draft(&model, &engine, &mut blocks)
            .expect("draft before verify");
        // Retry safety (T6): run Wanted::All twice before advance_model.
        for _ in 0..2 {
            let mut parts = [Part {
                sequence: &mut seq,
                ids: &verify_block,
                logits: Wanted::All,
            }];
            let _ = cache.run(&model, &engine, &mut parts).expect("verify");
        }
        cache
            .advance_model(&model, &engine, &mut seq, &verify_block[..accepted])
            .expect("partial advance");
        model.clear_verification_scratch();

        // Run 3 follow-up tokens and compare every logit row to Qwen4Model.
        for (k, &tok) in follow.iter().enumerate() {
            let mut parts = [Part {
                sequence: &mut seq,
                ids: std::slice::from_ref(&tok),
                logits: Wanted::Last,
            }];
            let logits = cache
                .run(&model, &engine, &mut parts)
                .expect("follow")
                .expect("logits");
            let got = model.read_logits(&logits).expect("read");
            let want = &ref_seq[base_len + accepted + k];
            let rel = max_rel_diff(&got, want);
            assert!(
                rel <= 2e-5,
                "start={base_len} accepted={accepted} follow={k}: rel_diff={rel:e}"
            );
            assert_eq!(argmax(&got), argmax(want));
            cache
                .advance_model(&model, &engine, &mut seq, std::slice::from_ref(&tok))
                .expect("adv follow");
        }
        cache.finish(seq);
    }

    // Verify start_pos == 0 partial acceptance against a single-seq baseline too.
    for accepted in 1..=block {
        let mut solo_tokens = verify_block[..accepted].to_vec();
        solo_tokens.extend_from_slice(&follow);
        let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
        let (want, _) = paged_logits_seq(&engine, &model, &mut cache, &solo_tokens, 1, None);
        let mut seq = cache.begin(&engine, &[0], 64).expect("begin").sequence;
        let mut parts = [Part {
            sequence: &mut seq,
            ids: &verify_block,
            logits: Wanted::All,
        }];
        let _ = cache.run(&model, &engine, &mut parts).expect("verify0");
        cache
            .advance_model(&model, &engine, &mut seq, &verify_block[..accepted])
            .expect("partial adv0");
        model.clear_verification_scratch();
        for (k, &tok) in follow.iter().enumerate() {
            let mut parts = [Part {
                sequence: &mut seq,
                ids: std::slice::from_ref(&tok),
                logits: Wanted::Last,
            }];
            let got = model
                .read_logits(
                    &cache
                        .run(&model, &engine, &mut parts)
                        .expect("follow0")
                        .expect("logits"),
                )
                .expect("read");
            let rel = max_rel_diff(&got, &want[accepted + k]);
            assert!(rel <= 2e-5, "fresh accepted={accepted} follow={k}: {rel:e}");
            assert_eq!(argmax(&got), argmax(&want[accepted + k]));
            cache
                .advance_model(&model, &engine, &mut seq, std::slice::from_ref(&tok))
                .expect("adv0");
        }
        cache.finish(seq);
    }
    eprintln!("drafter partial acceptance 1..={block} (fresh + prefix + retry + len==0) passed");
}

#[test]
#[ignore = "needs GPU and draft fixture"]
fn qsa_sparse_indexer_and_partial_rollback_match_qwen4_model() {
    let Some(draft) = env_path("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let mut config = load_config(&draft);
    // Shrink QSA budget so dense_tokens = 11 and group boundaries (4, 8, 12, 16) trigger quickly.
    config.indexer.budget = 8;
    assert_eq!(config.dense_tokens(), 11);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 64;
    let tokens: Vec<u32> = (0..22).map(|i| (i * 17 + 3) % 256).collect();
    let want = ref_logits(&ctx, &engine, &config, source.clone(), positions, &tokens);
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config,
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 2,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load qsa paged");
    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };
    let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
    let (got, _) = paged_logits_seq(&engine, &model, &mut cache, &tokens, 5, None);
    for (t, (g, w)) in got.iter().zip(&want).enumerate() {
        let rel = max_rel_diff(g, w);
        assert!(rel <= 2e-5, "QSA pos={t}: rel_diff={rel:e}");
        assert_eq!(argmax(g), argmax(w), "QSA pos={t}: argmax mismatch");
    }

    // Verify partial acceptance crossing a 4-token QSA group boundary past dense_tokens.
    let prefix = &tokens[..10];
    let verify = &tokens[10..15];
    let accepted = 3; // crosses group boundary at pos 11 -> 12
    let mut seq = cache.begin(&engine, &[0], 48).expect("begin").sequence;
    let mut parts = [Part {
        sequence: &mut seq,
        ids: prefix,
        logits: Wanted::Last,
    }];
    let _ = cache.run(&model, &engine, &mut parts).expect("qsa prefix");
    cache
        .advance_model(&model, &engine, &mut seq, prefix)
        .expect("adv qsa prefix");
    let mut parts = [Part {
        sequence: &mut seq,
        ids: verify,
        logits: Wanted::All,
    }];
    let _ = cache.run(&model, &engine, &mut parts).expect("qsa verify");
    cache
        .advance_model(&model, &engine, &mut seq, &verify[..accepted])
        .expect("qsa partial adv");
    model.clear_verification_scratch();
    for (k, &tok) in tokens[13..18].iter().enumerate() {
        let mut parts = [Part {
            sequence: &mut seq,
            ids: std::slice::from_ref(&tok),
            logits: Wanted::Last,
        }];
        let g = model
            .read_logits(
                &cache
                    .run(&model, &engine, &mut parts)
                    .expect("qsa follow")
                    .expect("logits"),
            )
            .expect("read");
        let rel = max_rel_diff(&g, &want[13 + k]);
        assert!(rel <= 2e-5, "QSA rollback follow={k}: rel_diff={rel:e}");
        assert_eq!(argmax(&g), argmax(&want[13 + k]));
        cache
            .advance_model(&model, &engine, &mut seq, std::slice::from_ref(&tok))
            .expect("adv");
    }
    cache.finish(seq);
    eprintln!("QSA sparse indexer + partial group-boundary rollback passed");
}

#[test]
#[ignore = "needs GPU and tiny pack"]
fn zero_host_readbacks_in_moe_and_nan_logit_rejection() {
    let Some(pack) = env_path("FERROTENSOR_QWEN4_TINY_PACK") else {
        return;
    };
    let config = load_pack_config(&pack);
    let source: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).expect("pack"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let model = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source,
        Qwen4PagedOptions {
            f16_weights: false,
            positions: 64,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load paged pack");
    let limits = CacheLimits {
        bytes: 64 << 20,
        context: 64,
        chunk: 32,
        dtype: DType::FP32,
        max_states: Some(8),
    };
    let mut cache = Conversations::new(&model, &engine, limits).expect("cache");
    let mut seq = cache
        .begin(&engine, &[1, 2, 3, 4], 32)
        .expect("begin")
        .sequence;

    // Wanted::None step must perform zero GPU host readbacks inside MoE layers.
    let wait_before = ctx.gpu_wait_time();
    let mut parts = [Part {
        sequence: &mut seq,
        ids: &[1, 2, 3, 4],
        logits: Wanted::None,
    }];
    let out = cache.run(&model, &engine, &mut parts).expect("run");
    assert!(out.is_none());
    let wait_after = ctx.gpu_wait_time();
    assert_eq!(
        wait_after, wait_before,
        "forward_step with Wanted::None triggered a host readback"
    );
    cache.finish(seq);

    // NaN logit rejection through both helper and read_logits.
    assert!(reject_nan_logits(&[0.5, -1.0, 2.0]).is_ok());
    assert!(reject_nan_logits(&[0.5, f32::NAN, 2.0]).is_err());
    let nan_tensor = ferrotensor_autograd::Tensor::frozen(
        ctx.clone(),
        UnifiedTensor::new(&ctx, &[0.0, f32::NAN, 1.0], &[1, 1, 3]),
    );
    assert!(model.read_logits(&nan_tensor).is_err());
    eprintln!("zero host readbacks in MoE + NaN logit rejection passed");
}

#[test]
#[ignore = "needs GPU and draft fixture"]
fn paged_verify_embed_and_bounds_regressions() {
    let Some(draft) = env_path("FERROTENSOR_QWEN4_DRAFT_FIXTURE") else {
        return;
    };
    let config = load_config(&draft);
    let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&draft).expect("draft dir"));
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let positions = 128;

    // draft_depth == usize::MAX and 0 must be rejected during load.
    for bad_depth in [0usize, usize::MAX] {
        let res = Qwen4PagedModel::load(
            ctx.clone(),
            &engine,
            config.clone(),
            source.clone(),
            Qwen4PagedOptions {
                f16_weights: false,
                positions,
                draft: true,
                draft_depth: bad_depth,
                ..Qwen4PagedOptions::default()
            },
        );
        assert!(res.is_err(), "draft_depth={bad_depth} should fail");
    }

    // Target logits must match bit-for-bit with MTP enabled vs disabled.
    let model_no_mtp = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: false,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load without mtp");
    let model_mtp = Qwen4PagedModel::load(
        ctx.clone(),
        &engine,
        config.clone(),
        source.clone(),
        Qwen4PagedOptions {
            f16_weights: false,
            positions,
            draft: true,
            draft_depth: 4,
            ..Qwen4PagedOptions::default()
        },
    )
    .expect("load with mtp");
    let limits = CacheLimits {
        bytes: 128 << 20,
        context: positions,
        chunk: 64,
        dtype: DType::FP16,
        max_states: Some(16),
    };
    let tokens = [1u32, 4, 9, 16, 20, 21];
    let (logits_no_mtp, _) = {
        let mut cache = Conversations::new(&model_no_mtp, &engine, limits).expect("cache no mtp");
        paged_logits_seq(&engine, &model_no_mtp, &mut cache, &tokens, 64, None)
    };
    let (logits_mtp, _) = {
        let mut cache = Conversations::new(&model_mtp, &engine, limits).expect("cache mtp");
        paged_logits_seq(&engine, &model_mtp, &mut cache, &tokens, 64, None)
    };
    assert_eq!(logits_no_mtp.len(), logits_mtp.len());
    for (row, (a, b)) in logits_no_mtp.iter().zip(&logits_mtp).enumerate() {
        let a_bits: Vec<u32> = a.iter().copied().map(f32::to_bits).collect();
        let b_bits: Vec<u32> = b.iter().copied().map(f32::to_bits).collect();
        assert_eq!(a_bits, b_bits, "target logits differ at row {row}");
    }

    // Conversations::new must reject explicit max_states < 2 on stateful models.
    for bad_states in [0usize, 1] {
        let bad_limits = CacheLimits {
            max_states: Some(bad_states),
            ..limits
        };
        assert!(Conversations::new(&model_mtp, &engine, bad_limits).is_err());
    }

    // Two independent Conversations sharing one Qwen4PagedModel must interleave
    // verify and partial commit without corrupting each other's verification scratch.
    let prefix_a = [2u32, 5, 8];
    let verify_a = [11u32, 12, 13, 14, 15];
    let follow_a = [21u32, 22, 23];
    let prefix_b = [3u32, 7, 10];
    let verify_b = [31u32, 32, 33, 34, 35];
    let follow_b = [41u32, 42, 43];
    let acc_a = 2usize;
    let acc_b = 3usize;
    let ref_a = ref_logits(
        &ctx,
        &engine,
        &config,
        source.clone(),
        positions,
        &[&prefix_a[..], &verify_a[..acc_a], &follow_a[..]].concat(),
    );
    let ref_b = ref_logits(
        &ctx,
        &engine,
        &config,
        source.clone(),
        positions,
        &[&prefix_b[..], &verify_b[..acc_b], &follow_b[..]].concat(),
    );
    let mut cache_a = Conversations::new(&model_mtp, &engine, limits).expect("cache a");
    let mut cache_b = Conversations::new(&model_mtp, &engine, limits).expect("cache b");
    let mut seq_a = cache_a.begin(&engine, &[0], 64).expect("seq a").sequence;
    let mut seq_b = cache_b.begin(&engine, &[0], 64).expect("seq b").sequence;
    let _ = cache_a
        .run(
            &model_mtp,
            &engine,
            &mut [Part {
                sequence: &mut seq_a,
                ids: &prefix_a,
                logits: Wanted::Last,
            }],
        )
        .expect("prefill a");
    cache_a
        .advance_model(&model_mtp, &engine, &mut seq_a, &prefix_a)
        .expect("adv a");
    let _ = cache_b
        .run(
            &model_mtp,
            &engine,
            &mut [Part {
                sequence: &mut seq_b,
                ids: &prefix_b,
                logits: Wanted::Last,
            }],
        )
        .expect("prefill b");
    cache_b
        .advance_model(&model_mtp, &engine, &mut seq_b, &prefix_b)
        .expect("adv b");
    // Interleave Wanted::All verify steps before either commits.
    let _ = cache_a
        .run(
            &model_mtp,
            &engine,
            &mut [Part {
                sequence: &mut seq_a,
                ids: &verify_a,
                logits: Wanted::All,
            }],
        )
        .expect("verify a");
    let _ = cache_b
        .run(
            &model_mtp,
            &engine,
            &mut [Part {
                sequence: &mut seq_b,
                ids: &verify_b,
                logits: Wanted::All,
            }],
        )
        .expect("verify b");
    cache_a
        .advance_model(&model_mtp, &engine, &mut seq_a, &verify_a[..acc_a])
        .expect("partial commit a");
    cache_b
        .advance_model(&model_mtp, &engine, &mut seq_b, &verify_b[..acc_b])
        .expect("partial commit b");
    for (k, &tok) in follow_a.iter().enumerate() {
        let logits = cache_a
            .run(
                &model_mtp,
                &engine,
                &mut [Part {
                    sequence: &mut seq_a,
                    ids: std::slice::from_ref(&tok),
                    logits: Wanted::Last,
                }],
            )
            .expect("follow a")
            .expect("logits a");
        let got = model_mtp.read_logits(&logits).expect("read a");
        let want = &ref_a[prefix_a.len() + acc_a + k];
        assert!(max_rel_diff(&got, want) <= 2e-5);
        assert_eq!(argmax(&got), argmax(want));
        cache_a
            .advance_model(&model_mtp, &engine, &mut seq_a, std::slice::from_ref(&tok))
            .expect("adv follow a");
    }
    for (k, &tok) in follow_b.iter().enumerate() {
        let logits = cache_b
            .run(
                &model_mtp,
                &engine,
                &mut [Part {
                    sequence: &mut seq_b,
                    ids: std::slice::from_ref(&tok),
                    logits: Wanted::Last,
                }],
            )
            .expect("follow b")
            .expect("logits b");
        let got = model_mtp.read_logits(&logits).expect("read b");
        let want = &ref_b[prefix_b.len() + acc_b + k];
        assert!(max_rel_diff(&got, want) <= 2e-5);
        assert_eq!(argmax(&got), argmax(want));
        cache_b
            .advance_model(&model_mtp, &engine, &mut seq_b, std::slice::from_ref(&tok))
            .expect("adv follow b");
    }

    // Wanted::Last step followed by partial advance_model must fail cleanly.
    let _ = cache_a
        .run(
            &model_mtp,
            &engine,
            &mut [Part {
                sequence: &mut seq_a,
                ids: &[51, 52, 53, 54, 55],
                logits: Wanted::Last,
            }],
        )
        .expect("run wanted last");
    assert!(cache_a
        .advance_model(&model_mtp, &engine, &mut seq_a, &[51, 52])
        .is_err());

    // Mixed batch with one empty sequence still drafts for the non-empty sequence.
    let mut empty_seq = cache_b.begin(&engine, &[0], 32).expect("empty").sequence;
    assert!(empty_seq.is_empty());
    let last = [1u32, 44u32];
    let tensors = cache_b
        .draft(
            &model_mtp,
            &engine,
            &mut [(&mut empty_seq, last[0]), (&mut seq_b, last[1])],
        )
        .expect("mixed draft");
    assert_eq!(tensors.len(), 4);
    let refs: Vec<&UnifiedTensor> = tensors.iter().collect();
    let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).expect("read draft");
    let proposals = model_mtp.choose(&last, &read);
    assert_eq!(proposals.len(), 2);
    assert!(proposals[0].is_empty());
    assert_eq!(proposals[1].len(), 4);
    cache_b.finish(empty_seq);
    cache_a.finish(seq_a);
    cache_b.finish(seq_b);

    // Default PagedModel::commit_partial_states fails closed.
    struct DefaultPartialStub(Arc<WgpuContext>);
    impl PagedModel for DefaultPartialStub {
        fn device(&self) -> &Arc<WgpuContext> {
            &self.0
        }
        fn layer_shapes(&self) -> Result<Vec<ferrotensor_graph::paged::LayerShape>, String> {
            Ok(Vec::new())
        }
        fn forward_step(
            &self,
            _engine: &ComputeEngine,
            _ids: &[u32],
            _step: ferrotensor_graph::paged::Step<'_>,
            _outputs: &[u32],
        ) -> Result<ferrotensor_autograd::Tensor, String> {
            Err("unused".to_string())
        }
    }
    let stub = DefaultPartialStub(ctx.clone());
    let commit = ferrotensor_graph::paged::PartialStateCommit {
        cache_id: 1,
        verify_gen: 1,
        from_place: None,
        to_place: 1,
        start_pos: 0,
        accepted: 2,
        prev_tokens: [0, 0],
        states: &[],
        layer_aux: Vec::new(),
    };
    assert!(stub.commit_partial_states(&engine, commit).is_err());
}
