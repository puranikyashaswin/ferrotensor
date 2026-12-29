//! Muse Glimmer 1.5's text model at reduced size against a float64 NumPy
//! reference of the released model code (`scripts/muse_reference.py`): all
//! positions in one pass, paged KV cache parity, and decoding token by token
//! with a KV cache past the sliding window. Run it with:
//!
//! ```text
//! FERROTENSOR_MUSE_TINY_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_muse_tiny -- --ignored --test-threads=1
//! ```
//!
//! where `DIR` holds what the script writes (`config.json`, `model.safetensors`
//! and `expected.safetensors`), or several such directories separated by `:`
//! (Unix) or `;` (Windows). Set `FERROTENSOR_REQUIRE_FIXTURES=1` to fail when
//! fixtures are missing; otherwise missing fixtures print a skip line.
//!
//! On a device with cooperative matrices, products of several rows against 4-bit
//! weights round their operands to f16. There each comparison with the reference
//! runs twice: with those kernels off, to the bound of the f32 kernels, and with
//! them on, to a bound of its own.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use ferrotensor_backend::DType;
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, MuseLayout};
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::WeightsContext;
use std::path::{Path, PathBuf};

fn fixtures() -> Option<Vec<PathBuf>> {
    let dirs = support::fixture_dirs("FERROTENSOR_MUSE_TINY_FIXTURE")?;
    for dir in &dirs {
        assert!(
            dir.join("config.json").is_file(),
            "Muse fixture config.json missing in {}",
            dir.display()
        );
        assert!(
            dir.join("expected.safetensors").is_file(),
            "Muse fixture expected.safetensors missing in {}",
            dir.display()
        );
    }
    Some(dirs)
}

fn require_fixtures_env() -> bool {
    std::env::var("FERROTENSOR_REQUIRE_FIXTURES")
        .ok()
        .as_deref()
        == Some("1")
}

/// The f32 tensor `name` of the reference's outputs in `dir`.
fn expected_tensor(dir: &Path, name: &str) -> Vec<f32> {
    let path = dir.join("expected.safetensors");
    assert!(
        path.is_file(),
        "Muse expected.safetensors missing: {}",
        path.display()
    );
    let bytes = std::fs::read(&path).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let (quads, _) = st.tensor(name).unwrap().data().as_chunks::<4>();
    quads.iter().map(|q| f32::from_le_bytes(*q)).collect()
}

/// The input ids, the expected logits (capped) and the vocabulary size.
fn expected(dir: &Path) -> (Vec<u32>, Vec<f32>, usize) {
    let ids = expected_tensor(dir, "input_ids");
    let ids: Vec<u32> = ids.into_iter().map(|v| v as u32).collect();
    let logits = expected_tensor(dir, "logits");
    let vocab = logits.len() / ids.len();
    (ids, logits, vocab)
}

/// The model of `dir`, its INT4 weights stored as `layout` says.
fn build(gpu: &common::Gpu, dir: &Path, layout: Option<MuseLayout>) -> MuseModel {
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config);
    match layout {
        Some(layout) => builder.build_muse_with(&muse, layout),
        None => builder.build_muse(&muse),
    }
    .unwrap()
}

/// Weights of any size, with the projections joined or apart.
fn layout(joined: bool) -> Option<MuseLayout> {
    Some(MuseLayout {
        max_binding: usize::MAX,
        joined,
    })
}

/// Largest error of the f32 kernels against the reference, over the largest
/// logit.
const F32_BOUND: f64 = 1e-4;

/// The same with products of f16-rounded operands. The released formula rounds
/// every weight to bf16, which moves the logits of the published INT4 weights by
/// 3e-3; f16 keeps three bits more.
const F16_BOUND: f64 = 5e-3;

/// Runs `test` with the cooperative kernels off and, where the device has them,
/// again with them on, each time with the bound that holds there.
fn on_each_product(gpu: &common::Gpu, test: impl Fn(&str, f64)) {
    let active = gpu.engine.coop_matmul_active();
    gpu.engine.set_coop_routed(false);
    test("f32 products", F32_BOUND);
    gpu.engine.set_coop_routed(active);
    if active {
        test("f16 cooperative products", F16_BOUND);
    }
}

/// Keeps the cooperative kernels off until it is dropped, for a test that
/// compares two layouts of the same products more tightly than f16 allows.
struct F32Products<'a> {
    gpu: &'a common::Gpu,
    active: bool,
}

impl<'a> F32Products<'a> {
    fn on(gpu: &'a common::Gpu) -> Self {
        let active = gpu.engine.coop_matmul_active();
        gpu.engine.set_coop_routed(false);
        Self { gpu, active }
    }
}

impl Drop for F32Products<'_> {
    fn drop(&mut self) {
        self.gpu.engine.set_coop_routed(self.active);
    }
}

/// NaN-safe largest difference over the largest expected magnitude.
fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    let want_f64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
    support::max_rel_diff_f64(got, &want_f64, 1e-12)
}

fn assert_rel_err(label: &str, got: &[f32], want: &[f32], bound: f64) -> f64 {
    let err = rel_err(got, want);
    assert!(
        err.is_finite() && err < bound,
        "{label}: rel_err {err} exceeds bound {bound}"
    );
    err
}

fn assert_close_f64(label: &str, got: &[f32], want: &[f64], atol: f64, rtol: f64) {
    let abs = support::max_abs_diff_f64(got, want);
    let rel = support::max_rel_diff_f64(got, want, 1e-12);
    assert!(
        abs.is_finite() && (abs <= atol || rel <= rtol),
        "{label}: max_abs={abs:.3e} (atol {atol:.3e}), max_rel={rel:.3e} (rtol {rtol:.3e})"
    );
}

fn logits(gpu: &common::Gpu, model: &MuseModel, out: &ferrotensor_autograd::Tensor) -> Vec<f32> {
    let mut v = pollster::block_on(out.data.to_vec(&gpu.ctx)).unwrap();
    model.cap_logits(&mut v);
    v
}

#[test]
#[ignore = "needs a GPU"]
fn reduced_muse_matches_the_reference_in_one_pass() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir, None);
        let (ids, want, _) = expected(&dir);
        on_each_product(&gpu, |products, bound| {
            let out = model.forward(&gpu.ctx, &gpu.engine, &ids, 0, None).unwrap();
            let err = assert_rel_err(
                &format!("{}: {products}", dir.display()),
                &logits(&gpu, &model, &out),
                &want,
                bound,
            );
            eprintln!(
                "{}: {products}, one pass of {} tokens, max error {err:.3e} of the largest logit",
                dir.display(),
                ids.len()
            );
        });
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_outputs_of_chosen_layers_match_the_reference() {
    // What a draft head reads, with the logits of the same pass.
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir, None);
        let (ids, want, _) = expected(&dir);
        let layers: Vec<usize> = expected_tensor(&dir, "state_layers")
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let states = expected_tensor(&dir, "states");
        on_each_product(&gpu, |products, bound| {
            let (ctx, engine) = (&gpu.ctx, &gpu.engine);
            let (normed, kept) = model
                .hidden_states(ctx, engine, &ids, 0, None, &layers)
                .unwrap();
            assert_eq!(kept.len(), layers.len());
            let mut worst = 0f64;
            for (layer_idx, (got, want_state)) in kept
                .iter()
                .zip(states.chunks(states.len() / layers.len()))
                .enumerate()
            {
                let got = pollster::block_on(got.data.to_vec(ctx)).unwrap();
                let err = assert_rel_err(
                    &format!("{}: {products} layer {}", dir.display(), layers[layer_idx]),
                    &got,
                    want_state,
                    bound,
                );
                worst = worst.max(err);
            }
            let err = assert_rel_err(
                &format!("{}: {products} logits", dir.display()),
                &logits(&gpu, &model, &model.logits(engine, &normed).unwrap()),
                &want,
                bound,
            );
            eprintln!(
                "{}: {products}, outputs of layers {layers:?}, max error {worst:.3e} of the largest value; logits {err:.3e}",
                dir.display()
            );
        });
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_head_in_parts_gives_the_logits_of_the_whole_head() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    let _f32 = F32Products::on(&gpu);
    for dir in dirs {
        // Only an INT4 head is split, and the head of a whole released
        // checkpoint is large enough for the device to split by itself.
        let (ids, want, vocab) = expected(&dir);
        if vocab > 1000 {
            continue;
        }
        // The limit that splits the head would also keep some projections of the
        // layers apart, so both models keep all of them apart: only the head differs.
        let whole = build(&gpu, &dir, layout(false));
        if whole.lm_head[0].weight.data.q4_group().is_none() {
            continue;
        }
        let row = whole.lm_head[0].weight.data.size_in_bytes() as usize / vocab;
        let parts = MuseLayout {
            max_binding: row * 70 + 1,
            joined: false,
        };
        let split = build(&gpu, &dir, Some(parts));
        assert_eq!(split.lm_head.len(), vocab.div_ceil(70));
        let all = |m: &MuseModel| {
            let rows = m.forward(&gpu.ctx, &gpu.engine, &ids, 0, None).unwrap();
            let last = m
                .forward_last_row(&gpu.ctx, &gpu.engine, &ids, 0, None)
                .unwrap();
            (logits(&gpu, m, &rows), logits(&gpu, m, &last))
        };
        let ((a, a_last), (b, b_last)) = (all(&whole), all(&split));
        let to_reference = assert_rel_err(&format!("{} ref", dir.display()), &b, &want, 1e-4);
        let all_rows = assert_rel_err(&format!("{} all", dir.display()), &b, &a, 1e-6);
        let last_row = assert_rel_err(&format!("{} last", dir.display()), &b_last, &a_last, 1e-6);
        eprintln!(
            "{}: a head in {} parts, max error {to_reference:.3e}; against the whole head {all_rows:.3e}, for the last row alone {last_row:.3e}",
            dir.display(),
            split.lm_head.len()
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn joined_projections_give_the_logits_of_separate_ones() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    let _f32 = F32Products::on(&gpu);
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    for dir in dirs {
        let (ids, _, vocab) = expected(&dir);
        if vocab > 1000 {
            continue;
        }
        let apart = build(&gpu, &dir, layout(false));
        assert!(apart.layers.iter().all(|l| l.joined.is_none()));
        let joined = build(&gpu, &dir, layout(true));
        let Some(first) = &joined.layers[0].joined else {
            // A float checkpoint keeps its projections apart.
            assert!(apart.lm_head[0].weight.data.q4_group().is_none());
            continue;
        };
        let gate_up = first.gate_up.as_ref().unwrap();
        let bytes = gate_up.weight.data.size_in_bytes() as usize;
        assert!(first.qkvg.weight.data.size_in_bytes() < bytes as u64);
        // On a device that cannot bind the gate and the up projection together
        // those two stay apart.
        let small = MuseLayout {
            max_binding: bytes - 1,
            joined: true,
        };
        let partly = build(&gpu, &dir, Some(small));
        let kept = partly.layers[0].joined.as_ref().unwrap();
        assert!(kept.gate_up.is_none());

        // One pass without a cache at a position that is not 0, then a prompt
        // and single tokens through a cache.
        let run = |m: &MuseModel| {
            let mut all = logits(&gpu, m, &m.forward(ctx, engine, &ids, 5, None).unwrap());
            let cache = m.new_kv_cache(ctx, ids.len());
            all.extend(logits(
                &gpu,
                m,
                &m.forward(ctx, engine, &ids[..9], 0, Some(&cache)).unwrap(),
            ));
            for t in 9..ids.len() {
                let out = m
                    .forward(ctx, engine, &ids[t..=t], t, Some(&cache))
                    .unwrap();
                all.extend(logits(&gpu, m, &out));
            }
            all
        };
        let want = run(&apart);
        for (what, model) in [("joined", &joined), ("gate and up apart", &partly)] {
            let err = assert_rel_err(
                &format!("{}: {what}", dir.display()),
                &run(model),
                &want,
                1e-5,
            );
            eprintln!("{}: {what}, max difference {err:.3e}", dir.display());
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_prompt_read_in_parts_gives_the_logits_of_one_pass() {
    // Parts shorter and longer than the sliding window of 8, and one that ends
    // on the last token.
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    let _f32 = F32Products::on(&gpu);
    for dir in dirs {
        let (ids, want, vocab) = expected(&dir);
        if vocab > 1000 {
            continue;
        }
        let model = build(&gpu, &dir, None);
        let last = &want[want.len() - vocab..];
        for pass in [1, 3, 7, 11, ids.len()] {
            let cache = model.new_kv_cache(&gpu.ctx, ids.len() + 1);
            let (ctx, engine) = (&gpu.ctx, &gpu.engine);
            let out = model
                .forward_last_row_in_parts(ctx, engine, &ids, 0, Some(&cache), pass)
                .unwrap();
            assert_rel_err(
                &format!("{}: parts of {pass}", dir.display()),
                &logits(&gpu, &model, &out),
                last,
                1e-4,
            );
        }
        eprintln!(
            "{}: parts of 1 to {} tokens agree",
            dir.display(),
            ids.len()
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_prompt_holds_the_buffers_of_one_layer_at_a_time() {
    // The gradient graph of a pass would keep every layer's buffers, tens of
    // GB for a prompt of 2,500 tokens through the 52 layers of the release.
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let (ids, _, vocab) = expected(&dir);
        if vocab > 1000 {
            continue;
        }
        let ids: Vec<u32> = ids.iter().copied().cycle().take(1024).collect();
        let mut model = build(&gpu, &dir, None);
        let memory = gpu.ctx.memory();
        let mut peak = |layers: usize| {
            model.layers.truncate(layers);
            let cache = model.new_kv_cache(&gpu.ctx, ids.len());
            let run = || {
                gpu.ctx.synchronize();
                let before = memory.live_bytes();
                memory.reset_peak();
                let out = model
                    .forward_last_row(&gpu.ctx, &gpu.engine, &ids, 0, Some(&cache))
                    .unwrap();
                logits(&gpu, &model, &out);
                (
                    memory.peak_live_bytes().saturating_sub(before),
                    memory.peak_awaiting_gpu_bytes(),
                    memory.peak_total_bytes(),
                )
            };
            // The second pass finds the pool filled.
            run();
            run()
        };
        let (four, one) = (peak(4), peak(1));
        eprintln!(
            "{}: live, waiting for the GPU and total peak of 1,024 tokens: {four:?} bytes in 4 layers, {one:?} in 1",
            dir.display()
        );
        assert!(four.0 < one.0 * 3 / 2, "{four:?} in 4 layers, {one:?} in 1");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn reduced_muse_decodes_token_by_token_with_its_cache() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir, None);
        let (ids, want, vocab) = expected(&dir);
        let prefill = 12;
        on_each_product(&gpu, |products, bound| {
            // The whole prefill's logits, then only its last row's.
            for (what, first_row) in [("forward", 0), ("forward_last_row", prefill - 1)] {
                let cache = model.new_kv_cache(&gpu.ctx, ids.len().max(32));
                let run = |ids: &[u32], pos: usize| {
                    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
                    let out = match first_row {
                        0 => model.forward(ctx, engine, ids, pos, Some(&cache)).unwrap(),
                        _ => model
                            .forward_last_row(ctx, engine, ids, pos, Some(&cache))
                            .unwrap(),
                    };
                    logits(&gpu, &model, &out)
                };
                let mut worst = assert_rel_err(
                    &format!("{}: {products}, {what} prefill", dir.display()),
                    &run(&ids[..prefill], 0),
                    &want[first_row * vocab..prefill * vocab],
                    bound,
                );
                for t in prefill..ids.len() {
                    let row = &want[t * vocab..(t + 1) * vocab];
                    let err = assert_rel_err(
                        &format!("{}: {products}, {what} token {t}", dir.display()),
                        &run(&ids[t..=t], t),
                        row,
                        bound,
                    );
                    worst = worst.max(err);
                }
                eprintln!(
                    "{}: {products}, {what}, prefill {prefill}, then {} decode steps, max error {worst:.3e}",
                    dir.display(),
                    ids.len() - prefill
                );
            }
        });
    }
}

#[test]
#[ignore = "needs a GPU"]
fn paged_muse_matches_contiguous_muse_logits() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    let _f32 = F32Products::on(&gpu);
    for dir in dirs {
        let model = build(&gpu, &dir, None);
        let (ids, want, vocab) = expected(&dir);
        let contiguous = logits(
            &gpu,
            &model,
            &model.forward(&gpu.ctx, &gpu.engine, &ids, 0, None).unwrap(),
        );
        let mut convs = Conversations::new(
            &model,
            &gpu.engine,
            CacheLimits {
                bytes: 32 * 1024 * 1024,
                context: ids.len().max(64),
                chunk: 32,
                dtype: DType::FP32,
                max_states: None,
            },
        )
        .unwrap();

        // 1) Prefill first 12 tokens with Wanted::All, then decode remaining tokens one by one.
        let mut seq = convs
            .begin(&gpu.engine, &ids, ids.len() + 8)
            .unwrap()
            .sequence;
        let prefill = 12.min(ids.len());
        let prefill_out = convs
            .run(
                &model,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut seq,
                    ids: &ids[..prefill],
                    logits: Wanted::All,
                }],
            )
            .unwrap()
            .expect("prefill Wanted::All must return logits");
        convs.advance(&mut seq, &ids[..prefill]).unwrap();
        let mut paged_all = logits(&gpu, &model, &prefill_out);
        for &tok in &ids[prefill..] {
            let step_out = convs
                .run(
                    &model,
                    &gpu.engine,
                    &mut [Part {
                        sequence: &mut seq,
                        ids: &[tok],
                        logits: Wanted::Last,
                    }],
                )
                .unwrap()
                .expect("decode Wanted::Last must return logits");
            convs.advance(&mut seq, &[tok]).unwrap();
            paged_all.extend(logits(&gpu, &model, &step_out));
        }
        convs.finish(seq);

        let want_f64: Vec<f64> = want.iter().map(|&v| f64::from(v)).collect();
        let cont_f64: Vec<f64> = contiguous.iter().map(|&v| f64::from(v)).collect();
        assert_close_f64(
            &format!("{} paged vs contiguous", dir.display()),
            &paged_all,
            &cont_f64,
            1e-3,
            1e-4,
        );
        assert_close_f64(
            &format!("{} paged vs reference", dir.display()),
            &paged_all,
            &want_f64,
            2e-3,
            2e-4,
        );

        // 2) Chunked prefill with Wanted::None on earlier chunks and Wanted::Last on final chunk.
        let mut seq2 = convs
            .begin(&gpu.engine, &ids, ids.len() + 8)
            .unwrap()
            .sequence;
        let first_none = convs
            .run(
                &model,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut seq2,
                    ids: &ids[..6],
                    logits: Wanted::None,
                }],
            )
            .unwrap();
        assert!(first_none.is_none(), "Wanted::None must return None");
        convs.advance(&mut seq2, &ids[..6]).unwrap();
        let last_out = convs
            .run(
                &model,
                &gpu.engine,
                &mut [Part {
                    sequence: &mut seq2,
                    ids: &ids[6..],
                    logits: Wanted::Last,
                }],
            )
            .unwrap()
            .expect("final Wanted::Last must return logits");
        convs.advance(&mut seq2, &ids[6..]).unwrap();
        let last_got = logits(&gpu, &model, &last_out);
        let last_want_f64: Vec<f64> = contiguous[contiguous.len() - vocab..]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        assert_close_f64(
            &format!("{} chunked paged last row", dir.display()),
            &last_got,
            &last_want_f64,
            1e-3,
            1e-4,
        );
        convs.finish(seq2);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn oversized_bf16_weights_are_refused_before_loading() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    let Some(dir) = dirs.into_iter().find(|d| {
        let mut w = WeightsContext::new();
        w.load_model_dir(d).unwrap();
        w.get_tensor_info("model.language_model.embed_tokens.weight_packed")
            .unwrap()
            .is_none()
    }) else {
        assert!(
            !require_fixtures_env(),
            "need a float Muse fixture in FERROTENSOR_MUSE_TINY_FIXTURE when FERROTENSOR_REQUIRE_FIXTURES=1"
        );
        eprintln!("skipped: FERROTENSOR_MUSE_TINY_FIXTURE has no float fixture");
        return;
    };
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir).unwrap();
    let tiny = MuseLayout {
        max_binding: 64,
        joined: false,
    };
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse_with(&muse, tiny)
        .err()
        .expect("oversized float embedding/head must be refused before loading");
    let msg = err.to_string();
    assert!(
        msg.contains("binding") && msg.contains("INT4"),
        "unexpected error: {msg}"
    );

    // Logits buffer bound check (e.g. 4,096 tokens * vocab * 4 exceeding 2 GiB binding).
    let model = build(&gpu, &dir, None);
    let logit_err = model
        .check_logits_fit_with(4096, 4096)
        .expect_err("oversized logits output must be refused cleanly");
    assert!(
        logit_err.contains("binding") && logit_err.contains("forward_last_row"),
        "unexpected logits error: {logit_err}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn mismatched_int4_projection_shapes_and_biases_are_refused() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    let Some(dir) = dirs.into_iter().find(|d| {
        let mut w = WeightsContext::new();
        w.load_model_dir(d).unwrap();
        w.get_tensor_info("model.language_model.embed_tokens.weight_packed")
            .unwrap()
            .is_some()
    }) else {
        assert!(
            !require_fixtures_env(),
            "need an INT4 Muse fixture in FERROTENSOR_MUSE_TINY_FIXTURE when FERROTENSOR_REQUIRE_FIXTURES=1"
        );
        eprintln!("skipped: FERROTENSOR_MUSE_TINY_FIXTURE has no INT4 fixture");
        return;
    };
    let tmp = common::TempDir::new("muse-bad-int4-shape");
    std::fs::copy(dir.join("config.json"), tmp.path().join("config.json")).unwrap();
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let k_prefix = "model.language_model.layers.0.self_attn.k_proj";
    let v_prefix = "model.language_model.layers.0.self_attn.v_proj";
    let mut owned: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in st.names() {
        let view = st.tensor(name).unwrap();
        let dtype = view.dtype();
        let shape = view.shape().to_vec();
        let data = view.data().to_vec();
        if let Some(suffix) = name.strip_prefix(&format!("{k_prefix}.")) {
            let half_rows = shape[0] / 2;
            let row_bytes = data.len() / shape[0];
            let mut new_shape = shape;
            new_shape[0] = half_rows;
            owned.push((
                format!("{k_prefix}.{suffix}"),
                dtype,
                new_shape,
                data[..half_rows * row_bytes].to_vec(),
            ));
        } else if let Some(suffix) = name.strip_prefix(&format!("{v_prefix}.")) {
            let extra_rows = shape[0] / 2;
            let row_bytes = data.len() / shape[0];
            let mut new_shape = shape;
            new_shape[0] += extra_rows;
            let mut bigger = data.clone();
            bigger.extend_from_slice(&data[..extra_rows * row_bytes]);
            owned.push((format!("{v_prefix}.{suffix}"), dtype, new_shape, bigger));
        } else {
            owned.push((name.to_string(), dtype, shape, data));
        }
    }
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = owned
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                name.clone(),
                safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    let out_bytes = safetensors::tensor::serialize(views, &None).unwrap();
    std::fs::write(tmp.path().join("model.safetensors"), out_bytes).unwrap();

    let (config, muse) = load_muse_config(&tmp.path().join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(tmp.path()).unwrap();
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse(&muse)
        .err()
        .expect("mismatched INT4 K/V projection shapes with equal sum must be refused");
    let msg = err.to_string();
    assert!(msg.contains("k_proj"), "unexpected error: {msg}");

    // An INT4 checkpoint containing an attention projection `.bias` tensor when
    // `attention_bias` is not enabled must also be refused by name.
    let tmp_bias = common::TempDir::new("muse-int4-bias");
    std::fs::copy(dir.join("config.json"), tmp_bias.path().join("config.json")).unwrap();
    let mut with_bias: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = st
        .names()
        .into_iter()
        .map(|name| {
            let view = st.tensor(name).unwrap();
            (
                name.to_string(),
                view.dtype(),
                view.shape().to_vec(),
                view.data().to_vec(),
            )
        })
        .collect();
    with_bias.push((
        "model.language_model.layers.0.self_attn.q_proj.bias".to_string(),
        safetensors::Dtype::F32,
        vec![8],
        vec![0u8; 8 * 4],
    ));
    let bias_views: Vec<(String, safetensors::tensor::TensorView<'_>)> = with_bias
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                name.clone(),
                safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect();
    std::fs::write(
        tmp_bias.path().join("model.safetensors"),
        safetensors::tensor::serialize(bias_views, &None).unwrap(),
    )
    .unwrap();
    let (config, muse) = load_muse_config(&tmp_bias.path().join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(tmp_bias.path()).unwrap();
    let bias_err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse(&muse)
        .err()
        .expect("INT4 checkpoint with attention .bias tensor must be refused");
    let bias_msg = bias_err.to_string();
    assert!(
        bias_msg.contains("q_proj.bias"),
        "unexpected bias error: {bias_msg}"
    );
}
