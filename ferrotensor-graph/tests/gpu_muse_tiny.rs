//! Muse Glimmer 1.5's text model at reduced size against a float64 NumPy
//! reference of the released model code (`scripts/muse_reference.py`): all
//! positions in one pass, and decoding token by token with a KV cache past the
//! sliding window. Run it with:
//!
//! ```text
//! FERROTENSOR_MUSE_TINY_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_muse_tiny -- --ignored --test-threads=1
//! ```
//!
//! where `DIR` holds what the script writes (`config.json`, `model.safetensors`
//! and `expected.safetensors`), or several such directories separated by `:`
//! (the script's float and `--int4` outputs, or the first layers of a released
//! checkpoint, `--cut`); without it the tests are skipped.
//!
//! On a device with cooperative matrices, products of several rows against 4-bit
//! weights round their operands to f16. There each comparison with the reference
//! runs twice: with those kernels off, to the bound of the f32 kernels, and with
//! them on, to a bound of its own.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use ferrotensor_backend::{ComputeEngine, DType, KernelTiming, WgpuContext};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, MuseLayout};
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::muse_stages::MuseStages;
use ferrotensor_graph::paged::{CacheLimits, Conversations, PagedModel, Part, Place, Wanted};
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::WeightsContext;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn fixtures() -> Vec<PathBuf> {
    std::env::var("FERROTENSOR_MUSE_TINY_FIXTURE")
        .map(|v| {
            v.split(':')
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

/// The f32 tensor `name` of the reference's outputs in `dir`.
fn expected_tensor(dir: &Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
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
    build_with(gpu, dir, layout, false)
}

/// As [`build`], with what goes into the products of the layers in 8 bits if `int8`.
fn build_with(gpu: &common::Gpu, dir: &Path, layout: Option<MuseLayout>, int8: bool) -> MuseModel {
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_int8_activations(int8);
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

/// Largest difference over the largest expected magnitude.
fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-12f64, |m, v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max)
        / scale
}

fn logits(gpu: &common::Gpu, model: &MuseModel, out: &ferrotensor_autograd::Tensor) -> Vec<f32> {
    let mut v = pollster::block_on(out.data.to_vec(&gpu.ctx)).unwrap();
    model.cap_logits(&mut v);
    v
}

#[test]
#[ignore = "needs a GPU"]
fn reduced_muse_matches_the_reference_in_one_pass() {
    let dirs = fixtures();
    if dirs.is_empty() {
        eprintln!("FERROTENSOR_MUSE_TINY_FIXTURE is not set: skipped");
        return;
    }
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir, None);
        let (ids, want, _) = expected(&dir);
        on_each_product(&gpu, |products, bound| {
            let out = model.forward(&gpu.ctx, &gpu.engine, &ids, 0, None);
            let err = rel_err(&logits(&gpu, &model, &out), &want);
            eprintln!(
                "{}: {products}, one pass of {} tokens, max error {err:.3e} of the largest logit",
                dir.display(),
                ids.len()
            );
            assert!(err < bound, "{}: {products}: {err}", dir.display());
        });
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_outputs_of_chosen_layers_match_the_reference() {
    // What a draft head reads, with the logits of the same pass.
    let gpu = common::gpu();
    for dir in fixtures() {
        let model = build(&gpu, &dir, None);
        let (ids, want, _) = expected(&dir);
        let layers: Vec<usize> = expected_tensor(&dir, "state_layers")
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let states = expected_tensor(&dir, "states");
        on_each_product(&gpu, |products, bound| {
            let (ctx, engine) = (&gpu.ctx, &gpu.engine);
            let (normed, kept) = model.hidden_states(ctx, engine, &ids, 0, None, &layers);
            assert_eq!(kept.len(), layers.len());
            let mut worst = 0f64;
            for (got, want) in kept.iter().zip(states.chunks(states.len() / layers.len())) {
                let got = pollster::block_on(got.data.to_vec(ctx)).unwrap();
                worst = worst.max(rel_err(&got, want));
            }
            let err = rel_err(&logits(&gpu, &model, &model.logits(engine, &normed)), &want);
            eprintln!(
                "{}: {products}, outputs of layers {layers:?}, max error {worst:.3e} of the largest value; logits {err:.3e}",
                dir.display()
            );
            assert!(
                worst < bound && err < bound,
                "{}: {products}",
                dir.display()
            );
        });
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_head_in_parts_gives_the_logits_of_the_whole_head() {
    let gpu = common::gpu();
    let _f32 = F32Products::on(&gpu);
    for dir in fixtures() {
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
            let rows = m.forward(&gpu.ctx, &gpu.engine, &ids, 0, None);
            let last = m.forward_last_row(&gpu.ctx, &gpu.engine, &ids, 0, None);
            (logits(&gpu, m, &rows), logits(&gpu, m, &last))
        };
        let ((a, a_last), (b, b_last)) = (all(&whole), all(&split));
        let to_reference = rel_err(&b, &want);
        let (all_rows, last_row) = (rel_err(&b, &a), rel_err(&b_last, &a_last));
        eprintln!(
            "{}: a head in {} parts, max error {to_reference:.3e}; against the whole head {all_rows:.3e}, for the last row alone {last_row:.3e}",
            dir.display(),
            split.lm_head.len()
        );
        assert!(to_reference < 1e-4, "{}", dir.display());
        assert!(all_rows < 1e-6, "{}", dir.display());
        assert!(last_row < 1e-6, "{}", dir.display());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn joined_projections_give_the_logits_of_separate_ones() {
    let gpu = common::gpu();
    let _f32 = F32Products::on(&gpu);
    let (ctx, engine) = (&gpu.ctx, &gpu.engine);
    for dir in fixtures() {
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
            let mut all = logits(&gpu, m, &m.forward(ctx, engine, &ids, 5, None));
            let cache = m.new_kv_cache(ctx, ids.len());
            all.extend(logits(
                &gpu,
                m,
                &m.forward(ctx, engine, &ids[..9], 0, Some(&cache)),
            ));
            for t in 9..ids.len() {
                let out = m.forward(ctx, engine, &ids[t..=t], t, Some(&cache));
                all.extend(logits(&gpu, m, &out));
            }
            all
        };
        let want = run(&apart);
        for (what, model) in [("joined", &joined), ("gate and up apart", &partly)] {
            let err = rel_err(&run(model), &want);
            eprintln!("{}: {what}, max difference {err:.3e}", dir.display());
            assert!(err < 1e-5, "{}: {what}: {err}", dir.display());
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_prompt_read_in_parts_gives_the_logits_of_one_pass() {
    // Parts shorter and longer than the sliding window of 8, and one that ends
    // on the last token.
    let gpu = common::gpu();
    let _f32 = F32Products::on(&gpu);
    for dir in fixtures() {
        let (ids, want, vocab) = expected(&dir);
        if vocab > 1000 {
            continue;
        }
        let model = build(&gpu, &dir, None);
        let last = &want[want.len() - vocab..];
        for pass in [1, 3, 7, 11, ids.len()] {
            let cache = model.new_kv_cache(&gpu.ctx, ids.len() + 1);
            let (ctx, engine) = (&gpu.ctx, &gpu.engine);
            let out = model.forward_last_row_in_parts(ctx, engine, &ids, 0, Some(&cache), pass);
            let err = rel_err(&logits(&gpu, &model, &out), last);
            assert!(err < 1e-4, "{}: parts of {pass}: {err}", dir.display());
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
    let gpu = common::gpu();
    for dir in fixtures() {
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
                let out = model.forward_last_row(&gpu.ctx, &gpu.engine, &ids, 0, Some(&cache));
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
    let dirs = fixtures();
    if dirs.is_empty() {
        eprintln!("FERROTENSOR_MUSE_TINY_FIXTURE is not set: skipped");
        return;
    }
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
                        0 => model.forward(ctx, engine, ids, pos, Some(&cache)),
                        _ => model.forward_last_row(ctx, engine, ids, pos, Some(&cache)),
                    };
                    logits(&gpu, &model, &out)
                };
                let mut worst = rel_err(
                    &run(&ids[..prefill], 0),
                    &want[first_row * vocab..prefill * vocab],
                );
                for t in prefill..ids.len() {
                    let row = &want[t * vocab..(t + 1) * vocab];
                    worst = worst.max(rel_err(&run(&ids[t..=t], t), row));
                }
                eprintln!(
                "{}: {products}, {what}, prefill {prefill}, then {} decode steps, max error {worst:.3e}",
                dir.display(),
                ids.len() - prefill
            );
                assert!(
                    worst < bound,
                    "{}: {products}, {what}: {worst}",
                    dir.display()
                );
            }
        });
    }
}

/// The model with its layers on two devices gives the reference's logits, through a cache
/// in pages: with f32 products, as routed, and with activations in 8 bits, whose error is
/// only printed. The devices are on the GPUs that `FERROTENSOR_TEST_GPUS` numbers (as
/// `0,1`), or both on one.
#[test]
#[ignore = "needs a GPU"]
fn layers_on_two_devices_give_the_reference() {
    let numbers = std::env::var("FERROTENSOR_TEST_GPUS").unwrap_or_default();
    let numbers: Vec<usize> = numbers.split(',').filter_map(|s| s.parse().ok()).collect();
    let place = |i: usize| {
        let ctx = match numbers.get(i) {
            Some(&n) => pollster::block_on(WgpuContext::try_new_at(n, KernelTiming::Off)),
            None => pollster::block_on(WgpuContext::try_new()),
        };
        let ctx = Arc::new(ctx.unwrap());
        let engine = Arc::new(ComputeEngine::new(&ctx));
        Place { ctx, engine }
    };
    let places = [place(0), place(1)];
    let last = &places[1];
    for dir in fixtures() {
        let (ids, want, vocab) = expected(&dir);
        let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&dir).unwrap();
        for int8 in [false, true] {
            let model = MuseStages::build(&places, (&weights, &config), &muse, int8).unwrap();
            let active = last.engine.coop_matmul_active();
            for coop in [false, true] {
                places
                    .iter()
                    .for_each(|p| p.engine.set_coop_routed(coop && active));
                let limits = CacheLimits {
                    bytes: 1 << 30,
                    context: ids.len() + 1,
                    chunk: ids.len(),
                    dtype: DType::FP32,
                    max_states: None,
                };
                let mut cache = Conversations::new(&model, &last.engine, limits).unwrap();
                let begin = cache.begin(&last.engine, &ids, ids.len()).unwrap();
                let mut sequence = begin.sequence;
                let mut got = Vec::new();
                for part in [&ids[..9], &ids[9..10], &ids[10..]] {
                    let mut parts = [Part {
                        sequence: &mut sequence,
                        ids: part,
                        logits: Wanted::All,
                    }];
                    let logits = cache.run(&model, &last.engine, &mut parts);
                    let logits = logits.unwrap().unwrap();
                    cache.advance(&mut sequence, part);
                    let mut rows = pollster::block_on(logits.data.to_vec(&last.ctx)).unwrap();
                    if let Some(cap) = model.logit_cap() {
                        rows.iter_mut().for_each(|x| *x = cap * (*x / cap).tanh());
                    }
                    got.extend(rows);
                }
                cache.finish(sequence);
                let err = rel_err(&got, &want);
                let first = |of: &[f32]| -> Vec<Option<usize>> {
                    of.chunks(vocab)
                        .map(|row| (0..vocab).max_by(|&a, &b| row[a].total_cmp(&row[b])))
                        .collect()
                };
                let (a, b) = (first(&got), first(&want));
                let same = a.iter().zip(&b).filter(|(a, b)| a == b).count();
                eprintln!(
                    "{}: layers {:?}, {}{}: {err:.3e} of the largest logit off the reference, the same first choice for {same} of {} tokens",
                    dir.display(),
                    model.layers(),
                    if coop && active { "as routed" } else { "in f32" },
                    if int8 { ", activations in 8 bits" } else { "" },
                    ids.len()
                );
                let bound = if coop { 4e-3 } else { 1e-4 };
                assert!(int8 || err < bound, "{}: {err}", dir.display());
            }
            places.iter().for_each(|p| p.engine.set_coop_routed(active));
        }
    }
}

/// With activations in 8 bits every kernel computes the same rounded product, on matrices
/// of bytes as in f32. The logits of one pass still lie further from those token by token
/// than without: what comes before a product differs in its last bits, a value between two
/// whole numbers then rounds the other way, and that is a 254th of the largest value of its
/// group. How far all of them are off the reference, which rounds nothing, is printed.
#[test]
#[ignore = "needs a GPU"]
fn int8_activations_give_the_same_logits_on_every_path() {
    let dirs = fixtures();
    if dirs.is_empty() {
        eprintln!("FERROTENSOR_MUSE_TINY_FIXTURE is not set: skipped");
        return;
    }
    let gpu = common::gpu();
    for dir in dirs {
        let model = build_with(&gpu, &dir, None, true);
        let (ids, reference, vocab) = expected(&dir);
        let active = gpu.engine.coop_matmul_active();
        let run = |coop: bool| {
            gpu.engine.set_coop_routed(coop && active);
            let whole = model.forward(&gpu.ctx, &gpu.engine, &ids, 0, None);
            let whole = logits(&gpu, &model, &whole);
            let cache = model.new_kv_cache(&gpu.ctx, ids.len().max(32));
            let mut parts = Vec::new();
            for (at, ids) in [(0, &ids[..5]), (5, &ids[5..12])]
                .into_iter()
                .chain((12..ids.len()).map(|at| (at, &ids[at..=at])))
            {
                let out = model.forward(&gpu.ctx, &gpu.engine, ids, at, Some(&cache));
                parts.extend(logits(&gpu, &model, &out));
            }
            gpu.engine.set_coop_routed(active);
            (whole, parts)
        };
        let (want, by_token) = run(false);
        let (bytes, bytes_by_token) = run(true);
        for (what, got) in [
            ("token by token in f32", &by_token),
            ("one pass as routed", &bytes),
            ("token by token as routed", &bytes_by_token),
        ] {
            let err = rel_err(got, &want);
            eprintln!("{}: {what}, max difference {err:.3e}", dir.display());
            // On an RTX PRO 4500 Blackwell 1.4e-2 for the small model and 3.7e-2 for the
            // released one.
            assert!(err < 5e-2, "{}: {what}: {err}", dir.display());
        }
        let first = |of: &[f32]| -> Vec<Option<usize>> {
            of.chunks(vocab)
                .map(|row| (0..vocab).max_by(|&a, &b| row[a].total_cmp(&row[b])))
                .collect()
        };
        let same = first(&want)
            .iter()
            .zip(first(&reference))
            .filter(|(a, b)| **a == *b)
            .count();
        eprintln!(
            "{}: {:.3e} of the largest logit off the reference, the same first choice for {same} of {} tokens",
            dir.display(),
            rel_err(&want, &reference),
            ids.len()
        );
    }
}
