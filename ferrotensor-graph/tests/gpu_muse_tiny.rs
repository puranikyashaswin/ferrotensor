//! Muse Glimmer 1.5's text model at reduced size against a float64 NumPy
//! reference of the released model code (`scripts/muse_reference.py`): all
//! positions in one pass, decoding token by token past the sliding window, and
//! steps over a cache in pages. Run it with:
//!
//! ```text
//! FERROTENSOR_MUSE_TINY_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_muse_tiny -- --ignored --test-threads=1
//! ```
//!
//! where `DIR` holds what the script writes (`config.json`, `model.safetensors`
//! and `expected.safetensors`), or several such directories separated by `:`
//! (Unix) or `;` (Windows). Without it the tests print a skip line, or fail when
//! `FERROTENSOR_REQUIRE_FIXTURES=1`.
//!
//! On a device with cooperative matrices, products of several rows against 4-bit
//! weights can run on them, which rounds their operands to f16. There the comparisons
//! with such products run twice: on the f32 kernels, and on those matrices with a bound
//! of its own.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, DType};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::WeightsContext;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};

const FIXTURE: &str = "FERROTENSOR_MUSE_TINY_FIXTURE";

fn is_int4(dir: &Path) -> bool {
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    let packed = "model.language_model.embed_tokens.weight_packed";
    weights.get_tensor_info(packed).unwrap().is_some()
}

/// The fixture with INT4 weights. Without one the test is skipped, as without a fixture.
fn int4_fixture() -> Option<PathBuf> {
    let int4 = support::fixture_dirs(FIXTURE)?
        .into_iter()
        .find(|dir| is_int4(dir));
    if int4.is_none() {
        let required = std::env::var("FERROTENSOR_REQUIRE_FIXTURES").is_ok_and(|v| v == "1");
        assert!(!required, "{FIXTURE} names no INT4 checkpoint");
        eprintln!("skipped: {FIXTURE} names no INT4 checkpoint");
    }
    int4
}

/// The f32 tensor `name` of the reference's outputs in `dir`.
fn expected_tensor(dir: &Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let (quads, _) = st.tensor(name).unwrap().data().as_chunks::<4>();
    quads.iter().map(|q| f32::from_le_bytes(*q)).collect()
}

/// The input ids, the expected logits (capped) and the vocabulary size.
fn expected(dir: &Path) -> (Vec<u32>, Vec<f64>, usize) {
    expected_text(dir, ["input_ids", "logits"])
}

/// The same of the text whose ids and logits have these names.
fn expected_text(dir: &Path, [ids, logits]: [&str; 2]) -> (Vec<u32>, Vec<f64>, usize) {
    let ids: Vec<u32> = expected_tensor(dir, ids)
        .into_iter()
        .map(|v| v as u32)
        .collect();
    let logits = expected_tensor(dir, logits);
    let vocab = logits.len() / ids.len();
    (ids, logits.into_iter().map(f64::from).collect(), vocab)
}

/// The model of `dir`, as on a device whose bindings hold `max_binding` bytes.
fn try_build(
    gpu: &common::Gpu,
    dir: &Path,
    max_binding: Option<usize>,
) -> Result<MuseModel, String> {
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config);
    match max_binding {
        Some(bytes) => builder.build_muse_with(&muse, bytes),
        None => builder.build_muse(&muse),
    }
    .map_err(|e| e.to_string())
}

fn build(gpu: &common::Gpu, dir: &Path) -> MuseModel {
    try_build(gpu, dir, None).unwrap()
}

/// Largest error of the f32 kernels against the reference, over the largest
/// logit.
const F32_BOUND: f64 = 1e-4;

/// The same with products of f16-rounded operands. The released formula rounds
/// every weight to bf16, which moves the logits of the first four released layers by up
/// to 3.1e-3; f16 keeps three bits more.
const F16_BOUND: f64 = 5e-3;

/// Runs `test` on the f32 kernels and, for INT4 weights where the device has cooperative
/// matrices for them, again on those, each time with the bound that holds there.
fn on_each_product(gpu: &common::Gpu, dir: &Path, test: impl Fn(&str, f64)) {
    gpu.engine.enable_inference_coop_quant();
    let active = gpu.engine.coop_matmul_active();
    let cooperative = is_int4(dir) && gpu.engine.coop_quant_active();
    gpu.engine.set_coop_routed(false);
    test("f32 products", F32_BOUND);
    if cooperative {
        gpu.engine.set_coop_routed(true);
        test("f16 cooperative products", F16_BOUND);
    }
    // For the next checkpoint.
    gpu.engine.set_coop_routed(active);
}

/// Holds `got` against the reference's `want`; NaN and infinities fail.
fn assert_near(label: &str, got: &[f32], want: &[f64], bound: f64) {
    let err = support::max_rel_diff_f64(got, want, 1e-12);
    eprintln!("{label}: max error {err:.3e} of the largest logit");
    assert!(err < bound, "{label}: {err:.3e} is above {bound:.0e}");
}

/// The logits `out` on the host, through the softcap.
fn logits(gpu: &common::Gpu, model: &MuseModel, out: &Tensor) -> Vec<f32> {
    let mut v = pollster::block_on(out.data.to_vec(&gpu.ctx)).unwrap();
    model.cap_logits(&mut v);
    v
}

/// The logits of all of `ids` in one pass.
fn one_pass(gpu: &common::Gpu, model: &MuseModel, ids: &[u32]) -> Vec<f32> {
    let cache = model.new_kv_cache(ids.len());
    logits(
        gpu,
        model,
        &model.forward(&gpu.engine, ids, 0, &cache).unwrap(),
    )
}

#[test]
#[ignore = "needs a GPU"]
fn reduced_muse_matches_the_reference_in_one_pass() {
    let Some(dirs) = support::fixture_dirs(FIXTURE) else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir);
        let (ids, want, _) = expected(&dir);
        on_each_product(&gpu, &dir, |products, bound| {
            let label = format!("{}: {products}, one pass", dir.display());
            assert_near(&label, &one_pass(&gpu, &model, &ids), &want, bound);
        });
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_device_with_small_bindings_gets_the_logits_from_weights_in_parts() {
    let Some(dirs) = support::fixture_dirs(FIXTURE) else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    for dir in dirs {
        let whole = build(&gpu, &dir);
        assert_eq!(whole.lm_head.len(), 1);
        // The largest weight that has to stay whole. The head of the reduced model is
        // larger, and so is the feed-forward's gate beside its up projection in INT4.
        let limit = whole.layers[0].qkvg.weight.data.size_in_bytes() as usize;
        let parts = try_build(&gpu, &dir, Some(limit)).unwrap();
        assert!(parts.lm_head.len() > 1, "{limit} bytes hold the head");
        let gate_up = if is_int4(&dir) { 2 } else { 1 };
        assert_eq!(parts.layers[0].gate_up.len(), gate_up);
        let (ids, want, _) = expected(&dir);
        let label = format!(
            "{}: weights of {limit} bytes at most, the head in {} parts",
            dir.display(),
            parts.lm_head.len()
        );
        assert_near(&label, &one_pass(&gpu, &parts, &ids), &want, F32_BOUND);

        // Below that the model is refused, with the name of what does not fit.
        let err = try_build(&gpu, &dir, Some(limit - 1)).err().unwrap();
        assert!(err.contains("layers.0.self_attn.q_proj"), "{err}");
        assert!(err.contains("storage binding"), "{err}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_prompt_read_in_parts_gives_the_logits_of_one_pass() {
    let Some(dirs) = support::fixture_dirs(FIXTURE) else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    for dir in dirs {
        let (ids, want, vocab) = expected(&dir);
        let model = build(&gpu, &dir);
        // Parts shorter and longer than the sliding window of 8, and one that ends
        // on the last token.
        for pass in [1, 3, 7, 11, ids.len()] {
            let cache = model.new_kv_cache(ids.len());
            let out = model
                .forward_last_row_in_parts(&gpu.engine, &ids, 0, &cache, pass)
                .unwrap();
            assert_near(
                &format!("{}: parts of {pass}", dir.display()),
                &logits(&gpu, &model, &out),
                &want[want.len() - vocab..],
                F32_BOUND,
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_prompt_holds_the_buffers_of_one_layer_at_a_time() {
    // The gradient graph of a pass would keep every layer's buffers, tens of
    // GB for a prompt of 2,500 tokens through the 52 layers of the release.
    let Some(dir) = int4_fixture() else {
        return;
    };
    let gpu = common::gpu();
    let (ids, _, _) = expected(&dir);
    let ids: Vec<u32> = ids.iter().copied().cycle().take(1024).collect();
    let mut model = build(&gpu, &dir);
    let memory = gpu.ctx.memory();
    let mut peak = |layers: usize| {
        model.layers.truncate(layers);
        let cache = model.new_kv_cache(ids.len());
        let run = || {
            gpu.ctx.synchronize();
            let before = memory.live_bytes();
            memory.reset_peak();
            let out = model
                .forward_last_row(&gpu.engine, &ids, 0, &cache)
                .unwrap();
            logits(&gpu, &model, &out);
            memory.peak_live_bytes().saturating_sub(before)
        };
        // The second pass finds the pool filled.
        run();
        run()
    };
    let (four, one) = (peak(4), peak(1));
    assert!(
        four < one * 3 / 2,
        "{four} bytes in 4 layers, {one} in 1 for 1,024 tokens"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn reduced_muse_decodes_token_by_token_with_its_cache() {
    let Some(dirs) = support::fixture_dirs(FIXTURE) else {
        return;
    };
    let gpu = common::gpu();
    const PREFILL: usize = 12;
    for dir in dirs {
        let model = build(&gpu, &dir);
        let (ids, want, vocab) = expected(&dir);
        let cache = model.new_kv_cache(ids.len());
        let mut got = Vec::new();
        for (pos, ids) in std::iter::once((0, &ids[..PREFILL]))
            .chain((PREFILL..ids.len()).map(|t| (t, &ids[t..=t])))
        {
            let out = model
                .forward_last_row(&gpu.engine, ids, pos, &cache)
                .unwrap();
            got.extend(logits(&gpu, &model, &out));
        }
        let label = format!("{}: token by token", dir.display());
        assert_near(&label, &got, &want[(PREFILL - 1) * vocab..], F32_BOUND);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn steps_over_a_cache_in_pages_match_the_reference() {
    let Some(dirs) = support::fixture_dirs(FIXTURE) else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir);
        let (ids, want, vocab) = expected(&dir);
        let (other_ids, other_want, _) = expected_text(&dir, ["other_ids", "other_logits"]);
        let limits = CacheLimits {
            bytes: 64 << 20,
            context: 256,
            chunk: 64,
            dtype: DType::FP32,
            max_states: None,
        };
        on_each_product(&gpu, &dir, |products, bound| {
            let mut cache = Conversations::new(&model, &gpu.engine, limits).unwrap();
            let [mut a, mut b] = [(); 2].map(|()| {
                let begin = cache.begin(&gpu.engine, &[], ids.len());
                begin.unwrap().sequence
            });
            // One text is read 12 tokens at once and then one by one; the other shares the
            // first steps and is read in parts of up to 64. Both end in the second page.
            let mut steps = vec![
                (0..12, 0..6, Wanted::None),
                (12..13, 6..70, Wanted::All),
                (13..14, 70..134, Wanted::All),
                (14..15, 134..ids.len(), Wanted::Last),
            ];
            steps.extend((15..ids.len()).map(|t| (t..t + 1, 0..0, Wanted::None)));
            let (mut got, mut got_b) = (Vec::new(), Vec::new());
            for (of_a, of_b, wanted_b) in steps {
                let part = |sequence, ids, logits| Part {
                    sequence,
                    ids,
                    logits,
                };
                let (ids_a, ids_b) = (&ids[of_a], &other_ids[of_b]);
                let mut parts = [
                    part(&mut a, ids_a, Wanted::All),
                    part(&mut b, ids_b, wanted_b),
                ];
                let out = cache.run(&model, &gpu.engine, &mut parts).unwrap().unwrap();
                cache.advance(&mut a, ids_a).unwrap();
                cache.advance(&mut b, ids_b).unwrap();
                let mut rows = logits(&gpu, &model, &out);
                got_b.extend(rows.split_off(ids_a.len() * vocab));
                got.extend(rows);
            }
            let label = format!("{}: {products}, over pages", dir.display());
            assert_near(&label, &got, &want, bound);
            let last = other_want.len() - vocab;
            let want_b = [&other_want[6 * vocab..134 * vocab], &other_want[last..]].concat();
            assert_near(&format!("{label}, the other text"), &got_b, &want_b, bound);
            cache.finish(a);
            cache.finish(b);
        });
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_pass_whose_logits_no_buffer_holds_is_refused() {
    let Some(dir) = int4_fixture() else {
        return;
    };
    let gpu = common::gpu();
    let model = build(&gpu, &dir);
    let (_, _, vocab) = expected(&dir);
    let limit = ComputeEngine::storage_binding_limit(&gpu.ctx);
    let ids = vec![0; limit as usize / (4 * vocab) + 1];
    // Refused before the cache is looked at, which has no room for them.
    let cache = model.new_kv_cache(1);
    let err = model.forward(&gpu.engine, &ids, 0, &cache).err().unwrap();
    assert!(err.contains("storage binding"), "{err}");
}

/// A tensor of a checkpoint.
struct Stored {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// The checkpoint `dir` in a new directory, with its tensors as `change` leaves them.
fn changed(dir: &Path, change: impl Fn(&mut Vec<Stored>)) -> common::TempDir {
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors: Vec<Stored> = st
        .tensors()
        .into_iter()
        .map(|(name, view)| Stored {
            name,
            dtype: view.dtype(),
            shape: view.shape().to_vec(),
            bytes: view.data().to_vec(),
        })
        .collect();
    change(&mut tensors);
    let views = tensors.iter().map(|t| {
        let view = TensorView::new(t.dtype, t.shape.clone(), &t.bytes).unwrap();
        (t.name.as_str(), view)
    });
    let out = common::TempDir::new("muse-changed");
    std::fs::copy(dir.join("config.json"), out.path().join("config.json")).unwrap();
    let file = safetensors::tensor::serialize(views, &None).unwrap();
    std::fs::write(out.path().join("model.safetensors"), file).unwrap();
    out
}

/// Why the model of `dir` is refused.
fn refusal(gpu: &common::Gpu, dir: &Path) -> String {
    let built = try_build(gpu, dir, None);
    built.err().expect("the model must be refused")
}

#[test]
#[ignore = "needs a GPU"]
fn weights_that_do_not_fit_the_settings_are_refused_by_name() {
    let Some(dir) = int4_fixture() else {
        return;
    };
    let gpu = common::gpu();
    let layer = "model.language_model.layers.0.self_attn";

    // Half of the keys' rows moved to the values: together they have the right size.
    let moved = changed(&dir, |tensors| {
        for part in ["weight_packed", "weight_scale", "weight_offset"] {
            let find = |projection: &str| {
                let name = format!("{layer}.{projection}.{part}");
                tensors.iter().position(|t| t.name == name).unwrap()
            };
            let (keys, values) = (find("k_proj"), find("v_proj"));
            let half = tensors[keys].shape[0] / 2;
            let cut = tensors[keys].bytes.len() / 2;
            let rows = tensors[keys].bytes.split_off(cut);
            tensors[keys].shape[0] -= half;
            tensors[values].bytes.extend(rows);
            tensors[values].shape[0] += half;
        }
    });
    let err = refusal(&gpu, moved.path());
    assert!(err.contains("k_proj"), "{err}");

    let biased = changed(&dir, |tensors| {
        tensors.push(Stored {
            name: format!("{layer}.q_proj.bias"),
            dtype: Dtype::F32,
            shape: vec![8],
            bytes: vec![0; 32],
        });
    });
    let err = refusal(&gpu, biased.path());
    assert!(err.contains("q_proj.bias"), "{err}");
}

/// The INT4 checkpoint with settings that `change` leaves is refused, and `name` is in the
/// reason.
fn assert_refused(name: &str, change: impl Fn(&mut Value)) {
    let Some(dir) = int4_fixture() else {
        return;
    };
    let other = changed(&dir, |_| {});
    let path = other.path().join("config.json");
    let mut config = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    change(&mut config);
    std::fs::write(&path, config.to_string()).unwrap();
    let err = refusal(&common::gpu(), other.path());
    assert!(err.contains(name), "{name}: {err}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_vocabulary_that_is_not_the_rows_of_the_table_is_refused() {
    assert_refused("vocab_size", |c| {
        c["text_config"]["vocab_size"] = 661.into();
    });
}

#[test]
#[ignore = "needs a GPU"]
fn settings_with_fewer_layers_than_the_weights_hold_are_refused() {
    assert_refused("num_hidden_layers", |c| {
        let text = &mut c["text_config"];
        text["num_hidden_layers"] = 3.into();
        for list in ["layer_types", "layer_rope_theta"] {
            text[list].as_array_mut().unwrap().pop();
        }
    });
}

#[test]
#[ignore = "needs a GPU"]
fn a_window_that_does_not_fit_in_32_bits_is_refused() {
    assert_refused("sliding_window", |c| {
        c["text_config"]["sliding_window"] = (1u64 << 32).into();
    });
}

#[test]
#[ignore = "needs a GPU"]
fn another_packing_under_the_same_names_is_refused() {
    assert_refused("quant_method", |c| {
        c["quantization_config"]["quant_method"] = "gptq".into();
    });
}

#[test]
#[ignore = "needs a GPU"]
fn a_text_model_with_weights_that_it_does_not_read_is_refused() {
    let Some(dir) = int4_fixture() else {
        return;
    };
    let gpu = common::gpu();
    let stored = |name: &str| Stored {
        name: name.to_string(),
        dtype: Dtype::F32,
        shape: vec![1],
        bytes: vec![0; 4],
    };
    // The weights of the vision part are not read and stand beside every release.
    let vision = "model.vision_tower.layers.9.norm1.weight";
    let with_vision = changed(&dir, |tensors| tensors.push(stored(vision)));
    assert!(try_build(&gpu, with_vision.path(), None).is_ok());
    let extra = "model.language_model.layers.0.self_attn.q_norm.weight";
    let with_extra = changed(&dir, |tensors| tensors.push(stored(extra)));
    let err = refusal(&gpu, with_extra.path());
    assert!(err.contains(extra), "{err}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_device_that_cannot_build_the_kernels_is_refused_before_the_weights_are_read() {
    let Some(dir) = int4_fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.refuse_muse_kernels("no such shader");
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir).unwrap();
    let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse(&muse)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("kernels of Muse's layers"), "{err}");
    assert!(err.contains("no such shader"), "{err}");
    assert!(weights.tensors_read().is_empty());
}

#[test]
#[ignore = "needs a GPU"]
fn settings_that_muse_does_not_follow_are_refused() {
    let Some(dir) = int4_fixture() else {
        return;
    };
    let gpu = common::gpu();
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir).unwrap();
    let builder = || {
        let (ctx, engine) = (gpu.ctx.clone(), gpu.engine.clone());
        Lfm2ModelBuilder::new(ctx, engine, &weights, config.clone())
    };
    for (builder, name) in [
        (builder().with_lora(LoRaConfig::default()), "LoRA"),
        (builder().with_trainable_base(true), "trainable"),
        (builder().with_q4_weights(true), "4-bit"),
        (builder().with_q8_weights(true), "8-bit"),
    ] {
        let err = builder.build_muse(&muse).err().unwrap().to_string();
        assert!(err.contains(name), "{err}");
    }
}
