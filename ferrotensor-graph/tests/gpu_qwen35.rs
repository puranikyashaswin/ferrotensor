//! The text models of Qwen3.5, and Qwen3 with experts, against what `transformers`
//! computes.
//!
//! ```text
//! for kind in qwen3_5 qwen3_5_moe qwen3_moe; do
//!   python3 scripts/qwen35_reference.py FIXTURES/$kind $kind
//! done
//! FERROTENSOR_RUN_GPU_TESTS=1 \
//! FERROTENSOR_QWEN35_TINY_FIXTURE=FIXTURES/qwen3_5:FIXTURES/qwen3_5_moe:FIXTURES/qwen3_moe \
//!   cargo test -p ferrotensor-graph --test gpu_qwen35 -- --ignored --test-threads=1 --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use common::Gpu;
use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{q8, DType, PAGE};
use ferrotensor_graph::model_builder::{BuildError, Lfm2ModelBuilder, LoRaConfig, Q4Selection};
use ferrotensor_graph::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_graph::qwen35::Qwen35Model;
use ferrotensor_loader::qwen35_config::{load_qwen35_config, Qwen35TextConfig};
use ferrotensor_loader::WeightsContext;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The model of `dir`, made by `build` with a builder and the settings of the family.
fn try_build(
    gpu: &Gpu,
    dir: &Path,
    build: impl Fn(Lfm2ModelBuilder<'_>, &Qwen35TextConfig) -> Result<Qwen35Model, BuildError>,
) -> Result<Qwen35Model, String> {
    let (config, text) = load_qwen35_config(&dir.join("config.json")).map_err(|e| e.to_string())?;
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config);
    build(builder, &text).map_err(|e| e.to_string())
}

/// The model of `dir` with its weights in f32, or in 4 or 8 bits.
fn load(gpu: &Gpu, dir: &Path, dtype: DType) -> Qwen35Model {
    let build = |b: Lfm2ModelBuilder<'_>, text: &Qwen35TextConfig| {
        b.with_q4_weights(dtype == DType::Q4)
            .with_q8_weights(dtype == DType::Q8)
            .build_qwen35(text)
    };
    try_build(gpu, dir, build).unwrap()
}

/// A tensor of a checkpoint.
struct Stored {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// The checkpoint `dir` in a new directory, with its settings and tensors as `change`
/// leaves them.
fn changed(dir: &Path, change: impl Fn(&mut Value, &mut Vec<Stored>)) -> common::TempDir {
    let config = std::fs::read(dir.join("config.json")).unwrap();
    let mut config = serde_json::from_slice(&config).unwrap();
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors: Vec<Stored> = file
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            assert_eq!(view.dtype(), Dtype::F32, "{name}");
            let values = view.data().as_chunks::<4>().0.iter();
            Stored {
                name,
                shape: view.shape().to_vec(),
                values: values.map(|b| f32::from_le_bytes(*b)).collect(),
            }
        })
        .collect();
    change(&mut config, &mut tensors);
    let views = tensors.iter().map(|t| {
        let bytes = bytemuck::cast_slice(&t.values);
        let view = TensorView::new(Dtype::F32, t.shape.clone(), bytes).unwrap();
        (t.name.as_str(), view)
    });
    let out = common::TempDir::new("qwen35");
    let file = safetensors::tensor::serialize(views, &None).unwrap();
    std::fs::write(out.path().join("model.safetensors"), file).unwrap();
    std::fs::write(out.path().join("config.json"), config.to_string()).unwrap();
    out
}

/// The checkpoint `dir` with the weights that a build in 8 bits rounds replaced by what
/// these decode to.
fn decoded_from_8_bits(dir: &Path) -> common::TempDir {
    // The projections that steer a recurrent layer stay as they are.
    let kept = ["in_proj_a.", "in_proj_b.", "conv1d.", "embed_tokens."];
    changed(dir, |_, tensors| {
        for t in tensors {
            let &[rows, cols] = &t.shape[..] else {
                continue;
            };
            if kept.iter().any(|part| t.name.contains(part)) {
                continue;
            }
            let words = q8::quantize_rows(&t.values, rows, cols).unwrap();
            let by_input = q8::dequantize(&words, cols, rows);
            for (i, value) in t.values.iter_mut().enumerate() {
                *value = by_input[(i % cols) * rows + i / cols];
            }
        }
    })
}

/// What the script wrote for a reduced model.
struct Expected {
    ids: Vec<u32>,
    /// The logits of every token, `[tokens, vocab]`.
    logits: Vec<f64>,
    /// Those of the model with the weights that 4 bits decode to.
    logits_q4: Vec<f64>,
    /// How far these are from what the library computes for them in f32.
    q4_f32_rel: f64,
}

fn expected(dir: &Path) -> Expected {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let words = |name: &str| {
        file.tensor(name)
            .unwrap()
            .data()
            .as_chunks::<8>()
            .0
            .to_vec()
    };
    let values = |name: &str| words(name).into_iter().map(f64::from_le_bytes).collect();
    let ids = words("ids").into_iter().map(i64::from_le_bytes);
    let q4_f32_rel: Vec<f64> = values("q4_f32_rel");
    Expected {
        ids: ids.map(|id| id as u32).collect(),
        logits: values("logits"),
        logits_q4: values("logits_q4"),
        q4_f32_rel: q4_f32_rel[0],
    }
}

/// The logits of every token of `ids`, run in steps of `chunk`.
fn logits(gpu: &Gpu, model: &Qwen35Model, ids: &[u32], chunk: usize) -> Vec<f32> {
    let limits = CacheLimits {
        bytes: 1 << 30,
        context: ids.len(),
        chunk,
        dtype: DType::FP32,
        max_states: None,
    };
    let mut cache = Conversations::new(model, &gpu.engine, limits).unwrap();
    let mut sequence = cache.begin(&gpu.engine, ids, ids.len()).unwrap().sequence;
    let mut all = Vec::new();
    for ids in ids.chunks(chunk) {
        let mut parts = [Part {
            sequence: &mut sequence,
            ids,
            logits: Wanted::All,
        }];
        let logits = cache.run(model, &gpu.engine, &mut parts).unwrap().unwrap();
        all.extend(pollster::block_on(logits.data.to_vec(&gpu.ctx)).unwrap());
        cache.advance(&mut sequence, ids).unwrap();
    }
    all
}

/// The largest error of `got` over the largest value of `want`, which is less than `bound`.
fn assert_near(label: &str, got: &[f32], want: &[f64], bound: f64) {
    let rel = support::max_rel_diff_f64(got, want, 1e-12);
    eprintln!("{label}: rel {rel:.2e}, bound {bound:.2e}");
    assert!(rel < bound, "{label}: rel {rel:.2e} >= {bound:.2e}");
}

fn fixtures() -> Option<Vec<PathBuf>> {
    support::fixture_dirs("FERROTENSOR_QWEN35_TINY_FIXTURE")
}

/// The reduced Qwen3.5 without experts.
fn dense() -> Option<PathBuf> {
    let dense = |dir: &PathBuf| {
        let (_, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
        text.delta.is_some() && text.experts.is_none()
    };
    let dir = fixtures()?.into_iter().find(dense);
    Some(dir.expect("FERROTENSOR_QWEN35_TINY_FIXTURE names a qwen3_5"))
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn reduced_models_give_what_the_reference_gives() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let Expected {
            ids, logits: want, ..
        } = expected(&dir);
        let vocab = want.len() / ids.len();
        let model = load(&gpu, &dir, DType::FP32);
        // Token by token as far as into the second page.
        for (n, chunk) in [(ids.len(), ids.len()), (ids.len(), 33), (PAGE + 6, 1)] {
            let got = logits(&gpu, &model, &ids[..n], chunk);
            let label = format!("{}, {n} tokens, steps of {chunk}", dir.display());
            // The reference itself in f32 is 1.1e-5 off its f64 logits for the first.
            assert_near(&label, &got, &want[..n * vocab], 3e-5);
        }
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn weights_in_4_bits_give_what_the_reference_gives_for_the_decoded_ones() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let want = expected(&dir);
        let got = logits(&gpu, &load(&gpu, &dir, DType::Q4), &want.ids, 40);
        // At most twice the error that the library has in f32 with the same weights.
        let bound = (2.0 * want.q4_f32_rel).max(3e-5);
        let label = format!("{}, 4 bits", dir.display());
        assert_near(&label, &got, &want.logits_q4, bound);
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn weights_in_8_bits_give_what_the_decoded_ones_give() {
    let Some(dir) = dense() else {
        return;
    };
    let gpu = common::gpu();
    if !gpu.engine.q8_available(&gpu.ctx) {
        eprintln!("skipped: this device has no 8-bit kernel");
        return;
    }
    let ids = [1, 2, 3, 4, 5, 6, 7, 8];
    let got = logits(&gpu, &load(&gpu, &dir, DType::Q8), &ids, ids.len());
    let model = load(&gpu, decoded_from_8_bits(&dir).path(), DType::FP32);
    let want = logits(&gpu, &model, &ids, ids.len());
    let want: Vec<f64> = want.into_iter().map(f64::from).collect();
    assert_near("8 bits", &got, &want, 3e-5);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_head_in_parts_and_a_tied_one_give_the_logits_of_the_whole() {
    let Some(dir) = dense() else {
        return;
    };
    let gpu = common::gpu();
    let Expected {
        ids, logits: want, ..
    } = expected(&dir);
    let ids = &ids[..6];
    // Room for 128 of the 300 rows of 64 values.
    let parts =
        |b: Lfm2ModelBuilder<'_>, text: &Qwen35TextConfig| b.build_qwen35_with(text, 128 * 64 * 4);
    let model = try_build(&gpu, &dir, parts).unwrap();
    assert_eq!(model.lm_head.len(), 3);
    let vocab = want.len() / 300;
    assert_near(
        "a head in parts",
        &logits(&gpu, &model, ids, 6),
        &want[..6 * vocab],
        3e-5,
    );

    // The same table as the embedding and as the head, once tied and once stored twice.
    let twice = changed(&dir, |_, tensors| {
        let embed = tensors.iter().find(|t| t.name.contains("embed_tokens"));
        let table = embed.unwrap().values.clone();
        let head = tensors.iter_mut().find(|t| t.name == "lm_head.weight");
        head.unwrap().values = table;
    });
    let tied = changed(&dir, |config, tensors| {
        config["tie_word_embeddings"] = true.into();
        config["text_config"]["tie_word_embeddings"] = true.into();
        tensors.retain(|t| t.name != "lm_head.weight");
    });
    let of = |dir: &Path| logits(&gpu, &load(&gpu, dir, DType::FP32), ids, 6);
    assert_eq!(of(tied.path()), of(twice.path()));
}

/// Why the reduced Qwen3.5 is refused with the settings and weights that `change` leaves.
fn assert_refused(says: &str, change: impl Fn(&mut Value, &mut Vec<Stored>)) {
    let Some(dir) = dense() else {
        return;
    };
    let other = changed(&dir, change);
    let built = try_build(&common::gpu(), other.path(), |b, text| b.build_qwen35(text));
    let err = built.err().expect("the model must be refused");
    assert!(err.contains(says), "{says}: {err}");
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_vocabulary_that_is_not_the_rows_of_the_table_is_refused() {
    assert_refused("vocab_size 301", |config, _| {
        config["text_config"]["vocab_size"] = 301.into();
    });
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_missing_head_that_is_not_tied_is_refused() {
    assert_refused("lm_head.weight is missing", |_, tensors| {
        tensors.retain(|t| t.name != "lm_head.weight");
    });
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_projection_of_another_shape_is_refused() {
    // As many values as the settings ask for, in another order.
    assert_refused("mlp.down_proj.weight has shape", |_, tensors| {
        let down = tensors.iter_mut().find(|t| t.name.contains("down_proj"));
        down.unwrap().shape.reverse();
    });
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_projection_with_a_bias_is_refused() {
    for name in [
        "self_attn.q_proj",
        "self_attn.o_proj",
        "linear_attn.out_proj",
    ] {
        assert_refused(&format!("{name}.bias"), |_, tensors| {
            let of = tensors.iter().find(|t| t.name.contains(name)).unwrap();
            let (name, rows) = (of.name.replace(".weight", ".bias"), of.shape[0]);
            tensors.push(Stored {
                name,
                shape: vec![rows],
                values: vec![0.0; rows],
            });
        });
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn settings_that_the_family_does_not_follow_are_refused() {
    let Some(dirs) = fixtures() else {
        return;
    };
    type With = fn(Lfm2ModelBuilder<'_>) -> Lfm2ModelBuilder<'_>;
    let cases: [(&str, With, bool); 6] = [
        ("LoRA", |b| b.with_lora(LoRaConfig::default()), true),
        ("trainable", |b| b.with_trainable_base(true), true),
        ("a head shared", |b| b.with_shared_head(true), true),
        (
            "cannot be combined",
            |b| b.with_q4_weights(true).with_q8_weights(true),
            false,
        ),
        ("experts in 8 bits", |b| b.with_q8_weights(true), false),
        (
            "matches no linear weight",
            |b| {
                b.with_q4_selection(Q4Selection {
                    modules: vec!["no_such_module".into()],
                    skip: vec![],
                    group: Q4Group::DEFAULT,
                })
            },
            true,
        ),
    ];
    let gpu = common::gpu();
    for dir in dirs {
        let (_, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
        for (says, with, always) in cases {
            // The two about 8 bits: one is for models with experts, the other for those without.
            if !always && (says == "experts in 8 bits") != text.experts.is_some() {
                continue;
            }
            let built = try_build(&gpu, &dir, |b, text| with(b).build_qwen35(text));
            let err = built.err().expect(says);
            assert!(err.contains(says), "{says}: {err}");
        }
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_cache_with_room_for_one_state_is_refused() {
    let Some(dir) = dense() else {
        return;
    };
    let gpu = common::gpu();
    let model = load(&gpu, &dir, DType::FP32);
    let limits = |max_states| CacheLimits {
        bytes: 64 << 20,
        context: 64,
        chunk: 64,
        dtype: DType::FP32,
        max_states: Some(max_states),
    };
    let refused = Conversations::new(&model, &gpu.engine, limits(1));
    let err = refused.err().expect("one place holds no running sequence");
    assert!(err.contains("max_states is 1"), "{err}");
    assert!(Conversations::new(&model, &gpu.engine, limits(2)).is_ok());
}
