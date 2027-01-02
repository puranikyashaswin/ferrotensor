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
mod texts;

use common::Gpu;
use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{q8, DType, UnifiedTensor, PAGE};
use ferrotensor_graph::model_builder::{BuildError, Lfm2ModelBuilder, LoRaConfig, Q4Selection};
use ferrotensor_graph::paged::{CacheLimits, Conversations, PagedModel, Part, Sequence, Wanted};
use ferrotensor_graph::qwen35::{FeedForward, Mixer, Qwen35Model};
use ferrotensor_graph::Linear;
use ferrotensor_loader::qwen35_config::{
    load_qwen35_config, DeltaNetConfig, ExpertsConfig, Qwen35TextConfig,
};
use ferrotensor_loader::{Lfm2Config, WeightsContext};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::{Path, PathBuf};
use texts::{
    assert_near, cache, expected, logits, on_each_product, side_by_side_and_from_kept_places,
    the_last_row_or_none_as_asked, F32_BOUND, TOKENS, VOCAB,
};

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

/// The model of `dir` with its weights in f32 or f16, or in 4 or 8 bits.
fn load(gpu: &Gpu, dir: &Path, dtype: DType) -> Qwen35Model {
    let build = |b: Lfm2ModelBuilder<'_>, text: &Qwen35TextConfig| {
        b.with_f16_weights(dtype == DType::FP16)
            .with_q4_weights(dtype == DType::Q4)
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
        let want = expected(&dir);
        for dtype in [DType::FP32, DType::FP16] {
            let model = load(&gpu, &dir, dtype);
            on_each_product(&gpu, |products, bound| {
                // Token by token as far as into the second page.
                for (n, chunk) in [(TOKENS, TOKENS), (TOKENS, 33), (PAGE + 6, 1)] {
                    let got = logits(&gpu, &model, &want.ids[0][..n], chunk);
                    let dir = dir.display();
                    let label = format!("{dir}, {dtype:?}, {products}, {n} by {chunk}");
                    assert_near(&label, &got, &want.logits[0][..n * VOCAB], bound);
                }
            });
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
        let model = load(&gpu, &dir, DType::Q4);
        on_each_product(&gpu, |products, bound| {
            let got = logits(&gpu, &model, &want.ids[0], 40);
            let label = format!("{}, 4 bits, {products}", dir.display());
            assert_near(&label, &got, &want.logits_q4, bound);
        });
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn routers_and_steering_projections_stay_in_f32() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        for dtype in [DType::FP16, DType::Q4] {
            let model = load(&gpu, &dir, dtype);
            for (l, layer) in model.layers.iter().enumerate() {
                let label = format!("{}, {dtype:?}, layer {l}", dir.display());
                if let Mixer::Delta(delta) = &layer.mixer {
                    assert_eq!(delta.in_ba.weight.data.dtype, DType::FP32, "{label}");
                }
                if let FeedForward::Experts(experts) = &layer.mlp {
                    assert_eq!(experts.router.weight.data.dtype, DType::FP32, "{label}");
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn texts_side_by_side_and_from_kept_places_give_what_the_reference_gives() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    for dir in dirs {
        let (want, model) = (expected(&dir), load(&gpu, &dir, DType::FP32));
        side_by_side_and_from_kept_places(&gpu, &model, &want, &dir.display().to_string());
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_step_gives_the_last_row_or_none_as_its_parts_ask() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    for dir in dirs {
        let (want, model) = (expected(&dir), load(&gpu, &dir, DType::FP32));
        the_last_row_or_none_as_asked(&gpu, &model, &want, &dir.display().to_string());
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_step_over_states_runs_again_but_is_not_taken_in_part() {
    let Some(dir) = dense() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let (want, model) = (expected(&dir), load(&gpu, &dir, DType::FP32));
    let mut cache = cache(&gpu, &model, DType::FP32);
    let ids = &want.ids[0];
    let mut sequence = cache.begin(&gpu.engine, ids, TOKENS).unwrap().sequence;
    let run = |sequence: &mut Sequence, ids: &[u32], cache: &mut Conversations| {
        let mut parts = [Part {
            sequence,
            ids,
            logits: Wanted::All,
        }];
        cache.run(&model, &gpu.engine, &mut parts)
    };
    run(&mut sequence, &ids[..5], &mut cache).unwrap();
    cache.advance(&mut sequence, &ids[..5]).unwrap();
    run(&mut sequence, &ids[5..10], &mut cache).unwrap();
    let again = run(&mut sequence, &ids[5..10], &mut cache)
        .unwrap()
        .unwrap();
    let got = pollster::block_on(again.data.to_vec(&gpu.ctx)).unwrap();
    let rows = 5 * VOCAB..10 * VOCAB;
    assert_near("a step again", &got, &want.logits[0][rows], F32_BOUND);
    cache.advance(&mut sequence, &ids[5..8]).unwrap();
    let refused = run(&mut sequence, &ids[8..10], &mut cache);
    let err = refused.expect_err("the state has gone through 10 tokens");
    assert!(err.contains("cannot be taken in part"), "{err}");
}

/// A later prompt would go on from a state that is not there.
#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_state_whose_copy_was_lost_is_not_kept() {
    let Some(dir) = dense() else {
        return;
    };
    let gpu = common::gpu();
    let (want, model) = (expected(&dir), load(&gpu, &dir, DType::FP32));
    let mut cache = cache(&gpu, &model, DType::FP32);
    let ids = &want.ids[0];
    for lost in [true, false] {
        let begun = cache.begin(&gpu.engine, ids, TOKENS).unwrap();
        let mut sequence = begun.sequence;
        assert!(sequence.is_empty());
        let mut parts = [Part {
            sequence: &mut sequence,
            ids: &ids[..10],
            logits: Wanted::Last,
        }];
        cache.run(&model, &gpu.engine, &mut parts).unwrap();
        cache.advance(&mut sequence, &ids[..10]).unwrap();
        gpu.ctx.flush();
        let errors = gpu.ctx.watch_errors();
        if lost {
            // wgpu drops the copy with what waits in front of it.
            let too_large = gpu.ctx.device.limits().max_buffer_size as usize / 4 + 1024;
            let refused = UnifiedTensor::empty_unpooled(&gpu.ctx, &[too_large], DType::FP32);
            let out = UnifiedTensor::empty(&gpu.ctx, &[1]);
            gpu.ctx
                .copy_buffer_range(refused.buffer(), 0, out.buffer(), 0, 4);
        }
        cache.keep(&gpu.engine, &sequence);
        assert_eq!(errors.finish().is_err(), lost);
        // To keep it took more places, and the sequence goes on from its own state.
        let mut parts = [Part {
            sequence: &mut sequence,
            ids: &ids[10..20],
            logits: Wanted::All,
        }];
        let logits = cache.run(&model, &gpu.engine, &mut parts).unwrap().unwrap();
        let got = pollster::block_on(logits.data.to_vec(&gpu.ctx)).unwrap();
        let rows = 10 * VOCAB..20 * VOCAB;
        assert_near("after it", &got, &want.logits[0][rows], F32_BOUND);
        cache.finish(sequence);
    }
    let next = cache.begin(&gpu.engine, ids, TOKENS).unwrap().sequence;
    assert_eq!(next.len(), 10);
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
    gpu.engine.set_coop_routed(false);
    let ids = [1, 2, 3, 4, 5, 6, 7, 8];
    let got = logits(&gpu, &load(&gpu, &dir, DType::Q8), &ids, ids.len());
    let model = load(&gpu, decoded_from_8_bits(&dir).path(), DType::FP32);
    let want = logits(&gpu, &model, &ids, ids.len());
    let want: Vec<f64> = want.into_iter().map(f64::from).collect();
    assert_near("8 bits", &got, &want, F32_BOUND);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_head_in_parts_gives_the_logits_of_the_whole() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    // One of them has a head of its own, another the token table for its head.
    for dir in dirs {
        let want = expected(&dir);
        // Room for 128 of the 300 rows of 64 values.
        let parts = |b: Lfm2ModelBuilder<'_>, text: &Qwen35TextConfig| {
            b.build_qwen35_with(text, 128 * 64 * 4)
        };
        let model = try_build(&gpu, &dir, parts).unwrap();
        assert_eq!(model.lm_head.len(), 3);
        // Each part is one binding, not the whole.
        assert_eq!(model.logits_width(), Some(128));
        let got = logits(&gpu, &model, &want.ids[0][..6], 6);
        let label = format!("{}, a head in parts", dir.display());
        assert_near(&label, &got, &want.logits[0][..6 * VOCAB], F32_BOUND);
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn logits_that_no_buffer_holds_are_refused() {
    let Some(dir) = dense() else {
        return;
    };
    let gpu = common::gpu();
    let mut model = load(&gpu, &dir, DType::FP32);
    // As many parts as one buffer holds for the rows of a step, and one more.
    let rows = 256;
    let most = gpu.ctx.device.limits().max_buffer_size as usize / (rows * VOCAB * 4);
    if most > 1 << 20 {
        eprintln!("skipped: a buffer of this device holds {most} times the logits of a step");
        return;
    }
    let part = model.lm_head.remove(0);
    model.lm_head = (0..=most)
        .map(|_| Linear::new(part.weight.clone()))
        .collect();
    let mut cache = cache(&gpu, &model, DType::FP32);
    let ids = vec![1; rows];
    let mut sequence = cache.begin(&gpu.engine, &ids, rows).unwrap().sequence;
    let mut parts = [Part {
        sequence: &mut sequence,
        ids: &ids,
        logits: Wanted::All,
    }];
    let refused = cache.run(&model, &gpu.engine, &mut parts);
    let err = refused.expect_err("the logits are larger than a buffer");
    assert!(err.contains("one buffer of this device"), "{err}");
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn a_conversation_is_not_longer_than_the_checkpoint_allows() {
    let Some(dir) = dense() else {
        return;
    };
    let short = changed(&dir, |config, _| {
        config["text_config"]["max_position_embeddings"] = 200.into();
    });
    let gpu = common::gpu();
    let model = load(&gpu, short.path(), DType::FP32);
    assert_eq!(cache(&gpu, &model, DType::FP32).limits().context, 200);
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
fn settings_with_fewer_layers_than_the_weights_hold_are_refused() {
    assert_refused("the weights hold 5 layers", |config, _| {
        config["text_config"]["num_hidden_layers"] = 4.into();
        let kinds = config["text_config"]["layer_types"].as_array_mut();
        kinds.unwrap().pop();
    });
}

/// A tensor of 4 values.
fn extra(name: &str) -> Stored {
    Stored {
        name: name.into(),
        shape: vec![4],
        values: vec![0.0; 4],
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn weights_of_the_text_model_that_nothing_reads_are_refused() {
    let gate = "model.language_model.layers.2.self_attn.gate_proj.weight";
    assert_refused(&format!("does not read {gate}"), |_, tensors| {
        tensors.push(extra(gate));
    });
    // The vision encoder and the head for the token after the next stand beside it.
    let Some(dir) = dense() else {
        return;
    };
    let whole = changed(&dir, |_, tensors| {
        tensors.push(extra("model.visual.blocks.7.norm1.weight"));
        tensors.push(extra("mtp.layers.0.input_layernorm.weight"));
    });
    load(&common::gpu(), whole.path(), DType::FP32);
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn weights_that_are_packed_already_are_refused() {
    assert_refused("already quantized (pre-quantized gptq", |config, _| {
        config["quantization_config"] = serde_json::json!({"quant_method": "gptq", "bits": 4});
    });
    assert_refused("lm_head.weight_packed", |_, tensors| {
        let head = tensors.iter_mut().find(|t| t.name == "lm_head.weight");
        head.unwrap().name += "_packed";
    });
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn layers_that_the_kernels_do_not_take_are_refused_before_the_weights_are_read() {
    let Some(dirs) = fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let (config, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&dir).unwrap();
        let refusal = |config: &Lfm2Config, text: &Qwen35TextConfig| {
            let (ctx, engine) = (gpu.ctx.clone(), gpu.engine.clone());
            let builder = Lfm2ModelBuilder::new(ctx, engine, &weights, config.clone());
            builder.build_qwen35(text).err().unwrap().to_string()
        };
        // Four query heads cannot share three key-value heads.
        let mut heads = config.clone();
        heads.num_key_value_heads = Some(3);
        let err = refusal(&heads, &text);
        assert!(err.contains("3 key-value heads"), "{err}");
        let mut turned = text.clone();
        turned.rotary_dim = 34;
        let err = refusal(&config, &turned);
        assert!(err.contains("turn 34 of the 32 values"), "{err}");
        if let Some(experts) = text.experts {
            let mut text = text.clone();
            text.experts = Some(ExpertsConfig {
                count: 300,
                ..experts
            });
            let err = refusal(&config, &text);
            assert!(err.contains("at most 16 of 256 experts"), "{err}");
        }
        if let Some(delta) = text.delta {
            let mut text = text.clone();
            text.delta = Some(DeltaNetConfig {
                key_dim: 14,
                ..delta
            });
            let err = refusal(&config, &text);
            assert!(err.contains("a multiple of 4 values"), "{err}");
        }
        assert!(weights.tensors_read().is_empty());
    }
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
