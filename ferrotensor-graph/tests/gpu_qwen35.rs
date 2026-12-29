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
//!
//! `FERROTENSOR_QWEN35_CHECKPOINT` names a released checkpoint, and
//! `FERROTENSOR_QWEN35_EXPECTED` the file that the script wrote for it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;

use common::Gpu;
use ferrotensor_backend::q4::{dequantize, quantize_rows, Q4Group};
use ferrotensor_backend::{q8, DType, PAGE};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_graph::qwen35::Qwen35Model;
use ferrotensor_loader::qwen35_config::load_qwen35_config;
use ferrotensor_loader::WeightsContext;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use std::path::{Path, PathBuf};

/// The model of `dir` with its weights in f32, in f16 or in 4 bits.
fn load(gpu: &Gpu, dir: &Path, dtype: DType) -> Qwen35Model {
    let (config, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_f16_weights(dtype == DType::FP16)
        .with_q4_weights(dtype == DType::Q4)
        .build_qwen35(&text)
        .unwrap()
}

/// Writes the checkpoint of `dir` to `to` with the weights that a build in 4 bits rounds
/// replaced by what these decode to.
fn write_decoded(dir: &Path, to: &Path) {
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let group = Q4Group::DEFAULT;
    let mut tensors = Vec::new();
    for (name, view) in file.tensors() {
        let shape = view.shape().to_vec();
        let values = view.data().as_chunks::<4>().0.iter();
        let mut values: Vec<f32> = values.map(|b| f32::from_le_bytes(*b)).collect();
        // The projections that steer a recurrent layer and the routers stay as they are.
        let steers = [
            "in_proj_a.",
            "in_proj_b.",
            ".gate.",
            "expert_gate.",
            "conv1d.",
        ];
        let kept = shape.len() < 2 || steers.iter().any(|part| name.contains(part));
        if name.contains(".layers.") && !kept {
            // The experts of a layer in one tensor stand one below the other.
            let cols = *shape.last().unwrap();
            let rows = values.len() / cols;
            let words = quantize_rows(&values, rows, cols, group).unwrap();
            let by_input = dequantize(&words, cols, rows, group);
            values = (0..values.len())
                .map(|i| by_input[(i % cols) * rows + i / cols])
                .collect();
        }
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.push((name, shape, data));
    }
    let views = tensors.iter().map(|(name, shape, data)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), data).unwrap();
        (name.clone(), view)
    });
    safetensors::serialize_to_file(views, &None, &to.join("model.safetensors")).unwrap();
    std::fs::copy(dir.join("config.json"), to.join("config.json")).unwrap();
}

/// Writes the checkpoint of `dir` to `to` with every weight that `with_q8_weights(true)`
/// quantizes replaced by its exact Q8-decoded values.
fn write_decoded_q8(dir: &Path, to: &Path) {
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors = Vec::new();
    for (name, view) in file.tensors() {
        let shape = view.shape().to_vec();
        let values = view.data().as_chunks::<4>().0.iter();
        let mut values: Vec<f32> = values.map(|b| f32::from_le_bytes(*b)).collect();
        let steers = [
            "in_proj_a.",
            "in_proj_b.",
            ".gate.",
            "expert_gate.",
            "conv1d.",
            "embed_tokens.",
        ];
        let quantised = shape.len() == 2
            && (name.contains(".layers.") || name == "lm_head.weight")
            && !steers.iter().any(|part| name.contains(part));
        if quantised {
            let (rows, cols) = (shape[0], shape[1]);
            let words = q8::quantize_rows(&values, rows, cols).unwrap();
            let by_input = q8::dequantize(&words, cols, rows);
            values = (0..values.len())
                .map(|i| by_input[(i % cols) * rows + i / cols])
                .collect();
        }
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.push((name, shape, data));
    }
    let views = tensors.iter().map(|(name, shape, data)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), data).unwrap();
        (name.clone(), view)
    });
    safetensors::serialize_to_file(views, &None, &to.join("model.safetensors")).unwrap();
    std::fs::copy(dir.join("config.json"), to.join("config.json")).unwrap();
}

struct ExpectedLogits {
    ids: Vec<u32>,
    logits: Vec<f64>,
    q4: Option<(Vec<f64>, f64)>,
}

/// The token ids, the f64 logits (`[rows, vocab]`), and optional f64 logits plus
/// reference-f32 error for the Q4-decoded weights that the script wrote.
fn expected_with_q4(path: &Path) -> ExpectedLogits {
    let bytes = std::fs::read(path).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let values = |name: &str| {
        let data = file.tensor(name).unwrap().data().to_vec();
        data.as_chunks::<8>().0.to_vec()
    };
    let ids = values("ids").into_iter().map(i64::from_le_bytes);
    let logits = values("logits").into_iter().map(f64::from_le_bytes);
    let q4 = file.tensor("logits_q4").ok().map(|t| {
        let vals: Vec<f64> = t
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect();
        let ref_f32_rel = file
            .tensor("q4_f32_rel")
            .ok()
            .and_then(|r| r.data().as_chunks::<8>().0.first().copied())
            .map_or(0.0, f64::from_le_bytes);
        (vals, ref_f32_rel)
    });
    ExpectedLogits {
        ids: ids.map(|id| id as u32).collect(),
        logits: logits.collect(),
        q4,
    }
}

/// The token ids and the logits (`[rows, vocab]`) that the script wrote.
fn expected(path: &Path) -> (Vec<u32>, Vec<f64>) {
    let exp = expected_with_q4(path);
    (exp.ids, exp.logits)
}

/// The logits of `ids`, run in steps of `chunk`: of every token, or of the last.
fn logits(gpu: &Gpu, model: &Qwen35Model, ids: &[u32], chunk: usize, wanted: Wanted) -> Vec<f32> {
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
    while sequence.len() < ids.len() {
        let at = sequence.len();
        let part = &ids[at..ids.len().min(at + chunk)];
        let ends = at + part.len() == ids.len();
        let mut parts = [Part {
            sequence: &mut sequence,
            ids: part,
            logits: match wanted {
                Wanted::Last if !ends => Wanted::None,
                wanted => wanted,
            },
        }];
        if let Some(logits) = cache.run(model, &gpu.engine, &mut parts).unwrap() {
            all.extend(pollster::block_on(logits.data.to_vec(&gpu.ctx)).unwrap());
        }
        cache.advance(&mut sequence, part).unwrap();
    }
    all
}

fn qwen35_fixtures() -> Option<Vec<PathBuf>> {
    let dirs = support::fixture_dirs("FERROTENSOR_QWEN35_TINY_FIXTURE")?;
    for dir in &dirs {
        assert!(
            dir.join("config.json").is_file(),
            "missing config.json in {}",
            dir.display()
        );
        assert!(
            dir.join("expected.safetensors").is_file(),
            "missing expected.safetensors in {}",
            dir.display()
        );
    }
    Some(dirs)
}

fn dense_stateful_fixture(dirs: &[PathBuf]) -> &PathBuf {
    dirs.iter()
        .find(|d| {
            load_qwen35_config(&d.join("config.json")).is_ok_and(|(_, t)| {
                t.recurrent.iter().any(|&r| r) && t.delta.is_some() && t.experts.is_none()
            })
        })
        .expect("FERROTENSOR_QWEN35_TINY_FIXTURE must include a dense stateful qwen3_5 fixture")
}

/// Reference head reordering matching `model_builder/qwen35.rs::paired`.
fn paired_order(head_dim: usize, rotary: usize) -> Vec<usize> {
    let (turned, still) = (rotary / 2, (head_dim - rotary) / 2);
    let half = |first: usize, rest: usize| (first..first + turned).chain(rest..rest + still);
    half(0, rotary)
        .chain(half(turned, rotary + still))
        .collect()
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn small_models_give_what_the_reference_gives() {
    let Some(dirs) = qwen35_fixtures() else {
        return;
    };
    let gpu = common::gpu();
    for dir in dirs {
        let ExpectedLogits {
            ids,
            logits: want,
            q4: want_q4,
        } = expected_with_q4(&dir.join("expected.safetensors"));
        let vocab = want.len() / ids.len();
        let model = load(&gpu, &dir, DType::FP32);
        // Full-sequence pass and 33-token chunked pass span all tokens (300 tokens = 3 KV pages).
        for chunk in [ids.len(), 33] {
            let got = logits(&gpu, &model, &ids, chunk, Wanted::All);
            let rel = support::max_rel_diff_f64(&got, &want, 1e-12);
            eprintln!(
                "{}, {} tokens, steps of {chunk}: rel {rel:.2e}",
                dir.display(),
                ids.len()
            );
            // The reference itself in f32 is 1.1e-5 off its f64 logits for the first.
            assert!(
                rel < 3e-5,
                "{}, steps of {chunk}: rel {rel:.2e} >= 3e-5",
                dir.display()
            );
        }
        // Single-token decode over the opening tokens.
        let short_n = ids.len().min(90);
        let got_short = logits(&gpu, &model, &ids[..short_n], 1, Wanted::All);
        let rel_short = support::max_rel_diff_f64(&got_short, &want[..short_n * vocab], 1e-12);
        eprintln!(
            "{}, {short_n} tokens, steps of 1: rel {rel_short:.2e}",
            dir.display()
        );
        assert!(
            rel_short < 3e-5,
            "{}, steps of 1: rel {rel_short:.2e} >= 3e-5",
            dir.display()
        );
        // Single-token decode crossing a KV page boundary (PAGE = 128) when the fixture spans > 1 page.
        if ids.len() >= PAGE + 8 {
            let prefill = PAGE - 2;
            let end = PAGE + 6;
            let limits = CacheLimits {
                bytes: 1 << 30,
                context: end,
                chunk: prefill,
                dtype: DType::FP32,
                max_states: None,
            };
            let mut cache = Conversations::new(&model, &gpu.engine, limits).unwrap();
            let mut seq = cache.begin(&gpu.engine, &ids[..end], end).unwrap().sequence;
            let mut parts = [Part {
                sequence: &mut seq,
                ids: &ids[..prefill],
                logits: Wanted::None,
            }];
            cache.run(&model, &gpu.engine, &mut parts).unwrap();
            cache.advance(&mut seq, &ids[..prefill]).unwrap();
            let mut tail = Vec::new();
            for pos in prefill..end {
                let mut parts = [Part {
                    sequence: &mut seq,
                    ids: &ids[pos..pos + 1],
                    logits: Wanted::Last,
                }];
                let out = cache.run(&model, &gpu.engine, &mut parts).unwrap().unwrap();
                tail.extend(pollster::block_on(out.data.to_vec(&gpu.ctx)).unwrap());
                cache.advance(&mut seq, &ids[pos..pos + 1]).unwrap();
            }
            let rel_page =
                support::max_rel_diff_f64(&tail, &want[prefill * vocab..end * vocab], 1e-12);
            eprintln!(
                "{}, 1-token across page boundary ({prefill}..{end}): rel {rel_page:.2e}",
                dir.display()
            );
            assert!(
                rel_page < 3e-5,
                "{}, 1-token across page boundary: rel {rel_page:.2e} >= 3e-5",
                dir.display()
            );
        }
        // In 4 bits it is the model whose weights are those that the 4 bits decode to.
        let whole = |model: &Qwen35Model| logits(&gpu, model, &ids, 40, Wanted::All);
        let model = load(&gpu, &dir, DType::Q4);
        let got = whole(&model);
        if let Some((ref want_q4, ref_f32_rel)) = want_q4 {
            let ours_rel = support::max_rel_diff_f64(&got, want_q4, 1e-12);
            if model.has_experts() {
                // Compare Q4 directly against the exact f64 reference of the Q4-decoded
                // weights; the FP32 model stores experts in f16, which would add f16
                // rounding noise on top of the Q4-decoded values.
                let limit = (2.0 * ref_f32_rel).max(3e-5);
                eprintln!(
                    "{}, 4 bits vs f64: ref_f32_vs_f64={ref_f32_rel:.3e}, ours_vs_f64={ours_rel:.3e}, limit={limit:.3e}",
                    dir.display()
                );
                assert!(
                    ours_rel <= limit,
                    "{}, 4 bits vs f64: ours_vs_f64={ours_rel:.3e} > limit {limit:.3e} (ref_f32_vs_f64={ref_f32_rel:.3e})",
                    dir.display()
                );
            } else {
                // Ground the dense 4-bit limit in twice the ordinary f32 error on the exact
                // same decoded weights (max of GPU FP32 and transformers f32 vs f64).
                let decoded = common::TempDir::new("qwen35");
                write_decoded(&dir, decoded.path());
                let same = load(&gpu, decoded.path(), DType::FP32);
                let ordinary = whole(&same);
                let ordinary_rel = support::max_rel_diff_f64(&ordinary, want_q4, 1e-12);
                let baseline = ordinary_rel.max(ref_f32_rel);
                let limit = (2.0 * baseline).max(1e-6);
                eprintln!(
                    "{}, 4 bits vs f64: ordinary_gpu_vs_f64={ordinary_rel:.3e}, ref_f32_vs_f64={ref_f32_rel:.3e}, ours_vs_f64={ours_rel:.3e}, limit={limit:.3e}",
                    dir.display()
                );
                assert!(
                    ours_rel <= limit,
                    "{}, 4 bits vs f64: ours_vs_f64={ours_rel:.3e} > limit {limit:.3e} (ordinary_gpu_vs_f64={ordinary_rel:.3e}, ref_f32_vs_f64={ref_f32_rel:.3e})",
                    dir.display()
                );
            }
        } else {
            let decoded = common::TempDir::new("qwen35");
            write_decoded(&dir, decoded.path());
            let same = load(&gpu, decoded.path(), DType::FP32);
            let want: Vec<f64> = whole(&same).into_iter().map(f64::from).collect();
            let rel = support::max_rel_diff_f64(&got, &want, 1e-12);
            eprintln!("{}, 4 bits: rel {rel:.2e}", dir.display());
            let bound = if model.has_experts() { 5e-3 } else { 3e-5 };
            assert!(
                rel < bound,
                "{}, 4 bits: rel {rel:.2e} >= {bound:.2e}",
                dir.display()
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN35_CHECKPOINT and FERROTENSOR_QWEN35_EXPECTED"]
fn a_released_checkpoint_gives_what_the_reference_gives() {
    let (dir, file) = match (
        std::env::var_os("FERROTENSOR_QWEN35_CHECKPOINT"),
        std::env::var_os("FERROTENSOR_QWEN35_EXPECTED"),
    ) {
        (Some(dir), Some(file)) => (PathBuf::from(dir), PathBuf::from(file)),
        (None, None) => {
            eprintln!(
                "skipped: FERROTENSOR_QWEN35_CHECKPOINT and FERROTENSOR_QWEN35_EXPECTED are not set"
            );
            return;
        }
        (Some(_), None) => {
            panic!("FERROTENSOR_QWEN35_CHECKPOINT is set without FERROTENSOR_QWEN35_EXPECTED")
        }
        (None, Some(_)) => {
            panic!("FERROTENSOR_QWEN35_EXPECTED is set without FERROTENSOR_QWEN35_CHECKPOINT")
        }
    };
    assert!(
        dir.is_dir(),
        "FERROTENSOR_QWEN35_CHECKPOINT is not a directory: {}",
        dir.display()
    );
    assert!(
        file.is_file(),
        "FERROTENSOR_QWEN35_EXPECTED is not a file: {}",
        file.display()
    );
    let gpu = common::gpu();
    let (ids, want) = expected(&file);
    for dtype in [DType::FP32, DType::FP16] {
        let model = load(&gpu, &dir, dtype);
        let start = std::time::Instant::now();
        let got = logits(&gpu, &model, &ids, 512, Wanted::Last);
        let mut best: Vec<(usize, f32)> = got.iter().copied().enumerate().collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1));
        let rel = support::max_rel_diff_f64(&got, &want, 1e-12);
        eprintln!(
            "{dtype:?}: rel {rel:.2e} of the reference, {:.1} s, best {:?}",
            start.elapsed().as_secs_f32(),
            &best[..5]
        );
        // The checkpoint is in bf16, so f16 weights lose nothing but the smallest values.
        assert!(rel < 1e-3, "released {dtype:?}: rel {rel:.2e} >= 1e-3");
        let first = (0..want.len()).max_by(|&a, &b| want[a].total_cmp(&want[b]));
        assert_eq!(Some(best[0].0), first, "the next token");
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_attention_bias_loads_all_projections() {
    use ferrotensor_graph::qwen35::Mixer;

    let Some(dirs) = qwen35_fixtures() else {
        return;
    };
    let dir = dense_stateful_fixture(&dirs);
    let gpu = common::gpu();

    // Build a checkpoint with attention_bias: true and strictly unique per-row biases on q, k, v, o.
    let biased = common::TempDir::new("qwen35-bias");
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = file
        .tensors()
        .into_iter()
        .map(|(n, v)| (n, v.shape().to_vec(), v.data().to_vec()))
        .collect();
    let mut cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let text_obj = if cfg.get("text_config").is_some() {
        cfg["text_config"].as_object_mut().unwrap()
    } else {
        cfg.as_object_mut().unwrap()
    };
    text_obj.insert("attention_bias".into(), serde_json::json!(true));
    let extra: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .filter_map(|(name, shape, _)| {
            let prefix = name.strip_suffix(".weight")?;
            if prefix.contains(".self_attn.")
                && (prefix.ends_with(".q_proj")
                    || prefix.ends_with(".k_proj")
                    || prefix.ends_with(".v_proj")
                    || prefix.ends_with(".o_proj"))
            {
                let len = shape[0];
                let bias: Vec<f32> = (0..len).map(|i| 0.01 * (i as f32 + 1.0)).collect();
                let raw: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
                Some((format!("{prefix}.bias"), vec![len], raw))
            } else {
                None
            }
        })
        .collect();
    assert!(!extra.is_empty());
    tensors.extend(extra);
    let views = tensors.iter().map(|(n, s, d)| {
        (
            n.clone(),
            TensorView::new(Dtype::F32, s.clone(), d).unwrap(),
        )
    });
    safetensors::serialize_to_file(views, &None, &biased.path().join("model.safetensors")).unwrap();
    std::fs::write(
        biased.path().join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let (_, text_cfg) = load_qwen35_config(&biased.path().join("config.json")).unwrap();
    let model = load(&gpu, biased.path(), DType::FP32);
    let attn = model
        .layers
        .iter()
        .find_map(|l| match &l.mixer {
            Mixer::Attention(a) => Some(a),
            Mixer::Delta(_) => None,
        })
        .unwrap();
    let q_vals =
        pollster::block_on(attn.q_proj.bias.as_ref().unwrap().data.to_vec(&gpu.ctx)).unwrap();
    let k_vals =
        pollster::block_on(attn.k_proj.bias.as_ref().unwrap().data.to_vec(&gpu.ctx)).unwrap();
    let v_vals =
        pollster::block_on(attn.v_proj.bias.as_ref().unwrap().data.to_vec(&gpu.ctx)).unwrap();
    let o_vals =
        pollster::block_on(attn.o_proj.bias.as_ref().unwrap().data.to_vec(&gpu.ctx)).unwrap();

    // Verify exact per-head paired(head_dim, rotary_dim) ordering for Q and K biases,
    // exact head-strided gate bias values, and exact V and O bias values.
    let order = paired_order(attn.head_dim, text_cfg.rotary_dim);
    let q_dim = attn.head_dim * (1 + usize::from(text_cfg.gated));
    let expected_q: Vec<f32> = (0..attn.n_heads)
        .flat_map(|h| {
            order
                .iter()
                .map(move |&i| 0.01 * ((h * q_dim + i) as f32 + 1.0))
        })
        .collect();
    assert_eq!(q_vals.len(), expected_q.len());
    for (idx, (&got, &want)) in q_vals.iter().zip(&expected_q).enumerate() {
        assert!(
            (got - want).abs() < 1e-6,
            "q_proj.bias[{idx}] = {got}, want {want} (head/rotary order mismatch)"
        );
    }
    let expected_k: Vec<f32> = (0..attn.num_kv_heads)
        .flat_map(|h| {
            order
                .iter()
                .map(move |&i| 0.01 * ((h * attn.head_dim + i) as f32 + 1.0))
        })
        .collect();
    assert_eq!(k_vals.len(), expected_k.len());
    for (idx, (&got, &want)) in k_vals.iter().zip(&expected_k).enumerate() {
        assert!(
            (got - want).abs() < 1e-6,
            "k_proj.bias[{idx}] = {got}, want {want} (head/rotary order mismatch)"
        );
    }
    if let Some(gate) = &attn.out_gate {
        let gate_vals =
            pollster::block_on(gate.bias.as_ref().unwrap().data.to_vec(&gpu.ctx)).unwrap();
        let expected_gate: Vec<f32> = (0..attn.n_heads)
            .flat_map(|h| {
                (attn.head_dim..2 * attn.head_dim)
                    .map(move |i| 0.01 * ((h * q_dim + i) as f32 + 1.0))
            })
            .collect();
        assert_eq!(gate_vals.len(), expected_gate.len());
        for (idx, (&got, &want)) in gate_vals.iter().zip(&expected_gate).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "out_gate.bias[{idx}] = {got}, want {want}"
            );
        }
    }
    for (label, vals) in [("v_proj", &v_vals), ("o_proj", &o_vals)] {
        for (idx, &got) in vals.iter().enumerate() {
            let want = 0.01 * (idx as f32 + 1.0);
            assert!(
                (got - want).abs() < 1e-6,
                "{label}.bias[{idx}] = {got}, want {want}"
            );
        }
    }

    // Forward pass runs cleanly with all biases loaded and differs from the unbiased model.
    let unbiased = load(&gpu, dir, DType::FP32);
    let a = logits(&gpu, &model, &[1, 2, 3, 4], 4, Wanted::Last);
    let b: Vec<f64> = logits(&gpu, &unbiased, &[1, 2, 3, 4], 4, Wanted::Last)
        .into_iter()
        .map(f64::from)
        .collect();
    let rel = support::max_rel_diff_f64(&a, &b, 1e-12);
    assert!(
        rel.is_finite() && rel > 1e-4,
        "biases must affect logits (rel={rel})"
    );

    // Missing bias when config sets attention_bias: true must be refused.
    let missing_bias = common::TempDir::new("qwen35-missing-bias");
    std::fs::copy(
        dir.join("model.safetensors"),
        missing_bias.path().join("model.safetensors"),
    )
    .unwrap();
    std::fs::write(
        missing_bias.path().join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let (config, text) = load_qwen35_config(&missing_bias.path().join("config.json")).unwrap();
    assert!(text.attention_bias);
    let mut weights = WeightsContext::new();
    weights.load_model_dir(missing_bias.path()).unwrap();
    let res = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_qwen35(&text);
    assert!(
        res.is_err(),
        "attention_bias: true with missing bias tensors must be refused"
    );
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_builder_refuses_untied_head_short_recurrent_and_bad_quant() {
    use ferrotensor_graph::model_builder::Q4Selection;

    let Some(dirs) = qwen35_fixtures() else {
        return;
    };
    let dir = dense_stateful_fixture(&dirs);
    let gpu = common::gpu();

    // Untied checkpoint missing lm_head.weight must be refused.
    {
        let untied = common::TempDir::new("qwen35-untied");
        let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
        let file = SafeTensors::deserialize(&bytes).unwrap();
        let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = file
            .tensors()
            .into_iter()
            .filter(|(n, _)| n != "lm_head.weight")
            .map(|(n, v)| (n, v.shape().to_vec(), v.data().to_vec()))
            .collect();
        let views = tensors.iter().map(|(n, s, d)| {
            (
                n.clone(),
                TensorView::new(Dtype::F32, s.clone(), d).unwrap(),
            )
        });
        safetensors::serialize_to_file(views, &None, &untied.path().join("model.safetensors"))
            .unwrap();
        std::fs::copy(dir.join("config.json"), untied.path().join("config.json")).unwrap();
        let (config, text) = load_qwen35_config(&untied.path().join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_model_dir(untied.path()).unwrap();
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .build_qwen35(&text)
            .err()
            .expect("untied missing lm_head must fail")
            .to_string();
        assert!(err.contains("lm_head.weight"), "{err}");
    }

    // Short text.recurrent and recurrent without delta must be refused.
    {
        let (config, mut text) = load_qwen35_config(&dir.join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir).unwrap();
        text.recurrent.truncate(1);
        let err = Lfm2ModelBuilder::new(
            gpu.ctx.clone(),
            gpu.engine.clone(),
            &weights,
            config.clone(),
        )
        .build_qwen35(&text)
        .err()
        .expect("short recurrent list must fail")
        .to_string();
        assert!(err.contains("recurrent layer list"), "{err}");

        let (_, mut no_delta) = load_qwen35_config(&dir.join("config.json")).unwrap();
        no_delta.delta = None;
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .build_qwen35(&no_delta)
            .err()
            .expect("recurrent without delta must fail")
            .to_string();
        assert!(err.contains("DeltaNet"), "{err}");
    }

    // Q8+Q4 together, unmatched Q4 selection, and Q8 accuracy / unavailability refusal.
    {
        let (config, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir).unwrap();
        let both = Lfm2ModelBuilder::new(
            gpu.ctx.clone(),
            gpu.engine.clone(),
            &weights,
            config.clone(),
        )
        .with_q8_weights(true)
        .with_q4_weights(true)
        .build_qwen35(&text)
        .err()
        .expect("Q8 + Q4 must be refused")
        .to_string();
        assert!(both.contains("cannot be combined"), "{both}");

        let empty_q4 = Lfm2ModelBuilder::new(
            gpu.ctx.clone(),
            gpu.engine.clone(),
            &weights,
            config.clone(),
        )
        .with_q4_selection(Q4Selection {
            modules: vec!["no_such_module_xyz".into()],
            skip: vec![],
            group: Q4Group::DEFAULT,
        })
        .build_qwen35(&text)
        .err()
        .expect("unmatched Q4 filter must fail")
        .to_string();
        assert!(empty_q4.contains("matches no linear weight"), "{empty_q4}");

        let q8_res = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .with_q8_weights(true)
            .build_qwen35(&text);
        if gpu.engine.q8_available(&gpu.ctx) {
            let q8_model = q8_res.expect("Q8 dense build must succeed when kernel is available");
            let sample = [1u32, 2, 3, 4, 5, 6, 7, 8];
            let got = logits(&gpu, &q8_model, &sample, sample.len(), Wanted::All);
            // Compare Q8 logits against the exact decoded-Q8 f32 reference model
            // (matching how 4-bit weights are checked in small_models_give_what_the_reference_gives).
            let decoded = common::TempDir::new("qwen35-q8-decoded");
            write_decoded_q8(dir, decoded.path());
            let decoded_model = load(&gpu, decoded.path(), DType::FP32);
            let want_decoded: Vec<f64> =
                logits(&gpu, &decoded_model, &sample, sample.len(), Wanted::All)
                    .into_iter()
                    .map(f64::from)
                    .collect();
            let rel_decoded = support::max_rel_diff_f64(&got, &want_decoded, 1e-12);
            eprintln!("{}, 8 bits: rel {rel_decoded:.2e}", dir.display());
            assert!(
                rel_decoded < 3e-5,
                "Q8 dense logits must match decoded-Q8 f32 reference (rel {rel_decoded:.2e} >= 3e-5)"
            );
        } else {
            let err = q8_res
                .err()
                .expect("Q8 build must fail up front when unavailable")
                .to_string();
            assert!(err.contains("not available on this device"), "{err}");
        }
    }

    // Q8 must be refused on MoE checkpoints as well.
    if let Some(moe_dir) = dirs.iter().find(|d| {
        load_qwen35_config(&d.join("config.json"))
            .map(|(_, t)| t.experts.is_some())
            .unwrap_or(false)
    }) {
        let (config, text) = load_qwen35_config(&moe_dir.join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_model_dir(moe_dir).unwrap();
        let err = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .with_q8_weights(true)
            .build_qwen35(&text)
            .err()
            .expect("Q8 on MoE must be refused")
            .to_string();
        assert!(
            err.contains("not in 8") || err.contains("not available"),
            "{err}"
        );
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_split_lm_head_and_oversized_logits_guard() {
    use ferrotensor_autograd::Tensor;
    use ferrotensor_backend::UnifiedTensor;
    use ferrotensor_graph::Linear;

    let Some(dirs) = qwen35_fixtures() else {
        return;
    };
    let dir = dense_stateful_fixture(&dirs);
    let gpu = common::gpu();

    let whole_model = load(&gpu, dir, DType::FP32);
    let ids = [1u32, 5, 11, 23, 7, 19];
    let whole_out: Vec<f64> = logits(&gpu, &whole_model, &ids, ids.len(), Wanted::All)
        .into_iter()
        .map(f64::from)
        .collect();

    // Split lm_head into 3 parts to exercise the join_columns path in Qwen35Model::forward_step.
    let mut split_model = load(&gpu, dir, DType::FP32);
    let vocab = split_model.embed_tokens.len();
    let full_w = pollster::block_on(split_model.lm_head[0].weight.data.to_vec(&gpu.ctx)).unwrap();
    let hidden = split_model.lm_head[0].weight.data.shape[0];
    assert_eq!(split_model.lm_head[0].weight.data.shape, [hidden, vocab]);
    let cuts = [0usize, vocab / 3, (2 * vocab) / 3, vocab];
    split_model.lm_head = cuts
        .windows(2)
        .map(|w| {
            let (start, end) = (w[0], w[1]);
            let cols = end - start;
            let mut slice = Vec::with_capacity(hidden * cols);
            for r in 0..hidden {
                slice.extend_from_slice(&full_w[r * vocab + start..r * vocab + end]);
            }
            let tensor = UnifiedTensor::new(&gpu.ctx, &slice, &[hidden, cols]);
            Linear::new(Tensor::frozen(gpu.ctx.clone(), tensor))
        })
        .collect();
    assert_eq!(split_model.lm_head.len(), 3);
    let split_out = logits(&gpu, &split_model, &ids, ids.len(), Wanted::All);
    let rel = support::max_rel_diff_f64(&split_out, &whole_out, 1e-12);
    assert!(
        rel < 1e-5,
        "split lm_head must match single lm_head (rel={rel:.2e})"
    );

    // Split-head limit arithmetic: only the widest part is held to max_storage_buffer_binding_size,
    // while the joined logits buffer is held to max_buffer_size.
    let widest = cuts.windows(2).map(|w| w[1] - w[0]).max().unwrap();
    let rows = 10usize;
    let part_bytes = (rows * widest * 4) as u64;
    let total_bytes = (rows * vocab * 4) as u64;
    assert!(
        total_bytes > part_bytes,
        "split head must have total > widest part"
    );
    assert!(
        split_model
            .check_logits_fit_with(rows, part_bytes, total_bytes)
            .is_ok(),
        "split head must pass when joined logits exceed binding limit but widest part fits"
    );
    let bind_err = split_model
        .check_logits_fit_with(rows, part_bytes - 1, total_bytes)
        .expect_err("widest part past binding limit must be refused");
    assert!(bind_err.contains("storage binding limit"), "{bind_err}");
    let buf_err = split_model
        .check_logits_fit_with(rows, part_bytes, total_bytes - 1)
        .expect_err("joined logits past buffer limit must be refused");
    assert!(buf_err.contains("buffer limit"), "{buf_err}");

    // Live forward_step check: construct a 0-layer model with a wide f16 lm_head part so
    // `Conversations::run` -> `Qwen35Model::forward_step` hits `check_logits_fit` directly
    // against real device limits (this fails if the guard call in `forward_step` is removed).
    let limits = gpu.ctx.device.limits();
    let max_buffer = limits.max_buffer_size;
    let max_binding = limits.max_storage_buffer_binding_size.min(max_buffer);
    let cols = 262_144usize;
    let wide_part = UnifiedTensor::empty_unpooled(&gpu.ctx, &[hidden, cols], DType::FP16);
    let wide_linear = Linear::new(Tensor::frozen(gpu.ctx.clone(), wide_part));
    let mut guard_model = load(&gpu, dir, DType::FP32);
    guard_model.layers.clear();
    guard_model.lm_head = vec![wide_linear];
    let over_bind_rows = (max_binding / (cols as u64 * 4)) as usize + 1;
    if over_bind_rows <= 16_384 {
        let over_ids = vec![0u32; over_bind_rows];
        let mut cache = Conversations::new(
            &guard_model,
            &gpu.engine,
            CacheLimits {
                bytes: 64 << 20,
                context: over_bind_rows,
                chunk: over_bind_rows,
                dtype: DType::FP32,
                max_states: None,
            },
        )
        .unwrap();
        let mut seq = cache
            .begin(&gpu.engine, &over_ids, over_bind_rows)
            .unwrap()
            .sequence;
        let mut parts = [Part {
            sequence: &mut seq,
            ids: &over_ids,
            logits: Wanted::All,
        }];
        let err = cache
            .run(&guard_model, &gpu.engine, &mut parts)
            .expect_err("forward_step must refuse logits exceeding storage binding limit");
        assert!(err.contains("storage binding limit"), "{err}");
    }
    // Also exercise the joined buffer-limit branch through forward_step when max_buffer is
    // within a small multiple of max_binding, reusing the same Arc weight handle (0 extra VRAM).
    let parts_for_buf = (max_buffer / max_binding) as usize + 2;
    let fit_bind_rows = (max_binding / (cols as u64 * 4)) as usize;
    if (1..=16_384).contains(&fit_bind_rows) && parts_for_buf <= 64 {
        let shared_w = guard_model.lm_head[0].weight.clone();
        guard_model.lm_head = (0..parts_for_buf)
            .map(|_| Linear::new(shared_w.clone()))
            .collect();
        let buf_ids = vec![0u32; fit_bind_rows];
        let mut cache = Conversations::new(
            &guard_model,
            &gpu.engine,
            CacheLimits {
                bytes: 64 << 20,
                context: fit_bind_rows,
                chunk: fit_bind_rows,
                dtype: DType::FP32,
                max_states: None,
            },
        )
        .unwrap();
        let mut seq = cache
            .begin(&gpu.engine, &buf_ids, fit_bind_rows)
            .unwrap()
            .sequence;
        let mut parts = [Part {
            sequence: &mut seq,
            ids: &buf_ids,
            logits: Wanted::All,
        }];
        let err = cache
            .run(&guard_model, &gpu.engine, &mut parts)
            .expect_err("forward_step must refuse joined logits exceeding buffer limit");
        assert!(err.contains("buffer limit"), "{err}");
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn qwen35_foreign_cache_sequence_is_refused() {
    use ferrotensor_graph::paged::PagedModel;

    let Some(dirs) = qwen35_fixtures() else {
        return;
    };
    let dir = dense_stateful_fixture(&dirs);
    let gpu = common::gpu();
    let model = load(&gpu, dir, DType::FP32);
    assert!(!model.state_shapes().is_empty());

    let limits = CacheLimits {
        bytes: 64 << 20,
        context: 256,
        chunk: 64,
        dtype: DType::FP32,
        max_states: Some(8),
    };
    let mut cache_a = Conversations::new(&model, &gpu.engine, limits).unwrap();
    let mut cache_b = Conversations::new(&model, &gpu.engine, limits).unwrap();
    let mut seq_a = cache_a.begin(&gpu.engine, &[1, 2, 3], 16).unwrap().sequence;
    let mut seq_b = cache_b.begin(&gpu.engine, &[4, 5, 6], 16).unwrap().sequence;
    let mut p_a = [Part {
        sequence: &mut seq_a,
        ids: &[1, 2, 3],
        logits: Wanted::None,
    }];
    cache_a.run(&model, &gpu.engine, &mut p_a).unwrap();
    cache_a.advance(&mut seq_a, &[1, 2, 3]).unwrap();
    let mut p_b = [Part {
        sequence: &mut seq_b,
        ids: &[4, 5, 6],
        logits: Wanted::None,
    }];
    cache_b.run(&model, &gpu.engine, &mut p_b).unwrap();
    cache_b.advance(&mut seq_b, &[4, 5, 6]).unwrap();

    // Foreign sequence from cache A must be rejected by cache B in run().
    let mut foreign = [Part {
        sequence: &mut seq_a,
        ids: &[7],
        logits: Wanted::Last,
    }];
    let run_err = cache_b
        .run(&model, &gpu.engine, &mut foreign)
        .expect_err("foreign sequence in run must fail");
    assert!(run_err.contains("not begun in this cache"), "{run_err}");

    // Foreign finish() must be a no-op on cache B and leave seq_b healthy.
    let held_b_before = cache_b.book().held();
    cache_b.finish(seq_a);
    assert_eq!(cache_b.book().held(), held_b_before);
    let mut ok_b = [Part {
        sequence: &mut seq_b,
        ids: &[8],
        logits: Wanted::Last,
    }];
    assert!(cache_b
        .run(&model, &gpu.engine, &mut ok_b)
        .unwrap()
        .is_some());
    cache_b.advance(&mut seq_b, &[8]).unwrap();
    cache_b.finish(seq_b);
}
