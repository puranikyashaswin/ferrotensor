//! Frozen base weights stored at 4 bits (`Lfm2ModelBuilder::with_q4_weights`).
//!
//! 4-bit weights change the model, so the reference is not the original
//! checkpoint: it is the same model loaded in f32 from a copy of the
//! checkpoint whose decoder-block weights were replaced on the host by
//! `q4::dequantize(q4::quantize(w))`. The 4-bit model must match that
//! reference to f32 tolerance in logits, loss, LoRA gradients, training
//! and generation. How far either is from the original weights is the
//! quantisation effect; it is printed, not asserted.
//!
//! Most tests need a GPU, so they are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test q4_base_weights -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::memory::wgpu_buffer_size;
use ferrotensor_backend::q4::{Q4Fit, Q4Group};
use ferrotensor_backend::{q4, DType, MemoryCategory, UnifiedTensor};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, Q4Selection};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::memory::{tag_trainable, MemoryRecorder};
use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;

/// File-name suffixes of the weights the builder stores at 4 bits in the
/// tiny Llama-style model (every decoder-block projection; the tied head
/// is not one of them).
const QUANTISED: [&str; 7] = [
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
];

/// Written to the stream directly so it shows in the CI log.
fn report(line: &str) {
    let _ = writeln!(std::io::stderr(), "{line}");
}

fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; data.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Every tensor of `dir/model.safetensors` as `(name, shape, f32 values)`,
/// sorted by name.
fn read_tensors(dir: &Path) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(dir.join("model.safetensors")).expect("read weights");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = st
        .tensors()
        .into_iter()
        .map(|(name, view)| {
            assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name}");
            let values = view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (name, view.shape().to_vec(), values)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Writes `config.json` (copied from `src`) and `tensors` as F32
/// safetensors into `dst`, the way `common::write_tiny_llama` does.
fn write_model(src: &Path, dst: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    std::fs::copy(src.join("config.json"), dst.join("config.json")).expect("copy config");
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(n, s, v)| {
            (
                n.clone(),
                s.clone(),
                v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            )
        })
        .collect();
    let views: HashMap<String, safetensors::tensor::TensorView<'_>> = bytes
        .iter()
        .map(|(n, s, b)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                    .expect("tensor view"),
            )
        })
        .collect();
    let data = safetensors::tensor::serialize(views, &None).expect("serialize");
    std::fs::write(dst.join("model.safetensors"), data).expect("write weights");
}

/// The builder's 4-bit round trip of a PyTorch-order `[out, in]` weight:
/// transposed to the logical `[in, out]`, quantised and decoded there, and
/// transposed back.
fn round_trip(values: &[f32], out: usize, inp: usize, group: Q4Group) -> Vec<f32> {
    round_trip_with(values, out, inp, group, Q4Fit::default())
}

/// [`round_trip`] with the scale and minimum of each group chosen by `fit`.
fn round_trip_with(values: &[f32], out: usize, inp: usize, group: Q4Group, fit: Q4Fit) -> Vec<f32> {
    let logical = transpose(values, out, inp);
    let words = q4::quantize_with(&logical, inp, out, group, fit).expect("quantise");
    transpose(&q4::dequantize(&words, inp, out, group), inp, out)
}

/// Copies the model in `src` to `dst` with every decoder-block projection
/// replaced by its 4-bit round trip; every other tensor is unchanged.
/// Returns how many tensors were replaced.
fn write_dequantised_copy(src: &Path, dst: &Path) -> usize {
    write_dequantised_copy_with(src, dst, Q4Fit::default())
}

/// [`write_dequantised_copy`] with the groups fitted by `fit`.
fn write_dequantised_copy_with(src: &Path, dst: &Path, fit: Q4Fit) -> usize {
    let mut replaced = 0;
    let tensors: Vec<_> = read_tensors(src)
        .into_iter()
        .map(|(name, shape, values)| {
            if QUANTISED.iter().any(|s| name.ends_with(s)) {
                let [out, inp] = shape[..] else {
                    panic!("{name} is not 2-D: {shape:?}");
                };
                replaced += 1;
                let values = round_trip_with(&values, out, inp, Q4Group::DEFAULT, fit);
                (name, shape, values)
            } else {
                (name, shape, values)
            }
        })
        .collect();
    write_model(src, dst, &tensors);
    replaced
}

fn builder<'a>(gpu: &Gpu, weights: &'a WeightsContext, dir: &Path) -> Lfm2ModelBuilder<'a> {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), weights, config)
}

fn load_weights(dir: &Path) -> WeightsContext {
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    weights
}

/// The tiny model in `dir` with LoRA on q/k/v/o and f32 weights, the
/// decoder blocks at 4 bits when `q4`.
fn build(gpu: &Gpu, dir: &Path, q4: bool) -> Lfm2Model {
    let weights = load_weights(dir);
    builder(gpu, &weights, dir)
        .with_lora(lora_config())
        .with_q4_weights(q4)
        .build()
        .expect("build")
}

/// Non-zero LoRA B matrices, so every LoRA A gradient is non-zero too.
fn set_lora_b(gpu: &Gpu, model: &Lfm2Model) {
    let (names, params) = sorted_lora_params(model);
    for (i, (name, t)) in names.iter().zip(&params).enumerate() {
        if !name.ends_with("lora_B.weight") {
            continue;
        }
        let numel = t.data.shape.iter().product();
        let bytes: Vec<u8> = pseudo_random(numel, 1000 + i as u64, 0.1)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        t.data.write_data(&gpu.ctx, &bytes);
    }
}

/// One forward and backward pass: logits, loss and the gradient of every
/// LoRA tensor (sorted by name).
struct Pass {
    logits: Vec<f32>,
    loss: f32,
    grads: Vec<(String, Option<Vec<f32>>)>,
}

/// Runs one row through `forward` or several equally long rows through
/// `forward_batch`, then the loss and its backward pass.
fn pass(gpu: &Gpu, model: &Lfm2Model, rows: &[Vec<u32>], targets: &[Vec<u32>]) -> Pass {
    let logits_t = if rows.len() == 1 {
        model.forward(&gpu.engine, &rows[0], 0, None, None)
    } else {
        let refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
        model.forward_batch(&gpu.engine, &refs)
    };
    let logits = host(gpu, &logits_t);
    let (tensor, loss): (Tensor, f32) = if rows.len() == 1 {
        let mask = vec![1u8; targets[0].len()];
        let l =
            ferrotensor_trainer::masked_cross_entropy(&logits_t, &targets[0], &mask, &gpu.engine)
                .expect("loss");
        (l.tensor, l.value)
    } else {
        let flat: Vec<u32> = targets.iter().flatten().copied().collect();
        let mask = vec![1u8; flat.len()];
        let l = ferrotensor_trainer::masked_cross_entropy_batch(
            &logits_t,
            &flat,
            &mask,
            rows.len(),
            &gpu.engine,
        )
        .expect("loss");
        (l.tensor, l.per_sequence.iter().map(|(v, _)| v).sum())
    };
    tensor.backward(&gpu.engine);
    let (names, params) = sorted_lora_params(model);
    let grads = names
        .into_iter()
        .zip(params)
        .map(|(name, t)| {
            let g = t
                .grad
                .borrow()
                .as_ref()
                .map(|g| pollster::block_on(g.to_vec(&gpu.ctx)).expect("GPU readback"));
            (name, g)
        })
        .collect();
    Pass {
        logits,
        loss,
        grads,
    }
}

/// Largest `|x - y| - rel * |y|` and its index.
fn worst(x: &[f32], y: &[f32], rel: f32) -> (f32, usize) {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(x, y)| (x - y).abs() - rel * y.abs())
        .zip(0..)
        .fold((f32::MIN, 0), |m, (d, i)| if d > m.0 { (d, i) } else { m })
}

fn max_abs_diff(x: &[f32], y: &[f32]) -> f32 {
    x.iter()
        .zip(y)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Asserts the 4-bit pass equals the dequantised-f32 pass to f32
/// tolerance and prints the largest differences.
fn assert_matches(label: &str, q: &Pass, r: &Pass) {
    let (d, at) = worst(&q.logits, &r.logits, 1e-3);
    assert!(
        d <= 1e-4,
        "{label}: logit {at}: 4-bit {} vs dequantised f32 {}",
        q.logits[at],
        r.logits[at]
    );
    assert!(
        (q.loss - r.loss).abs() <= 1e-4 * r.loss.abs(),
        "{label}: loss 4-bit {} vs dequantised f32 {}",
        q.loss,
        r.loss
    );
    assert_eq!(q.grads.len(), LAYERS * 4 * 2, "q/k/v/o adapters, A and B");
    assert_eq!(q.grads.len(), r.grads.len());
    let mut max_grad = 0.0f32;
    for ((name, x), (name_r, y)) in q.grads.iter().zip(&r.grads) {
        assert_eq!(name, name_r);
        let (Some(x), Some(y)) = (x, y) else {
            panic!(
                "{label}: {name}: gradient present 4-bit {}, dequantised f32 {}",
                x.is_some(),
                y.is_some()
            );
        };
        assert!(y.iter().any(|v| *v != 0.0), "{label}: {name} is all zero");
        let (d, at) = worst(x, y, 1e-3);
        assert!(
            d <= 1e-5,
            "{label}: {name}[{at}]: 4-bit {} vs dequantised f32 {}",
            x[at],
            y[at]
        );
        max_grad = max_grad.max(max_abs_diff(x, y));
    }
    report(&format!(
        "{label}: 4-bit vs dequantised f32: max |logit diff| {:.3e}, loss {} vs {} (diff {:.3e}), max |LoRA grad diff| {:.3e}",
        max_abs_diff(&q.logits, &r.logits),
        q.loss,
        r.loss,
        (q.loss - r.loss).abs(),
        max_grad
    ));
}

/// Tiny model in `a`, its dequantised copy in `b`.
fn fixtures(tag: &str) -> (TempDir, TempDir) {
    let a = TempDir::new(&format!("{tag}-orig"));
    let b = TempDir::new(&format!("{tag}-deq"));
    write_tiny_llama(a.path());
    assert_eq!(write_dequantised_copy(a.path(), b.path()), LAYERS * 7);
    (a, b)
}

fn one_row() -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let seq = pattern_sequence();
    (vec![seq[..23].to_vec()], vec![seq[1..].to_vec()])
}

fn three_rows() -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let seq = pattern_sequence();
    let rows = [0, 3, 6].map(|s| seq[s..s + 16].to_vec()).to_vec();
    let targets = [0, 3, 6].map(|s| seq[s + 1..s + 17].to_vec()).to_vec();
    (rows, targets)
}

fn compare_with_dequantised(tag: &str, rows: &[Vec<u32>], targets: &[Vec<u32>]) {
    let (a, b) = fixtures(tag);
    let gpu = gpu();
    let m_q4 = build(&gpu, a.path(), true);
    let m_ref = build(&gpu, b.path(), false);
    let m_orig = build(&gpu, a.path(), false);
    for m in [&m_q4, &m_ref, &m_orig] {
        set_lora_b(&gpu, m);
    }
    let q = pass(&gpu, &m_q4, rows, targets);
    let r = pass(&gpu, &m_ref, rows, targets);
    assert_matches(tag, &q, &r);
    let o = pass(&gpu, &m_orig, rows, targets);
    report(&format!(
        "{tag}: quantisation effect (not a check): loss 4-bit {} vs original f32 weights {} (diff {:+.3e}, {:+.3}%), max |logit diff| {:.3e}",
        q.loss,
        o.loss,
        q.loss - o.loss,
        100.0 * (q.loss - o.loss) / o.loss,
        max_abs_diff(&q.logits, &o.logits)
    ));
}

#[test]
#[ignore = "needs a GPU"]
fn q4_weights_are_stored_at_four_bits() {
    let dir = TempDir::new("q4-dtypes");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let kv = HIDDEN / HEADS * KV_HEADS;
    for f16 in [false, true] {
        let weights = load_weights(dir.path());
        let model = builder(&gpu, &weights, dir.path())
            .with_lora(lora_config())
            .with_f16_weights(f16)
            .with_q4_weights(true)
            .build()
            .expect("build");
        for layer in &model.layers {
            let Lfm2LayerOp::Attention(attn) = &layer.op else {
                panic!("llama blocks are attention");
            };
            // Logical [in, out] shapes.
            for (name, linear, k, n) in [
                ("q_proj", &attn.q_proj, HIDDEN, HIDDEN),
                ("k_proj", &attn.k_proj, HIDDEN, kv),
                ("v_proj", &attn.v_proj, HIDDEN, kv),
                ("o_proj", &attn.o_proj, HIDDEN, HIDDEN),
                (
                    "gate_proj",
                    layer
                        .mlp
                        .gate_proj
                        .as_ref()
                        .expect("a Llama MLP has a gate"),
                    HIDDEN,
                    FFN,
                ),
                ("up_proj", &layer.mlp.up_proj, HIDDEN, FFN),
                ("down_proj", &layer.mlp.down_proj, FFN, HIDDEN),
            ] {
                let w = &linear.weight;
                assert_eq!(w.data.dtype, DType::Q4, "{name}");
                assert_eq!(w.data.shape, vec![k, n], "{name}: logical shape");
                assert_eq!(
                    w.data.size_in_bytes(),
                    4 * q4::packed_words(k, n, Q4Group::DEFAULT) as u64,
                    "{name}"
                );
                assert!(!w.requires_grad, "{name} must be frozen");
                if let Some(lora) = &linear.lora {
                    assert_eq!(lora.a.data.dtype, DType::FP32, "{name} LoRA A");
                    assert_eq!(lora.b.data.dtype, DType::FP32, "{name} LoRA B");
                }
            }
            assert_eq!(layer.operator_norm.weight.data.dtype, DType::FP32);
            assert_eq!(layer.ffn_norm.weight.data.dtype, DType::FP32);
        }
        // 32 x 32 at 4 bits: 1024 / 64 = 16 groups of 8 code words and 1
        // scale word each.
        assert_eq!(4 * q4::packed_words(HIDDEN, HIDDEN, Q4Group::DEFAULT), 576);
        let head = if f16 { DType::FP16 } else { DType::FP32 };
        assert_eq!(model.lm_head.weight.data.dtype, head, "lm_head (f16 {f16})");
        // The frozen embedding follows the linear weight type, never 4-bit.
        assert_eq!(model.embed_tokens.data.dtype, head, "embedding (f16 {f16})");
        assert_eq!(model.norm_f.weight.data.dtype, DType::FP32);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn q4_model_matches_dequantised_f32_model_batch_1() {
    let (rows, targets) = one_row();
    compare_with_dequantised("batch 1", &rows, &targets);
}

#[test]
#[ignore = "needs a GPU"]
fn q4_model_matches_dequantised_f32_model_batch_3() {
    let (rows, targets) = three_rows();
    compare_with_dequantised("batch 3", &rows, &targets);
}

#[test]
#[ignore = "needs a GPU"]
fn q4_selection_matches_dequantising_exactly_those_weights() {
    // Attention and the tied head at 4 bits in groups of 16, k_proj left
    // out. The reference dequantises the same weights, named here without
    // the selection matcher, and stores the head untied so the embedding
    // stays exact.
    let a = TempDir::new("q4-select-orig");
    let b = TempDir::new("q4-select-deq");
    write_tiny_llama(a.path());
    let group = Q4Group::new(16).expect("group size");
    let chosen = ["q_proj.weight", "v_proj.weight", "o_proj.weight"];
    let mut tensors = read_tensors(a.path());
    let mut replaced = 0;
    for (name, shape, values) in &mut tensors {
        if chosen.iter().any(|s| name.ends_with(s)) {
            *values = round_trip(values, shape[0], shape[1], group);
            replaced += 1;
        }
    }
    assert_eq!(replaced, LAYERS * 3);
    let (_, shape, embed) = tensors
        .iter()
        .find(|t| t.0 == "model.embed_tokens.weight")
        .expect("embedding");
    let head = round_trip(embed, VOCAB, HIDDEN, group);
    tensors.push(("lm_head.weight".to_string(), shape.clone(), head));
    write_model(a.path(), b.path(), &tensors);

    let gpu = gpu();
    let weights = load_weights(a.path());
    let m_q4 = builder(&gpu, &weights, a.path())
        .with_lora(lora_config())
        .with_q4_selection(Q4Selection {
            modules: vec!["attn".to_string(), "head".to_string()],
            skip: vec!["k_proj".to_string()],
            group,
        })
        .build()
        .expect("build");
    let mut quantised: Vec<String> = m_q4
        .named_params()
        .into_iter()
        .filter(|(_, t)| t.data.dtype == DType::Q4)
        .map(|(name, t)| {
            assert_eq!(t.data.q4_group(), Some(group), "{name}");
            name
        })
        .collect();
    quantised.sort();
    let mut want: Vec<String> = (0..LAYERS)
        .flat_map(|l| {
            ["q_proj", "v_proj", "o_proj"].map(|p| format!("model.layers.{l}.self_attn.{p}.weight"))
        })
        .chain(["lm_head.weight".to_string()])
        .collect();
    want.sort();
    assert_eq!(quantised, want);

    let m_ref = build(&gpu, b.path(), false);
    for m in [&m_q4, &m_ref] {
        set_lora_b(&gpu, m);
    }
    let (rows, targets) = three_rows();
    let q = pass(&gpu, &m_q4, &rows, &targets);
    let r = pass(&gpu, &m_ref, &rows, &targets);
    assert_matches("attn and head at 4 bits, groups of 16", &q, &r);
}

#[test]
#[ignore = "needs a GPU"]
fn q4_selection_that_matches_nothing_is_an_error() {
    let dir = TempDir::new("q4-select-none");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let weights = load_weights(dir.path());
    let err = builder(&gpu, &weights, dir.path())
        .with_q4_selection(Q4Selection {
            modules: vec!["qproj".to_string()],
            ..Q4Selection::default()
        })
        .build()
        .err()
        .expect("no weight is named qproj");
    assert!(
        err.to_string().contains("matches no linear weight"),
        "{err}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn q4_differs_from_the_unquantised_model() {
    let dir = TempDir::new("q4-differs");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let q = build(&gpu, dir.path(), true);
    let full = build(&gpu, dir.path(), false);
    let seq = pattern_sequence();
    let lq = host(&gpu, &q.forward(&gpu.engine, &seq[..23], 0, None, None));
    let lf = host(&gpu, &full.forward(&gpu.engine, &seq[..23], 0, None, None));
    // Proves the 4-bit weights are really used.
    let diff = max_abs_diff(&lq, &lf);
    assert!(diff > 1e-4, "4-bit logits equal the f32 ones ({diff})");
    let mask = vec![1u8; 23];
    let loss = |l: &[f32]| {
        ferrotensor_trainer::masked_cross_entropy_from_logits(l, VOCAB, &seq[1..], &mask)
            .expect("loss")
            .0
    };
    let (q_loss, f_loss) = (loss(&lq), loss(&lf));
    assert!(q_loss.is_finite());
    report(&format!(
        "quantisation effect (not a check): loss 4-bit {q_loss} vs f32 {f_loss} (diff {:+.3e}), max |logit diff| {diff:.3e}",
        q_loss - f_loss
    ));
}

/// Trainer-level comparison: several optimizer steps with gradient
/// accumulation, on single sequences and on batches.
#[test]
#[ignore = "needs a GPU"]
fn q4_training_matches_dequantised_f32_training() {
    let (a, b) = fixtures("q4-train");
    let gpu = gpu();
    let seq = pattern_sequence();
    // Six sequences of three lengths; two per optimizer step.
    let windows: Vec<(Vec<u32>, Vec<u32>)> = [(0, 20), (2, 23), (1, 15), (4, 24), (0, 23), (3, 18)]
        .iter()
        .map(|&(s, e)| (seq[s..e - 1].to_vec(), seq[s + 1..e].to_vec()))
        .collect();
    let mut losses = Vec::new();
    for dir in [a.path(), b.path()] {
        let model = build(&gpu, dir, dir == a.path());
        let (_, params) = sorted_lora_params(&model);
        let mut t = trainer(&gpu, model, 1e-2).with_grad_accum_steps(2);
        let mut run = Vec::new();
        for (input, target) in &windows {
            let stats = t.train_step(input, target, &params).expect("step");
            assert!(stats.loss.is_finite());
            run.push((stats.loss, stats.optimizer_step, stats.grad_norm));
        }
        losses.push(run);
    }
    let (q, r) = (&losses[0], &losses[1]);
    for (i, (x, y)) in q.iter().zip(r).enumerate() {
        assert_eq!(x.1, y.1, "call {i}: optimizer step");
        assert!(
            (x.0 - y.0).abs() <= 1e-4 * y.0.abs(),
            "call {i}: loss 4-bit {} vs dequantised f32 {}",
            x.0,
            y.0
        );
        if let (Some(gx), Some(gy)) = (x.2, y.2) {
            assert!(
                (gx - gy).abs() <= 1e-3 * gy,
                "call {i}: grad norm {gx} vs {gy}"
            );
        }
    }
    assert_eq!(q.iter().filter(|s| s.1).count(), 3, "three optimizer steps");
    report(&format!(
        "training, 3 steps x accum 2: losses 4-bit {:?} vs dequantised f32 {:?}",
        q.iter().map(|s| s.0).collect::<Vec<_>>(),
        r.iter().map(|s| s.0).collect::<Vec<_>>()
    ));
}

#[test]
#[ignore = "needs a GPU"]
fn q4_base_weights_still_learn() {
    let dir = TempDir::new("q4-learn");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build(&gpu, dir.path(), true);
    let (_, params) = sorted_lora_params(&model);
    let mut t = trainer(&gpu, model, 1e-2);
    let seq = pattern_sequence();
    let (input, target) = (&seq[..seq.len() - 1], &seq[1..]);
    let losses: Vec<f32> = (0..40)
        .map(|_| t.train_step(input, target, &params).expect("step").loss)
        .collect();
    assert!(losses.iter().all(|l| l.is_finite()));
    assert!(
        losses[39] < 0.5 * losses[0],
        "4-bit base weights should still learn the sequence: {losses:?}"
    );
}

/// Greedy decoding with a KV cache, as `ferrotensor generate` does it:
/// the generated tokens and the logits each one was chosen from.
fn generate(gpu: &Gpu, model: &Lfm2Model, prompt: &[u32], n: usize) -> (Vec<u32>, Vec<f32>) {
    let mut cache = model.new_kv_cache(prompt.len() + n).expect("kv cache");
    let mut tokens = prompt.to_vec();
    let mut generated = Vec::new();
    let mut seen = Vec::new();
    let mut logits = host(
        gpu,
        &model.forward(&gpu.engine, prompt, 0, Some(&mut cache), None),
    );
    for _ in 0..n {
        let last = &logits[logits.len() - VOCAB..];
        seen.extend_from_slice(last);
        let next = (0..VOCAB)
            .max_by(|&i, &j| last[i].total_cmp(&last[j]))
            .expect("vocab") as u32;
        generated.push(next);
        tokens.push(next);
        logits = host(
            gpu,
            &model.forward(
                &gpu.engine,
                &[next],
                tokens.len() - 1,
                Some(&mut cache),
                None,
            ),
        );
    }
    (generated, seen)
}

#[test]
#[ignore = "needs a GPU"]
fn q4_kv_cache_generation_matches_dequantised_f32() {
    let (a, b) = fixtures("q4-generate");
    let gpu = gpu();
    let m_q4 = build(&gpu, a.path(), true);
    let m_ref = build(&gpu, b.path(), false);
    for m in [&m_q4, &m_ref] {
        set_lora_b(&gpu, m);
    }
    let prompt = &pattern_sequence()[..5];
    let (tq, lq) = generate(&gpu, &m_q4, prompt, 10);
    let (tr, lr) = generate(&gpu, &m_ref, prompt, 10);
    let (d, at) = worst(&lq, &lr, 1e-3);
    assert!(
        d <= 1e-4,
        "logit {at}: 4-bit {} vs dequantised f32 {}",
        lq[at],
        lr[at]
    );
    assert_eq!(tq, tr, "greedy tokens");
    // The cached 4-bit decode equals a full recompute of the same tokens.
    let mut all = prompt.to_vec();
    all.extend_from_slice(&tq[..tq.len() - 1]);
    let full = host(&gpu, &m_q4.forward(&gpu.engine, &all, 0, None, None));
    let full_rows = &full[(prompt.len() - 1) * VOCAB..];
    let (d, at) = worst(&lq, full_rows, 1e-3);
    assert!(
        d <= 1e-4,
        "logit {at}: cached {} vs full {}",
        lq[at],
        full_rows[at]
    );
    report(&format!(
        "kv-cache generation: 4-bit tokens {tq:?} = dequantised f32 tokens {tr:?}, max |logit diff| {:.3e}",
        max_abs_diff(&lq, &lr)
    ));
}

/// Logits and LoRA gradients of a build, as raw bits.
fn bits(gpu: &Gpu, model: &Lfm2Model) -> (Vec<DType>, Vec<u32>, Vec<Vec<u32>>) {
    set_lora_b(gpu, model);
    let (rows, targets) = one_row();
    let p = pass(gpu, model, &rows, &targets);
    let mut dtypes: Vec<(String, DType)> = model
        .named_params()
        .into_iter()
        .map(|(n, t)| (n, t.data.dtype))
        .collect();
    dtypes.sort_by(|a, b| a.0.cmp(&b.0));
    (
        dtypes.into_iter().map(|(_, d)| d).collect(),
        p.logits.iter().map(|x| x.to_bits()).collect(),
        p.grads
            .iter()
            .map(|(_, g)| {
                g.as_ref()
                    .expect("grad")
                    .iter()
                    .map(|x| x.to_bits())
                    .collect()
            })
            .collect(),
    )
}

#[test]
#[ignore = "needs a GPU"]
fn q4_off_is_bit_identical_to_not_asking() {
    let dir = TempDir::new("q4-off");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    for f16 in [false, true] {
        let weights = load_weights(dir.path());
        let plain = builder(&gpu, &weights, dir.path())
            .with_lora(lora_config())
            .with_f16_weights(f16)
            .build()
            .expect("build");
        let off = builder(&gpu, &weights, dir.path())
            .with_lora(lora_config())
            .with_f16_weights(f16)
            .with_q4_weights(false)
            .build()
            .expect("build");
        let (dp, lp, gp) = bits(&gpu, &plain);
        let (doff, loff, goff) = bits(&gpu, &off);
        assert!(!dp.contains(&DType::Q4), "no 4-bit tensor without the flag");
        assert_eq!(dp.contains(&DType::FP16), f16);
        assert_eq!(dp, doff, "dtypes (f16 {f16})");
        assert_eq!(lp, loff, "logits (f16 {f16})");
        assert_eq!(gp, goff, "LoRA gradients (f16 {f16})");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn q4_with_trainable_base_is_an_error() {
    let dir = TempDir::new("q4-trainable");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let weights = load_weights(dir.path());
    let err = builder(&gpu, &weights, dir.path())
        .with_trainable_base(true)
        .with_q4_weights(true)
        .build()
        .err()
        .expect("4-bit with a trainable base must fail");
    assert!(err.0.contains("cannot train"), "{err}");
    assert!(err.0.contains("4-bit"), "{err}");
}

#[test]
#[ignore = "needs a GPU"]
fn pre_quantized_checkpoints_are_rejected() {
    let a = TempDir::new("scales-orig");
    let b = TempDir::new("scales");
    write_tiny_llama(a.path());
    let mut tensors = read_tensors(a.path());
    tensors.push((
        "model.layers.0.self_attn.q_proj.scales".into(),
        vec![1],
        vec![1.0],
    ));
    write_model(a.path(), b.path(), &tensors);
    let gpu = gpu();
    for q4 in [false, true] {
        let weights = load_weights(b.path());
        let err = builder(&gpu, &weights, b.path())
            .with_lora(lora_config())
            .with_q4_weights(q4)
            .build()
            .err()
            .expect("a .scales tensor must be rejected");
        assert!(err.0.contains("pre-quantized"), "{err}");
        assert!(err.0.contains("q_proj"), "{err}");
    }
}

#[test]
#[ignore = "needs a GPU"]
#[should_panic(expected = "a 4-bit right operand must not require a gradient")]
fn q4_weight_that_requires_a_gradient_is_rejected() {
    let gpu = gpu();
    let w = UnifiedTensor::from_f32_as_q4(
        &gpu.ctx,
        &pseudo_random(64 * 2, 7, 0.1),
        &[64, 2],
        Q4Group::DEFAULT,
    )
    .expect("quantise");
    let w = Tensor::new(gpu.ctx.clone(), w);
    assert!(w.requires_grad);
    let x = Tensor::frozen(
        gpu.ctx.clone(),
        UnifiedTensor::new(&gpu.ctx, &pseudo_random(3 * 64, 8, 1.0), &[3, 64]),
    );
    let _ = Tensor::matmul(&x, &w, &gpu.engine);
}

#[test]
#[ignore = "needs a GPU"]
fn memory_report_counts_the_q4_weights() {
    let dir = TempDir::new("q4-memory");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let mut recorder = MemoryRecorder::start(gpu.ctx.clone());
    let model = {
        let _tag = gpu.ctx.memory().scope(MemoryCategory::BaseWeights);
        let weights = load_weights(dir.path());
        builder(&gpu, &weights, dir.path())
            .with_lora(lora_config())
            .with_f16_weights(true)
            .with_q4_weights(true)
            .build()
            .expect("build")
    };
    let (_, params) = sorted_lora_params(&model);
    tag_trainable(&params);
    let load = recorder.record("after model load").clone();
    recorder.stop();
    let table = load.to_table();
    report(&table);

    let kv = HIDDEN / HEADS * KV_HEADS;
    // Logical [in, out] of each quantised projection.
    let shapes = [
        (HIDDEN, HIDDEN),
        (HIDDEN, kv),
        (HIDDEN, kv),
        (HIDDEN, HIDDEN),
        (HIDDEN, FFN),
        (HIDDEN, FFN),
        (FFN, HIDDEN),
    ];
    let q4_bytes: u64 = LAYERS as u64
        * shapes
            .iter()
            .map(|&(k, n)| 4 * q4::packed_words(k, n, Q4Group::DEFAULT) as u64)
            .sum::<u64>();
    // The tied lm_head [HIDDEN, VOCAB] and the frozen embedding table
    // [VOCAB, HIDDEN] are the f16 weights.
    let f16_bytes = 2 * wgpu_buffer_size(((HIDDEN * VOCAB) as u64 * 2).next_multiple_of(4));
    for s in [&load.peak, &load.live] {
        let b = s.category(MemoryCategory::BaseWeights);
        assert_eq!(b.q4_bytes, q4_bytes, "4-bit base weights");
        assert_eq!(b.f16_bytes, f16_bytes, "f16 lm_head and embedding");
        assert_eq!(s.category(MemoryCategory::Trainable).q4_bytes, 0);
    }
    let row = table
        .lines()
        .find(|l| l.contains("of which 4-bit"))
        .expect("an \"of which 4-bit\" row");
    report(&format!(
        "4-bit base weights: {q4_bytes} bytes in {} tensors; report row: {}",
        LAYERS * shapes.len(),
        row.trim()
    ));
}

// ---------------------------------------------------------------------------
// Closeness to the original weights
// ---------------------------------------------------------------------------

/// `y = W x` in f64 for every row `x`, with `W` in `[out, in]` layout.
fn linear64(rows: &[f64], w: &[f64], in_dim: usize) -> Vec<f64> {
    rows.chunks(in_dim)
        .flat_map(|x| {
            w.chunks(in_dim)
                .map(move |w_row| x.iter().zip(w_row).map(|(a, b)| a * b).sum::<f64>())
        })
        .collect()
}

/// `x / sqrt(mean(x^2) + eps) * g` in f64 for every row `x`.
fn rms_norm64(rows: &[f64], g: &[f64]) -> Vec<f64> {
    rows.chunks(g.len())
        .flat_map(|x| {
            let mean_square = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let inv = 1.0 / (mean_square + 1e-5).sqrt();
            x.iter().zip(g).map(move |(v, w)| v * inv * w)
        })
        .collect()
}

/// Rotary embedding in the "rotate half" form on `[seq, heads * d]` rows,
/// token `t` at position `t`.
fn rope64(rows: &mut [f64], heads: usize, d: usize) {
    let half = d / 2;
    for (pos, token) in rows.chunks_mut(heads * d).enumerate() {
        for head in token.chunks_mut(d) {
            let (first, second) = head.split_at_mut(half);
            for (i, (x1, x2)) in first.iter_mut().zip(second.iter_mut()).enumerate() {
                let angle = pos as f64 * 10000f64.powf(-2.0 * i as f64 / d as f64);
                let (sin, cos) = angle.sin_cos();
                let (a, b) = (*x1, *x2);
                *x1 = a * cos - b * sin;
                *x2 = a * sin + b * cos;
            }
        }
    }
}

/// Causal grouped-query attention in f64.
fn attention64(q: &[f64], k: &[f64], v: &[f64]) -> Vec<f64> {
    let d = HIDDEN / HEADS;
    let group = HEADS / KV_HEADS;
    let seq = q.len() / (HEADS * d);
    let kv_row = |t: usize, kv_head: usize| (t * KV_HEADS + kv_head) * d;
    let mut out = vec![0.0; q.len()];
    for t in 0..seq {
        for head in 0..HEADS {
            let kv_head = head / group;
            let q_start = (t * HEADS + head) * d;
            let query = &q[q_start..q_start + d];
            let scores: Vec<f64> = (0..=t)
                .map(|j| {
                    let key = &k[kv_row(j, kv_head)..kv_row(j, kv_head) + d];
                    query.iter().zip(key).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            let o = &mut out[q_start..q_start + d];
            for (j, e) in exps.iter().enumerate() {
                let value = &v[kv_row(j, kv_head)..kv_row(j, kv_head) + d];
                for (oi, vi) in o.iter_mut().zip(value) {
                    *oi += e / total * vi;
                }
            }
        }
    }
    out
}

/// Logits `[seq, VOCAB]` of the tiny model in f64 from its original weights
/// (tied head), computed on the host with no GPU code in the path.
fn reference_logits64(tensors: &[(String, Vec<usize>, Vec<f32>)], ids: &[u32]) -> Vec<f64> {
    let get = |name: &str| -> Vec<f64> {
        let (_, _, values) = tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("missing weight {name}"));
        values.iter().map(|&v| f64::from(v)).collect()
    };
    let embed = get("model.embed_tokens.weight");
    let mut x: Vec<f64> = ids
        .iter()
        .flat_map(|&id| embed[id as usize * HIDDEN..(id as usize + 1) * HIDDEN].to_vec())
        .collect();
    let d = HIDDEN / HEADS;
    for l in 0..LAYERS {
        let lw = |name: &str| get(&format!("model.layers.{l}.{name}.weight"));
        let h = rms_norm64(&x, &lw("input_layernorm"));
        let mut q = linear64(&h, &lw("self_attn.q_proj"), HIDDEN);
        let mut k = linear64(&h, &lw("self_attn.k_proj"), HIDDEN);
        let v = linear64(&h, &lw("self_attn.v_proj"), HIDDEN);
        rope64(&mut q, HEADS, d);
        rope64(&mut k, KV_HEADS, d);
        let attn = attention64(&q, &k, &v);
        for (a, b) in x
            .iter_mut()
            .zip(linear64(&attn, &lw("self_attn.o_proj"), HIDDEN))
        {
            *a += b;
        }
        let h = rms_norm64(&x, &lw("post_attention_layernorm"));
        let gate = linear64(&h, &lw("mlp.gate_proj"), HIDDEN);
        let up = linear64(&h, &lw("mlp.up_proj"), HIDDEN);
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        for (a, b) in x.iter_mut().zip(linear64(&act, &lw("mlp.down_proj"), FFN)) {
            *a += b;
        }
    }
    let h = rms_norm64(&x, &get("model.norm.weight"));
    linear64(&h, &embed, HIDDEN)
}

/// Logits of the model in `dir` for `ids`, on the GPU.
fn gpu_logits(gpu: &Gpu, dir: &Path, q4: bool, ids: &[u32]) -> Vec<f32> {
    let model = build(gpu, dir, q4);
    let out = model.forward(&gpu.engine, ids, 0, None, None);
    assert_eq!(out.data.shape, vec![1, ids.len(), VOCAB]);
    host(gpu, &out)
}

fn squared_error(got: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(got.len(), reference.len());
    got.iter()
        .zip(reference)
        .map(|(g, r)| (f64::from(*g) - r).powi(2))
        .sum()
}

#[test]
#[ignore = "needs a GPU"]
fn searched_q4_scales_give_logits_closer_to_the_original_weights() {
    // Eight tiny models with different random weights. For each, the logits
    // of the 4-bit model (the default, error-minimising fit) and of an f32
    // model built from a min/max-fitted round trip are compared with an
    // independent f64 forward pass of the original weights. A single tiny
    // model is too small a sample for a per-model claim, so the squared
    // errors are summed over the eight.
    let gpu = gpu();
    let base = TempDir::new("q4-fit-base");
    write_tiny_llama(base.path());
    let template = read_tensors(base.path());
    let ids = &pattern_sequence()[..23];

    let (mut sum_search, mut sum_minmax) = (0.0f64, 0.0f64);
    for v in 1..=8u64 {
        let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = template
            .iter()
            .enumerate()
            .map(|(idx, (name, shape, values))| {
                if name.contains("norm") {
                    return (name.clone(), shape.clone(), values.clone());
                }
                let scale = if name == "model.embed_tokens.weight" {
                    0.5
                } else {
                    0.2
                };
                let fresh = pseudo_random(values.len(), 10_000 * v + idx as u64 + 1, scale);
                (name.clone(), shape.clone(), fresh)
            })
            .collect();
        let original = TempDir::new(&format!("q4-fit-{v}-orig"));
        let minmax = TempDir::new(&format!("q4-fit-{v}-minmax"));
        write_model(base.path(), original.path(), &tensors);
        assert_eq!(
            write_dequantised_copy_with(original.path(), minmax.path(), Q4Fit::MinMax),
            LAYERS * 7
        );

        let reference = reference_logits64(&tensors, ids);
        // The reference must be right before it can judge anything: the f32
        // model of the original weights has to agree with it.
        let exact = gpu_logits(&gpu, original.path(), false, ids);
        let drift = exact
            .iter()
            .zip(&reference)
            .map(|(g, r)| (f64::from(*g) - r).abs())
            .fold(0.0, f64::max);
        assert!(
            drift < 5e-3,
            "variant {v}: f32 model vs f64 reference {drift}"
        );

        let search = squared_error(&gpu_logits(&gpu, original.path(), true, ids), &reference);
        let old = squared_error(&gpu_logits(&gpu, minmax.path(), false, ids), &reference);
        report(&format!(
            "variant {v}: squared logit error vs f64 reference: min/max {old:.4}, search {search:.4}, rms ratio {:.3}",
            (search / old).sqrt()
        ));
        sum_search += search;
        sum_minmax += old;
    }
    report(&format!(
        "summed over 8 models: min/max {sum_minmax:.4}, search {sum_search:.4}, rms ratio {:.3}",
        (sum_search / sum_minmax).sqrt()
    ));
    assert!(
        sum_search < sum_minmax,
        "search {sum_search} is not below min/max {sum_minmax}"
    );
}
