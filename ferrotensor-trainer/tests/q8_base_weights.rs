//! Frozen base weights stored at 8 bits (`Lfm2ModelBuilder::with_q8_weights`).
//!
//! 8-bit weights change the model, so the reference is not the original
//! checkpoint: it is the same model loaded in f32 from a copy of the
//! checkpoint whose projections and `lm_head` were replaced on the host by
//! `q8::dequantize(q8::quantize(w))`. The 8-bit model must match that
//! reference to f32 tolerance in logits and generation. How far either is
//! from the original weights is the quantisation effect: it is printed, and
//! bounded loosely for the tied head, which cannot be given a reference
//! copy (it is made from the embedding table, which stays as it is).
//!
//! The checkpoint of the tiny model has a tied head, so the tests with a
//! reference copy add an `lm_head.weight` equal to the embedding table.
//!
//! LoRA adapters train on the frozen 8-bit weights. The reference for the
//! gradients is the dequantised f32 model: the backward pass through an
//! 8-bit weight must give the gradients of the same matrix in f32.
//!
//! Most tests need a GPU, so they are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test q8_base_weights -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{q8, DType};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::Batch;
use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;

/// File-name suffixes of the weights the builder stores at 8 bits in the
/// tiny Llama-style model: every decoder-block projection and the head.
const QUANTISED: [&str; 8] = [
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
    "lm_head.weight",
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

type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

/// Every tensor of `dir/model.safetensors` as `(name, shape, f32 values)`,
/// sorted by name.
fn read_tensors(dir: &Path) -> Tensors {
    let bytes = std::fs::read(dir.join("model.safetensors")).expect("read weights");
    let st = safetensors::SafeTensors::deserialize(&bytes).expect("parse weights");
    let mut out: Tensors = st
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
/// safetensors into `dst`.
fn write_model(src: &Path, dst: &Path, tensors: &Tensors) {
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

/// The builder's 8-bit round trip of a PyTorch-order `[out, in]` weight:
/// transposed to the logical `[in, out]`, quantised and decoded there, and
/// transposed back.
fn round_trip(values: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let logical = transpose(values, out, inp);
    let words = q8::quantize(&logical, inp, out).expect("quantise");
    transpose(&q8::dequantize(&words, inp, out), inp, out)
}

/// The tiny model with an untied head: `lm_head.weight` is a copy of the
/// embedding table, so the original model computes what the tied one does.
fn untied(tensors: Tensors) -> Tensors {
    let (_, shape, values) = tensors
        .iter()
        .find(|(name, _, _)| name == "model.embed_tokens.weight")
        .expect("the tiny model has an embedding table")
        .clone();
    let mut out = tensors;
    out.push(("lm_head.weight".to_string(), shape, values));
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// `tensors` with every 8-bit weight replaced by its round trip. Returns
/// the tensors and how many were replaced.
fn dequantised(tensors: &Tensors) -> (Tensors, usize) {
    let mut replaced = 0;
    let out = tensors
        .iter()
        .map(|(name, shape, values)| {
            if QUANTISED.iter().any(|s| name.ends_with(s)) {
                let [out, inp] = shape[..] else {
                    panic!("{name} is not 2-D: {shape:?}");
                };
                replaced += 1;
                (name.clone(), shape.clone(), round_trip(values, out, inp))
            } else {
                (name.clone(), shape.clone(), values.clone())
            }
        })
        .collect();
    (out, replaced)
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

/// The tiny model in `dir` with f32 weights, the linear weights at 8 bits
/// when `q8`, and LoRA on q/k/v/o when `lora`.
fn build(gpu: &Gpu, dir: &Path, q8: bool, lora: bool) -> Lfm2Model {
    let weights = load_weights(dir);
    let mut b = builder(gpu, &weights, dir).with_q8_weights(q8);
    if lora {
        b = b.with_lora(lora_config());
    }
    b.build().expect("build")
}

/// Non-zero LoRA B matrices, so the adapters change the logits.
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

/// Logits of one row through `forward`, or of equally long rows through
/// `forward_batch`.
fn logits(gpu: &Gpu, model: &Lfm2Model, rows: &[Vec<u32>]) -> Vec<f32> {
    let t = if rows.len() == 1 {
        model.forward(&gpu.engine, &rows[0], 0, None, None)
    } else {
        let refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
        model.forward_batch(&gpu.engine, &refs)
    };
    host(gpu, &t)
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

fn one_row() -> Vec<Vec<u32>> {
    vec![pattern_sequence()[..23].to_vec()]
}

fn three_rows() -> Vec<Vec<u32>> {
    let seq = pattern_sequence();
    [0, 3, 6].map(|s| seq[s..s + 16].to_vec()).to_vec()
}

/// Tiny model with an untied head in `a`, its 8-bit round trip in `b`.
fn fixtures(tag: &str) -> (TempDir, TempDir) {
    let base = TempDir::new(&format!("{tag}-base"));
    write_tiny_llama(base.path());
    let tensors = untied(read_tensors(base.path()));
    let a = TempDir::new(&format!("{tag}-orig"));
    let b = TempDir::new(&format!("{tag}-deq"));
    write_model(base.path(), a.path(), &tensors);
    let (round, replaced) = dequantised(&tensors);
    assert_eq!(replaced, LAYERS * 7 + 1);
    write_model(base.path(), b.path(), &round);
    (a, b)
}

fn compare_with_dequantised(tag: &str, rows: &[Vec<u32>], lora: bool) {
    let (a, b) = fixtures(tag);
    let gpu = gpu();
    let m_q8 = build(&gpu, a.path(), true, lora);
    let m_ref = build(&gpu, b.path(), false, lora);
    let m_orig = build(&gpu, a.path(), false, lora);
    if lora {
        for m in [&m_q8, &m_ref, &m_orig] {
            set_lora_b(&gpu, m);
        }
    }
    let q = logits(&gpu, &m_q8, rows);
    let r = logits(&gpu, &m_ref, rows);
    let (rel, abs) = if gpu.engine.coop_quant_active() {
        (1e-2, 1e-2)
    } else {
        (1e-3, 1e-4)
    };
    let (d, at) = worst(&q, &r, rel);
    assert!(
        d <= abs,
        "{tag}: logit {at}: 8-bit {} vs dequantised f32 {}",
        q[at],
        r[at]
    );
    let o = logits(&gpu, &m_orig, rows);
    report(&format!(
        "{tag}: 8-bit vs dequantised f32: max |logit diff| {:.3e}; quantisation effect (not a check): max |logit diff| from the original {:.3e}",
        max_abs_diff(&q, &r),
        max_abs_diff(&q, &o)
    ));
}

#[test]
#[ignore = "needs a GPU"]
fn q8_model_matches_dequantised_f32_model_batch_1() {
    compare_with_dequantised("q8-b1", &one_row(), false);
}

#[test]
#[ignore = "needs a GPU"]
fn q8_model_matches_dequantised_f32_model_batch_3() {
    compare_with_dequantised("q8-b3", &three_rows(), false);
}

#[test]
#[ignore = "needs a GPU"]
fn q8_model_with_lora_matches_dequantised_f32_model() {
    compare_with_dequantised("q8-lora-b1", &one_row(), true);
    compare_with_dequantised("q8-lora-b3", &three_rows(), true);
}

#[test]
#[ignore = "needs a GPU"]
fn q8_weights_are_stored_at_eight_bits() {
    let base = TempDir::new("q8-dtypes");
    write_tiny_llama(base.path());
    let untied_dir = TempDir::new("q8-dtypes-untied");
    write_model(
        base.path(),
        untied_dir.path(),
        &untied(read_tensors(base.path())),
    );
    let gpu = gpu();
    let kv = HIDDEN / HEADS * KV_HEADS;
    // The tied head is made from the embedding table; the untied one is read.
    for (tag, dir) in [("tied", base.path()), ("untied", untied_dir.path())] {
        for f16 in [false, true] {
            let weights = load_weights(dir);
            let model = builder(&gpu, &weights, dir)
                .with_lora(lora_config())
                .with_f16_weights(f16)
                .with_q8_weights(true)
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
                    assert_eq!(w.data.dtype, DType::Q8, "{tag} {name}");
                    assert_eq!(w.data.shape, vec![k, n], "{tag} {name}: logical shape");
                    assert_eq!(
                        w.data.size_in_bytes(),
                        4 * q8::packed_words(k, n) as u64,
                        "{tag} {name}"
                    );
                    assert!(!w.requires_grad, "{tag} {name} must be frozen");
                    if let Some(lora) = &linear.lora {
                        assert_eq!(lora.a.data.dtype, DType::FP32, "{tag} {name} LoRA A");
                        assert_eq!(lora.b.data.dtype, DType::FP32, "{tag} {name} LoRA B");
                    }
                }
                assert_eq!(layer.operator_norm.weight.data.dtype, DType::FP32);
                assert_eq!(layer.ffn_norm.weight.data.dtype, DType::FP32);
            }
            // 32 x 32 at 8 bits: 256 words of codes and 16 words of scales
            // (one block per column, two scales to a word), 272 words in all.
            assert_eq!(4 * q8::packed_words(HIDDEN, HIDDEN), 1088, "32 x 32");
            let head = &model.lm_head.weight;
            assert_eq!(head.data.dtype, DType::Q8, "{tag} lm_head (f16 {f16})");
            assert_eq!(head.data.shape, vec![HIDDEN, VOCAB], "{tag} lm_head shape");
            // The frozen embedding follows the linear weight type, never 8-bit.
            let table = if f16 { DType::FP16 } else { DType::FP32 };
            assert_eq!(model.embed_tokens.data.dtype, table, "{tag} embedding");
            assert_eq!(model.norm_f.weight.data.dtype, DType::FP32);
        }
    }
}

/// Greedy decoding with a KV cache, as `ferrotensor generate` does it:
/// the generated tokens and the logits each one was chosen from.
fn generate(gpu: &Gpu, model: &Lfm2Model, prompt: &[u32], n: usize) -> (Vec<u32>, Vec<f32>) {
    let mut cache = model.new_kv_cache(prompt.len() + n).expect("kv cache");
    let mut tokens = prompt.to_vec();
    let mut generated = Vec::new();
    let mut seen = Vec::new();
    let mut out = host(
        gpu,
        &model.forward(&gpu.engine, prompt, 0, Some(&mut cache), None),
    );
    for _ in 0..n {
        let last = &out[out.len() - VOCAB..];
        seen.extend_from_slice(last);
        let next = (0..VOCAB)
            .max_by(|&i, &j| last[i].total_cmp(&last[j]))
            .expect("vocab") as u32;
        generated.push(next);
        tokens.push(next);
        out = host(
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
fn q8_kv_cache_generation_matches_dequantised_f32() {
    // One-token steps run the decode matvec; the prompt runs the tile kernel.
    let (a, b) = fixtures("q8-generate");
    let gpu = gpu();
    let m_q8 = build(&gpu, a.path(), true, true);
    let m_ref = build(&gpu, b.path(), false, true);
    for m in [&m_q8, &m_ref] {
        set_lora_b(&gpu, m);
    }
    let prompt = &pattern_sequence()[..5];
    let (tq, lq) = generate(&gpu, &m_q8, prompt, 10);
    let (tr, lr) = generate(&gpu, &m_ref, prompt, 10);
    let (rel, abs) = if gpu.engine.coop_quant_active() {
        (1e-2, 1e-2)
    } else {
        (1e-3, 1e-4)
    };
    let (d, at) = worst(&lq, &lr, rel);
    assert!(
        d <= abs,
        "logit {at}: 8-bit {} vs dequantised f32 {}",
        lq[at],
        lr[at]
    );
    assert_eq!(tq, tr, "greedy tokens");
    // The cached 8-bit decode equals a full recompute of the same tokens.
    let mut all = prompt.to_vec();
    all.extend_from_slice(&tq[..tq.len() - 1]);
    let full = host(&gpu, &m_q8.forward(&gpu.engine, &all, 0, None, None));
    let full_rows = &full[(prompt.len() - 1) * VOCAB..];
    let (d, at) = worst(&lq, full_rows, rel);
    assert!(
        d <= abs,
        "logit {at}: cached {} vs full {}",
        lq[at],
        full_rows[at]
    );
    report(&format!(
        "kv-cache generation: 8-bit tokens {tq:?} = dequantised f32 tokens {tr:?}, max |logit diff| {:.3e}",
        max_abs_diff(&lq, &lr)
    ));
}

#[test]
#[ignore = "needs a GPU"]
fn q8_tied_head_is_quantised_and_stays_near_the_original() {
    // A tied head is quantised from the embedding table, which stays f32.
    // Each weight is off by at most 1/254 of its block's largest value (0.4%),
    // the errors of a logit's terms are independent, and the model is two
    // layers deep, so the logits move by a small share of their range. 5% of
    // the largest logit leaves a wide margin, while a wrong scale, index or
    // sign moves them by the whole range.
    let dir = TempDir::new("q8-tied");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let m_q8 = build(&gpu, dir.path(), true, false);
    let m_orig = build(&gpu, dir.path(), false, false);
    assert_eq!(m_q8.lm_head.weight.data.dtype, DType::Q8);
    assert_eq!(m_q8.embed_tokens.data.dtype, DType::FP32);
    for rows in [one_row(), three_rows()] {
        let q = logits(&gpu, &m_q8, &rows);
        let o = logits(&gpu, &m_orig, &rows);
        let range = o.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = max_abs_diff(&q, &o);
        assert!(
            diff <= 0.05 * range,
            "{} rows: max |logit diff| {diff} against a range of {range}",
            rows.len()
        );
        assert!(diff > 0.0, "8-bit weights must change the logits a little");
        report(&format!(
            "tied head, {} rows: max |logit diff| {diff:.3e} of {range:.3}",
            rows.len()
        ));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn q8_with_a_trainable_base_or_q4_is_an_error() {
    let dir = TempDir::new("q8-refusals");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let weights = load_weights(dir.path());
    let err = builder(&gpu, &weights, dir.path())
        .with_trainable_base(true)
        .with_q8_weights(true)
        .build()
        .err()
        .expect("8-bit with a trainable base must fail");
    assert!(err.0.contains("cannot train"), "{err}");
    assert!(err.0.contains("8-bit"), "{err}");
    let weights = load_weights(dir.path());
    let err = builder(&gpu, &weights, dir.path())
        .with_q4_weights(true)
        .with_q8_weights(true)
        .build()
        .err()
        .expect("8-bit with 4-bit must fail");
    assert!(err.0.contains("cannot be combined"), "{err}");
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

/// The next-token targets of `one_row`.
fn one_row_targets() -> Vec<Vec<u32>> {
    vec![pattern_sequence()[1..24].to_vec()]
}

/// The next-token targets of `three_rows`.
fn three_rows_targets() -> Vec<Vec<u32>> {
    let seq = pattern_sequence();
    [0, 3, 6].map(|s| seq[s + 1..s + 17].to_vec()).to_vec()
}

/// The gradients of the LoRA adapters through 8-bit base weights equal
/// those through the dequantised f32 weights. Both sides multiply by the
/// same values; only the order of the f32 sums differs.
fn compare_training_pass(tag: &str, rows: &[Vec<u32>], targets: &[Vec<u32>]) {
    let (a, b) = fixtures(tag);
    let gpu = gpu();
    let m_q8 = build(&gpu, a.path(), true, true);
    let m_ref = build(&gpu, b.path(), false, true);
    for m in [&m_q8, &m_ref] {
        set_lora_b(&gpu, m);
    }
    let q = pass(&gpu, &m_q8, rows, targets);
    let r = pass(&gpu, &m_ref, rows, targets);
    let (logit_rel, logit_abs, loss_rel, grad_rel, grad_abs) = if gpu.engine.coop_quant_active() {
        (1e-2, 1e-2, 2e-3, 2e-2, 5e-3)
    } else {
        (1e-3, 1e-4, 1e-4, 1e-3, 1e-5)
    };
    let (d, at) = worst(&q.logits, &r.logits, logit_rel);
    assert!(
        d <= logit_abs,
        "{tag}: logit {at}: 8-bit {} vs dequantised f32 {}",
        q.logits[at],
        r.logits[at]
    );
    assert!(
        (q.loss - r.loss).abs() <= loss_rel * r.loss.abs(),
        "{tag}: loss 8-bit {} vs dequantised f32 {}",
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
                "{tag}: {name}: gradient present 8-bit {}, dequantised f32 {}",
                x.is_some(),
                y.is_some()
            );
        };
        assert!(y.iter().any(|v| *v != 0.0), "{tag}: {name} is all zero");
        let (d, at) = worst(x, y, grad_rel);
        assert!(
            d <= grad_abs,
            "{tag}: {name}[{at}]: 8-bit {} vs dequantised f32 {}",
            x[at],
            y[at]
        );
        max_grad = max_grad.max(max_abs_diff(x, y));
    }
    report(&format!(
        "{tag}: 8-bit vs dequantised f32: loss {} vs {}, max |LoRA grad diff| {:.3e}",
        q.loss, r.loss, max_grad
    ));
}

#[test]
#[ignore = "needs a GPU"]
fn q8_lora_gradients_match_dequantised_f32_batch_1() {
    compare_training_pass("q8-grad-1", &one_row(), &one_row_targets());
}

#[test]
#[ignore = "needs a GPU"]
fn q8_lora_gradients_match_dequantised_f32_batch_3() {
    compare_training_pass("q8-grad-3", &three_rows(), &three_rows_targets());
}

#[test]
#[ignore = "needs a GPU"]
fn q8_training_matches_dequantised_f32_training() {
    let (a, b) = fixtures("q8-train");
    let gpu = gpu();
    let seq = pattern_sequence();
    // Six sequences of three lengths; two per optimizer step.
    let windows: Vec<(Vec<u32>, Vec<u32>)> = [(0, 20), (2, 23), (1, 15), (4, 24), (0, 23), (3, 18)]
        .iter()
        .map(|&(s, e)| (seq[s..e - 1].to_vec(), seq[s + 1..e].to_vec()))
        .collect();
    let mut losses = Vec::new();
    for dir in [a.path(), b.path()] {
        let model = build(&gpu, dir, dir == a.path(), true);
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
            "call {i}: loss 8-bit {} vs dequantised f32 {}",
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
        "training, 3 steps x accum 2: losses 8-bit {:?} vs dequantised f32 {:?}",
        q.iter().map(|s| s.0).collect::<Vec<_>>(),
        r.iter().map(|s| s.0).collect::<Vec<_>>()
    ));
}

#[test]
#[ignore = "needs a GPU"]
fn q8_base_weights_still_learn() {
    let dir = TempDir::new("q8-learn");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build(&gpu, dir.path(), true, true);
    assert!(model.has_q8_weights());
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
        "8-bit base weights should still learn the sequence: {losses:?}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn trainer_refuses_an_8_bit_weight_among_the_parameters() {
    // The builder never hands out a trainable 8-bit weight, so a direct
    // caller is the only way to reach the trainer's own check: it names the
    // problem before the forward pass instead of failing in backward.
    let dir = TempDir::new("q8-trainer");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build(&gpu, dir.path(), true, true);
    assert!(model.has_q8_weights());
    let (_, mut params) = sorted_lora_params(&model);
    let frozen = model
        .named_params()
        .into_values()
        .find(|t| t.data.dtype == DType::Q8)
        .expect("an 8-bit weight");
    params.push(frozen);
    let mut trainer = trainer(&gpu, model, 1e-3);
    let seq = pattern_sequence();
    let err = trainer
        .train_step(&seq[..8], &seq[1..9], &params)
        .expect_err("an 8-bit weight among the parameters must fail");
    assert!(err.to_string().contains("8-bit"), "{err}");

    // A batch of several sequences takes another path, checked the same way:
    // merged passes of one-sequence batches take it too.
    let rows = vec![seq[..8].to_vec(), seq[1..9].to_vec()];
    let batch = Batch {
        input_ids: rows.clone(),
        target_ids: rows.clone(),
        padded_input_ids: rows.clone(),
        padded_target_ids: rows,
        attention_mask: vec![vec![1; 8]; 2],
        loss_masks: vec![vec![1; 8]; 2],
        batch_size: 2,
        max_seq_len: 8,
    };
    let err = trainer
        .train_batch(&batch, &params)
        .expect_err("nor in a batch of two");
    assert!(err.to_string().contains("8-bit"), "{err}");
    let plain = build(&gpu, dir.path(), false, true);
    assert!(!plain.has_q8_weights());
}
