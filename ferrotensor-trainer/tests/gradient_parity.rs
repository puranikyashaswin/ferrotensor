//! Gradient parity with PyTorch autograd for LoRA training.
//!
//! `scripts/gen_gradient_fixtures.py` builds the tiny Llama-style model of
//! `ferrotensor-graph/tests/common` in plain PyTorch (the LoRA math written
//! out, no PEFT), with non-zero LoRA factors on every linear layer, and
//! stores its logits, loss and the autograd gradient of every trainable
//! tensor in `ferrotensor-graph/tests/fixtures/gradient_parity`. These tests
//! run the same batches through [`Lfm2Model`], [`masked_cross_entropy`] /
//! [`masked_cross_entropy_batch`] and backward on the GPU, and compare.
//!
//! `model_correctness.rs` in ferrotensor-graph checks that the fixture's
//! weights are the Rust fixture's and that its logits equal the CPU
//! reference there, so the PyTorch side is tied to an independent forward.
//!
//! `python scripts/gen_gradient_fixtures.py --amp` (it needs a GPU) writes the
//! same batches as PyTorch AMP computes them in float16, to
//! `expected_amp.safetensors` and `cases_amp.json` in that folder, which
//! `amp_gradient_fixtures.rs` in ferrotensor-graph checks. The `f16_*` tests
//! here run those batches with f16 activations and compare with them; they
//! are skipped without `SHADER_F16`.
//!
//! These need a GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test --release -p ferrotensor-trainer --test gradient_parity -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::{gpu, has_f16, Gpu};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, UnifiedTensor};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_graph::Linear;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::{masked_cross_entropy, masked_cross_entropy_batch};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// An element passes in float32 when `|actual - expected| <= F32_TOL`.
///
/// Both sides compute in f32 from the same weights. Recomputing the PyTorch
/// side in f64 moves its gradients by at most 7e-7 and its loss by 2e-7, so
/// that is the size of f32 rounding here; the GPU adds different summation
/// orders (blocked matmuls, online softmax in the attention kernels) and its
/// own `exp`. On llvmpipe the largest difference is 2.2e-6 (a logit of size
/// 2.8; 1.7e-6 for a gradient), and the bound leaves room for other drivers,
/// while a real backward mistake (a missing LoRA scale, a transposed
/// product, a dropped residual or norm term, the wrong loss normalisation)
/// changes gradients by 1e-2 or more.
const F32_TOL: f32 = 1e-5;

/// The same bound with f16 activations, against PyTorch AMP in float16, whose
/// own gradients differ from its float32 ones by up to 4.5e-3.
const F16_TOL: f32 = 1e-2;

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../ferrotensor-graph/tests/fixtures/gradient_parity")
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Meta {
    lora_rank: usize,
    lora_alpha: f32,
    cases: HashMap<String, Case>,
}

#[derive(Deserialize)]
struct Case {
    rows: Vec<Vec<u32>>,
    targets: Vec<Vec<u32>>,
    masks: Vec<Vec<u8>>,
    trainable_base: bool,
    loss: f32,
    /// The loss scale PyTorch AMP took its gradients at.
    #[serde(default)]
    loss_scale: Option<f32>,
}

/// `(shape, values)` by name.
type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

fn read_tensors(path: &Path) -> Tensors {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let file = safetensors::SafeTensors::deserialize(&bytes)
        .unwrap_or_else(|e| panic!("{} is not a safetensors file: {e}", path.display()));
    let mut out = Tensors::new();
    for (name, view) in file.tensors() {
        assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name} is not f32");
        let values = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        out.insert(name, (view.shape().to_vec(), values));
    }
    out
}

struct Fixture {
    meta: Meta,
    adapters: Tensors,
    expected: Tensors,
}

impl Fixture {
    /// The float32 references, or for f16 activations PyTorch AMP's.
    fn load(activations: DType) -> Self {
        let dir = fixture_dir();
        let (cases, expected) = match activations {
            DType::FP16 => ("cases_amp.json", "expected_amp.safetensors"),
            _ => ("cases.json", "expected.safetensors"),
        };
        let meta = std::fs::read_to_string(dir.join(cases)).expect("read the cases");
        Self {
            meta: serde_json::from_str(&meta).expect("parse the cases"),
            adapters: read_tensors(&dir.join("adapters.safetensors")),
            expected: read_tensors(&dir.join(expected)),
        }
    }

    fn expected(&self, key: &str) -> &(Vec<usize>, Vec<f32>) {
        self.expected
            .get(key)
            .unwrap_or_else(|| panic!("fixture has no {key}"))
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// The values in f32, whatever dtype they are stored in.
fn host(gpu: &Gpu, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec_widened(&gpu.ctx)).expect("GPU readback")
}

/// The fixture checkpoint with an adapter on every linear layer and the LM
/// head; base weights frozen unless `trainable_base`.
fn build(gpu: &Gpu, meta: &Meta, trainable_base: bool) -> Lfm2Model {
    let dir = fixture_dir();
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir).expect("weights");
    let lora = LoRaConfig {
        rank: meta.lora_rank,
        alpha: meta.lora_alpha,
        target_modules: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "lm_head",
        ]
        .map(String::from)
        .to_vec(),
    };
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_lora(lora)
        .with_trainable_base(trainable_base)
        .build()
        .expect("build")
}

/// Every linear layer with the Hugging Face name prefix of its weight.
fn linears(model: &Lfm2Model) -> Vec<(String, &Linear)> {
    let mut out = Vec::new();
    for (l, layer) in model.layers.iter().enumerate() {
        let p = format!("model.layers.{l}");
        let Lfm2LayerOp::Attention(attn) = &layer.op else {
            panic!("layer {l} should be attention");
        };
        out.push((format!("{p}.self_attn.q_proj"), &attn.q_proj));
        out.push((format!("{p}.self_attn.k_proj"), &attn.k_proj));
        out.push((format!("{p}.self_attn.v_proj"), &attn.v_proj));
        out.push((format!("{p}.self_attn.o_proj"), &attn.o_proj));
        out.push((
            format!("{p}.mlp.gate_proj"),
            layer
                .mlp
                .gate_proj
                .as_ref()
                .expect("a Llama MLP has a gate"),
        ));
        out.push((format!("{p}.mlp.up_proj"), &layer.mlp.up_proj));
        out.push((format!("{p}.mlp.down_proj"), &layer.mlp.down_proj));
    }
    out.push(("lm_head".to_string(), &model.lm_head));
    out
}

/// Every tensor that can hold a gradient, under the fixture's names:
/// linear weights (`[in, out]`), LoRA factors, norm scales, embedding.
fn named_tensors(model: &Lfm2Model) -> Vec<(String, Tensor)> {
    let mut out = vec![(
        "model.embed_tokens.weight".to_string(),
        model.embed_tokens.clone(),
    )];
    for (l, layer) in model.layers.iter().enumerate() {
        let p = format!("model.layers.{l}");
        out.push((
            format!("{p}.input_layernorm.weight"),
            layer.operator_norm.weight.clone(),
        ));
        out.push((
            format!("{p}.post_attention_layernorm.weight"),
            layer.ffn_norm.weight.clone(),
        ));
    }
    out.push(("model.norm.weight".to_string(), model.norm_f.weight.clone()));
    for (prefix, linear) in linears(model) {
        out.push((format!("{prefix}.weight"), linear.weight.clone()));
        let lora = linear
            .lora
            .as_ref()
            .unwrap_or_else(|| panic!("{prefix} has no adapter"));
        out.push((format!("{prefix}.lora_a"), lora.a.clone()));
        out.push((format!("{prefix}.lora_b"), lora.b.clone()));
    }
    out
}

/// Replace the fresh adapters (B = 0) with the fixture's non-zero factors.
fn load_adapters(gpu: &Gpu, model: &mut Lfm2Model, adapters: &Tensors) {
    let set = |prefix: String, linear: &mut Linear| {
        let lora = linear
            .lora
            .as_mut()
            .unwrap_or_else(|| panic!("{prefix} has no adapter"));
        for (suffix, slot) in [("lora_a", &mut lora.a), ("lora_b", &mut lora.b)] {
            let (shape, values) = adapters
                .get(&format!("{prefix}.{suffix}"))
                .unwrap_or_else(|| panic!("fixture has no {prefix}.{suffix}"));
            assert_eq!(&slot.data.shape, shape, "{prefix}.{suffix} shape");
            *slot = Tensor::new(gpu.ctx.clone(), UnifiedTensor::new(&gpu.ctx, values, shape));
        }
    };
    for (l, layer) in model.layers.iter_mut().enumerate() {
        let p = format!("model.layers.{l}");
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            set(format!("{p}.self_attn.q_proj"), &mut attn.q_proj);
            set(format!("{p}.self_attn.k_proj"), &mut attn.k_proj);
            set(format!("{p}.self_attn.v_proj"), &mut attn.v_proj);
            set(format!("{p}.self_attn.o_proj"), &mut attn.o_proj);
        }
        set(
            format!("{p}.mlp.gate_proj"),
            layer
                .mlp
                .gate_proj
                .as_mut()
                .expect("a Llama MLP has a gate"),
        );
        set(format!("{p}.mlp.up_proj"), &mut layer.mlp.up_proj);
        set(format!("{p}.mlp.down_proj"), &mut layer.mlp.down_proj);
    }
    set("lm_head".to_string(), &mut model.lm_head);
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

struct Diff {
    name: String,
    max_abs: f32,
    max_rel: f32,
    /// Largest `|a - e|` over the tolerance; the check passes at <= 1.
    worst: f32,
    expected_max: f32,
}

impl Diff {
    /// Every element within tolerance (false for NaN).
    fn passes(&self) -> bool {
        self.worst <= 1.0
    }
}

fn diff(name: &str, actual: &[f32], expected: &[f32], tol: f32) -> Diff {
    assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
    let mut d = Diff {
        name: name.to_string(),
        max_abs: 0.0,
        max_rel: 0.0,
        worst: 0.0,
        expected_max: 0.0,
    };
    for (&a, &e) in actual.iter().zip(expected) {
        let err = (a - e).abs();
        if !err.is_finite() {
            d.worst = f32::INFINITY;
        }
        d.max_abs = d.max_abs.max(err);
        // Relative error is only meaningful away from zero.
        if e.abs() > 1e-3 {
            d.max_rel = d.max_rel.max(err / e.abs());
        }
        d.worst = d.worst.max(err / tol);
        d.expected_max = d.expected_max.max(e.abs());
    }
    d
}

/// Print every diff (to the real stderr, so it shows in CI logs even for
/// passing tests) and fail listing every tensor out of tolerance.
fn report(case: &str, diffs: &[Diff], tol: f32) {
    let mut text = format!(
        "\ngradient parity [{case}] vs PyTorch, pass if |a-e| <= {tol:e}\n\
         {:<52} {:>10} {:>10} {:>10} {:>8}\n",
        "tensor", "max|e|", "max abs", "max rel", "worst"
    );
    for d in diffs {
        text += &format!(
            "{:<52} {:>10.3e} {:>10.3e} {:>10.3e} {:>8.4}{}\n",
            d.name,
            d.expected_max,
            d.max_abs,
            d.max_rel,
            d.worst,
            if d.passes() { "" } else { "  FAIL" }
        );
    }
    let grads: Vec<&Diff> = diffs
        .iter()
        .filter(|d| d.name != "loss" && d.name != "logits")
        .collect();
    if let Some(w) = grads.iter().max_by(|a, b| a.worst.total_cmp(&b.worst)) {
        text += &format!(
            "worst gradient: {} (max abs {:.3e}, max rel {:.3e}); {} gradients compared\n",
            w.name,
            w.max_abs,
            w.max_rel,
            grads.len()
        );
    }
    let _ = std::io::stderr().write_all(text.as_bytes());
    let failing: Vec<&str> = diffs
        .iter()
        .filter(|d| !d.passes())
        .map(|d| d.name.as_str())
        .collect();
    assert!(
        failing.is_empty(),
        "[{case}] out of tolerance: {failing:?}{text}"
    );
}

/// Forward, loss and backward for one fixture case with activations of
/// `activations`, compared with PyTorch.
fn check_case(case_name: &str, activations: DType) {
    let gpu = gpu();
    let f16 = activations == DType::FP16;
    if f16 && !has_f16(&gpu) {
        return;
    }
    let tol = if f16 { F16_TOL } else { F32_TOL };
    let label = if f16 {
        format!("{case_name}, f16 activations")
    } else {
        case_name.to_string()
    };
    let fixture = Fixture::load(activations);
    let case = fixture
        .meta
        .cases
        .get(case_name)
        .unwrap_or_else(|| panic!("fixture has no case {case_name}"));
    let mut model = build(&gpu, &fixture.meta, case.trainable_base);
    load_adapters(&gpu, &mut model, &fixture.adapters);
    if f16 {
        if case.trainable_base {
            // As `--precision f16-mixed` does. Every linear here has an
            // adapter, so none gets an f16 copy of its weight.
            model.enable_half_weights(&gpu.engine).expect("f16 copies");
        }
        model
            .set_activation_dtype(&gpu.engine, activations)
            .expect("f16 activations");
    }

    let (logits, loss, value) = if let [row] = &case.rows[..] {
        let logits = model.forward(&gpu.engine, row, 0, None, None);
        let loss = masked_cross_entropy(&logits, &case.targets[0], &case.masks[0], &gpu.engine)
            .expect("supervised positions");
        (logits, loss.tensor, loss.value)
    } else {
        assert!(model.supports_batching());
        let rows: Vec<&[u32]> = case.rows.iter().map(Vec::as_slice).collect();
        let logits = model.forward_batch(&gpu.engine, &rows);
        let loss = masked_cross_entropy_batch(
            &logits,
            &case.targets.concat(),
            &case.masks.concat(),
            rows.len(),
            &gpu.engine,
        )
        .expect("supervised positions");
        let value = loss.per_sequence.iter().map(|&(l, _)| l).sum::<f32>();
        (logits, loss.tensor, value)
    };
    // Seeded with the loss scale, as AMP's scaler does it; the gradients are
    // divided by it again.
    let scale = case.loss_scale.unwrap_or(1.0);
    let seed = vec![scale; loss.data.shape.iter().product()];
    *loss.grad.borrow_mut() = Some(UnifiedTensor::new(&gpu.ctx, &seed, &loss.data.shape));
    loss.backward(&gpu.engine);

    let mut diffs = vec![diff("loss", &[value], &[case.loss], tol)];
    let (shape, expected_logits) = fixture.expected(&format!("logits.{case_name}"));
    assert_eq!(&logits.data.shape, shape, "logits shape");
    diffs.push(diff(
        "logits",
        &host(&gpu, &logits.data),
        expected_logits,
        tol,
    ));

    let prefix = format!("grad.{case_name}.");
    let expected_count = fixture
        .expected
        .keys()
        .filter(|k| k.starts_with(&prefix))
        .count();
    for (name, tensor) in named_tensors(&model) {
        let grad = tensor.grad.borrow().clone();
        match (fixture.expected.get(&format!("{prefix}{name}")), grad) {
            (Some((shape, expected)), Some(grad)) => {
                assert_eq!(&grad.shape, shape, "{label}: gradient shape of {name}");
                assert_eq!(grad.dtype, DType::FP32, "{label}: {name} gradient dtype");
                let values: Vec<f32> = host(&gpu, &grad).iter().map(|g| g / scale).collect();
                diffs.push(diff(&name, &values, expected, tol));
            }
            (Some(_), None) => panic!("{label}: no gradient for {name}"),
            // Frozen base weights, and the embedding (frozen unless
            // `with_trainable_embedding` is set; PyTorch keeps it frozen
            // too).
            (None, Some(_)) => panic!("{label}: {name} should be frozen but got a gradient"),
            (None, None) => {}
        }
    }
    assert_eq!(
        diffs.len() - 2,
        expected_count,
        "{label}: not every expected gradient was compared"
    );
    report(&label, &diffs, tol);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// One sequence through `forward` and `masked_cross_entropy`, every
/// position supervised: loss and the gradients of all 30 LoRA tensors.
#[test]
#[ignore = "needs a GPU"]
fn lora_gradients_match_pytorch_for_one_sequence() {
    check_case("single", DType::FP32);
}

/// Two sequences through `forward_batch` and `masked_cross_entropy_batch`
/// (the batched training path): the loss is the sum of per-sequence means.
#[test]
#[ignore = "needs a GPU"]
fn lora_gradients_match_pytorch_for_a_batch() {
    check_case("batch", DType::FP32);
}

/// The batch with ignored target positions, a different number in each
/// sequence, so each sequence's mean has its own normaliser.
#[test]
#[ignore = "needs a GPU"]
fn lora_gradients_match_pytorch_with_a_loss_mask() {
    check_case("masked", DType::FP32);
}

/// The masked batch with trainable base weights: the gradients of every
/// linear weight and norm scale as well as the adapters.
#[test]
#[ignore = "needs a GPU"]
fn all_gradients_match_pytorch_with_a_trainable_base() {
    check_case("full", DType::FP32);
}

#[test]
#[ignore = "needs a GPU"]
fn f16_activations_match_pytorch_amp_for_one_sequence() {
    check_case("single", DType::FP16);
}

#[test]
#[ignore = "needs a GPU"]
fn f16_activations_match_pytorch_amp_for_a_batch() {
    check_case("batch", DType::FP16);
}

/// AMP overflowed twice on these four sequences and took its gradients at a
/// loss scale of 16384.
#[test]
#[ignore = "needs a GPU"]
fn f16_activations_match_pytorch_amp_for_four_sequences() {
    check_case("batch4", DType::FP16);
}

#[test]
#[ignore = "needs a GPU"]
fn f16_activations_match_pytorch_amp_with_a_loss_mask() {
    check_case("masked", DType::FP16);
}

#[test]
#[ignore = "needs a GPU"]
fn f16_activations_match_pytorch_amp_with_a_trainable_base() {
    check_case("full", DType::FP16);
}
