//! Tiny random checkpoints of each supported model family against Hugging
//! Face transformers: Qwen2 (biased query, key and value projections), Qwen2
//! with a sliding window on its second layer, Mistral (a sliding window on
//! every layer), Qwen3 (per-head q/k norms and a different head size), Llama 3
//! (scaled RoPE), Phi-3 (fused qkv and gate_up weights, a sliding window on
//! every layer), Granite (embedding, residual, attention and logits scaling
//! multipliers), SmolLM3 (a layer without RoPE), GPT-2 (LayerNorm, learned
//! positions, no RoPE, a fused `c_attn`, a plain GELU MLP, an odd vocabulary
//! of 97), GPT-Neo (LayerNorm, learned positions, no RoPE, unscaled attention
//! scores, global and local layers, a plain GELU MLP and the two unread
//! attention buffers), GPT-NeoX (LayerNorm, partial RoPE, parallel and
//! sequential residuals, head-interleaved `query_key_value`, `attention.dense`,
//! a plain GELU MLP, untied `embed_out.weight` and the three unread attention
//! buffers), BLOOM (LayerNorm including
//! `word_embeddings_layernorm`, ALiBi position biases with power-of-two and
//! non-power-of-two head counts, head-interleaved `query_key_value`,
//! `self_attention.dense`, a plain GELU MLP and a tied head) and OPT
//! (LayerNorm, learned positions with fixed offset 2, no RoPE, a plain ReLU
//! MLP), StarCoder2 (LayerNorm, GQA, full RoPE, a sliding window on every
//! layer, biases on all six block linears, a plain GELU-tanh MLP and a tied
//! head) and Phi (single shared LayerNorm, parallel residuals, partial RoPE,
//! `self_attn.dense`, biases on all six block linears and on `lm_head`, a
//! plain GELU-new MLP and an untied head), and GPT-J (single shared LayerNorm,
//! parallel residuals, partial RoPE over neighbouring pairs, no bias on
//! attention, biases on `mlp.fc_in`, `mlp.fc_out` and `lm_head`, a plain
//! GELU-new MLP and an untied head).
//!
//! `scripts/gen_family_fixtures.py` builds one tiny random model per family,
//! saves it, and records its logits and the gradients of a cross-entropy
//! loss with respect to every decoder-block linear weight. These tests load
//! each saved checkpoint through [`Lfm2ModelBuilder`] and compare. A new
//! family is one row in the generator, one [`Family`] constant and one
//! `family!` line at the bottom of this file.
//!
//! They need a GPU, so they are `#[ignore]`d by default. Without
//! `FERROTENSOR_FAMILY_FIXTURES` they print a message and skip; CI sets it:
//!
//! ```text
//! python scripts/gen_family_fixtures.py /tmp/family-fixtures   # add --only gpt2 for one row
//! FERROTENSOR_FAMILY_FIXTURES=/tmp/family-fixtures \
//!   cargo test --release -p ferrotensor-trainer --test family_parity -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::{gpu, host, pseudo_random, sorted_lora_params, Gpu, TempDir};
use ferrotensor_autograd::{no_grad, AdamW};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_graph::{FuseChoice, FusedMode, Linear};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::checkpoint::{
    apply_checkpoint, load_lora_checkpoint, save_lora_checkpoint, LoraMetadata,
};
use ferrotensor_trainer::{masked_cross_entropy, supervised_head_loss, Trainer};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

/// Logits agree with transformers within this absolute error, as in the
/// Llama parity tests (`model_correctness.rs`): both sides compute in f32,
/// so they differ only in summation order and in `exp`, `sin` and `cos`,
/// about 1e-5 on logits of order 1, while a dropped bias or an unscaled RoPE
/// moves them by more than 0.05 (checked in the logits test).
const REFERENCE_TOL: f32 = 1e-3;

/// Gradients pass when `|actual - expected| <= ATOL + RTOL * |expected|`,
/// the rule and values of `gradient_parity.rs`.
const ATOL: f32 = 1e-4;
const RTOL: f32 = 1e-3;

const LLAMA_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// GPT-2 names its output and MLP projections `c_proj`, `c_fc` and `c_proj`;
/// the model keeps `c_attn` as three projections.
const GPT2_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.c_proj",
    "mlp.c_fc",
    "mlp.c_proj",
];

/// GPT-Neo names its attention output projection `out_proj` and its plain MLP
/// projections `c_fc` and `c_proj`.
const GPT_NEO_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "mlp.c_fc",
    "mlp.c_proj",
];

/// GPT-NeoX names its attention output projection `dense` and its plain MLP
/// projections `dense_h_to_4h` and `dense_4h_to_h`; the model keeps
/// `query_key_value` as three projections.
const GPT_NEOX_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.dense",
    "mlp.dense_h_to_4h",
    "mlp.dense_4h_to_h",
];

/// GPT-J names its attention output projection `out_proj` and its plain MLP
/// projections `fc_in` and `fc_out`.
const GPTJ_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "mlp.fc_in",
    "mlp.fc_out",
];

/// BLOOM names its attention output projection `dense` and its plain MLP
/// projections `dense_h_to_4h` and `dense_4h_to_h`; the model keeps
/// `query_key_value` as three projections.
const BLOOM_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.dense",
    "mlp.dense_h_to_4h",
    "mlp.dense_4h_to_h",
];

/// OPT names its attention output projection `out_proj` and its plain MLP
/// projections `fc1` and `fc2` directly under `model.layers.N`.
const OPT_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "fc1",
    "fc2",
];

/// StarCoder2 names its attention projections like Llama and its plain MLP
/// projections `c_fc` and `c_proj`.
const STARCODER2_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.c_fc",
    "mlp.c_proj",
];

/// Phi names its attention output projection `dense` and its plain MLP
/// projections `fc1` and `fc2`.
const PHI_LINEARS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.dense",
    "mlp.fc1",
    "mlp.fc2",
];

/// What differs between the rows of the fixture table.
struct Family {
    /// The row of `gen_family_fixtures.py` and the fixture subdirectory.
    name: &'static str,
    /// The decoder-block linear layers, by weight name without the layer
    /// prefix and `.weight`, in the order of the fixture's gradients.
    linears: &'static [&'static str],
    /// LoRA target modules that select each of `linears` exactly once.
    lora_targets: &'static [&'static str],
    /// Rows of the output head, as written in the checkpoint's config.
    vocab: usize,
    /// The linear modules that carry a bias in the checkpoint.
    biased: &'static [&'static str],
    /// Entries of each layer's RoPE table when the family scales RoPE.
    rope_table: Option<usize>,
    /// The attention window of each layer, in tokens.
    windows: &'static [Option<u32>],
    /// Switches off the feature the row tests, so the logits test can show
    /// that the comparison depends on it.
    control: fn(&mut Lfm2Model),
    /// Suffixes of the checkpoint tensors that the builder has no use for.
    unread: &'static [&'static str],
}

fn drop_biases(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            for proj in [&mut attn.q_proj, &mut attn.k_proj, &mut attn.v_proj] {
                proj.bias = None;
            }
        }
    }
}

fn drop_positions(model: &mut Lfm2Model) {
    model.embed_positions = None;
}

fn drop_position_offset(model: &mut Lfm2Model) {
    model.embed_positions_offset = 0;
}

fn drop_rope_scaling(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            attn.rope_inv_freq = None;
        }
    }
}

fn drop_windows(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            attn.window = None;
        }
    }
}

fn drop_qk_norms(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            attn.q_norm = None;
            attn.k_norm = None;
        }
    }
}

fn drop_granite_scales(model: &mut Lfm2Model) {
    model.embedding_scale = 1.0;
    model.logits_scale = 1.0;
    for layer in &mut model.layers {
        layer.residual_scale = 1.0;
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            attn.attention_scale = None;
        }
    }
}

fn enable_all_rope(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            attn.rope = true;
        }
    }
}

fn disable_parallel_residual(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        layer.parallel_residual = false;
    }
}

fn enable_parallel_residual(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        layer.parallel_residual = true;
    }
}

fn drop_alibi(model: &mut Lfm2Model) {
    for layer in &mut model.layers {
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            attn.alibi = None;
        }
    }
}

fn drop_lm_head_bias(model: &mut Lfm2Model) {
    model.lm_head.bias = None;
}

const LLAMA_TARGETS: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

const QWEN2: Family = Family {
    name: "qwen2",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &["q_proj", "k_proj", "v_proj"],
    rope_table: None,
    // `use_sliding_window` is false, so the config's `sliding_window` of 128
    // is dropped, as transformers drops it.
    windows: &[None, None],
    control: drop_biases,
    unread: &[],
};

/// `use_sliding_window` with `max_window_layers` 1: layer 0 attends to the
/// whole sequence and layer 1 to the last 4 tokens.
const QWEN2_WINDOW: Family = Family {
    name: "qwen2_window",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &["q_proj", "k_proj", "v_proj"],
    rope_table: None,
    windows: &[None, Some(4)],
    control: drop_windows,
    unread: &[],
};

/// Mistral windows every layer to 4 tokens.
const MISTRAL: Family = Family {
    name: "mistral",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &[],
    rope_table: None,
    windows: &[Some(4), Some(4)],
    control: drop_windows,
    unread: &[],
};

const LLAMA3: Family = Family {
    name: "llama3",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &[],
    windows: &[None, None],
    // One entry per rotation pair of the 16-wide head.
    rope_table: Some(8),
    control: drop_rope_scaling,
    unread: &[],
};

/// Qwen3: bias-free projections, per-head q/k norms, head_dim different from
/// hidden_size divided by heads, tied embeddings, and a RoPE base of 1e6.
const QWEN3: Family = Family {
    name: "qwen3",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &[],
    rope_table: None,
    windows: &[None, None],
    control: drop_qk_norms,
    unread: &[],
};

/// Phi-3: fused `qkv_proj` and `gate_up_proj` weights, an untied head and a
/// window of 4 tokens on every layer.
const PHI3: Family = Family {
    name: "phi3",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &[],
    rope_table: None,
    windows: &[Some(4), Some(4)],
    control: drop_windows,
    unread: &[],
};

/// Granite: Llama-style weights with an untied head and four scaling
/// multipliers (`embedding_multiplier`, `residual_multiplier`,
/// `attention_multiplier` and `logits_scaling`).
const GRANITE: Family = Family {
    name: "granite",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &[],
    rope_table: None,
    windows: &[None, None],
    control: drop_granite_scales,
    unread: &[],
};

/// SmolLM3: Llama layout with RoPE on layer 0 and NoPE on layer 1, RoPE base
/// 2e6 and tied embeddings. The control enables RoPE on every layer.
const SMOLLM3: Family = Family {
    name: "smollm3",
    linears: LLAMA_LINEARS,
    lora_targets: LLAMA_TARGETS,
    vocab: 96,
    biased: &[],
    rope_table: None,
    windows: &[None, None],
    control: enable_all_rope,
    unread: &[],
};

/// GPT-2: biases on every projection, learned positions instead of RoPE, and
/// the two attention buffers of old checkpoints, which nothing reads. The
/// control drops the position table, which moves the logits.
const GPT2: Family = Family {
    name: "gpt2",
    linears: GPT2_LINEARS,
    // `q_proj`, `k_proj` and `v_proj` match the three halves of `c_attn`;
    // the others name the output and MLP projections without matching one
    // another.
    lora_targets: &[
        "q_proj",
        "k_proj",
        "v_proj",
        "attn.c_proj",
        "mlp.c_fc",
        "mlp.c_proj",
    ],
    vocab: 97,
    biased: &["q_proj", "k_proj", "v_proj", "c_proj", "c_fc"],
    rope_table: None,
    windows: &[None, None],
    control: drop_positions,
    // With the dot: "attn.bias" alone would also match `c_attn.bias`.
    unread: &[".attn.bias", ".attn.masked_bias"],
};

/// GPT-Neo: learned positions instead of RoPE, unscaled attention scores
/// (`1.0`), layer 0 global and layer 1 local with window 4, biases on
/// `out_proj`, `c_fc` and `c_proj` only, a plain GELU MLP, and the two
/// attention buffers of old checkpoints, which nothing reads. The control
/// drops the local window; a separate test checks the attention scale.
const GPT_NEO: Family = Family {
    name: "gpt_neo",
    linears: GPT_NEO_LINEARS,
    lora_targets: &["q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj"],
    vocab: 96,
    biased: &["out_proj", "c_fc", "c_proj"],
    rope_table: None,
    windows: &[None, Some(4)],
    control: drop_windows,
    unread: &[".attn.attention.bias", ".attn.attention.masked_bias"],
};

/// GPT-NeoX: partial RoPE (`rotary_dim = 8` of `head_dim = 16`), parallel
/// attention and MLP residuals, biases on every projection, a plain GELU MLP,
/// untied `embed_out.weight`, and the three attention buffers of old
/// checkpoints, which nothing reads. The control switches parallel residuals
/// off; a separate test checks `rotary_dim`.
const GPT_NEOX: Family = Family {
    name: "gpt_neox",
    linears: GPT_NEOX_LINEARS,
    // `dense` matches all three dense projections; `attention.dense` selects
    // the output projection only.
    lora_targets: &[
        "q_proj",
        "k_proj",
        "v_proj",
        "attention.dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
    ],
    vocab: 96,
    biased: &[
        "q_proj",
        "k_proj",
        "v_proj",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
    ],
    rope_table: None,
    windows: &[None, None],
    control: disable_parallel_residual,
    unread: &[
        ".attention.bias",
        ".attention.masked_bias",
        ".attention.rotary_emb.inv_freq",
    ],
};

/// GPT-NeoX with `use_parallel_residual: false`. The control switches parallel
/// residuals on.
const GPT_NEOX_SEQUENTIAL: Family = Family {
    name: "gpt_neox_sequential",
    control: enable_parallel_residual,
    ..GPT_NEOX
};

/// GPT-J: single shared LayerNorm with bias, parallel residuals, partial RoPE
/// (`rotary_dim = 8` of `head_dim = 20`), no bias in attention, biases on
/// `fc_in` and `fc_out`, a plain GELU-new MLP and an untied `lm_head` with a
/// bias. The control drops `lm_head.bias`.
const GPTJ: Family = Family {
    name: "gptj",
    linears: GPTJ_LINEARS,
    lora_targets: &["q_proj", "k_proj", "v_proj", "out_proj", "fc_in", "fc_out"],
    vocab: 96,
    biased: &["fc_in", "fc_out"],
    rope_table: None,
    windows: &[None, None],
    control: drop_lm_head_bias,
    unread: &[],
};

/// BLOOM: LayerNorm with bias (including `word_embeddings_layernorm`), ALiBi
/// position biases with 4 heads (power of two), biases on every projection, a
/// plain GELU MLP and a tied head. The control removes the ALiBi table.
const BLOOM: Family = Family {
    name: "bloom",
    linears: BLOOM_LINEARS,
    // `dense` matches all three dense projections; `self_attention.dense`
    // selects the output projection only.
    lora_targets: &[
        "q_proj",
        "k_proj",
        "v_proj",
        "self_attention.dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
    ],
    vocab: 96,
    biased: &[
        "q_proj",
        "k_proj",
        "v_proj",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
    ],
    rope_table: None,
    windows: &[None, None],
    control: drop_alibi,
    unread: &[],
};

/// BLOOM with 6 heads (`hidden_size = 96`, `head_dim = 16`), which takes the
/// non-power-of-two ALiBi slope formula.
const BLOOM_SIX_HEADS: Family = Family {
    name: "bloom_six_heads",
    ..BLOOM
};

/// OPT: biases on every projection, learned positions with fixed offset 2
/// instead of RoPE, and a plain ReLU MLP. The control drops the offset.
const OPT: Family = Family {
    name: "opt",
    linears: OPT_LINEARS,
    lora_targets: &["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    vocab: 96,
    biased: &["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    rope_table: None,
    windows: &[None, None],
    control: drop_position_offset,
    unread: &[],
};

/// StarCoder2: LayerNorm with bias, GQA, full RoPE, sliding window of 4 tokens
/// on every layer, biases on all six block linears, a plain GELU-tanh MLP and
/// a tied head. The control drops the sliding window.
const STARCODER2: Family = Family {
    name: "starcoder2",
    linears: STARCODER2_LINEARS,
    lora_targets: &["q_proj", "k_proj", "v_proj", "o_proj", "c_fc", "c_proj"],
    vocab: 96,
    biased: &["q_proj", "k_proj", "v_proj", "o_proj", "c_fc", "c_proj"],
    rope_table: None,
    windows: &[Some(4), Some(4)],
    control: drop_windows,
    unread: &[],
};

/// Phi: single shared LayerNorm with bias, parallel residuals, partial RoPE
/// (`rotary_dim = 8` of `head_dim = 20`), biases on all six block linears and
/// on `lm_head`, a plain GELU-new MLP and an untied head. The control drops
/// `lm_head.bias`.
const PHI: Family = Family {
    name: "phi",
    linears: PHI_LINEARS,
    lora_targets: &["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
    vocab: 96,
    biased: &["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
    rope_table: None,
    windows: &[None, None],
    control: drop_lm_head_bias,
    unread: &[],
};

#[derive(Deserialize)]
struct Case {
    ids: Vec<u32>,
    targets: Vec<u32>,
    loss: f32,
}

struct Fixture {
    dir: PathBuf,
    case: Case,
    /// `(shape, values)` by name: `logits` and `grad.<weight name>`.
    expected: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Fixture {
    /// `None`, with a message, when `FERROTENSOR_FAMILY_FIXTURES` is unset, so
    /// the suite still runs on a machine without PyTorch. A path that is set
    /// but wrong fails, which keeps CI strict.
    fn load(name: &str) -> Option<Self> {
        let Some(root) = std::env::var_os("FERROTENSOR_FAMILY_FIXTURES").map(PathBuf::from) else {
            eprintln!(
                "skipping {name} parity; set FERROTENSOR_FAMILY_FIXTURES to the output of scripts/gen_family_fixtures.py"
            );
            return None;
        };
        let dir = root.join(name);
        let case = std::fs::read_to_string(dir.join("cases.json")).expect("read cases.json");
        let bytes = std::fs::read(dir.join("expected.safetensors")).expect("read expected");
        let file = safetensors::SafeTensors::deserialize(&bytes).expect("parse expected");
        let expected = file
            .tensors()
            .into_iter()
            .map(|(name, view)| {
                assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name} is not f32");
                let values = view
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                (name, (view.shape().to_vec(), values))
            })
            .collect();
        Some(Self {
            dir,
            case: serde_json::from_str(&case).expect("parse cases.json"),
            expected,
        })
    }

    fn expected(&self, name: &str) -> &(Vec<usize>, Vec<f32>) {
        self.expected
            .get(name)
            .unwrap_or_else(|| panic!("fixture has no {name}"))
    }

    fn weights(&self) -> WeightsContext {
        let mut weights = WeightsContext::new();
        weights
            .load_model_dir(self.dir.join("model"))
            .expect("weights");
        weights
    }

    fn build_from(
        &self,
        weights: &WeightsContext,
        gpu: &Gpu,
        lora: Option<LoRaConfig>,
        f16_weights: bool,
    ) -> Lfm2Model {
        let config = ModelLoader::load_config(self.dir.join("model/config.json")).expect("config");
        let mut builder =
            Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), weights, config)
                .with_f16_weights(f16_weights);
        if let Some(lora) = lora {
            builder = builder.with_lora(lora);
        }
        builder.build().expect("build")
    }

    fn build(&self, gpu: &Gpu, lora: Option<LoRaConfig>, f16_weights: bool) -> Lfm2Model {
        self.build_from(&self.weights(), gpu, lora, f16_weights)
    }
}

/// Every decoder-block linear layer with its weight name.
fn linears<'a>(family: &Family, model: &'a Lfm2Model) -> Vec<(String, &'a Linear)> {
    let mut out = Vec::new();
    for (l, layer) in model.layers.iter().enumerate() {
        let Lfm2LayerOp::Attention(attn) = &layer.op else {
            panic!("layer {l} should be attention");
        };
        let mlp = &layer.mlp;
        let mut layer_linears = vec![&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj];
        layer_linears.extend(mlp.gate_proj.as_ref());
        layer_linears.push(&mlp.up_proj);
        layer_linears.push(&mlp.down_proj);
        assert_eq!(
            layer_linears.len(),
            family.linears.len(),
            "linear layers of block {l}"
        );
        for (name, linear) in family.linears.iter().zip(layer_linears) {
            out.push((format!("model.layers.{l}.{name}.weight"), linear));
        }
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert!(actual.iter().all(|v| v.is_finite()), "{what}: non-finite");
    let diff = max_abs_diff(actual, expected);
    assert!(diff <= tol, "{what}: max abs diff {diff} > {tol}");
}

fn logits_match_transformers(family: &Family) {
    let Some(fixture) = Fixture::load(family.name) else {
        return;
    };
    let gpu = gpu();
    let mut model = fixture.build(&gpu, None, false);
    for (name, linear) in linears(family, &model) {
        let biased = family.biased.iter().any(|p| name.contains(p));
        assert_eq!(linear.bias.is_some(), biased, "bias of {name}");
    }
    let mut windows = Vec::new();
    for layer in &model.layers {
        let Lfm2LayerOp::Attention(attn) = &layer.op else {
            panic!("every layer should be attention");
        };
        let table = attn.rope_inv_freq.as_ref().map(|t| t.values().len());
        assert_eq!(table, family.rope_table, "RoPE table length");
        windows.push(attn.window);
    }
    assert_eq!(windows, family.windows, "attention window of each layer");
    // The output head, tied to the embeddings or a checkpoint tensor of its own.
    let config = ModelLoader::load_config(fixture.dir.join("model/config.json")).expect("config");
    assert_eq!(
        (model.lm_head.in_features(), model.lm_head.out_features()),
        (config.hidden_size, family.vocab)
    );

    let (shape, expected) = fixture.expected("logits");
    let logits = model.forward(&gpu.engine, &fixture.case.ids, 0, None, None);
    assert_eq!(&logits.data.shape, shape);
    let actual = host(&gpu, &logits);
    assert_close(&actual, expected, REFERENCE_TOL, "logits vs transformers");

    // The feature matters, or the comparison above would not prove that it
    // loads: without it the logits move.
    (family.control)(&mut model);
    let without = host(
        &gpu,
        &model.forward(&gpu.engine, &fixture.case.ids, 0, None, None),
    );
    assert!(
        max_abs_diff(&without, expected) > 0.05,
        "switching off the feature of {} barely changes the logits",
        family.name
    );
}

fn kv_cache_and_batched_forward_match_transformers(family: &Family) {
    let Some(fixture) = Fixture::load(family.name) else {
        return;
    };
    let gpu = gpu();
    let model = fixture.build(&gpu, None, false);
    let ids = &fixture.case.ids;
    let (_, expected) = fixture.expected("logits");

    let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
    let prompt = 5;
    let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
    let mut decoded = host(&gpu, &prefill);
    for pos in prompt..ids.len() {
        let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
        decoded.extend(host(&gpu, &step));
    }
    assert_close(&decoded, expected, REFERENCE_TOL, "cached decoding");

    let batched = model.forward_batch(&gpu.engine, &[ids.as_slice(), ids.as_slice()]);
    let batched = host(&gpu, &batched);
    let (first, second) = batched.split_at(expected.len());
    assert_close(first, expected, REFERENCE_TOL, "batch row 0");
    assert_close(second, expected, REFERENCE_TOL, "batch row 1");
}

fn f16_base_weights_stay_close_to_transformers(family: &Family) {
    let Some(fixture) = Fixture::load(family.name) else {
        return;
    };
    let gpu = gpu();
    let model = fixture.build(&gpu, None, true);
    let actual = host(
        &gpu,
        &model.forward(&gpu.engine, &fixture.case.ids, 0, None, None),
    );
    // The bound of `f16_base_weights_stay_close_to_f32` in
    // model_correctness.rs; biases and norms stay f32.
    let (_, expected) = fixture.expected("logits");
    assert_close(&actual, expected, 1e-2, "f16 logits vs transformers");
}

/// With B = 0 a LoRA adapter leaves the forward unchanged, and the gradient
/// of B is `scale * A^T (x^T dY)`, where `x^T dY` is the gradient of the
/// base weight in Ferrotensor's `[in, out]` layout: transformers' weight
/// gradient (`[out, in]`) gives the expected value of every B. Biases stay
/// frozen.
fn lora_gradients_match_transformers(family: &Family) {
    let Some(fixture) = Fixture::load(family.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: family
            .lora_targets
            .iter()
            .map(|m| (*m).to_string())
            .collect(),
    };
    let scale = lora.alpha / lora.rank as f32;
    let model = fixture.build(&gpu, Some(lora), false);
    assert_eq!(model.lora_params().len(), 2 * 2 * family.linears.len());

    let ids = &fixture.case.ids;
    let logits = model.forward(&gpu.engine, ids, 0, None, None);
    let mask = vec![1u8; ids.len()];
    let loss = masked_cross_entropy(&logits, &fixture.case.targets, &mask, &gpu.engine)
        .expect("supervised positions");
    assert!(
        (loss.value - fixture.case.loss).abs() <= ATOL,
        "loss {} vs transformers {}",
        loss.value,
        fixture.case.loss
    );
    loss.tensor.backward(&gpu.engine);

    for (name, linear) in linears(family, &model) {
        if let Some(bias) = &linear.bias {
            assert!(!bias.requires_grad, "{name}: bias trains");
            assert!(bias.grad.borrow().is_none(), "{name}: bias got a gradient");
        }
        let adapter = linear.lora.as_ref().expect("adapter");
        let [in_dim, rank] = adapter.a.data.shape[..] else {
            panic!("{name}: A should be 2-D");
        };
        let out_dim = adapter.b.data.shape[1];
        let a = host(&gpu, &adapter.a);
        let (shape, weight_grad) = fixture.expected(&format!("grad.{name}"));
        assert_eq!(shape, &[out_dim, in_dim], "{name}: gradient shape");
        let expected: Vec<f32> = (0..rank)
            .flat_map(|r| {
                let a = &a;
                (0..out_dim).map(move |o| {
                    let dot: f32 = (0..in_dim)
                        .map(|i| a[i * rank + r] * weight_grad[o * in_dim + i])
                        .sum();
                    scale * dot
                })
            })
            .collect();
        let grad = adapter
            .b
            .grad
            .borrow()
            .clone()
            .unwrap_or_else(|| panic!("{name}: B has no gradient"));
        let actual = pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback");
        assert!(
            expected.iter().any(|v| v.abs() > 1e-3),
            "{name}: expected gradient is too small to test"
        );
        for (index, (got, want)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() <= ATOL + RTOL * want.abs(),
                "{name}: grad B[{index}] {got} vs {want}"
            );
        }
    }
}

/// The builder reads every tensor of the checkpoint except the ones the
/// family lists as unread, so a family that loads and runs cannot drop a
/// weight unseen: the failure names the tensor. This checks that a tensor was
/// read, not that it was kept: a tensor that is read and then thrown away is
/// caught by the logits comparison, not here.
fn every_weight_is_used(family: &Family) {
    let Some(fixture) = Fixture::load(family.name) else {
        return;
    };
    let gpu = gpu();
    let weights = fixture.weights();
    let _model = fixture.build_from(&weights, &gpu, None, false);
    let expected: BTreeSet<String> = weights
        .tensor_names()
        .filter(|name| !family.unread.iter().any(|suffix| name.ends_with(suffix)))
        .map(str::to_string)
        .collect();
    let read: BTreeSet<String> = weights.tensors_read().into_iter().collect();
    let unused: Vec<_> = expected.difference(&read).collect();
    assert!(
        unused.is_empty(),
        "{}: tensors in the checkpoint that the builder never read: {unused:?}",
        family.name
    );
    let unknown: Vec<_> = read.difference(&expected).collect();
    assert!(
        unknown.is_empty(),
        "{}: tensors the builder read that are not in the checkpoint or are listed as unread: {unknown:?}",
        family.name
    );
}

/// One module of tests per family, each with the same checks on its own
/// fixture.
/// The builder refuses a `vocab_size` one larger or one smaller than the
/// fixture's token table, with both numbers.
fn a_vocab_size_that_does_not_fit_is_refused(family: &Family) {
    let Some(fixture) = Fixture::load(family.name) else {
        return;
    };
    let gpu = gpu();
    let weights = fixture.weights();
    for vocab in [family.vocab + 1, family.vocab - 1] {
        let mut config =
            ModelLoader::load_config(fixture.dir.join("model/config.json")).expect("config");
        config.vocab_size = vocab;
        let error = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
            .build()
            .err()
            .expect("the vocab_size does not fit")
            .to_string();
        let numbers = format!(
            "has {} rows, one per token, but config.json gives vocab_size {vocab}",
            family.vocab
        );
        assert!(error.contains(&numbers), "{}: {error}", family.name);
    }
}

macro_rules! family {
    ($module:ident, $family:expr) => {
        mod $module {
            use super::*;

            #[test]
            #[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
            fn logits_match_transformers() {
                super::logits_match_transformers(&$family);
            }

            #[test]
            #[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
            fn kv_cache_and_batched_forward_match_transformers() {
                super::kv_cache_and_batched_forward_match_transformers(&$family);
            }

            #[test]
            #[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
            fn f16_base_weights_stay_close_to_transformers() {
                super::f16_base_weights_stay_close_to_transformers(&$family);
            }

            #[test]
            #[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
            fn lora_gradients_match_transformers() {
                super::lora_gradients_match_transformers(&$family);
            }

            #[test]
            #[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
            fn every_weight_is_used() {
                super::every_weight_is_used(&$family);
            }

            #[test]
            #[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
            fn a_vocab_size_that_does_not_fit_is_refused() {
                super::a_vocab_size_that_does_not_fit_is_refused(&$family);
            }
        }
    };
}

family!(qwen2, QWEN2);
family!(qwen2_window, QWEN2_WINDOW);
family!(mistral, MISTRAL);
family!(llama3, LLAMA3);
family!(qwen3, QWEN3);
family!(phi3, PHI3);
family!(granite, GRANITE);
family!(smollm3, SMOLLM3);
family!(gpt2, GPT2);
family!(gpt_neo, GPT_NEO);
family!(gpt_neox, GPT_NEOX);
family!(gptj, GPTJ);
family!(gpt_neox_sequential, GPT_NEOX_SEQUENTIAL);
family!(bloom, BLOOM);
family!(bloom_six_heads, BLOOM_SIX_HEADS);
family!(opt, OPT);
family!(phi, PHI);
family!(starcoder2, STARCODER2);

/// The fused q/k/v attention rotates Q and K inside its own kernels, so it
/// reads the scaled table and the window too: its logits and loss stay with
/// transformers, and they leave transformers when the family's feature is
/// switched off. Only bias-free projections fuse, so the Qwen2 rows are out.
fn fused_attention_applies_the_feature(family: &Family) {
    let Some(fixture) = Fixture::load(family.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), true);
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert!(groups >= model.layers.len(), "every block fuses q, k and v");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;

    // The training forward is the one that takes the fused attention path.
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        2e-2,
        "fused logits vs transformers",
    );
    let mask = vec![1u8; ids.len()];
    let loss = masked_cross_entropy(&logits, &fixture.case.targets, &mask, &gpu.engine)
        .expect("supervised positions");
    assert!(
        (loss.value - fixture.case.loss).abs() <= 1e-2,
        "fused loss {} vs transformers {}",
        loss.value,
        fixture.case.loss
    );

    (family.control)(&mut model);
    let unscaled = host(
        &gpu,
        &model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None),
    );
    assert!(
        max_abs_diff(&unscaled, expected) > 0.05,
        "switching off the feature of {} barely changes the fused logits",
        family.name
    );
}

#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn llama3_fused_attention_applies_the_scaling() {
    fused_attention_applies_the_feature(&LLAMA3);
}

#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn mistral_fused_attention_applies_the_window() {
    fused_attention_applies_the_feature(&MISTRAL);
}

#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn granite_fused_attention_applies_the_scale() {
    fused_attention_applies_the_feature(&GRANITE);
}

#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn granite_each_scale_moves_the_logits() {
    let Some(fixture) = Fixture::load(GRANITE.name) else {
        return;
    };
    let gpu = gpu();
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;

    type Reset = fn(&mut Lfm2Model);
    let cases: [(&str, Reset); 4] = [
        ("embedding_scale", |m| m.embedding_scale = 1.0),
        ("residual_scale", |m| {
            for layer in &mut m.layers {
                layer.residual_scale = 1.0;
            }
        }),
        ("attention_scale", |m| {
            for layer in &mut m.layers {
                if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
                    attn.attention_scale = None;
                }
            }
        }),
        ("logits_scale", |m| m.logits_scale = 1.0),
    ];

    for (name, reset) in cases {
        let mut model = fixture.build(&gpu, None, false);
        reset(&mut model);
        let moved = max_abs_diff(
            &host(&gpu, &model.forward(&gpu.engine, ids, 0, None, None)),
            expected,
        );
        assert!(
            moved > 0.05,
            "resetting granite {name} barely changes the logits ({moved})"
        );
    }
}

#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn granite_chunked_head_applies_logits_scaling() {
    let Some(fixture) = Fixture::load(GRANITE.name) else {
        return;
    };
    let gpu = gpu();
    let lora = || LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: vec!["q_proj".to_string()],
    };
    let ids = &fixture.case.ids;
    let targets = &fixture.case.targets;
    let mask = vec![1u8; ids.len()];

    let full_model = fixture.build(&gpu, Some(lora()), false);
    let logits = full_model.forward(&gpu.engine, ids, 0, None, None);
    let loss =
        masked_cross_entropy(&logits, targets, &mask, &gpu.engine).expect("supervised positions");
    loss.tensor.backward(&gpu.engine);
    let expected_grad = {
        let Lfm2LayerOp::Attention(attn) = &full_model.layers[0].op else {
            panic!("layer 0 should be attention");
        };
        let grad = attn
            .q_proj
            .lora
            .as_ref()
            .expect("q_proj adapter")
            .b
            .grad
            .borrow()
            .clone()
            .expect("q_proj B gradient");
        pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback")
    };
    assert!(
        expected_grad.iter().any(|v| v.abs() > 1e-3),
        "expected gradient is too small to test"
    );

    let chunked_model = fixture.build(&gpu, Some(lora()), false);
    let (eval_loss, eval_tokens) =
        supervised_head_loss(&chunked_model, &gpu.engine, ids, targets, &mask, 1)
            .expect("supervised head loss")
            .expect("supervised positions");
    assert_eq!(eval_tokens, ids.len());
    assert!(
        (eval_loss - loss.value).abs() <= ATOL,
        "supervised_head_loss {eval_loss} vs full {loss_value}",
        loss_value = loss.value
    );

    let train_params = chunked_model.lora_params();
    let mut trainer = Trainer::new(
        chunked_model,
        Box::new(AdamW::new(gpu.engine.clone(), 0.0)),
        gpu.ctx.clone(),
        gpu.engine.clone(),
    )
    .with_head_chunk_rows(3)
    .with_grad_accum_steps(2)
    .with_length_bucket(1)
    .with_supervised_head_rows(false);
    let stats = trainer
        .train_step_masked(ids, targets, Some(&mask), &train_params)
        .expect("chunked training step");
    assert!(!stats.optimizer_step);
    assert_eq!(stats.tokens, ids.len());
    assert!(
        (stats.loss - loss.value).abs() <= ATOL,
        "chunked loss {} vs full {}",
        stats.loss,
        loss.value
    );

    let Lfm2LayerOp::Attention(attn) = &trainer.model.layers[0].op else {
        panic!("layer 0 should be attention");
    };
    let grad = attn
        .q_proj
        .lora
        .as_ref()
        .expect("q_proj adapter")
        .b
        .grad
        .borrow()
        .clone()
        .expect("chunked q_proj B gradient");
    let actual_grad = pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback");
    for (index, (&got, &want)) in actual_grad.iter().zip(&expected_grad).enumerate() {
        let got = got * 2.0;
        assert!(
            (got - want).abs() <= ATOL + RTOL * want.abs(),
            "chunked q_proj grad B[{index}] {got} vs {want}"
        );
    }
}

/// GPT-2 has no RoPE and a bias on every projection, so no projection group
/// fuses: forcing the fused mode builds none, and the training forward still
/// matches transformers (a fused attention kernel would rotate Q and K with
/// a table GPT-2 does not have).
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gpt2_fused_projections_refuse_no_rope_attention() {
    let Some(fixture) = Fixture::load(GPT2.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "GPT-2 has nothing to fuse");
    let (_, expected) = fixture.expected("logits");
    let logits = model.forward_with_dropout(&gpu.engine, &fixture.case.ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "training forward vs transformers",
    );
}

/// GPT-2 has no RoPE and no gate projection, so `enable_fused_decode` builds
/// no group and neither fold of the fused decode path (the residual add into
/// the output projections, the KV cache write in the split kernel) can run:
/// decoding without a gradient still matches transformers.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gpt2_decoding_takes_no_fused_decode_path() {
    let Some(fixture) = Fixture::load(GPT2.name) else {
        return;
    };
    let gpu = gpu();
    let mut model = fixture.build(&gpu, None, false);
    let groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(groups, (0, 0), "GPT-2 has no fused decode group");

    let ids = &fixture.case.ids;
    let (_, expected) = fixture.expected("logits");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(&decoded, expected, REFERENCE_TOL, "GPT-2 cached decoding");
}

/// SmolLM3 uses RoPE on layer 0 and NoPE on layer 1: forcing fused training
/// projections fuses QKV on layer 0 only (and both GateUp MLPs), training
/// logits and loss stay with transformers, and turning RoPE on for layer 1
/// moves the logits.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn smollm3_fused_skips_nope_layer() {
    let Some(fixture) = Fixture::load(SMOLLM3.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), true);
    let (qkv, gate_up) = model
        .enable_fused_projections_with(&gpu.engine, FusedMode::Force, FuseChoice::ON, 0)
        .expect("enable");
    assert_eq!((qkv, gate_up), (1, 2), "only layer 0 QKV fuses");
    let Lfm2LayerOp::Attention(attn0) = &model.layers[0].op else {
        panic!("layer 0 should be attention");
    };
    let Lfm2LayerOp::Attention(attn1) = &model.layers[1].op else {
        panic!("layer 1 should be attention");
    };
    assert!(attn0.rope && attn0.fused.get().is_some());
    assert!(!attn1.rope && attn1.fused.get().is_none());

    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        2e-2,
        "smollm3 fused logits vs transformers",
    );
    let mask = vec![1u8; ids.len()];
    let loss = masked_cross_entropy(&logits, &fixture.case.targets, &mask, &gpu.engine)
        .expect("supervised positions");
    assert!(
        (loss.value - fixture.case.loss).abs() <= 1e-2,
        "smollm3 fused loss {} vs transformers {}",
        loss.value,
        fixture.case.loss
    );

    enable_all_rope(&mut model);
    let with_all_rope = host(
        &gpu,
        &model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None),
    );
    assert!(
        max_abs_diff(&with_all_rope, expected) > 0.05,
        "enabling RoPE on the NoPE layer barely changes the fused logits"
    );
}

/// SmolLM3 fused decode fuses QKV on the RoPE layer only (and both GateUp
/// MLPs), and cached decoding matches transformers.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn smollm3_fused_decode_takes_rope_layer_only() {
    let Some(fixture) = Fixture::load(SMOLLM3.name) else {
        return;
    };
    let gpu = gpu();
    let mut model = fixture.build(&gpu, None, false);
    let groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(groups, (1, 2), "only layer 0 QKV fuses for decode");
    let Lfm2LayerOp::Attention(attn0) = &model.layers[0].op else {
        panic!("layer 0 should be attention");
    };
    let Lfm2LayerOp::Attention(attn1) = &model.layers[1].op else {
        panic!("layer 1 should be attention");
    };
    assert!(attn0.rope);
    assert!(!attn1.rope);

    let ids = &fixture.case.ids;
    let (_, expected) = fixture.expected("logits");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(&decoded, expected, REFERENCE_TOL, "smollm3 cached decoding");
}

/// OPT has no RoPE, no gate projection and a bias on every projection, so
/// neither `enable_fused_projections` nor `enable_fused_decode` builds any
/// group: forcing the fused mode builds none, the training forward still
/// matches transformers, and cached decoding without a gradient still matches.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn opt_takes_no_fused_projections_or_fused_decode_path() {
    let Some(fixture) = Fixture::load(OPT.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "OPT has nothing to fuse");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "OPT training forward vs transformers",
    );

    let mut model = fixture.build(&gpu, None, false);
    let decode_groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(decode_groups, (0, 0), "OPT has no fused decode group");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(&decoded, expected, REFERENCE_TOL, "OPT cached decoding");
}

/// GPT-Neo leaves attention scores unscaled (`attention_scale = Some(1.0)`).
/// Resetting it to `None` (the default `1 / sqrt(head_dim)`) must move the
/// logits by more than 0.05.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gpt_neo_attention_scale_moves_the_logits() {
    let Some(fixture) = Fixture::load(GPT_NEO.name) else {
        return;
    };
    let gpu = gpu();
    let mut model = fixture.build(&gpu, None, false);
    for layer in &mut model.layers {
        let Lfm2LayerOp::Attention(attn) = &mut layer.op else {
            panic!("every layer should be attention");
        };
        assert_eq!(attn.attention_scale, Some(1.0), "GPT-Neo attention scale");
        attn.attention_scale = None;
    }
    let (_, expected) = fixture.expected("logits");
    let moved = max_abs_diff(
        &host(
            &gpu,
            &model.forward(&gpu.engine, &fixture.case.ids, 0, None, None),
        ),
        expected,
    );
    assert!(
        moved > 0.05,
        "resetting gpt_neo attention_scale barely changes the logits ({moved})"
    );
}

/// GPT-Neo has no RoPE and no gate projection, so neither
/// `enable_fused_projections` nor `enable_fused_decode` builds any group:
/// forcing the fused mode builds none, the training forward still matches
/// transformers, and cached decoding without a gradient still matches past
/// the window of layer 1.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gpt_neo_takes_no_fused_projections_or_fused_decode_path() {
    let Some(fixture) = Fixture::load(GPT_NEO.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "GPT-Neo has nothing to fuse");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    assert!(ids.len() > 4, "input must extend past the window of 4");
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "GPT-Neo training forward vs transformers",
    );

    let mut model = fixture.build(&gpu, None, false);
    let decode_groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(decode_groups, (0, 0), "GPT-Neo has no fused decode group");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(&decoded, expected, REFERENCE_TOL, "GPT-Neo cached decoding");
}

/// GPT-NeoX rotates half of each head (`rotary_dim = 8` of `head_dim = 16`).
/// Setting `rotary_dim = head_dim` must move the logits by more than 0.05.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gpt_neox_rotary_dim_moves_the_logits() {
    let Some(fixture) = Fixture::load(GPT_NEOX.name) else {
        return;
    };
    let gpu = gpu();
    let mut model = fixture.build(&gpu, None, false);
    for layer in &mut model.layers {
        let Lfm2LayerOp::Attention(attn) = &mut layer.op else {
            panic!("every layer should be attention");
        };
        assert_eq!(attn.head_dim, 16, "GPT-NeoX head_dim");
        assert_eq!(attn.rotary_dim, 8, "GPT-NeoX rotary_dim");
        attn.rotary_dim = attn.head_dim;
    }
    let (_, expected) = fixture.expected("logits");
    let moved = max_abs_diff(
        &host(
            &gpu,
            &model.forward(&gpu.engine, &fixture.case.ids, 0, None, None),
        ),
        expected,
    );
    assert!(
        moved > 0.05,
        "resetting gpt_neox rotary_dim barely changes the logits ({moved})"
    );
}

/// GPT-NeoX has partial RoPE, biases on every projection and no gate
/// projection, so neither `enable_fused_projections` nor `enable_fused_decode`
/// builds any group: forcing the fused mode builds none, the training forward
/// still matches transformers, and cached decoding without a gradient still
/// matches.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gpt_neox_takes_no_fused_projections_or_fused_decode_path() {
    let Some(fixture) = Fixture::load(GPT_NEOX.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "GPT-NeoX has nothing to fuse");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "GPT-NeoX training forward vs transformers",
    );

    let mut model = fixture.build(&gpu, None, false);
    let decode_groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(decode_groups, (0, 0), "GPT-NeoX has no fused decode group");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(
        &decoded,
        expected,
        REFERENCE_TOL,
        "GPT-NeoX cached decoding",
    );
}

/// BLOOM uses ALiBi position biases, no RoPE, biases on every projection and
/// no gate projection, so neither `enable_fused_projections` nor
/// `enable_fused_decode` builds any group: forcing the fused mode builds none,
/// the training forward still matches transformers, and cached decoding
/// without a gradient still matches.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn bloom_takes_no_fused_projections_or_fused_decode_path() {
    let Some(fixture) = Fixture::load(BLOOM.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    assert!(
        model.embedding_norm.is_some(),
        "BLOOM must load word_embeddings_layernorm"
    );
    for layer in &model.layers {
        let Lfm2LayerOp::Attention(attn) = &layer.op else {
            panic!("every layer should be attention");
        };
        assert!(attn.alibi.is_some(), "BLOOM must load ALiBi biases");
    }
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "BLOOM has nothing to fuse");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "BLOOM training forward vs transformers",
    );

    let mut model = fixture.build(&gpu, None, false);
    let decode_groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(decode_groups, (0, 0), "BLOOM has no fused decode group");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(&decoded, expected, REFERENCE_TOL, "BLOOM cached decoding");
}

/// Cached BLOOM decoding past `ALIBI_DEFAULT_POSITIONS` (2048) matches a full
/// pass over the same sequence for both power-of-two (4 heads) and
/// non-power-of-two (6 heads) ALiBi slopes, so growing the stored table keeps
/// the same logits.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn bloom_decodes_past_the_stored_alibi_table() {
    for name in [BLOOM.name, BLOOM_SIX_HEADS.name] {
        let Some(fixture) = Fixture::load(name) else {
            return;
        };
        let gpu = gpu();
        let model = fixture.build(&gpu, None, false);
        let prompt = ferrotensor_graph::ALIBI_DEFAULT_POSITIONS - 2;
        let total = ferrotensor_graph::ALIBI_DEFAULT_POSITIONS + 3;
        let ids: Vec<u32> = fixture
            .case
            .ids
            .iter()
            .copied()
            .cycle()
            .take(total)
            .collect();
        let decoded = no_grad(|| {
            let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
            let _prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
            let mut decoded = Vec::new();
            for pos in prompt..ids.len() {
                let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
                decoded.extend(host(&gpu, &step));
            }
            decoded
        });

        let full_model = fixture.build(&gpu, None, false);
        let full = host(&gpu, &full_model.forward(&gpu.engine, &ids, 0, None, None));
        let vocab = full_model.lm_head.out_features();
        assert_close(
            &decoded,
            &full[prompt * vocab..],
            REFERENCE_TOL,
            "BLOOM decoding past 2048 positions",
        );
    }
}

/// StarCoder2 with `use_bias: true` has biases on all six block linears and no
/// gate projection, so `enable_fused_projections` builds no group and the
/// training forward still matches transformers. `enable_fused_decode` fuses
/// QKV attention (its split kernel accepts biases) when the device supports
/// it, keeps the MLP unfused, and cached decoding still matches transformers
/// past the sliding window of 4 tokens.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn starcoder2_fused_projections_stay_off_and_fused_decode_matches() {
    let Some(fixture) = Fixture::load(STARCODER2.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "biased StarCoder2 has no fused training group");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    assert!(ids.len() > 4, "input must extend past the window of 4");
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "StarCoder2 training forward vs transformers",
    );

    let mut model = fixture.build(&gpu, None, false);
    let expected_qkv_decode = if gpu.engine.fused_decode_ready(&gpu.ctx) {
        model.layers.len()
    } else {
        0
    };
    let decode_groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(
        decode_groups,
        (expected_qkv_decode, 0),
        "StarCoder2 fused decode fuses QKV only and no MLP"
    );
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(
        &decoded,
        expected,
        REFERENCE_TOL,
        "StarCoder2 cached decoding",
    );
}

/// Phi has partial RoPE (`rotary_dim = 8` of `head_dim = 20`), a single shared
/// LayerNorm with parallel residuals, biases on every projection and on
/// `lm_head`, and no gate projection, so neither `enable_fused_projections`
/// nor `enable_fused_decode` builds any group: forcing the fused mode builds
/// none, the training forward still matches transformers, and cached decoding
/// without a gradient still matches.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn phi_takes_no_fused_projections_or_fused_decode_path() {
    let Some(fixture) = Fixture::load(PHI.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    assert!(model.lm_head.bias.is_some(), "Phi must load lm_head.bias");
    for layer in &model.layers {
        assert!(layer.ffn_norm.is_none(), "Phi has no ffn_norm");
        assert!(layer.parallel_residual, "Phi uses parallel residuals");
        let Lfm2LayerOp::Attention(attn) = &layer.op else {
            panic!("every layer should be attention");
        };
        assert_eq!(attn.head_dim, 20, "Phi head_dim");
        assert_eq!(attn.rotary_dim, 8, "Phi rotary_dim");
    }
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "Phi has nothing to fuse");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "Phi training forward vs transformers",
    );

    let mut model = fixture.build(&gpu, None, false);
    let decode_groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(decode_groups, (0, 0), "Phi has no fused decode group");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(&decoded, expected, REFERENCE_TOL, "Phi cached decoding");
}

/// GPT-J has partial RoPE (`rotary_dim = 8` of `head_dim = 20`), a single
/// shared LayerNorm with parallel residuals, no bias in attention, and no gate
/// projection, so neither `enable_fused_projections` nor `enable_fused_decode`
/// builds any group: forcing the fused mode builds none, the training forward
/// still matches transformers, and cached decoding without a gradient still
/// matches.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gptj_takes_no_fused_projections_or_fused_decode_path() {
    let Some(fixture) = Fixture::load(GPTJ.name) else {
        return;
    };
    let gpu = gpu();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj", "v_proj"].map(String::from).to_vec(),
    };
    let mut model = fixture.build(&gpu, Some(lora), false);
    assert!(model.lm_head.bias.is_some(), "GPT-J must load lm_head.bias");
    for layer in &model.layers {
        assert!(layer.ffn_norm.is_none(), "GPT-J has no ffn_norm");
        assert!(layer.parallel_residual, "GPT-J uses parallel residuals");
        let Lfm2LayerOp::Attention(attn) = &layer.op else {
            panic!("every layer should be attention");
        };
        assert_eq!(attn.head_dim, 20, "GPT-J head_dim");
        assert_eq!(attn.rotary_dim, 8, "GPT-J rotary_dim");
    }
    let groups = model
        .enable_fused_projections(&gpu.engine, FusedMode::Force)
        .expect("enable");
    assert_eq!(groups, 0, "GPT-J has nothing to fuse");
    let (_, expected) = fixture.expected("logits");
    let ids = &fixture.case.ids;
    let logits = model.forward_with_dropout(&gpu.engine, ids, 0, None, None, None);
    assert_close(
        &host(&gpu, &logits),
        expected,
        REFERENCE_TOL,
        "GPT-J training forward vs transformers",
    );

    let mut model = fixture.build(&gpu, None, false);
    let decode_groups = model.enable_fused_decode(&gpu.engine).expect("enable");
    assert_eq!(decode_groups, (0, 0), "GPT-J has no fused decode group");
    let decoded = no_grad(|| {
        let mut cache = model.new_kv_cache(ids.len()).expect("all-attention model");
        let prompt = 5;
        let prefill = model.forward(&gpu.engine, &ids[..prompt], 0, Some(&mut cache), None);
        let mut decoded = host(&gpu, &prefill);
        for pos in prompt..ids.len() {
            let step = model.forward(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache), None);
            decoded.extend(host(&gpu, &step));
        }
        decoded
    });
    assert_close(&decoded, expected, REFERENCE_TOL, "GPT-J cached decoding");
}

#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gptj_quantized_weights_keep_the_row_order() {
    let Some(fixture) = Fixture::load(GPTJ.name) else {
        return;
    };
    let gpu = gpu();
    let base = gptj_build(&fixture, &gpu, None, false);
    let group = ferrotensor_backend::q4::Q4Group::new(32).expect("group size");
    for bits in [GptjBits::Q8, GptjBits::Q4(group)] {
        gptj_check_quantized_weights(&fixture, &gpu, &base, bits);
    }
}

#[derive(Clone, Copy)]
enum GptjBits {
    Q8,
    Q4(ferrotensor_backend::q4::Q4Group),
}

fn gptj_check_quantized_weights(fixture: &Fixture, gpu: &Gpu, base: &Lfm2Model, bits: GptjBits) {
    let model = {
        let weights = fixture.weights();
        let config =
            ModelLoader::load_config(fixture.dir.join("model/config.json")).expect("config");
        let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config);
        match bits {
            GptjBits::Q8 => builder
                .with_q8_weights(true)
                .build()
                .expect("build q8 GPT-J"),
            GptjBits::Q4(group) => builder
                .with_q4_selection(ferrotensor_graph::model_builder::Q4Selection {
                    modules: vec!["layers".to_string()],
                    skip: Vec::new(),
                    group,
                })
                .build()
                .expect("build q4 GPT-J"),
        }
    };
    let (dtype, half_step) = match bits {
        GptjBits::Q8 => (ferrotensor_backend::DType::Q8, 0.5 / 127.0 / 2.0),
        GptjBits::Q4(_) => (ferrotensor_backend::DType::Q4, 1.0 / 15.0 / 2.0),
    };
    let limit = half_step + 1e-6;
    assert_eq!(model.layers.len(), base.layers.len(), "layer count");
    let mut worst = 0.0f32;
    let mut swapped_worst = 0.0f32;
    for (layer, (model_layer, base_layer)) in model.layers.iter().zip(&base.layers).enumerate() {
        let (Lfm2LayerOp::Attention(model_attn), Lfm2LayerOp::Attention(base_attn)) =
            (&model_layer.op, &base_layer.op)
        else {
            panic!("every layer should be attention");
        };
        for (name, quantized, plain) in [
            ("q_proj", &model_attn.q_proj, &base_attn.q_proj),
            ("k_proj", &model_attn.k_proj, &base_attn.k_proj),
        ] {
            assert_eq!(
                quantized.weight.data.dtype, dtype,
                "{name} of layer {layer}"
            );
            let shape = &plain.weight.data.shape;
            let [k, n] = shape[..] else {
                panic!("{name} of layer {layer} is not 2-D");
            };
            assert!(n >= 3, "{name} of layer {layer} has {n} outputs");
            let expected =
                pollster::block_on(plain.weight.data.to_vec(&gpu.ctx)).expect("readback");
            let words: Vec<u32> = pollster::block_on(quantized.weight.data.to_vec(&gpu.ctx))
                .expect("readback")
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let got = match bits {
                GptjBits::Q8 => ferrotensor_backend::q8::dequantize(&words, k, n),
                GptjBits::Q4(group) => ferrotensor_backend::q4::dequantize(&words, k, n, group),
            };
            assert_eq!(got.len(), expected.len(), "{name} of layer {layer}");
            for input in 0..k {
                for output in 0..n {
                    let index = input * n + output;
                    let swapped_output = if output == 1 {
                        2
                    } else if output == 2 {
                        1
                    } else {
                        output
                    };
                    let swapped = input * n + swapped_output;
                    worst = worst.max((got[index] - expected[index]).abs());
                    swapped_worst = swapped_worst.max((got[index] - expected[swapped]).abs());
                }
            }
        }
    }
    assert!(
        worst <= limit,
        "GPT-J {dtype:?} weights differ from the 32-bit weights by {worst}, limit {limit}"
    );
    assert!(
        swapped_worst > limit,
        "GPT-J {dtype:?} swapped-output check is only {swapped_worst}, limit {limit}"
    );
}

fn gptj_build(
    fixture: &Fixture,
    gpu: &Gpu,
    lora: Option<LoRaConfig>,
    trainable_base: bool,
) -> Lfm2Model {
    let config = ModelLoader::load_config(fixture.dir.join("model/config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights
        .load_model_dir(fixture.dir.join("model"))
        .expect("weights");
    let mut builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_trainable_base(trainable_base);
    if let Some(lora) = lora {
        builder = builder.with_lora(lora);
    }
    builder.build().expect("build")
}

fn gptj_logits(gpu: &Gpu, model: &Lfm2Model, ids: &[u32]) -> Vec<f32> {
    host(gpu, &model.forward(&gpu.engine, ids, 0, None, None))
}

fn gptj_set_lora_b(gpu: &Gpu, model: &Lfm2Model) {
    let (names, params) = sorted_lora_params(model);
    for (index, (name, tensor)) in names.iter().zip(&params).enumerate() {
        if !name.ends_with("lora_B.weight") {
            continue;
        }
        let count = tensor.data.shape.iter().product();
        let values = pseudo_random(count, 900 + index as u64, 0.1);
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensor.data.write_data(&gpu.ctx, &bytes);
    }
}

/// GPT-J reorders the rows of `q_proj` and `k_proj` when it loads them. A
/// saved weight or adapter is already in that order, so loading it must not
/// reorder it again.
#[test]
#[ignore = "needs a GPU; skipped without FERROTENSOR_FAMILY_FIXTURES"]
fn gptj_saved_weights_are_not_reordered_twice() {
    let Some(fixture) = Fixture::load(GPTJ.name) else {
        return;
    };
    let gpu = gpu();
    let ids = &fixture.case.ids;
    let (_, expected) = fixture.expected("logits");
    let dir = TempDir::new("gptj-roundtrip");

    // Trained base weights: the saved model round-trips to the fixture logits.
    let trained = gptj_build(&fixture, &gpu, None, true);
    let path = dir.path().join("trained_weights.safetensors");
    let meta = LoraMetadata::trained_weights("full");
    let named = trained.named_params();
    pollster::block_on(save_lora_checkpoint(&gpu.ctx, &path, &named, Some(&meta)))
        .expect("save trained weights");
    let file = load_lora_checkpoint(&path).expect("load trained weights");
    let fresh = gptj_build(&fixture, &gpu, None, false);
    for layer in &fresh.layers {
        let Lfm2LayerOp::Attention(attn) = &layer.op else {
            panic!("every layer should be attention");
        };
        for linear in [&attn.q_proj, &attn.k_proj] {
            let count: usize = linear.weight.data.shape.iter().product();
            let zeros = vec![0u8; count * 4];
            linear.weight.data.write_data(&gpu.ctx, &zeros);
        }
    }
    apply_checkpoint(&gpu.ctx, &file, &fresh.named_params()).expect("apply trained weights");
    let restored = gptj_logits(&gpu, &fresh, ids);
    assert!(
        max_abs_diff(&restored, expected) <= REFERENCE_TOL,
        "GPT-J trained weights roundtrip: max abs diff {}",
        max_abs_diff(&restored, expected)
    );

    // LoRA: a non-zero adapter survives a save and load without a second
    // reorder of q_proj and k_proj.
    let lora = || LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules: ["q_proj", "k_proj"].map(String::from).to_vec(),
    };
    let model = gptj_build(&fixture, &gpu, Some(lora()), false);
    gptj_set_lora_b(&gpu, &model);
    let before = gptj_logits(&gpu, &model, ids);
    let path = dir.path().join("lora.safetensors");
    pollster::block_on(save_lora_checkpoint(
        &gpu.ctx,
        &path,
        &model.named_lora_params(),
        None,
    ))
    .expect("save LoRA");
    let file = load_lora_checkpoint(&path).expect("load LoRA");
    let fresh = gptj_build(&fixture, &gpu, Some(lora()), false);
    apply_checkpoint(&gpu.ctx, &file, &fresh.named_lora_params()).expect("apply LoRA");
    fresh.refresh_lora_mirrors(&gpu.engine).expect("mirrors");
    let after = gptj_logits(&gpu, &fresh, ids);
    assert_close(&after, &before, 1e-5, "GPT-J LoRA roundtrip");
    assert!(
        max_abs_diff(&before, expected) > 0.05,
        "GPT-J LoRA adapter barely changed the logits"
    );
    assert!(
        max_abs_diff(&after, expected) > 0.05,
        "GPT-J LoRA adapter barely changed the logits"
    );
}
