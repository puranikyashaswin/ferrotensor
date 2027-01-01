//! The family of a checkpoint as data: how its tensors are named, which
//! activation and RoPE table its blocks use, and what each layer is.
//!
//! [`family_spec`] reads a `config.json` once and either returns a
//! [`FamilySpec`] or refuses the config, so a model the forward pass cannot
//! compute fails to load instead of giving wrong logits. Every refusal sits
//! next to the field it guards. The model builder reads the layer, attention,
//! MLP and norm names and the settings from the spec, and
//! [`Architecture::names`] gives the same table to the code that names
//! checkpoint and PEFT tensors (`Lfm2Block::named_params_as`).
//!
//! Some names are the same for every family and stay in the builder: the
//! embedding table and head (`model.embed_tokens`, `lm_head`), the probe for
//! `q_layernorm` that refuses LFM2's per-head norms, and the conv names
//! (`conv`, `in_proj`, `out_proj`). The legacy Llama names in
//! `lfm::legacy_llama_name` are a second table, and a unit test there checks
//! that it agrees with `LLAMA_NAMES` and `LFM2_NAMES`.

use crate::model_builder::BuildError;
use crate::rope::{rope_scaling, Llama3Scaling};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::ComputeEngine;
use ferrotensor_loader::Lfm2Config;

/// Every Hugging Face `model_type` value supported by [`family_spec`], sorted
/// alphabetically.
///
/// Any other explicit `model_type` in `config.json` is refused before any
/// weight tensor is read, rather than silently loaded as Llama-style.
/// Qwen4 checkpoints (`qwen4_moe`) load through their own config reader.
pub const SUPPORTED_MODEL_TYPES: &[&str] = &[
    "bloom",
    "falcon",
    "gpt2",
    "gpt_neo",
    "gpt_neox",
    "granite",
    "lfm2",
    "llama",
    "mistral",
    "olmo2",
    "opt",
    "phi",
    "phi3",
    "qwen2",
    "qwen3",
    "smollm3",
    "stablelm",
    "starcoder2",
];

/// Fixed positional-embedding offset of OPT (`OPTLearnedPositionalEmbedding`).
pub const OPT_POSITION_OFFSET: usize = 2;

/// Default `max_position_embeddings` of `OPTConfig` in `transformers` 5.27.1.
pub const OPT_DEFAULT_MAX_POSITIONS: usize = 2048;

/// Default `max_position_embeddings` of `GPTNeoConfig` in `transformers` 5.27.1.
pub const GPT_NEO_DEFAULT_MAX_POSITIONS: usize = 2048;

/// Default `max_position_embeddings` of `GPTNeoXConfig` in `transformers` 5.27.1.
pub const GPT_NEOX_DEFAULT_MAX_POSITIONS: usize = 2048;

/// Default `rotary_pct` / `partial_rotary_factor` of `GPTNeoXConfig` in `transformers` 5.27.1.
pub const GPT_NEOX_DEFAULT_ROTARY_PCT: f64 = 0.25;

/// Default `rotary_emb_base` / `rope_theta` of `GPTNeoXConfig` in `transformers` 5.27.1.
pub const GPT_NEOX_DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// Default `rope_theta` of `FalconConfig` in `transformers` 5.27.1.
pub const FALCON_DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// Default `partial_rotary_factor` of `PhiConfig` in `transformers` 5.27.1.
pub const PHI_DEFAULT_PARTIAL_ROTARY_FACTOR: f64 = 0.5;

/// Default `rope_theta` of `PhiConfig` in `transformers` 5.27.1.
pub const PHI_DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// Default `partial_rotary_factor` of `StableLmConfig` in `transformers` 5.27.1.
pub const STABLELM_DEFAULT_PARTIAL_ROTARY_FACTOR: f64 = 0.25;

/// Default `rope_theta` of `StableLmConfig` in `transformers` 5.27.1.
pub const STABLELM_DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// Default `rope_theta` of `Olmo2Config` in `transformers` 5.27.1.
pub const OLMO2_DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// Default `window_size` of `GPTNeoConfig` in `transformers` 5.27.1.
const GPT_NEO_DEFAULT_WINDOW_SIZE: usize = 256;

/// Default repetition count of `[[["global", "local"], 12]]` in `GPTNeoConfig`.
const GPT_NEO_DEFAULT_REPEATS: usize = 12;

/// Checks whether `raw` is an accepted `model_type` value.
///
/// Matches `"lfm2"` case-insensitively and every other entry of
/// [`SUPPORTED_MODEL_TYPES`] by exact lowercase equality.
///
/// # Errors
/// [`BuildError::UnsupportedModelType`] when `raw` is not accepted.
pub fn validate_model_type(raw: &str) -> Result<(), BuildError> {
    if raw.eq_ignore_ascii_case("lfm2") || SUPPORTED_MODEL_TYPES.contains(&raw) {
        Ok(())
    } else {
        Err(BuildError::UnsupportedModelType {
            model_type: raw.to_string(),
        })
    }
}

/// Weight-naming family of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    /// Llama / Mistral / SmolLM2 / SmolLM3 / Qwen2 / Qwen3 naming; every block is attention.
    Llama,
    /// Liquid LFM2 naming; conv and attention blocks per `layer_types`.
    Lfm2,
    /// BLOOM naming: LayerNorm with a bias (including `word_embeddings_layernorm`),
    /// ALiBi position biases, no RoPE, fused head-interleaved
    /// `query_key_value`, `self_attention.dense`, and a plain two-matrix MLP
    /// (`dense_h_to_4h`, `dense_4h_to_h`) of width `4 * hidden_size`.
    Bloom,
    /// Falcon (7b form) naming: single shared LayerNorm with a bias, full
    /// RoPE, parallel attention and MLP residuals, contiguous MQA
    /// `self_attention.query_key_value`, `self_attention.dense`, a plain
    /// two-matrix MLP (`mlp.{dense_h_to_4h,dense_4h_to_h}`), no linear biases,
    /// and tied `lm_head` by default.
    Falcon,
    /// GPT-2 naming: LayerNorm with a bias, learned position embeddings, no
    /// RoPE, biases on every projection and a plain two-matrix MLP. The
    /// checkpoint stores q, k and v as one `c_attn` tensor; the model
    /// splits it into three projections.
    Gpt2,
    /// GPT-Neo naming: LayerNorm with a bias, learned position embeddings, no
    /// RoPE, unscaled attention scores (`1.0`), per-layer global or local
    /// causal attention, separate q/k/v/out projections and a plain two-matrix
    /// MLP (`c_fc`, `c_proj`).
    GptNeo,
    /// GPT-NeoX naming: LayerNorm with a bias, partial RoPE, optional parallel
    /// attention and MLP residuals, fused head-interleaved `query_key_value`,
    /// `attention.dense`, and a plain two-matrix MLP (`dense_h_to_4h`,
    /// `dense_4h_to_h`).
    GptNeoX,
    /// OPT naming: LayerNorm with a bias, learned position embeddings with
    /// fixed offset 2, no RoPE, separate q/k/v/out projections and a plain
    /// two-matrix MLP (`fc1`, `fc2`).
    Opt,
    /// Phi naming: single shared LayerNorm with a bias, partial RoPE, parallel
    /// attention and MLP residuals, separate `self_attn.{q,k,v}_proj` and
    /// `self_attn.dense`, a plain two-matrix MLP (`mlp.{fc1,fc2}`), and
    /// untied `lm_head` with a bias.
    Phi,
    /// StableLM naming: LayerNorm with a bias, GQA, partial RoPE, optional
    /// QKV biases (`use_qkv_bias`), optional parallel attention and MLP
    /// residuals with a single shared `input_layernorm`
    /// (`use_parallel_residual`), SwiGLU MLP (`mlp.{gate,up,down}_proj`), and
    /// untied `lm_head` by default.
    StableLm,
    /// OLMo 2 naming: RMSNorm after attention and MLP, full-width q and k
    /// RMSNorm before head split, full RoPE, optional attention biases, and
    /// SwiGLU MLP (`mlp.{gate,up,down}_proj`).
    Olmo2,
    /// StarCoder2 naming: LayerNorm with a bias, GQA, full RoPE, optional
    /// sliding window on every layer, separate `self_attn.{q,k,v,o}_proj`, and
    /// a plain two-matrix MLP (`mlp.{c_fc,c_proj}`).
    Starcoder2,
}

impl Architecture {
    /// The tensor names of this family.
    #[must_use]
    pub fn names(self) -> &'static Names {
        match self {
            Self::Llama => &LLAMA_NAMES,
            Self::Lfm2 => &LFM2_NAMES,
            Self::Bloom => &BLOOM_NAMES,
            Self::Falcon => &FALCON_NAMES,
            Self::Gpt2 => &GPT2_NAMES,
            Self::GptNeo => &GPT_NEO_NAMES,
            Self::GptNeoX => &GPT_NEOX_NAMES,
            Self::Opt => &OPT_NAMES,
            Self::Phi => &PHI_NAMES,
            Self::StableLm => &STABLELM_NAMES,
            Self::Olmo2 => &OLMO2_NAMES,
            Self::Starcoder2 => &STARCODER2_NAMES,
        }
    }
}

/// The MLP activation of a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// `x * sigmoid(x)`, the gate of a SwiGLU MLP, or the activation of a
    /// plain MLP.
    Silu,
    /// GELU in the tanh form (`gelu_new`, `gelu_pytorch_tanh` and
    /// `gelu_fast` of `transformers`), the default of GPT-2.
    GeluTanh,
    /// GELU in the exact form (`gelu`).
    GeluErf,
    /// `max(0, x)` (`relu`).
    Relu,
}

impl Act {
    /// Applies the activation to `input`.
    #[must_use]
    pub fn apply(self, engine: &ComputeEngine, input: &Tensor) -> Tensor {
        match self {
            Self::Silu => Tensor::silu(input, engine),
            Self::GeluTanh => Tensor::gelu_tanh(input, engine),
            Self::GeluErf => Tensor::gelu_erf(input, engine),
            Self::Relu => Tensor::relu(input, engine),
        }
    }
}

/// The kind of norm a family puts before its operators and after its last
/// block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// Root-mean-square norm with a weight (Llama, LFM2).
    Rms,
    /// LayerNorm with a weight and a bias (GPT-2).
    Layer,
}

/// How a family tells a token its position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Positions {
    /// RoPE inside attention.
    Rope,
    /// A learned table added to the token embeddings, row `p` for position
    /// `p`; attention has no RoPE.
    Learned,
    /// ALiBi additive linear bias per head and key position (BLOOM); no RoPE
    /// and no learned position table.
    Alibi,
}

/// What one decoder layer computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Full attention with RoPE.
    Attention,
    /// An LFM2 short convolution.
    Conv,
}

/// The tensor names of a family, relative to the layer or the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Names {
    /// Prefix of the decoder layers, followed by `.{index}`.
    pub layers: &'static str,
    /// Norm before the operator (attention or conv), inside a layer.
    pub operator_norm: &'static str,
    /// Norm before the MLP, inside a layer.
    pub ffn_norm: &'static str,
    /// The attention module, inside a layer.
    pub attn: &'static str,
    /// The query, key, value and output projections, inside the attention module.
    pub attn_proj: [&'static str; 4],
    /// The per-head query and key norms, inside the attention module; a
    /// checkpoint that lacks them has none.
    pub head_norms: [&'static str; 2],
    /// The MLP module, inside a layer.
    pub mlp: &'static str,
    /// The gate, up and down projections, inside the MLP module.
    pub mlp_proj: [&'static str; 3],
    /// Candidates for the final norm, tried in order.
    pub final_norms: &'static [&'static str],
}

/// Llama, Mistral, SmolLM2, SmolLM3, Qwen2 and Qwen3 names.
pub(crate) const LLAMA_NAMES: Names = Names {
    layers: "model.layers",
    operator_norm: "input_layernorm",
    ffn_norm: "post_attention_layernorm",
    attn: "self_attn",
    attn_proj: ["q_proj", "k_proj", "v_proj", "o_proj"],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["gate_proj", "up_proj", "down_proj"],
    // Hugging Face LFM2 applies `embedding_norm` after the last block, and
    // the builder tries both names for either family.
    final_norms: &["model.norm", "model.embedding_norm"],
};

/// LFM2 names: the SwiGLU projections are `w1` (gate), `w3` (up) and `w2`
/// (down).
pub(crate) const LFM2_NAMES: Names = Names {
    layers: "model.layers",
    operator_norm: "operator_norm",
    ffn_norm: "ffn_norm",
    attn: "self_attn",
    attn_proj: ["q_proj", "k_proj", "v_proj", "out_proj"],
    head_norms: ["q_norm", "k_norm"],
    mlp: "feed_forward",
    mlp_proj: ["w1", "w3", "w2"],
    final_norms: &["model.norm", "model.embedding_norm"],
};

/// BLOOM names, relative to the optional `transformer.` prefix. The
/// checkpoint's `query_key_value` is head-interleaved and split into `q_proj`,
/// `k_proj` and `v_proj` at load time (`lfm::attn_names`). The empty gate name
/// says the MLP has no gate.
pub(crate) const BLOOM_NAMES: Names = Names {
    layers: "h",
    operator_norm: "input_layernorm",
    ffn_norm: "post_attention_layernorm",
    attn: "self_attention",
    attn_proj: [
        "query_key_value",
        "query_key_value",
        "query_key_value",
        "dense",
    ],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["", "dense_h_to_4h", "dense_4h_to_h"],
    final_norms: &["ln_f"],
};

/// Falcon (7b form) names, relative to the optional `transformer.` prefix.
/// The checkpoint's `query_key_value` is contiguous MQA and split into
/// `q_proj`, `k_proj` and `v_proj` at load time (`lfm::attn_names`). The empty
/// `ffn_norm` means the shared `input_layernorm` feeds both branches, and the
/// empty gate name says the MLP has no gate.
pub(crate) const FALCON_NAMES: Names = Names {
    layers: "h",
    operator_norm: "input_layernorm",
    ffn_norm: "",
    attn: "self_attention",
    attn_proj: [
        "query_key_value",
        "query_key_value",
        "query_key_value",
        "dense",
    ],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["", "dense_h_to_4h", "dense_4h_to_h"],
    final_norms: &["ln_f"],
};

/// GPT-2 names, as the checkpoint has them relative to the optional
/// `transformer.` prefix, and as the model names its own blocks and MLPs
/// (`ln_1`, `ln_2`, `mlp.c_fc`, `mlp.c_proj`). The checkpoint's `c_attn` holds q, k and
/// v side by side, so the model names the three projections `q_proj`,
/// `k_proj` and `v_proj` and the output projection `c_proj` itself
/// (`lfm::attn_names`). The empty gate name says the MLP has no gate.
pub(crate) const GPT2_NAMES: Names = Names {
    layers: "h",
    operator_norm: "ln_1",
    ffn_norm: "ln_2",
    attn: "attn",
    attn_proj: ["c_attn", "c_attn", "c_attn", "c_proj"],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["", "c_fc", "c_proj"],
    final_norms: &["ln_f"],
};

/// GPT-Neo names, relative to the optional `transformer.` prefix. The empty
/// gate name says the MLP has no gate.
pub(crate) const GPT_NEO_NAMES: Names = Names {
    layers: "h",
    operator_norm: "ln_1",
    ffn_norm: "ln_2",
    attn: "attn.attention",
    attn_proj: ["q_proj", "k_proj", "v_proj", "out_proj"],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["", "c_fc", "c_proj"],
    final_norms: &["ln_f"],
};

/// GPT-NeoX names, relative to the optional `gpt_neox.` prefix. The
/// checkpoint's `query_key_value` is head-interleaved and split into `q_proj`,
/// `k_proj` and `v_proj` at load time (`lfm::attn_names`). The empty gate name
/// says the MLP has no gate.
pub(crate) const GPT_NEOX_NAMES: Names = Names {
    layers: "layers",
    operator_norm: "input_layernorm",
    ffn_norm: "post_attention_layernorm",
    attn: "attention",
    attn_proj: [
        "query_key_value",
        "query_key_value",
        "query_key_value",
        "dense",
    ],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["", "dense_h_to_4h", "dense_4h_to_h"],
    final_norms: &["final_layer_norm"],
};

/// OPT names, relative to the optional `model.` prefix (`model.decoder.*` for
/// `OPTForCausalLM`, `decoder.*` for base `OPTModel`). The empty `mlp` name
/// says `fc1` and `fc2` sit directly on the layer, and the empty gate name
/// says the MLP has no gate.
pub(crate) const OPT_NAMES: Names = Names {
    layers: "decoder.layers",
    operator_norm: "self_attn_layer_norm",
    ffn_norm: "final_layer_norm",
    attn: "self_attn",
    attn_proj: ["q_proj", "k_proj", "v_proj", "out_proj"],
    head_norms: ["q_norm", "k_norm"],
    mlp: "",
    mlp_proj: ["", "fc1", "fc2"],
    final_norms: &["decoder.final_layer_norm"],
};

/// Phi names, matching the checkpoint layout directly. The empty `ffn_norm`
/// means the shared `input_layernorm` feeds both branches, and the empty gate
/// name says the MLP has no gate.
pub(crate) const PHI_NAMES: Names = Names {
    layers: "model.layers",
    operator_norm: "input_layernorm",
    ffn_norm: "",
    attn: "self_attn",
    attn_proj: ["q_proj", "k_proj", "v_proj", "dense"],
    head_norms: ["q_layernorm", "k_layernorm"],
    mlp: "mlp",
    mlp_proj: ["", "fc1", "fc2"],
    final_norms: &["model.final_layernorm"],
};

/// StableLM names, matching the checkpoint layout directly. When
/// `use_parallel_residual` is true the checkpoint omits
/// `post_attention_layernorm` and shares `input_layernorm`.
pub(crate) const STABLELM_NAMES: Names = Names {
    layers: "model.layers",
    operator_norm: "input_layernorm",
    ffn_norm: "post_attention_layernorm",
    attn: "self_attn",
    attn_proj: ["q_proj", "k_proj", "v_proj", "o_proj"],
    head_norms: ["q_layernorm", "k_layernorm"],
    mlp: "mlp",
    mlp_proj: ["gate_proj", "up_proj", "down_proj"],
    final_norms: &["model.norm"],
};

/// OLMo 2 names, matching the checkpoint layout directly. The norms run after
/// attention and MLP, and `q_norm` and `k_norm` cover the full projection
/// width.
pub(crate) const OLMO2_NAMES: Names = Names {
    layers: "model.layers",
    operator_norm: "post_attention_layernorm",
    ffn_norm: "post_feedforward_layernorm",
    attn: "self_attn",
    attn_proj: ["q_proj", "k_proj", "v_proj", "o_proj"],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["gate_proj", "up_proj", "down_proj"],
    final_norms: &["model.norm"],
};

/// StarCoder2 names, matching the checkpoint layout directly. The empty gate
/// name says the MLP has no gate.
pub(crate) const STARCODER2_NAMES: Names = Names {
    layers: "model.layers",
    operator_norm: "input_layernorm",
    ffn_norm: "post_attention_layernorm",
    attn: "self_attn",
    attn_proj: ["q_proj", "k_proj", "v_proj", "o_proj"],
    head_norms: ["q_norm", "k_norm"],
    mlp: "mlp",
    mlp_proj: ["", "c_fc", "c_proj"],
    final_norms: &["model.norm"],
};

/// Everything the model builder takes from a `config.json` besides sizes.
#[derive(Clone, Debug, PartialEq)]
pub struct FamilySpec {
    /// The naming family.
    pub architecture: Architecture,
    /// The tensor names.
    pub names: Names,
    /// The MLP activation.
    pub act: Act,
    /// The norm before each operator and after the last block.
    pub norm: NormKind,
    /// RoPE or learned position embeddings.
    pub positions: Positions,
    /// Whether the MLP is gated (SwiGLU: gate, up and down projections) or
    /// plain (up and down only, `down(act(up(x)))`).
    pub gated_mlp: bool,
    /// RoPE scaling over the plain table, if the config asks for it.
    pub rope: Option<Llama3Scaling>,
    /// RoPE base frequency.
    pub rope_theta: f64,
    /// Fraction of each head rotated by RoPE (`1.0` for full RoPE).
    pub partial_rotary_factor: f64,
    /// Whether attention and MLP run in parallel from the same input residual.
    pub parallel_residual: bool,
    /// Whether the norms run after attention and MLP, before each residual
    /// add (OLMo 2).
    pub post_norm: bool,
    /// The `model_type` assumed when `config.json` omitted it (`"lfm2"` or
    /// `"llama"`), or `None` when `model_type` was explicitly set.
    pub assumed_model_type: Option<&'static str>,
    /// Multiplier applied to token embeddings (`1.0` skips the op).
    pub embedding_scale: f32,
    /// Multiplier applied to attention and MLP deltas before each residual add
    /// (`1.0` skips the op).
    pub residual_scale: f32,
    /// Explicit attention score scale (`None` keeps `1 / sqrt(head_dim)`).
    pub attention_scale: Option<f32>,
    /// Multiplier applied to `lm_head` logits (`1.0 / logits_scaling`; `1.0`
    /// skips the op).
    pub logits_scale: f32,
    /// The `layer_types` of the config, one per layer, or empty.
    layer_types: Vec<String>,
    /// The attention window of each layer, in tokens; empty when no layer has
    /// one. A layer past the end of the list has none.
    windows: Vec<Option<u32>>,
    /// Whether each layer rotates queries and keys with RoPE; empty means
    /// every layer follows `positions`.
    rope_layers: Vec<bool>,
}

impl FamilySpec {
    /// What layer `index` computes.
    ///
    /// # Errors
    /// A [`BuildError`] naming the layer when its type is not one this
    /// family can run: a Llama-style layer of a family that has no window
    /// (see [`window`](Self::window)) and is not full attention, or an LFM2
    /// layer of an unknown type.
    pub fn layer(&self, index: usize) -> Result<LayerKind, BuildError> {
        let layer_type = self.layer_types.get(index).map(String::as_str);
        match self.architecture {
            Architecture::Llama
            | Architecture::Bloom
            | Architecture::Falcon
            | Architecture::Gpt2
            | Architecture::GptNeoX
            | Architecture::Opt
            | Architecture::Phi
            | Architecture::StableLm
            | Architecture::Olmo2
            | Architecture::Starcoder2 => {
                match layer_type.filter(|t| *t != "full_attention") {
                    None => Ok(LayerKind::Attention),
                    // Only a family that reads the window gets here with a window
                    // set; `family_spec` has checked the type against it.
                    Some("sliding_attention") if self.window(index).is_some() => {
                        Ok(LayerKind::Attention)
                    }
                    Some(t) => Err(BuildError::Other(format!(
                        "layer {index} is {t:?}; only full attention is supported"
                    ))),
                }
            }
            Architecture::GptNeo => match layer_type {
                None | Some("global" | "full_attention") => Ok(LayerKind::Attention),
                Some("local") if self.window(index).is_some() => Ok(LayerKind::Attention),
                Some(t) => Err(BuildError::Other(format!(
                    "layer {index} is {t:?}; only global and local attention are supported"
                ))),
            },
            Architecture::Lfm2 => match layer_type.unwrap_or("full_attention") {
                "conv" => Ok(LayerKind::Conv),
                "full_attention" | "attention" => Ok(LayerKind::Attention),
                other => Err(BuildError::Other(format!(
                    "unknown layer type {other:?} at layer {index}"
                ))),
            },
        }
    }

    /// How many tokens the attention of layer `index` covers, itself
    /// included: a token sees the last `window` positions. `None` means the
    /// whole sequence.
    pub fn window(&self, index: usize) -> Option<u32> {
        self.windows.get(index).copied().flatten()
    }

    /// Whether any layer has an attention window.
    pub fn has_window(&self) -> bool {
        self.windows.iter().any(Option::is_some)
    }

    /// Whether layer `index` rotates queries and keys with RoPE.
    pub fn has_rope(&self, index: usize) -> bool {
        self.rope_layers
            .get(index)
            .copied()
            .unwrap_or(self.positions == Positions::Rope)
    }

    /// Leading dimensions of each head rotated by RoPE
    /// (`int(head_dim * partial_rotary_factor)` for GPT-NeoX, Phi and
    /// StableLM, `head_dim` otherwise).
    #[must_use]
    pub fn rotary_dim(&self, head_dim: usize) -> usize {
        if matches!(
            self.architecture,
            Architecture::GptNeoX | Architecture::Phi | Architecture::StableLm
        ) {
            (head_dim as f64 * self.partial_rotary_factor) as usize
        } else {
            head_dim
        }
    }

    /// Offset added to a token's position when indexing a learned position
    /// table (2 for OPT, 0 otherwise).
    #[must_use]
    pub fn position_offset(&self) -> usize {
        match self.architecture {
            Architecture::Opt => OPT_POSITION_OFFSET,
            _ => 0,
        }
    }

    /// How many positions the model can run when it has a learned position
    /// table (GPT-2: `n_positions`, GPT-Neo and OPT: `max_position_embeddings`,
    /// default 2048); `None` for a family that rotates q and k with RoPE, which
    /// has no hard limit.
    pub fn position_limit(&self, config: &Lfm2Config) -> Option<usize> {
        if self.positions != Positions::Learned {
            return None;
        }
        let default = match self.architecture {
            Architecture::GptNeo => Some(GPT_NEO_DEFAULT_MAX_POSITIONS),
            Architecture::Opt => Some(OPT_DEFAULT_MAX_POSITIONS),
            _ => None,
        };
        config.max_position_embeddings.or(default)
    }

    /// Checks that `tokens` positions fit the learned position table, so that
    /// a command refuses a too long `--seq-len` or prompt before it runs the
    /// model (the forward pass has no error path). `what` names the flag or
    /// the input.
    ///
    /// # Errors
    /// A [`BuildError`] that names `what` and the limit.
    pub fn check_positions(
        &self,
        config: &Lfm2Config,
        tokens: usize,
        what: &str,
    ) -> Result<(), BuildError> {
        match self.position_limit(config) {
            Some(limit) if tokens > limit => {
                let key = match self.architecture {
                    Architecture::GptNeo | Architecture::Opt => "max_position_embeddings",
                    _ => "n_positions",
                };
                Err(BuildError::Other(format!(
                    "{what} {tokens} is longer than the {limit} learned position embeddings of the model ({key})"
                )))
            }
            _ => Ok(()),
        }
    }
}

/// The window of each layer, as `transformers` decides it, for the families
/// that apply one: Mistral, Phi-3, Qwen2 and SmolLM3. Other families get an
/// empty list, and `family_spec` refuses their `use_sliding_window: true`.
///
/// Mistral and Phi-3 window every layer whenever `sliding_window` is set; they
/// have no `use_sliding_window` and ignore `layer_types`. Qwen2 and SmolLM3
/// have the window only when `use_sliding_window` is true, and then on the
/// layers their `layer_types` call `sliding_attention`; without `layer_types`,
/// Qwen2 uses the layers from `max_window_layers` on and SmolLM3 uses its
/// NoPE layers.
fn layer_windows(
    config: &Lfm2Config,
    rope_layers: &[bool],
) -> Result<Vec<Option<u32>>, BuildError> {
    let (window, sliding) = match config.model_type.as_deref() {
        Some("mistral" | "phi3" | "starcoder2") => {
            (config.sliding_window, vec![true; config.num_hidden_layers])
        }
        Some("qwen2") => qwen2_sliding_layers(config)?,
        Some("smollm3") => smollm3_sliding_layers(config, rope_layers)?,
        _ => return Ok(Vec::new()),
    };
    let Some(window) = window else {
        return Ok(Vec::new());
    };
    let window = match u32::try_from(window) {
        Ok(window) if window > 0 => window,
        _ => {
            return Err(BuildError::Other(format!(
                "sliding_window {window} is not supported: it must be between 1 and {}",
                u32::MAX
            )))
        }
    };
    Ok(sliding.into_iter().map(|s| s.then_some(window)).collect())
}

/// Validates explicit `layer_types` entries against `layers` and `window`.
fn sliding_layer_types(
    layer_types: &[String],
    layers: usize,
    window: Option<usize>,
) -> Result<Vec<bool>, BuildError> {
    if layer_types.len() != layers {
        return Err(BuildError::Other(format!(
            "layer_types has {} entries for {layers} layers",
            layer_types.len()
        )));
    }
    let mut sliding = Vec::with_capacity(layers);
    for (index, layer_type) in layer_types.iter().enumerate() {
        sliding.push(match layer_type.as_str() {
            "full_attention" => false,
            "sliding_attention" if window.is_some() => true,
            "sliding_attention" => {
                return Err(BuildError::Other(format!(
                    "layer {index} is \"sliding_attention\" but the config has no window: \
                     use_sliding_window is not true or sliding_window is null"
                )))
            }
            other => {
                return Err(BuildError::Other(format!(
                    "layer {index} is {other:?}; only full and sliding attention are supported"
                )))
            }
        });
    }
    Ok(sliding)
}

/// The window of a Qwen2 config, and which of its layers use it.
///
/// # Errors
/// A [`BuildError`] where `transformers` raises: `layer_types` that is not
/// one entry per layer, an entry that is neither `full_attention` nor
/// `sliding_attention`, or a `sliding_attention` layer in a config with no
/// window.
fn qwen2_sliding_layers(config: &Lfm2Config) -> Result<(Option<usize>, Vec<bool>), BuildError> {
    let layers = config.num_hidden_layers;
    let window = config
        .sliding_window
        .filter(|_| config.use_sliding_window == Some(true));
    if config.layer_types.is_empty() {
        let first = config.max_window_layers.unwrap_or(QWEN2_MAX_WINDOW_LAYERS);
        return Ok((window, (0..layers).map(|i| i >= first).collect()));
    }
    Ok((
        window,
        sliding_layer_types(&config.layer_types, layers, window)?,
    ))
}

/// The window of a SmolLM3 config, and which of its layers use it.
///
/// Without `layer_types`, `transformers` 5.27.1 marks a layer
/// `"sliding_attention"` when `use_sliding_window` is true, `sliding_window`
/// is set, and the layer has no RoPE.
fn smollm3_sliding_layers(
    config: &Lfm2Config,
    rope_layers: &[bool],
) -> Result<(Option<usize>, Vec<bool>), BuildError> {
    let layers = config.num_hidden_layers;
    let window = config
        .sliding_window
        .filter(|_| config.use_sliding_window == Some(true));
    if config.layer_types.is_empty() {
        let sliding = if window.is_some() {
            rope_layers.iter().map(|&has_rope| !has_rope).collect()
        } else {
            vec![false; layers]
        };
        return Ok((window, sliding));
    }
    Ok((
        window,
        sliding_layer_types(&config.layer_types, layers, window)?,
    ))
}

/// Per-layer RoPE flags of a SmolLM3 config (`true` = RoPE, `false` = NoPE).
fn smollm3_rope_layers(config: &Lfm2Config) -> Result<Vec<bool>, BuildError> {
    if config.no_rope_layer_interval == Some(0) {
        return Err(BuildError::Other(
            "no_rope_layer_interval 0 is not supported: it must be positive".into(),
        ));
    }
    let layers = config.num_hidden_layers;
    match &config.no_rope_layers {
        Some(flags) => {
            if flags.len() != layers {
                return Err(BuildError::Other(format!(
                    "no_rope_layers has {} entries for {layers} layers",
                    flags.len()
                )));
            }
            let mut rope = Vec::with_capacity(layers);
            for (index, &flag) in flags.iter().enumerate() {
                match flag {
                    0 => rope.push(false),
                    1 => rope.push(true),
                    other => {
                        return Err(BuildError::Other(format!(
                            "no_rope_layers[{index}] is {other}; expected 0 or 1"
                        )))
                    }
                }
            }
            Ok(rope)
        }
        None => {
            let interval = config
                .no_rope_layer_interval
                .unwrap_or(SMOLLM3_NO_ROPE_LAYER_INTERVAL);
            Ok((0..layers).map(|i| (i + 1) % interval != 0).collect())
        }
    }
}

/// `max_window_layers` of a Qwen2 config that does not set it.
const QWEN2_MAX_WINDOW_LAYERS: usize = 28;
/// Default `no_rope_layer_interval` of `SmolLM3Config` in `transformers` 5.27.1.
const SMOLLM3_NO_ROPE_LAYER_INTERVAL: usize = 4;
/// Default `rope_theta` of `SmolLM3Config` in `transformers` 5.27.1.
const SMOLLM3_DEFAULT_ROPE_THETA: f64 = 2_000_000.0;

/// Returns the fallback `model_type` (`"lfm2"` or `"llama"`) when `config`
/// omits `model_type`, or `None` when `config.model_type` is explicitly set.
#[must_use]
pub fn assumed_model_type(config: &Lfm2Config) -> Option<&'static str> {
    config
        .model_type
        .is_none()
        .then_some(if config.layer_types.is_empty() {
            "llama"
        } else {
            "lfm2"
        })
}

/// Reads the family of `config` and refuses what the forward pass does not
/// compute: an unlisted `model_type` (only [`SUPPORTED_MODEL_TYPES`] are
/// accepted), an unknown MLP activation (any family supports `silu`/`swish`,
/// `gelu_new`/`gelu_pytorch_tanh`/`gelu_fast`, `gelu` and `relu`), a RoPE
/// scheme other than `default` and `llama3`, a window for a family other than
/// Mistral, Phi-3 and Qwen2, and the GPT-2 options
/// `scale_attn_by_inverse_layer_idx`, `reorder_and_upcast_attn` and
/// `scale_attn_weights: false`.
///
/// `model_type: gpt2` selects GPT-2; `model_type: lfm2` (case-insensitive), a
/// `conv` entry in `layer_types`, or `layer_types` without a `model_type`
/// selects LFM2; the remaining entries of [`SUPPORTED_MODEL_TYPES`] select
/// Llama-style blocks. When `model_type` is omitted, LFM2 is assumed if
/// `layer_types` is non-empty and Llama otherwise, recorded in
/// [`FamilySpec::assumed_model_type`] so callers can emit one stderr note.
/// `layer_types` alone does not mean LFM2 when `model_type` is set:
/// recent `transformers` versions also write `full_attention` and
/// `sliding_attention` into Qwen3 and other configs.
///
/// # Errors
/// [`BuildError::UnsupportedModelType`] when `config.model_type` is set to an
/// unlisted value, or [`BuildError::Other`] naming any other unsupported field
/// and its value.
pub fn family_spec(config: &Lfm2Config) -> Result<FamilySpec, BuildError> {
    let model_type = config.model_type.as_deref();
    if let Some(raw) = model_type {
        validate_model_type(raw)?;
    }

    let bloom = model_type == Some("bloom");
    let falcon = model_type == Some("falcon");
    let gpt2 = model_type == Some("gpt2");
    let gpt_neo = model_type == Some("gpt_neo");
    let gpt_neox = model_type == Some("gpt_neox");
    let opt = model_type == Some("opt");
    let phi = model_type == Some("phi");
    let stablelm = model_type == Some("stablelm");
    let olmo2 = model_type == Some("olmo2");
    let starcoder2 = model_type == Some("starcoder2");
    let lfm2 = !bloom
        && !falcon
        && !gpt2
        && !gpt_neo
        && !gpt_neox
        && !opt
        && !phi
        && !stablelm
        && !olmo2
        && !starcoder2
        && (model_type.is_some_and(|t| t.eq_ignore_ascii_case("lfm2"))
            || config.layer_types.iter().any(|t| t == "conv")
            || (model_type.is_none() && !config.layer_types.is_empty()));
    let (architecture, names) = if bloom {
        (Architecture::Bloom, BLOOM_NAMES)
    } else if falcon {
        (Architecture::Falcon, FALCON_NAMES)
    } else if gpt2 {
        (Architecture::Gpt2, GPT2_NAMES)
    } else if gpt_neo {
        (Architecture::GptNeo, GPT_NEO_NAMES)
    } else if gpt_neox {
        (Architecture::GptNeoX, GPT_NEOX_NAMES)
    } else if opt {
        (Architecture::Opt, OPT_NAMES)
    } else if phi {
        (Architecture::Phi, PHI_NAMES)
    } else if stablelm {
        (Architecture::StableLm, STABLELM_NAMES)
    } else if olmo2 {
        (Architecture::Olmo2, OLMO2_NAMES)
    } else if starcoder2 {
        (Architecture::Starcoder2, STARCODER2_NAMES)
    } else if lfm2 {
        (Architecture::Lfm2, LFM2_NAMES)
    } else {
        (Architecture::Llama, LLAMA_NAMES)
    };

    let act = if bloom {
        // BLOOM has no activation key and always uses tanh GELU (bloom_gelu_forward).
        Act::GeluTanh
    } else if falcon {
        parse_act(config.hidden_act.as_deref(), Act::GeluErf, "activation")?
    } else if gpt2 || gpt_neo {
        parse_act(
            config.hidden_act.as_deref(),
            Act::GeluTanh,
            "activation_function",
        )?
    } else if gpt_neox {
        parse_act(config.hidden_act.as_deref(), Act::GeluErf, "hidden_act")?
    } else if opt {
        parse_act(
            config.hidden_act.as_deref(),
            Act::Relu,
            "activation_function",
        )?
    } else if phi || starcoder2 {
        parse_act(config.hidden_act.as_deref(), Act::GeluTanh, "hidden_act")?
    } else {
        parse_act(config.hidden_act.as_deref(), Act::Silu, "hidden_act")?
    };
    if bloom {
        refuse_bloom_options(config)?;
    }
    if falcon {
        refuse_falcon_options(config)?;
    }
    if gpt2 {
        refuse_gpt2_attention_options(config)?;
    }
    if opt {
        refuse_opt_options(config)?;
    }
    if phi {
        refuse_phi_options(config)?;
    }
    if stablelm {
        refuse_stablelm_options(config)?;
    }
    if olmo2 {
        refuse_olmo2_options(config)?;
    }
    if starcoder2 {
        refuse_starcoder2_options(config)?;
    }

    let rope = rope_scaling(config).map_err(BuildError::Other)?;
    let default_theta = if model_type == Some("smollm3") {
        SMOLLM3_DEFAULT_ROPE_THETA
    } else {
        GPT_NEOX_DEFAULT_ROPE_THETA
    };
    let (rope_theta, partial_rotary_factor) = if gpt_neox {
        // transformers 5.27.1 convert_rope_params_to_dict:
        // rope_parameters = rope_scaling or rope_parameters or {}, then
        // setdefault from rotary_emb_base / rotary_pct.
        let rope_obj = config
            .rope_scaling
            .as_ref()
            .or(config.rope_parameters.as_ref());
        let theta = rope_obj
            .and_then(|r| r.rope_theta)
            .or(config.rope_theta)
            .or(config.rotary_emb_base)
            .unwrap_or(GPT_NEOX_DEFAULT_ROPE_THETA);
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BuildError::Other(format!(
                "rotary_emb_base/rope_theta must be a positive finite number, got {theta}"
            )));
        }
        let factor = rope_obj
            .and_then(|r| r.partial_rotary_factor)
            .or(config.rotary_pct)
            .unwrap_or(GPT_NEOX_DEFAULT_ROTARY_PCT);
        if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
            return Err(BuildError::Other(format!(
                "rotary_pct/partial_rotary_factor must be in (0.0, 1.0], got {factor}"
            )));
        }
        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads.max(1));
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
            )));
        }
        let rotary_dim = (head_dim as f64 * factor) as usize;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "rotary_pct/partial_rotary_factor ({factor}) yields rotary_dim {rotary_dim} for head_dim {head_dim}; rotary_dim must be positive and even"
            )));
        }
        (theta, factor)
    } else if falcon {
        let rope_obj = config
            .rope_scaling
            .as_ref()
            .or(config.rope_parameters.as_ref());
        let theta = rope_obj
            .and_then(|r| r.rope_theta)
            .or(config.rope_theta)
            .unwrap_or(FALCON_DEFAULT_ROPE_THETA);
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BuildError::Other(format!(
                "rope_theta must be a positive finite number, got {theta}"
            )));
        }
        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads.max(1));
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
            )));
        }
        (theta, 1.0)
    } else if phi {
        let rope_obj = config
            .rope_scaling
            .as_ref()
            .or(config.rope_parameters.as_ref());
        let theta = rope_obj
            .and_then(|r| r.rope_theta)
            .or(config.rope_theta)
            .unwrap_or(PHI_DEFAULT_ROPE_THETA);
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BuildError::Other(format!(
                "rope_theta must be a positive finite number, got {theta}"
            )));
        }
        let factor = config
            .partial_rotary_factor
            .or_else(|| rope_obj.and_then(|r| r.partial_rotary_factor))
            .unwrap_or(PHI_DEFAULT_PARTIAL_ROTARY_FACTOR);
        if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
            return Err(BuildError::Other(format!(
                "partial_rotary_factor must be in (0.0, 1.0], got {factor}"
            )));
        }
        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads.max(1));
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
            )));
        }
        let rotary_dim = (head_dim as f64 * factor) as usize;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "partial_rotary_factor ({factor}) yields rotary_dim {rotary_dim} for head_dim {head_dim}; rotary_dim must be positive and even"
            )));
        }
        (theta, factor)
    } else if stablelm {
        let rope_obj = config
            .rope_scaling
            .as_ref()
            .or(config.rope_parameters.as_ref());
        let theta = rope_obj
            .and_then(|r| r.rope_theta)
            .or(config.rope_theta)
            .unwrap_or(STABLELM_DEFAULT_ROPE_THETA);
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BuildError::Other(format!(
                "rope_theta must be a positive finite number, got {theta}"
            )));
        }
        let factor = config
            .partial_rotary_factor
            .or_else(|| rope_obj.and_then(|r| r.partial_rotary_factor))
            .unwrap_or(STABLELM_DEFAULT_PARTIAL_ROTARY_FACTOR);
        if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
            return Err(BuildError::Other(format!(
                "partial_rotary_factor must be in (0.0, 1.0], got {factor}"
            )));
        }
        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads.max(1));
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
            )));
        }
        if config.num_attention_heads.saturating_mul(head_dim) != config.hidden_size {
            return Err(BuildError::Other(format!(
                "num_attention_heads ({}) * head_dim ({head_dim}) must equal hidden_size ({}) for StableLM",
                config.num_attention_heads, config.hidden_size
            )));
        }
        let rotary_dim = (head_dim as f64 * factor) as usize;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "partial_rotary_factor ({factor}) yields rotary_dim {rotary_dim} for head_dim {head_dim}; rotary_dim must be positive and even"
            )));
        }
        (theta, factor)
    } else if olmo2 {
        let rope_obj = config
            .rope_scaling
            .as_ref()
            .or(config.rope_parameters.as_ref());
        let theta = rope_obj
            .and_then(|r| r.rope_theta)
            .or(config.rope_theta)
            .unwrap_or(OLMO2_DEFAULT_ROPE_THETA);
        if !theta.is_finite() || theta <= 0.0 {
            return Err(BuildError::Other(format!(
                "rope_theta must be a positive finite number, got {theta}"
            )));
        }
        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads.max(1));
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
            )));
        }
        (theta, 1.0)
    } else {
        let theta = config
            .rope_theta
            .or_else(|| config.rope_parameters.as_ref()?.rope_theta)
            .unwrap_or(default_theta);
        (theta, 1.0)
    };
    let parallel_residual = falcon
        || phi
        || (gpt_neox && config.use_parallel_residual.unwrap_or(true))
        || (stablelm && config.use_parallel_residual.unwrap_or(false));
    let rope_layers = if model_type == Some("smollm3") {
        smollm3_rope_layers(config)?
    } else {
        Vec::new()
    };

    // Mistral, Phi-3, Qwen2, SmolLM3 and GPT-Neo get their windows here.
    // Another family that asks for `use_sliding_window` is refused, since it
    // would otherwise attend to the whole sequence.
    let (layer_types, windows) = if gpt_neo {
        let layers = gpt_neo_attention_layers(config)?;
        let windows = gpt_neo_windows(config, &layers)?;
        (layers, windows)
    } else if lfm2 {
        (config.layer_types.clone(), Vec::new())
    } else {
        (
            config.layer_types.clone(),
            layer_windows(config, &rope_layers)?,
        )
    };
    let reads_window = matches!(model_type, Some("mistral" | "phi3" | "qwen2" | "smollm3"));
    if config.use_sliding_window == Some(true) && !reads_window {
        let family = model_type.map_or_else(|| "(none)".to_owned(), |t| format!("{t:?}"));
        return Err(BuildError::Other(format!(
            "use_sliding_window is not supported for model_type {family}: \
             only mistral, phi3, qwen2 and smollm3 apply a window"
        )));
    }

    let (embedding_scale, residual_scale, attention_scale, logits_scale) =
        if model_type == Some("granite") {
            let embedding_scale =
                positive_scale("embedding_multiplier", config.embedding_multiplier, 1.0)?;
            let residual_scale =
                positive_scale("residual_multiplier", config.residual_multiplier, 1.0)?;
            let attention_scale = Some(positive_scale(
                "attention_multiplier",
                config.attention_multiplier,
                1.0,
            )?);
            let logits_div = positive_scale("logits_scaling", config.logits_scaling, 1.0)?;
            let logits_scale = if logits_div == 1.0 {
                1.0
            } else {
                1.0 / logits_div
            };
            (
                embedding_scale,
                residual_scale,
                attention_scale,
                logits_scale,
            )
        } else if gpt_neo {
            (1.0, 1.0, Some(1.0), 1.0)
        } else {
            (1.0, 1.0, None, 1.0)
        };

    let (norm, positions, gated_mlp) = match architecture {
        Architecture::Bloom => (NormKind::Layer, Positions::Alibi, false),
        Architecture::Gpt2 | Architecture::GptNeo | Architecture::Opt => {
            (NormKind::Layer, Positions::Learned, false)
        }
        Architecture::Falcon
        | Architecture::GptNeoX
        | Architecture::Phi
        | Architecture::Starcoder2 => (NormKind::Layer, Positions::Rope, false),
        Architecture::StableLm => (NormKind::Layer, Positions::Rope, true),
        Architecture::Llama | Architecture::Lfm2 | Architecture::Olmo2 => {
            (NormKind::Rms, Positions::Rope, true)
        }
    };

    Ok(FamilySpec {
        architecture,
        names,
        act,
        norm,
        positions,
        gated_mlp,
        rope,
        rope_theta,
        partial_rotary_factor,
        parallel_residual,
        post_norm: olmo2,
        assumed_model_type: assumed_model_type(config),
        embedding_scale,
        residual_scale,
        attention_scale,
        logits_scale,
        layer_types,
        windows,
        rope_layers,
    })
}

/// Expands `attention_types` as `GPTNeoConfig` in `transformers` 5.27.1 does.
/// `attention_types` always wins over `attention_layers`, defaulting to
/// `[[["global", "local"], 12]]` when omitted or null.
fn gpt_neo_attention_layers(config: &Lfm2Config) -> Result<Vec<String>, BuildError> {
    // Validate shapes and count the expanded length before allocating.
    let mut groups: Vec<(Vec<String>, usize)> = Vec::new();
    let mut total = 0usize;
    let items = match config.attention_types.as_ref().filter(|v| !v.is_null()) {
        Some(value) => value.as_array().map(Vec::as_slice).ok_or_else(|| {
            BuildError::Other(
                "attention_types must be a list of [types, repeats] entries".to_string(),
            )
        })?,
        None => {
            let pair = ["global", "local"].map(String::from).to_vec();
            total = pair.len() * GPT_NEO_DEFAULT_REPEATS;
            groups.push((pair, GPT_NEO_DEFAULT_REPEATS));
            &[]
        }
    };
    for (idx, item) in items.iter().enumerate() {
        let pair = item.as_array().ok_or_else(|| {
            BuildError::Other(format!(
                "attention_types[{idx}] must be a [types, repeats] pair"
            ))
        })?;
        if pair.len() != 2 {
            return Err(BuildError::Other(format!(
                "attention_types[{idx}] must have 2 elements, got {}",
                pair.len()
            )));
        }
        let names = pair[0].as_array().ok_or_else(|| {
            BuildError::Other(format!(
                "attention_types[{idx}][0] must be a list of \"global\" or \"local\""
            ))
        })?;
        let mut group = Vec::with_capacity(names.len());
        for (j, entry) in names.iter().enumerate() {
            let kind = entry.as_str().ok_or_else(|| {
                BuildError::Other(format!(
                    "attention_types[{idx}][0][{j}] must be a string, got {entry}"
                ))
            })?;
            match kind {
                "global" | "local" => group.push(kind.to_string()),
                other => {
                    return Err(BuildError::Other(format!(
                        "attention_layers contains unsupported attention type {other:?}; \
                         expected \"global\" or \"local\""
                    )))
                }
            }
        }
        let repeats = pair[1]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                BuildError::Other(format!(
                    "attention_types[{idx}][1] must be a non-negative integer, got {}",
                    pair[1]
                ))
            })?;
        let added = group.len().checked_mul(repeats);
        total = added.and_then(|n| total.checked_add(n)).ok_or_else(|| {
            BuildError::Other(format!(
                "attention_layers length overflows usize for num_layers = {}",
                config.num_hidden_layers
            ))
        })?;
        groups.push((group, repeats));
    }

    if total != config.num_hidden_layers {
        return Err(BuildError::Other(format!(
            "attention_layers has {total} entries for num_layers {} \
             (derived from attention_types)",
            config.num_hidden_layers
        )));
    }
    let mut expanded = Vec::with_capacity(total);
    for (group, repeats) in groups {
        if group.is_empty() {
            continue;
        }
        for _ in 0..repeats {
            expanded.extend(group.iter().cloned());
        }
    }
    Ok(expanded)
}

/// Computes per-layer attention windows for GPT-Neo. `window_size` is only
/// checked when at least one layer is `"local"`.
fn gpt_neo_windows(
    config: &Lfm2Config,
    attention_layers: &[String],
) -> Result<Vec<Option<u32>>, BuildError> {
    if !attention_layers.iter().any(|t| t == "local") {
        return Ok(Vec::new());
    }
    let raw = config.window_size.unwrap_or(GPT_NEO_DEFAULT_WINDOW_SIZE);
    let window = match u32::try_from(raw) {
        Ok(window) if window > 0 => window,
        _ => {
            return Err(BuildError::Other(format!(
                "window_size {raw} is not supported: it must be between 1 and {}",
                u32::MAX
            )))
        }
    };
    Ok(attention_layers
        .iter()
        .map(|t| (t == "local").then_some(window))
        .collect())
}

/// Validates a Granite scale field, returning `default` when absent.
fn positive_scale(field: &str, value: Option<f32>, default: f32) -> Result<f32, BuildError> {
    let v = value.unwrap_or(default);
    if !v.is_finite() || v <= 0.0 {
        return Err(BuildError::Other(format!(
            "{field} must be a positive finite number, got {v}"
        )));
    }
    Ok(v)
}

/// Parses an MLP activation name (`hidden_act` or `activation_function`) into
/// [`Act`], falling back to `default` when absent.
fn parse_act(name: Option<&str>, default: Act, field: &str) -> Result<Act, BuildError> {
    match name {
        None => Ok(default),
        Some("gelu_new" | "gelu_pytorch_tanh" | "gelu_fast") => Ok(Act::GeluTanh),
        Some("gelu") => Ok(Act::GeluErf),
        Some("relu") => Ok(Act::Relu),
        Some("silu" | "swish") => Ok(Act::Silu),
        Some(other) => Err(BuildError::Other(format!(
            "{field} {other:?} is not supported: the MLP computes gelu_new, \
             gelu_pytorch_tanh, gelu_fast, gelu, relu or silu"
        ))),
    }
}

/// Refuses the GPT-2 attention options that change the scores in a way the
/// attention kernels do not compute: they would run, and give wrong logits.
fn refuse_gpt2_attention_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if config.scale_attn_by_inverse_layer_idx == Some(true) {
        return Err(BuildError::Other(
            "scale_attn_by_inverse_layer_idx is not supported: \
             the attention scores would also be divided by the layer index plus one"
                .into(),
        ));
    }
    if config.reorder_and_upcast_attn == Some(true) {
        return Err(BuildError::Other(
            "reorder_and_upcast_attn is not supported: \
             attention computes its scores the usual way, not upcast to f32 and reordered"
                .into(),
        ));
    }
    if config.scale_attn_weights == Some(false) {
        return Err(BuildError::Other(
            "scale_attn_weights false is not supported: \
             attention divides its scores by the square root of the head size"
                .into(),
        ));
    }
    Ok(())
}

/// Refuses the BLOOM config options that the forward pass does not compute.
fn refuse_bloom_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if config.apply_residual_connection_post_layernorm == Some(true) {
        return Err(BuildError::Other(
            "apply_residual_connection_post_layernorm true is not supported: \
             post-LN BLOOM layers are not computed"
                .into(),
        ));
    }
    let expected = config.hidden_size.saturating_mul(4);
    if config.intermediate_size != expected {
        return Err(BuildError::Other(format!(
            "n_inner ({}) is not supported: BLOOM always uses 4 * hidden_size ({expected})",
            config.intermediate_size
        )));
    }
    Ok(())
}

/// Refuses the Falcon config options outside the supported 7b form.
fn refuse_falcon_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if config.new_decoder_architecture == Some(true) {
        return Err(BuildError::Other(
            "new_decoder_architecture true is not supported for falcon: \
             only the falcon-7b form is supported"
                .into(),
        ));
    }
    if config.multi_query == Some(false) {
        return Err(BuildError::Other(
            "multi_query false is not supported for falcon: \
             only the multi-query falcon-7b form is supported"
                .into(),
        ));
    }
    if config.parallel_attn == Some(false) {
        return Err(BuildError::Other(
            "parallel_attn false is not supported for falcon: \
             only the parallel-attention falcon-7b form is supported"
                .into(),
        ));
    }
    if config.alibi == Some(true) {
        return Err(BuildError::Other(
            "alibi true is not supported for falcon: Falcon ALiBi is not computed".into(),
        ));
    }
    if config.bias == Some(true) {
        return Err(BuildError::Other(
            "bias true is not supported for falcon: only bias-free falcon-7b checkpoints are supported"
                .into(),
        ));
    }
    if let Some(n) = config.num_ln_in_parallel_attn.filter(|&n| n != 1) {
        return Err(BuildError::Other(format!(
            "num_ln_in_parallel_attn ({n}) is not supported for falcon: \
             only 1 (or omitted/null) is supported"
        )));
    }
    if config.apply_residual_connection_post_layernorm == Some(true) {
        return Err(BuildError::Other(
            "apply_residual_connection_post_layernorm true is not supported for falcon: \
             post-LN Falcon layers are not computed"
                .into(),
        ));
    }
    if !config.layer_types.is_empty() {
        if config.layer_types.len() != config.num_hidden_layers {
            return Err(BuildError::Other(format!(
                "layer_types has {} entries for {} layers",
                config.layer_types.len(),
                config.num_hidden_layers
            )));
        }
        for (index, layer_type) in config.layer_types.iter().enumerate() {
            if layer_type != "full_attention" {
                return Err(BuildError::Other(format!(
                    "layer {index} is {layer_type:?}; only full attention is supported"
                )));
            }
        }
    }
    Ok(())
}

/// Refuses the OPT config options that the forward pass does not compute.
fn refuse_opt_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if config.do_layer_norm_before == Some(false) {
        return Err(BuildError::Other(
            "do_layer_norm_before false is not supported: post-LN OPT layers are not computed"
                .into(),
        ));
    }
    if config.remove_final_layer_norm == Some(true) {
        return Err(BuildError::Other(
            "_remove_final_layer_norm true is not supported: \
             the model always applies the final LayerNorm"
                .into(),
        ));
    }
    if let Some(proj_dim) = config.word_embed_proj_dim {
        if proj_dim != config.hidden_size {
            return Err(BuildError::Other(format!(
                "word_embed_proj_dim ({proj_dim}) != hidden_size ({}) is not supported: \
                 project_in and project_out projections are not computed",
                config.hidden_size
            )));
        }
    }
    if config.layer_norm_elementwise_affine == Some(false) {
        return Err(BuildError::Other(
            "layer_norm_elementwise_affine false is not supported: \
             LayerNorm always uses weight and bias"
                .into(),
        ));
    }
    if let Some(p) = config.layerdrop.filter(|&p| p != 0.0) {
        return Err(BuildError::Other(format!(
            "layerdrop ({p}) is not supported: only 0.0 is supported"
        )));
    }
    Ok(())
}

/// Refuses the Phi config options that the forward pass does not compute.
fn refuse_phi_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if config.qk_layernorm == Some(true) {
        return Err(BuildError::Other(
            "qk_layernorm true is not supported for phi: per-head LayerNorm is not computed".into(),
        ));
    }
    if config.tie_word_embeddings == Some(true) {
        return Err(BuildError::Other(
            "tie_word_embeddings true is not supported for phi: lm_head.weight and lm_head.bias must both be present"
                .into(),
        ));
    }
    if !config.layer_types.is_empty() {
        if config.layer_types.len() != config.num_hidden_layers {
            return Err(BuildError::Other(format!(
                "layer_types has {} entries for {} layers",
                config.layer_types.len(),
                config.num_hidden_layers
            )));
        }
        for (index, layer_type) in config.layer_types.iter().enumerate() {
            if layer_type != "full_attention" {
                return Err(BuildError::Other(format!(
                    "layer {index} is {layer_type:?}; only full attention is supported"
                )));
            }
        }
    }
    Ok(())
}

/// Refuses the StableLM config options that the forward pass does not compute.
fn refuse_stablelm_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if config.qk_layernorm == Some(true) {
        return Err(BuildError::Other(
            "qk_layernorm true is not supported for stablelm: \
             per-head bias-free LayerNorm (StableLmLayerNormPerHead) is not computed"
                .into(),
        ));
    }
    if !config.layer_types.is_empty() {
        if config.layer_types.len() != config.num_hidden_layers {
            return Err(BuildError::Other(format!(
                "layer_types has {} entries for {} layers",
                config.layer_types.len(),
                config.num_hidden_layers
            )));
        }
        for (index, layer_type) in config.layer_types.iter().enumerate() {
            if layer_type != "full_attention" {
                return Err(BuildError::Other(format!(
                    "layer {index} is {layer_type:?}; only full attention is supported"
                )));
            }
        }
    }
    Ok(())
}

/// Refuses the OLMo 2 config options that the forward pass does not compute.
fn refuse_olmo2_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if !config.layer_types.is_empty() {
        if config.layer_types.len() != config.num_hidden_layers {
            return Err(BuildError::Other(format!(
                "layer_types has {} entries for {} layers",
                config.layer_types.len(),
                config.num_hidden_layers
            )));
        }
        for (index, layer_type) in config.layer_types.iter().enumerate() {
            if layer_type != "full_attention" {
                return Err(BuildError::Other(format!(
                    "layer {index} is {layer_type:?}; only full attention is supported"
                )));
            }
        }
    }
    Ok(())
}

/// Refuses the StarCoder2 config options that the forward pass does not compute.
fn refuse_starcoder2_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if let Some(norm_type) = config.norm_type.as_deref().filter(|&t| t != "layer_norm") {
        return Err(BuildError::Other(format!(
            "norm_type {norm_type:?} is not supported: only \"layer_norm\" is supported"
        )));
    }
    if let Some(mlp_type) = config.mlp_type.as_deref().filter(|&t| t != "default") {
        return Err(BuildError::Other(format!(
            "mlp_type {mlp_type:?} is not supported: only \"default\" is supported"
        )));
    }
    if !config.layer_types.is_empty() {
        if config.layer_types.len() != config.num_hidden_layers {
            return Err(BuildError::Other(format!(
                "layer_types has {} entries for {} layers",
                config.layer_types.len(),
                config.num_hidden_layers
            )));
        }
        for (index, layer_type) in config.layer_types.iter().enumerate() {
            match layer_type.as_str() {
                "full_attention" => {}
                "sliding_attention" if config.sliding_window.is_some() => {}
                "sliding_attention" => {
                    return Err(BuildError::Other(format!(
                        "layer {index} is \"sliding_attention\" but sliding_window is null"
                    )));
                }
                other => {
                    return Err(BuildError::Other(format!(
                        "layer {index} is {other:?}; only full and sliding attention are supported"
                    )));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn config(json: serde_json::Value) -> Lfm2Config {
        ferrotensor_loader::ModelLoader::config_from_bytes(
            std::path::Path::new("config.json"),
            json.to_string().as_bytes(),
        )
        .expect("config")
    }

    fn spec_of(json: serde_json::Value) -> FamilySpec {
        family_spec(&config(json)).expect("spec")
    }

    /// `config.json` of SmolLM2-135M on the Hugging Face hub.
    fn llama_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 0,
            "eos_token_id": 0,
            "hidden_act": "silu",
            "hidden_size": 576,
            "initializer_range": 0.041666666666666664,
            "intermediate_size": 1536,
            "is_llama_config": true,
            "max_position_embeddings": 8192,
            "model_type": "llama",
            "num_attention_heads": 9,
            "num_hidden_layers": 30,
            "num_key_value_heads": 3,
            "pretraining_tp": 1,
            "rms_norm_eps": 1e-05,
            "rope_interleaved": false,
            "rope_scaling": null,
            "rope_theta": 100000,
            "tie_word_embeddings": true,
            "torch_dtype": "bfloat16",
            "use_cache": true,
            "vocab_size": 49152
        })
    }

    /// The `config.json` of Qwen2.5-0.5B on the Hugging Face hub.
    fn qwen2_5_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["Qwen2ForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "eos_token_id": 151643,
            "hidden_act": "silu",
            "hidden_size": 896,
            "initializer_range": 0.02,
            "intermediate_size": 4864,
            "max_position_embeddings": 32768,
            "max_window_layers": 24,
            "model_type": "qwen2",
            "num_attention_heads": 14,
            "num_hidden_layers": 24,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_theta": 1000000.0,
            "sliding_window": 32768,
            "tie_word_embeddings": true,
            "torch_dtype": "bfloat16",
            "use_cache": true,
            "use_sliding_window": false,
            "vocab_size": 151936
        })
    }

    /// The `config.json` of Qwen3-0.6B (`transformers` 5 layout, with
    /// `layer_types` and `rope_parameters`), cut to 3 layers.
    fn qwen3_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "layer_types": ["full_attention", "full_attention", "full_attention"],
            "max_position_embeddings": 40960,
            "max_window_layers": 28,
            "model_type": "qwen3",
            "num_attention_heads": 16,
            "num_hidden_layers": 3,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
            "sliding_window": null,
            "tie_word_embeddings": true,
            "use_cache": true,
            "use_sliding_window": false,
            "vocab_size": 151936
        })
    }

    /// The `config.json` of Mistral-7B-v0.1: a window of 4096 tokens.
    fn mistral_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["MistralForCausalLM"],
            "bos_token_id": 1,
            "eos_token_id": 2,
            "hidden_act": "silu",
            "hidden_size": 4096,
            "initializer_range": 0.02,
            "intermediate_size": 14336,
            "max_position_embeddings": 32768,
            "model_type": "mistral",
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-05,
            "rope_theta": 10000.0,
            "sliding_window": 4096,
            "tie_word_embeddings": false,
            "torch_dtype": "bfloat16",
            "use_cache": true,
            "vocab_size": 32000
        })
    }

    /// The `config.json` of Llama-3.2-1B.
    fn llama3_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 128000,
            "eos_token_id": 128001,
            "head_dim": 64,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "initializer_range": 0.02,
            "intermediate_size": 8192,
            "max_position_embeddings": 131072,
            "mlp_bias": false,
            "model_type": "llama",
            "num_attention_heads": 32,
            "num_hidden_layers": 16,
            "num_key_value_heads": 8,
            "pretraining_tp": 1,
            "rms_norm_eps": 1e-05,
            "rope_scaling": {
                "factor": 32.0,
                "high_freq_factor": 4.0,
                "low_freq_factor": 1.0,
                "original_max_position_embeddings": 8192,
                "rope_type": "llama3"
            },
            "rope_theta": 500000.0,
            "tie_word_embeddings": true,
            "torch_dtype": "bfloat16",
            "use_cache": true,
            "vocab_size": 128256
        })
    }

    /// The `config.json` of LFM2-350M, cut to 4 layers and the keys the
    /// loader reads.
    fn lfm2_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["Lfm2ForCausalLM"],
            "block_dim": 1024,
            "block_ff_dim": 6656,
            "bos_token_id": 1,
            "eos_token_id": 7,
            "hidden_size": 1024,
            "intermediate_size": 6656,
            "layer_types": ["conv", "conv", "full_attention", "conv"],
            "max_position_embeddings": 128000,
            "model_type": "lfm2",
            "norm_eps": 1e-05,
            "num_attention_heads": 16,
            "num_hidden_layers": 4,
            "num_key_value_heads": 8,
            "rope_theta": 1000000.0,
            "vocab_size": 65536
        })
    }

    fn with(base: serde_json::Value, changes: serde_json::Value) -> serde_json::Value {
        let mut json = base;
        let fields = json.as_object_mut().expect("object");
        for (key, value) in changes.as_object().expect("object") {
            fields.insert(key.clone(), value.clone());
        }
        json
    }

    fn refused(changes: serde_json::Value) -> Result<FamilySpec, BuildError> {
        family_spec(&config(with(qwen2_5_config(), changes)))
    }

    #[test]
    fn llama_spec() {
        let spec = spec_of(llama_config());
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.names, LLAMA_NAMES);
        assert_eq!(spec.names.layers, "model.layers");
        assert_eq!(spec.names.operator_norm, "input_layernorm");
        assert_eq!(spec.names.ffn_norm, "post_attention_layernorm");
        assert_eq!(
            spec.names.attn_proj,
            ["q_proj", "k_proj", "v_proj", "o_proj"]
        );
        assert_eq!(spec.names.mlp, "mlp");
        assert_eq!(spec.names.mlp_proj, ["gate_proj", "up_proj", "down_proj"]);
        assert_eq!(spec.act, Act::Silu);
        assert_eq!(spec.rope, None);
        assert_eq!(spec.rope_theta, 100000.0);
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.layer(29), Ok(LayerKind::Attention));
    }

    #[test]
    fn qwen2_spec_has_the_llama_names_and_reads_the_base_frequency() {
        // Qwen2's q, k and v biases and Qwen3's head norms are tensors the
        // builder probes by these names; the spec has no flag for them.
        let spec = spec_of(qwen2_5_config());
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.names, LLAMA_NAMES);
        assert_eq!(spec.rope_theta, 1_000_000.0);
        assert_eq!(spec.layer(23), Ok(LayerKind::Attention));
        // transformers 5 writes the base inside rope_parameters.
        let spec = spec_of(with(
            qwen2_5_config(),
            serde_json::json!({
                "rope_theta": null,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0}
            }),
        ));
        assert_eq!(spec.rope_theta, 1_000_000.0);
        assert_eq!(spec.rope, None);
    }

    #[test]
    fn qwen3_spec_is_llama_even_with_layer_types() {
        let spec = spec_of(qwen3_config());
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.names.head_norms, ["q_norm", "k_norm"]);
        assert_eq!(spec.rope_theta, 1_000_000.0);
        for layer in 0..3 {
            assert_eq!(spec.layer(layer), Ok(LayerKind::Attention));
        }
        // A sliding layer is refused when it is built, naming the layer.
        let sliding = family_spec(&config(with(
            qwen3_config(),
            serde_json::json!({
                "layer_types": ["full_attention", "sliding_attention", "full_attention"]
            }),
        )))
        .expect("the config loads; the layer does not");
        assert_eq!(sliding.layer(0), Ok(LayerKind::Attention));
        assert_eq!(
            sliding.layer(1),
            Err(BuildError::Other(
                "layer 1 is \"sliding_attention\"; only full attention is supported".into()
            ))
        );
    }

    #[test]
    fn mistral_windows_every_layer() {
        // transformers 5.20.2 applies the window of a Mistral config whenever
        // `sliding_window` is set (modeling_mistral.py, the attention and the
        // mask both read it): Mistral-7B-v0.1 attends over 4096 tokens.
        let spec = spec_of(mistral_config());
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.names, LLAMA_NAMES);
        assert_eq!(spec.rope_theta, 10000.0);
        assert!(spec.has_window());
        for layer in 0..32 {
            assert_eq!(spec.window(layer), Some(4096), "layer {layer}");
            assert_eq!(spec.layer(layer), Ok(LayerKind::Attention));
        }
        assert_eq!(spec.window(32), None);
        // Mistral has no `use_sliding_window` and ignores `layer_types`.
        let ignored = spec_of(with(
            mistral_config(),
            serde_json::json!({
                "use_sliding_window": false,
                "layer_types": vec!["full_attention"; 32]
            }),
        ));
        assert_eq!(ignored.window(0), Some(4096));
        assert_eq!(ignored.window(31), Some(4096));
        assert_eq!(ignored.layer(31), Ok(LayerKind::Attention));
    }

    #[test]
    fn mistral_with_a_null_sliding_window_gets_no_window() {
        // Mistral-7B-v0.2 and v0.3 set `sliding_window` to null.
        let null = spec_of(with(
            mistral_config(),
            serde_json::json!({"sliding_window": null}),
        ));
        assert!(!null.has_window());
        assert_eq!(null.window(0), None);
        assert_eq!(null.window(31), None);
        assert_eq!(null.layer(31), Ok(LayerKind::Attention));
    }

    #[test]
    fn a_missing_sliding_window_is_4096_as_in_transformers() {
        // `MistralConfig` and `Qwen2Config` (transformers 5.20.2) both default
        // `sliding_window` to 4096 when the key is absent. Qwen2 then keeps it
        // only with `use_sliding_window`.
        let mut mistral = mistral_config();
        let removed = mistral
            .as_object_mut()
            .expect("object")
            .remove("sliding_window");
        assert!(removed.is_some());
        let spec = spec_of(mistral);
        assert_eq!(spec.window(0), Some(4096));
        assert_eq!(spec.window(31), Some(4096));

        let mut qwen2 = with(
            qwen2_5_config(),
            serde_json::json!({
                "num_hidden_layers": 4, "max_window_layers": 2, "use_sliding_window": true
            }),
        );
        let removed = qwen2
            .as_object_mut()
            .expect("object")
            .remove("sliding_window");
        assert!(removed.is_some());
        let spec = spec_of(qwen2.clone());
        let windows: Vec<_> = (0..4).map(|l| spec.window(l)).collect();
        assert_eq!(windows, [None, None, Some(4096), Some(4096)]);
        // An explicit null is no window, as in transformers.
        qwen2["sliding_window"] = serde_json::Value::Null;
        assert!(!spec_of(qwen2.clone()).has_window());
        // Without `use_sliding_window` the default is dropped.
        qwen2["use_sliding_window"] = false.into();
        qwen2
            .as_object_mut()
            .expect("object")
            .remove("sliding_window");
        assert!(!spec_of(qwen2).has_window());
    }

    #[test]
    fn qwen2_window_starts_at_max_window_layers() {
        // transformers derives `layer_types` as sliding_attention for the
        // layers from `max_window_layers` on, when the window is on.
        let on = with(
            qwen2_5_config(),
            serde_json::json!({
                "num_hidden_layers": 4, "max_window_layers": 2,
                "use_sliding_window": true, "sliding_window": 8
            }),
        );
        let spec = spec_of(on.clone());
        assert!(spec.has_window());
        let windows: Vec<_> = (0..5).map(|l| spec.window(l)).collect();
        assert_eq!(windows, [None, None, Some(8), Some(8), None]);
        assert_eq!(spec.layer(1), Ok(LayerKind::Attention));
        assert_eq!(spec.layer(2), Ok(LayerKind::Attention));
        // The default of `max_window_layers` is 28.
        let long = spec_of(with(
            on.clone(),
            serde_json::json!({"num_hidden_layers": 30, "max_window_layers": null}),
        ));
        assert_eq!(long.window(27), None);
        assert_eq!(long.window(28), Some(8));
        assert_eq!(long.window(29), Some(8));
        // Layer 0 windowed: every layer is.
        let all = spec_of(with(on, serde_json::json!({"max_window_layers": 0})));
        assert_eq!((0..4).filter_map(|l| all.window(l)).count(), 4);
    }

    #[test]
    fn qwen2_without_use_sliding_window_has_no_window() {
        // Qwen2.5-0.5B: `sliding_window` is set and `use_sliding_window` is
        // false, so transformers drops the window.
        let spec = spec_of(qwen2_5_config());
        assert!(!spec.has_window());
        assert_eq!(spec.window(23), None);
        // `use_sliding_window` true with a null `sliding_window` has none either.
        let unset = spec_of(with(
            qwen2_5_config(),
            serde_json::json!({"use_sliding_window": true, "sliding_window": null}),
        ));
        assert!(!unset.has_window());
        // The same for a config that lists only full attention.
        let full = spec_of(with(
            qwen2_5_config(),
            serde_json::json!({"layer_types": vec!["full_attention"; 24]}),
        ));
        assert!(!full.has_window());
    }

    #[test]
    fn qwen2_layer_types_override_max_window_layers() {
        // With `max_window_layers` 1 the derived types would be [full,
        // sliding, sliding, sliding]; the listed ones win, as in
        // modeling_qwen2.py (the layer reads `config.layer_types[i]`).
        let spec = spec_of(with(
            qwen2_5_config(),
            serde_json::json!({
                "num_hidden_layers": 4, "max_window_layers": 1,
                "use_sliding_window": true, "sliding_window": 8,
                "layer_types": [
                    "sliding_attention", "full_attention", "full_attention", "sliding_attention"
                ]
            }),
        ));
        let windows: Vec<_> = (0..4).map(|l| spec.window(l)).collect();
        assert_eq!(windows, [Some(8), None, None, Some(8)]);
        for layer in 0..4 {
            assert_eq!(spec.layer(layer), Ok(LayerKind::Attention));
        }
    }

    #[test]
    fn llama3_spec_carries_the_scaling() {
        let spec = spec_of(llama3_config());
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(
            spec.rope,
            Some(Llama3Scaling {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192.0,
            })
        );
        assert_eq!(spec.rope_theta, 500_000.0);
    }

    #[test]
    fn lfm2_spec_names_and_layer_kinds() {
        let spec = spec_of(lfm2_config());
        assert_eq!(spec.architecture, Architecture::Lfm2);
        assert_eq!(spec.names, LFM2_NAMES);
        assert_eq!(spec.names.operator_norm, "operator_norm");
        assert_eq!(spec.names.ffn_norm, "ffn_norm");
        assert_eq!(
            spec.names.attn_proj,
            ["q_proj", "k_proj", "v_proj", "out_proj"]
        );
        assert_eq!(spec.names.mlp, "feed_forward");
        assert_eq!(spec.names.mlp_proj, ["w1", "w3", "w2"]);
        assert_eq!(spec.rope_theta, 1_000_000.0);
        assert_eq!(spec.layer(0), Ok(LayerKind::Conv));
        assert_eq!(spec.layer(2), Ok(LayerKind::Attention));
        assert_eq!(spec.layer(3), Ok(LayerKind::Conv));
        // Past the list, and the older "attention" name, are attention.
        assert_eq!(spec.layer(4), Ok(LayerKind::Attention));
        let named = spec_of(with(
            lfm2_config(),
            serde_json::json!({"layer_types": ["attention", "mamba"]}),
        ));
        assert_eq!(named.layer(0), Ok(LayerKind::Attention));
        assert_eq!(
            named.layer(1),
            Err(BuildError::Other(
                "unknown layer type \"mamba\" at layer 1".into()
            ))
        );
    }

    #[test]
    fn the_family_is_read_from_model_type_and_layer_types() {
        let arch = |changes: serde_json::Value| spec_of(with(llama_config(), changes)).architecture;
        let types = serde_json::json!({"layer_types": ["full_attention"]});
        assert_eq!(
            arch(serde_json::json!({"model_type": "lfm2"})),
            Architecture::Lfm2
        );
        assert_eq!(
            arch(serde_json::json!({"model_type": "LFM2"})),
            Architecture::Lfm2
        );
        assert_eq!(
            arch(serde_json::json!({"layer_types": ["conv", "full_attention"]})),
            Architecture::Lfm2
        );
        // Without a model_type, layer_types alone mean LFM2; with one, they do not.
        assert_eq!(
            arch(with(serde_json::json!({"model_type": null}), types.clone())),
            Architecture::Lfm2
        );
        assert_eq!(arch(types), Architecture::Llama);
        assert_eq!(
            arch(serde_json::json!({"model_type": "qwen3"})),
            Architecture::Llama
        );
    }

    #[test]
    fn supported_configs_load() {
        // A RoPE object with neither a type nor a factor is plain RoPE.
        let plain = refused(serde_json::json!({"rope_scaling": {"rope_theta": 1000000.0}}))
            .expect("plain rope");
        assert_eq!(plain.rope, None);
        // Gated MLPs support SiLU (SwiGLU), GELU tanh/erf (GeGLU) and ReLU (ReGLU).
        for (act, expected) in [
            (serde_json::json!("swish"), Act::Silu),
            (serde_json::Value::Null, Act::Silu),
            (serde_json::json!("gelu_pytorch_tanh"), Act::GeluTanh),
            (serde_json::json!("gelu_new"), Act::GeluTanh),
            (serde_json::json!("gelu_fast"), Act::GeluTanh),
            (serde_json::json!("gelu"), Act::GeluErf),
            (serde_json::json!("relu"), Act::Relu),
        ] {
            let spec = refused(serde_json::json!({"hidden_act": act})).expect("supported act");
            assert_eq!(spec.act, expected);
        }
        // A Qwen2 window that is set and switched off is dropped.
        let off = refused(serde_json::json!({"use_sliding_window": null, "sliding_window": 4096}))
            .expect("no window");
        assert!(!off.has_window());
    }

    #[test]
    fn unsupported_config_features_are_named() {
        let cases = [
            (
                serde_json::json!({"hidden_act": "quick_gelu"}),
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, \
                 gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_scaling": {"rope_type": "llama3", "factor": 8.0}}),
                "rope_scaling type \"llama3\" needs a positive number for low_freq_factor",
            ),
            (
                serde_json::json!({"rope_scaling": {
                    "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 4.0,
                    "high_freq_factor": 1.0, "original_max_position_embeddings": 8192
                }}),
                "rope_scaling type \"llama3\" needs high_freq_factor above low_freq_factor, got 1 and 4",
            ),
            (
                serde_json::json!({"rope_scaling": {"type": "linear", "factor": 2.0}}),
                "rope_scaling type \"linear\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"rope_scaling": {"rope_type": "dynamic", "factor": 2.0}}),
                "rope_scaling type \"dynamic\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"rope_scaling": {"rope_type": "longrope", "factor": 2.0}}),
                "rope_scaling type \"longrope\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"use_sliding_window": true, "sliding_window": 0}),
                "sliding_window 0 is not supported: it must be between 1 and 4294967295",
            ),
            (
                serde_json::json!({"use_sliding_window": true, "sliding_window": 4294967296u64}),
                "sliding_window 4294967296 is not supported: it must be between 1 and 4294967295",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention"]}),
                "layer_types has 1 entries for 24 layers",
            ),
            (
                serde_json::json!({"num_hidden_layers": 2, "layer_types": ["full_attention", "chunked"]}),
                "layer 1 is \"chunked\"; only full and sliding attention are supported",
            ),
            (
                serde_json::json!({
                    "num_hidden_layers": 2,
                    "layer_types": ["full_attention", "sliding_attention"]
                }),
                "layer 1 is \"sliding_attention\" but the config has no window: use_sliding_window is not true or sliding_window is null",
            ),
            (
                serde_json::json!({"rope_scaling": {"factor": 4.0}}),
                "rope_scaling type \"unnamed\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
        ];
        for (changes, message) in cases {
            assert_eq!(
                refused(changes.clone()),
                Err(BuildError::Other(message.into())),
                "{changes}"
            );
        }
    }

    #[test]
    fn a_window_is_refused_for_the_families_that_do_not_read_one() {
        let message =
            |json: serde_json::Value| family_spec(&config(json)).expect_err("refused").to_string();
        assert_eq!(
            message(with(
                llama_config(),
                serde_json::json!({"use_sliding_window": true, "sliding_window": 128})
            )),
            "use_sliding_window is not supported for model_type \"llama\": \
             only mistral, phi3, qwen2 and smollm3 apply a window"
        );
        assert_eq!(
            message(with(
                qwen3_config(),
                serde_json::json!({"use_sliding_window": true})
            )),
            "use_sliding_window is not supported for model_type \"qwen3\": \
             only mistral, phi3, qwen2 and smollm3 apply a window"
        );
        assert_eq!(
            message(with(
                llama_config(),
                serde_json::json!({"model_type": null, "use_sliding_window": true})
            )),
            "use_sliding_window is not supported for model_type (none): \
             only mistral, phi3, qwen2 and smollm3 apply a window"
        );
        // Phi-3 applies sliding_window across every layer when set, and none when null.
        let phi3 = spec_of(with(
            mistral_config(),
            serde_json::json!({"model_type": "phi3", "sliding_window": 2048}),
        ));
        assert_eq!(phi3.window(0), Some(2048));
        assert_eq!(phi3.window(31), Some(2048));
        let phi3_null = spec_of(with(
            mistral_config(),
            serde_json::json!({"model_type": "phi3", "sliding_window": null}),
        ));
        assert!(!phi3_null.has_window());
        // Their `sliding_window` alone, as in Qwen3-0.6B, is no window.
        let qwen3 = spec_of(with(
            qwen3_config(),
            serde_json::json!({"sliding_window": 4096}),
        ));
        assert!(!qwen3.has_window());
    }

    #[test]
    fn the_activation_is_refused_before_the_rope_and_the_window() {
        let both = refused(serde_json::json!({
            "hidden_act": "quick_gelu",
            "rope_scaling": {"type": "linear", "factor": 2.0},
            "use_sliding_window": true
        }));
        assert_eq!(
            both,
            Err(BuildError::Other(
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, \
                 gelu_pytorch_tanh, gelu_fast, gelu, relu or silu"
                    .into()
            ))
        );
        let rope_and_window = refused(serde_json::json!({
            "rope_scaling": {"type": "linear", "factor": 2.0},
            "use_sliding_window": true
        }));
        assert_eq!(
            rope_and_window,
            Err(BuildError::Other(
                "rope_scaling type \"linear\" is not supported: only \"default\" and \"llama3\" RoPE are".into()
            ))
        );
    }

    /// The `config.json` of `gpt2` (124M): its own key names, with
    /// `n_inner` null as in the Hub file.
    fn gpt2_config() -> serde_json::Value {
        serde_json::json!({
            "activation_function": "gelu_new",
            "architectures": ["GPT2LMHeadModel"],
            "attn_pdrop": 0.1,
            "bos_token_id": 50256,
            "embd_pdrop": 0.1,
            "eos_token_id": 50256,
            "initializer_range": 0.02,
            "layer_norm_epsilon": 1e-05,
            "model_type": "gpt2",
            "n_ctx": 1024,
            "n_embd": 768,
            "n_head": 12,
            "n_inner": null,
            "n_layer": 12,
            "n_positions": 1024,
            "reorder_and_upcast_attn": false,
            "resid_pdrop": 0.1,
            "scale_attn_by_inverse_layer_idx": false,
            "scale_attn_weights": true,
            "use_cache": true,
            "vocab_size": 50257
        })
    }

    #[test]
    fn gpt2_spec_reads_the_gpt2_key_names() {
        let json = gpt2_config();
        let config = config(json);
        assert_eq!(config.hidden_size, 768);
        assert_eq!(config.num_attention_heads, 12);
        assert_eq!(config.num_hidden_layers, 12);
        assert_eq!(config.max_position_embeddings, Some(1024));
        assert_eq!(config.norm_eps, 1e-5);
        let spec = family_spec(&config).expect("spec");
        assert_eq!(spec.architecture, Architecture::Gpt2);
        assert_eq!(spec.names, GPT2_NAMES);
        assert_eq!(spec.act, Act::GeluTanh);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Learned);
        assert!(!spec.gated_mlp);
        assert_eq!(spec.rope, None);
        assert!(!spec.has_window());
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.layer(11), Ok(LayerKind::Attention));
    }

    #[test]
    fn a_sequence_longer_than_the_position_table_is_refused() {
        let gpt2_config = config(gpt2_config());
        let gpt2 = family_spec(&gpt2_config).expect("spec");
        assert_eq!(gpt2.position_limit(&gpt2_config), Some(1024));
        assert_eq!(
            gpt2.check_positions(&gpt2_config, 1024, "--seq-len"),
            Ok(())
        );
        assert_eq!(
            gpt2.check_positions(&gpt2_config, 2048, "--seq-len"),
            Err(BuildError::Other(
                "--seq-len 2048 is longer than the 1024 learned position embeddings of the model (n_positions)"
                    .to_string()
            ))
        );
        // RoPE has no limit, whatever max_position_embeddings says.
        let llama_config = config(llama_config());
        let llama = family_spec(&llama_config).expect("spec");
        assert_eq!(llama.position_limit(&llama_config), None);
        assert_eq!(
            llama.check_positions(&llama_config, 1 << 20, "--seq-len"),
            Ok(())
        );
    }

    #[test]
    fn gpt2_activation_names_map_to_their_formulas() {
        let act = |name: serde_json::Value| {
            family_spec(&config(with(
                gpt2_config(),
                serde_json::json!({"activation_function": name}),
            )))
            .map(|spec| spec.act)
        };
        for name in ["gelu_new", "gelu_pytorch_tanh", "gelu_fast"] {
            assert_eq!(act(serde_json::json!(name)), Ok(Act::GeluTanh), "{name}");
        }
        // No activation_function means gelu_new, the default of GPT2Config.
        assert_eq!(act(serde_json::Value::Null), Ok(Act::GeluTanh));
        assert_eq!(act(serde_json::json!("gelu")), Ok(Act::GeluErf));
        assert_eq!(act(serde_json::json!("relu")), Ok(Act::Relu));
        assert_eq!(act(serde_json::json!("silu")), Ok(Act::Silu));
        assert_eq!(
            act(serde_json::json!("quick_gelu")),
            Err(BuildError::Other(
                "activation_function \"quick_gelu\" is not supported: the MLP computes gelu_new, \
                 gelu_pytorch_tanh, gelu_fast, gelu, relu or silu"
                    .into()
            ))
        );
    }

    #[test]
    fn gpt2_attention_options_that_change_the_scores_are_refused() {
        let cases = [
            (
                serde_json::json!({"scale_attn_by_inverse_layer_idx": true}),
                "scale_attn_by_inverse_layer_idx is not supported: the attention scores would also be divided by the layer index plus one",
            ),
            (
                serde_json::json!({"reorder_and_upcast_attn": true}),
                "reorder_and_upcast_attn is not supported: attention computes its scores the usual way, not upcast to f32 and reordered",
            ),
            (
                serde_json::json!({"scale_attn_weights": false}),
                "scale_attn_weights false is not supported: attention divides its scores by the square root of the head size",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(gpt2_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn the_gpt2_options_do_not_reach_other_families() {
        // Llama configs never carry these keys, and the refusals are GPT-2's.
        let spec = refused(serde_json::json!({"scale_attn_by_inverse_layer_idx": true}))
            .expect("qwen2 ignores a GPT-2 key");
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.norm, NormKind::Rms);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(spec.gated_mlp);
    }

    /// A Granite config (Llama-style with the four scaling fields).
    fn granite_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["GraniteForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "attention_multiplier": 0.015625,
            "bos_token_id": 0,
            "embedding_multiplier": 12.0,
            "eos_token_id": 0,
            "hidden_act": "silu",
            "hidden_size": 1536,
            "intermediate_size": 4096,
            "logits_scaling": 16.0,
            "max_position_embeddings": 4096,
            "mlp_bias": false,
            "model_type": "granite",
            "num_attention_heads": 24,
            "num_hidden_layers": 2,
            "num_key_value_heads": 8,
            "residual_multiplier": 0.22,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "vocab_size": 49152
        })
    }

    #[test]
    fn granite_spec_reads_multipliers_and_defaults() {
        let spec = spec_of(granite_config());
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.names, LLAMA_NAMES);
        assert_eq!(spec.norm, NormKind::Rms);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(spec.gated_mlp);
        assert_eq!(spec.act, Act::Silu);
        assert_eq!(spec.embedding_scale, 12.0);
        assert_eq!(spec.residual_scale, 0.22);
        assert_eq!(spec.attention_scale, Some(0.015625));
        assert_eq!(spec.logits_scale, 1.0 / 16.0);
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));

        let mut bare = granite_config();
        let obj = bare.as_object_mut().expect("object");
        for key in [
            "embedding_multiplier",
            "residual_multiplier",
            "attention_multiplier",
            "logits_scaling",
        ] {
            obj.remove(key);
        }
        let defaults = spec_of(bare);
        assert_eq!(defaults.embedding_scale, 1.0);
        assert_eq!(defaults.residual_scale, 1.0);
        assert_eq!(defaults.attention_scale, Some(1.0));
        assert_eq!(defaults.logits_scale, 1.0);
    }

    #[test]
    fn granite_rejects_bad_multipliers_and_sliding_window() {
        type Setter = fn(&mut Lfm2Config, f32);
        for field in [
            "embedding_multiplier",
            "residual_multiplier",
            "attention_multiplier",
            "logits_scaling",
        ] {
            for bad in [0.0f32, -1.0] {
                let err = family_spec(&config(with(
                    granite_config(),
                    serde_json::json!({field: bad}),
                )))
                .expect_err("non-positive multiplier must fail");
                assert_eq!(
                    err,
                    BuildError::Other(format!(
                        "{field} must be a positive finite number, got {bad}"
                    ))
                );
            }
        }
        let setters: [(Setter, &str); 4] = [
            (
                |c, v| c.embedding_multiplier = Some(v),
                "embedding_multiplier",
            ),
            (
                |c, v| c.residual_multiplier = Some(v),
                "residual_multiplier",
            ),
            (
                |c, v| c.attention_multiplier = Some(v),
                "attention_multiplier",
            ),
            (|c, v| c.logits_scaling = Some(v), "logits_scaling"),
        ];
        for (set, field) in setters {
            for bad in [f32::NAN, f32::INFINITY] {
                let mut cfg = config(granite_config());
                set(&mut cfg, bad);
                let err = family_spec(&cfg).expect_err("non-finite multiplier must fail");
                assert_eq!(
                    err,
                    BuildError::Other(format!(
                        "{field} must be a positive finite number, got {bad}"
                    ))
                );
            }
        }
        let err = family_spec(&config(with(
            granite_config(),
            serde_json::json!({"use_sliding_window": true, "sliding_window": 128}),
        )))
        .expect_err("sliding window must fail on granite");
        assert_eq!(
            err.to_string(),
            "use_sliding_window is not supported for model_type \"granite\": \
             only mistral, phi3, qwen2 and smollm3 apply a window"
        );
    }

    #[test]
    fn other_families_ignore_granite_multipliers() {
        let spec = spec_of(with(
            llama_config(),
            serde_json::json!({
                "embedding_multiplier": 12.0,
                "residual_multiplier": 0.22,
                "attention_multiplier": 0.5,
                "logits_scaling": 16.0
            }),
        ));
        assert_eq!(spec.embedding_scale, 1.0);
        assert_eq!(spec.residual_scale, 1.0);
        assert_eq!(spec.attention_scale, None);
        assert_eq!(spec.logits_scale, 1.0);
    }

    /// Minimal SmolLM3 config with SmolLM3-specific keys omitted so defaults
    /// are tested directly.
    fn smollm3_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["SmolLM3ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "hidden_act": "silu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "max_position_embeddings": 128,
            "mlp_bias": false,
            "model_type": "smollm3",
            "num_attention_heads": 4,
            "num_hidden_layers": 8,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "vocab_size": 96
        })
    }

    #[test]
    fn smollm3_spec_defaults_and_rope_layers() {
        let spec = spec_of(smollm3_config());
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.names, LLAMA_NAMES);
        assert_eq!(spec.rope_theta, 2_000_000.0);
        assert!(!spec.has_window());
        let default_rope: Vec<bool> = (0..8).map(|i| spec.has_rope(i)).collect();
        assert_eq!(
            default_rope,
            [true, true, true, false, true, true, true, false]
        );

        // `rope_parameters` without `rope_theta` keeps SmolLM3's 2e6 default.
        let params_no_theta = spec_of(with(
            smollm3_config(),
            serde_json::json!({"rope_parameters": {"rope_type": "default"}}),
        ));
        assert_eq!(params_no_theta.rope_theta, 2_000_000.0);

        // Explicit top-level or `rope_parameters` theta wins.
        let top_theta = spec_of(with(
            smollm3_config(),
            serde_json::json!({"rope_theta": 500_000.0}),
        ));
        assert_eq!(top_theta.rope_theta, 500_000.0);
        let param_theta = spec_of(with(
            smollm3_config(),
            serde_json::json!({"rope_parameters": {"rope_type": "default", "rope_theta": 500_000.0}}),
        ));
        assert_eq!(param_theta.rope_theta, 500_000.0);

        // Custom interval and explicit `no_rope_layers`.
        let interval_2 = spec_of(with(
            smollm3_config(),
            serde_json::json!({"num_hidden_layers": 4, "no_rope_layer_interval": 2}),
        ));
        let got: Vec<bool> = (0..4).map(|i| interval_2.has_rope(i)).collect();
        assert_eq!(got, [true, false, true, false]);

        let explicit = spec_of(with(
            smollm3_config(),
            serde_json::json!({
                "num_hidden_layers": 4,
                "no_rope_layer_interval": 2,
                "no_rope_layers": [0, 1, 1, 0]
            }),
        ));
        let got: Vec<bool> = (0..4).map(|i| explicit.has_rope(i)).collect();
        assert_eq!(got, [false, true, true, false]);

        // Existing families keep `has_rope` aligned with `positions`.
        assert!(spec_of(llama_config()).has_rope(0));
        assert!(!spec_of(gpt2_config()).has_rope(0));
    }

    #[test]
    fn smollm3_sliding_window_and_layer_types() {
        let derived = spec_of(with(
            smollm3_config(),
            serde_json::json!({
                "num_hidden_layers": 4,
                "no_rope_layer_interval": 2,
                "use_sliding_window": true,
                "sliding_window": 8
            }),
        ));
        let windows: Vec<_> = (0..4).map(|i| derived.window(i)).collect();
        assert_eq!(windows, [None, Some(8), None, Some(8)]);

        let explicit = spec_of(with(
            smollm3_config(),
            serde_json::json!({
                "num_hidden_layers": 4,
                "no_rope_layer_interval": 2,
                "use_sliding_window": true,
                "sliding_window": 8,
                "layer_types": ["sliding_attention", "full_attention", "full_attention", "sliding_attention"]
            }),
        ));
        let windows: Vec<_> = (0..4).map(|i| explicit.window(i)).collect();
        assert_eq!(windows, [Some(8), None, None, Some(8)]);

        let null_window = spec_of(with(
            smollm3_config(),
            serde_json::json!({"use_sliding_window": true, "sliding_window": null}),
        ));
        assert!(!null_window.has_window());
    }

    #[test]
    fn smollm3_invalid_configs_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"no_rope_layer_interval": 0}),
                "no_rope_layer_interval 0 is not supported: it must be positive",
            ),
            (
                serde_json::json!({"num_hidden_layers": 2, "no_rope_layers": [1]}),
                "no_rope_layers has 1 entries for 2 layers",
            ),
            (
                serde_json::json!({"num_hidden_layers": 2, "no_rope_layers": [1, 2]}),
                "no_rope_layers[1] is 2; expected 0 or 1",
            ),
            (
                serde_json::json!({"num_hidden_layers": 2, "no_rope_layers": [-1, 0]}),
                "no_rope_layers[0] is -1; expected 0 or 1",
            ),
            (
                serde_json::json!({"num_hidden_layers": 2, "layer_types": ["full_attention"]}),
                "layer_types has 1 entries for 2 layers",
            ),
            (
                serde_json::json!({"num_hidden_layers": 2, "layer_types": ["full_attention", "chunked"]}),
                "layer 1 is \"chunked\"; only full and sliding attention are supported",
            ),
            (
                serde_json::json!({
                    "num_hidden_layers": 2,
                    "use_sliding_window": false,
                    "sliding_window": 8,
                    "layer_types": ["full_attention", "sliding_attention"]
                }),
                "layer 1 is \"sliding_attention\" but the config has no window: use_sliding_window is not true or sliding_window is null",
            ),
            (
                serde_json::json!({
                    "num_hidden_layers": 2,
                    "use_sliding_window": true,
                    "sliding_window": null,
                    "layer_types": ["full_attention", "sliding_attention"]
                }),
                "layer 1 is \"sliding_attention\" but the config has no window: use_sliding_window is not true or sliding_window is null",
            ),
            (
                serde_json::json!({
                    "num_hidden_layers": 2,
                    "use_sliding_window": true,
                    "sliding_window": 0
                }),
                "sliding_window 0 is not supported: it must be between 1 and 4294967295",
            ),
            (
                serde_json::json!({"hidden_act": "quick_gelu"}),
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 2000000.0}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
        ];
        for (changes, message) in cases {
            assert_eq!(
                family_spec(&config(with(smollm3_config(), changes.clone()))),
                Err(BuildError::Other(message.into())),
                "{changes}"
            );
        }
    }

    #[test]
    fn supported_model_types_are_sorted_and_accepted() {
        for pair in SUPPORTED_MODEL_TYPES.windows(2) {
            assert!(pair[0] < pair[1], "not sorted: {} >= {}", pair[0], pair[1]);
        }
        for &kind in SUPPORTED_MODEL_TYPES {
            let json = match kind {
                "bloom" => bloom_config(),
                "gpt2" => gpt2_config(),
                "gpt_neo" => gpt_neo_config(),
                "gpt_neox" => gpt_neox_config(),
                "granite" => granite_config(),
                "lfm2" => lfm2_config(),
                "mistral" => mistral_config(),
                "opt" => opt_config(),
                "phi" => phi_config(),
                "qwen2" => qwen2_5_config(),
                "qwen3" => qwen3_config(),
                "smollm3" => smollm3_config(),
                "starcoder2" => starcoder2_config(),
                _ => with(llama_config(), serde_json::json!({"model_type": kind})),
            };
            let result = family_spec(&config(json));
            assert!(
                result.is_ok(),
                "expected {kind:?} to be accepted, got {result:?}"
            );
            assert_eq!(
                result.expect("supported model_type").assumed_model_type,
                None,
                "{kind:?}"
            );
        }
        // Mixed-case LFM2 remains accepted.
        let upper_lfm2 = family_spec(&config(with(
            lfm2_config(),
            serde_json::json!({"model_type": "LFM2"}),
        )));
        assert_eq!(upper_lfm2.expect("LFM2").architecture, Architecture::Lfm2);
    }

    #[test]
    fn unknown_model_types_are_refused_with_supported_list() {
        for rejected in [
            "made_up_type",
            "deepseek_v4",
            "glm_loop",
            "gemma",
            "olmo",
            "LLAMA",
            "Qwen2",
            "",
        ] {
            let err = family_spec(&config(with(
                llama_config(),
                serde_json::json!({"model_type": rejected}),
            )))
            .expect_err("unlisted model_type must fail");
            assert_eq!(
                err,
                BuildError::UnsupportedModelType {
                    model_type: rejected.to_string(),
                }
            );
            let message = err.to_string();
            assert!(
                message.contains(rejected),
                "message missing rejected type {rejected:?}: {message}"
            );
            for &supported in SUPPORTED_MODEL_TYPES {
                assert!(
                    message.contains(supported),
                    "message missing supported type {supported:?}: {message}"
                );
            }
        }
        // Unlisted model_type with conv layers is still refused.
        let conv_unknown = family_spec(&config(with(
            llama_config(),
            serde_json::json!({
                "model_type": "made_up_type",
                "layer_types": ["conv", "full_attention"]
            }),
        )))
        .expect_err("unlisted model_type with conv layers must fail");
        assert_eq!(
            conv_unknown,
            BuildError::UnsupportedModelType {
                model_type: "made_up_type".to_string(),
            }
        );
    }

    #[test]
    fn omitted_model_type_succeeds_with_existing_defaults() {
        let llama_cfg = config(with(
            llama_config(),
            serde_json::json!({"model_type": null}),
        ));
        let llama_family = family_spec(&llama_cfg).expect("omitted model_type assumes llama");
        assert_eq!(llama_family.architecture, Architecture::Llama);
        assert_eq!(llama_family.assumed_model_type, Some("llama"));

        let lfm2_cfg = config(with(lfm2_config(), serde_json::json!({"model_type": null})));
        let lfm2_family =
            family_spec(&lfm2_cfg).expect("omitted model_type with layers assumes lfm2");
        assert_eq!(lfm2_family.architecture, Architecture::Lfm2);
        assert_eq!(lfm2_family.assumed_model_type, Some("lfm2"));
    }

    fn opt_config() -> serde_json::Value {
        serde_json::json!({
            "_remove_final_layer_norm": false,
            "activation_function": "relu",
            "architectures": ["OPTForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 2,
            "do_layer_norm_before": true,
            "dropout": 0.1,
            "enable_bias": true,
            "eos_token_id": 2,
            "ffn_dim": 3072,
            "hidden_size": 768,
            "layer_norm_elementwise_affine": true,
            "layerdrop": 0.0,
            "max_position_embeddings": 2048,
            "model_type": "opt",
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "pad_token_id": 1,
            "tie_word_embeddings": true,
            "vocab_size": 50272,
            "word_embed_proj_dim": 768
        })
    }

    #[test]
    fn opt_spec_reads_keys_and_defaults() {
        let cfg = config(opt_config());
        let spec = family_spec(&cfg).expect("opt spec");
        assert_eq!(spec.architecture, Architecture::Opt);
        assert_eq!(spec.names, OPT_NAMES);
        assert_eq!(spec.act, Act::Relu);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Learned);
        assert_eq!(spec.position_offset(), 2);
        assert!(!spec.gated_mlp);
        assert_eq!(spec.rope, None);
        assert!(!spec.has_window());
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.layer(11), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), Some(2048));
        assert_eq!(spec.check_positions(&cfg, 2048, "--seq-len"), Ok(()));
        assert_eq!(
            spec.check_positions(&cfg, 2049, "--seq-len"),
            Err(BuildError::Other(
                "--seq-len 2049 is longer than the 2048 learned position embeddings of the model (max_position_embeddings)"
                    .to_string()
            ))
        );

        let mut omitted = opt_config();
        let obj = omitted.as_object_mut().expect("object");
        for key in [
            "activation_function",
            "do_layer_norm_before",
            "enable_bias",
            "layer_norm_elementwise_affine",
            "_remove_final_layer_norm",
            "word_embed_proj_dim",
            "layerdrop",
            "max_position_embeddings",
        ] {
            obj.remove(key);
        }
        let omitted_cfg = config(omitted);
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted opt spec");
        assert_eq!(omitted_spec.act, Act::Relu);
        assert_eq!(omitted_spec.position_limit(&omitted_cfg), Some(2048));
        assert_eq!(omitted_spec.position_offset(), 2);
    }

    #[test]
    fn opt_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"do_layer_norm_before": false}),
                "do_layer_norm_before false is not supported: post-LN OPT layers are not computed",
            ),
            (
                serde_json::json!({"_remove_final_layer_norm": true}),
                "_remove_final_layer_norm true is not supported: the model always applies the final LayerNorm",
            ),
            (
                serde_json::json!({"word_embed_proj_dim": 512}),
                "word_embed_proj_dim (512) != hidden_size (768) is not supported: project_in and project_out projections are not computed",
            ),
            (
                serde_json::json!({"layer_norm_elementwise_affine": false}),
                "layer_norm_elementwise_affine false is not supported: LayerNorm always uses weight and bias",
            ),
            (
                serde_json::json!({"layerdrop": 0.1}),
                "layerdrop (0.1) is not supported: only 0.0 is supported",
            ),
            (
                serde_json::json!({"activation_function": "quick_gelu"}),
                "activation_function \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"opt\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(opt_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn opt_options_do_not_reach_other_families() {
        let spec = refused(serde_json::json!({
            "do_layer_norm_before": false,
            "_remove_final_layer_norm": true,
            "word_embed_proj_dim": 16,
            "layer_norm_elementwise_affine": false,
            "layerdrop": 0.5
        }))
        .expect("qwen2 ignores OPT keys");
        assert_eq!(spec.architecture, Architecture::Llama);
    }

    fn gpt_neo_config() -> serde_json::Value {
        serde_json::json!({
            "activation_function": "gelu_new",
            "architectures": ["GPTNeoForCausalLM"],
            "attention_dropout": 0.0,
            "attention_layers": ["global", "local"],
            "attention_types": [[["global", "local"], 1]],
            "bos_token_id": 50256,
            "eos_token_id": 50256,
            "hidden_size": 64,
            "intermediate_size": null,
            "layer_norm_epsilon": 1e-5,
            "max_position_embeddings": 128,
            "model_type": "gpt_neo",
            "num_heads": 4,
            "num_layers": 2,
            "tie_word_embeddings": true,
            "vocab_size": 96,
            "window_size": 4
        })
    }

    #[test]
    fn gpt_neo_spec_reads_keys_defaults_and_scale() {
        let cfg = config(gpt_neo_config());
        let spec = family_spec(&cfg).expect("gpt_neo spec");
        assert_eq!(spec.architecture, Architecture::GptNeo);
        assert_eq!(spec.names, GPT_NEO_NAMES);
        assert_eq!(spec.act, Act::GeluTanh);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Learned);
        assert_eq!(spec.position_offset(), 0);
        assert!(!spec.gated_mlp);
        assert_eq!(spec.rope, None);
        assert_eq!(spec.attention_scale, Some(1.0));
        assert_eq!(spec.embedding_scale, 1.0);
        assert_eq!(spec.residual_scale, 1.0);
        assert_eq!(spec.logits_scale, 1.0);
        assert!(spec.has_window());
        assert_eq!(spec.window(0), None);
        assert_eq!(spec.window(1), Some(4));
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.layer(1), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), Some(128));
        assert_eq!(spec.check_positions(&cfg, 128, "--seq-len"), Ok(()));
        assert_eq!(
            spec.check_positions(&cfg, 129, "--seq-len"),
            Err(BuildError::Other(
                "--seq-len 129 is longer than the 128 learned position embeddings of the model (max_position_embeddings)"
                    .to_string()
            ))
        );

        let mut omitted = gpt_neo_config();
        let obj = omitted.as_object_mut().expect("object");
        obj.insert("num_layers".into(), serde_json::json!(24));
        for key in [
            "activation_function",
            "attention_layers",
            "attention_types",
            "max_position_embeddings",
            "window_size",
        ] {
            obj.remove(key);
        }
        let omitted_cfg = config(omitted);
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted gpt_neo spec");
        assert_eq!(omitted_spec.act, Act::GeluTanh);
        assert_eq!(omitted_spec.position_limit(&omitted_cfg), Some(2048));
        assert_eq!(omitted_spec.attention_scale, Some(1.0));
        for layer in 0..24 {
            let expected = if layer % 2 == 0 { None } else { Some(256) };
            assert_eq!(omitted_spec.window(layer), expected, "layer {layer}");
        }
    }

    #[test]
    fn gpt_neo_attention_types_and_windows() {
        // `attention_types` always wins over a disagreeing `attention_layers`.
        let override_spec = spec_of(with(
            gpt_neo_config(),
            serde_json::json!({
                "attention_types": [[["local", "global"], 1]],
                "attention_layers": ["global", "global"]
            }),
        ));
        assert_eq!(override_spec.window(0), Some(4));
        assert_eq!(override_spec.window(1), None);

        // An all-global config accepts window_size 0 because no layer reads it.
        let global_spec = spec_of(with(
            gpt_neo_config(),
            serde_json::json!({
                "attention_types": [[["global"], 2]],
                "window_size": 0
            }),
        ));
        assert!(!global_spec.has_window());
        assert_eq!(global_spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(global_spec.layer(1), Ok(LayerKind::Attention));
    }

    #[test]
    fn gpt_neo_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"attention_types": [[["global", "local"], 2]]}),
                "attention_layers has 4 entries for num_layers 2 (derived from attention_types)",
            ),
            (
                serde_json::json!({"attention_types": [[["global", "sparse"], 1]]}),
                "attention_layers contains unsupported attention type \"sparse\"; expected \"global\" or \"local\"",
            ),
            (
                serde_json::json!({"attention_types": [[["global"]]]}),
                "attention_types[0] must have 2 elements, got 1",
            ),
            (
                serde_json::json!({"attention_types": "global"}),
                "attention_types must be a list of [types, repeats] entries",
            ),
            (
                serde_json::json!({"attention_types": [[["global"], -1]]}),
                "attention_types[0][1] must be a non-negative integer, got -1",
            ),
            (
                serde_json::json!({"window_size": 0}),
                "window_size 0 is not supported: it must be between 1 and 4294967295",
            ),
            (
                serde_json::json!({"window_size": 4294967296u64}),
                "window_size 4294967296 is not supported: it must be between 1 and 4294967295",
            ),
            (
                serde_json::json!({"activation_function": "quick_gelu"}),
                "activation_function \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"gpt_neo\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(gpt_neo_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn gpt_neo_options_do_not_reach_other_families() {
        let spec = refused(serde_json::json!({
            "window_size": 0,
            "attention_types": "invalid",
            "attention_layers": ["sparse"]
        }))
        .expect("qwen2 ignores GPT-Neo keys");
        assert_eq!(spec.architecture, Architecture::Llama);
    }

    fn gpt_neox_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["GPTNeoXForCausalLM"],
            "attention_bias": true,
            "attention_dropout": 0.0,
            "bos_token_id": 0,
            "eos_token_id": 2,
            "hidden_act": "gelu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "model_type": "gpt_neox",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "rotary_emb_base": 10000.0,
            "rotary_pct": 0.5,
            "tie_word_embeddings": false,
            "use_parallel_residual": true,
            "vocab_size": 96
        })
    }

    #[test]
    fn gpt_neox_spec_reads_keys_defaults_and_rope_precedence() {
        let cfg = config(gpt_neox_config());
        let spec = family_spec(&cfg).expect("gpt_neox spec");
        assert_eq!(spec.architecture, Architecture::GptNeoX);
        assert_eq!(spec.names, GPT_NEOX_NAMES);
        assert_eq!(spec.act, Act::GeluErf);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(!spec.gated_mlp);
        assert!(spec.parallel_residual);
        assert_eq!(spec.partial_rotary_factor, 0.5);
        assert_eq!(spec.rotary_dim(16), 8);
        assert_eq!(spec.rope_theta, 10_000.0);
        assert_eq!(spec.rope, None);
        assert!(!spec.has_window());
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), None);
        assert_eq!(spec.check_positions(&cfg, 1 << 20, "--seq-len"), Ok(()));

        // Omitted optional keys take transformers 5.27.1 defaults.
        let mut omitted = gpt_neox_config();
        let obj = omitted.as_object_mut().expect("object");
        for key in [
            "hidden_act",
            "rotary_pct",
            "rotary_emb_base",
            "use_parallel_residual",
            "attention_bias",
            "max_position_embeddings",
        ] {
            obj.remove(key);
        }
        let omitted_spec = spec_of(omitted);
        assert_eq!(omitted_spec.act, Act::GeluErf);
        assert_eq!(omitted_spec.partial_rotary_factor, 0.25);
        assert_eq!(omitted_spec.rotary_dim(16), 4);
        assert_eq!(omitted_spec.rope_theta, 10_000.0);
        assert!(omitted_spec.parallel_residual);

        // rope_parameters wins over rotary_pct and rotary_emb_base.
        let new_rope = spec_of(with(
            gpt_neox_config(),
            serde_json::json!({
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 50000.0,
                    "partial_rotary_factor": 0.25
                }
            }),
        ));
        assert_eq!(new_rope.rope_theta, 50_000.0);
        assert_eq!(new_rope.partial_rotary_factor, 0.25);
        assert_eq!(new_rope.rotary_dim(16), 4);

        // Sequential residual when use_parallel_residual is false.
        let seq = spec_of(with(
            gpt_neox_config(),
            serde_json::json!({"use_parallel_residual": false}),
        ));
        assert!(!seq.parallel_residual);
    }

    #[test]
    fn gpt_neox_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"rotary_pct": 0.0}),
                "rotary_pct/partial_rotary_factor must be in (0.0, 1.0], got 0",
            ),
            (
                serde_json::json!({"rotary_pct": -0.5}),
                "rotary_pct/partial_rotary_factor must be in (0.0, 1.0], got -0.5",
            ),
            (
                serde_json::json!({"rotary_pct": 1.5}),
                "rotary_pct/partial_rotary_factor must be in (0.0, 1.0], got 1.5",
            ),
            (
                serde_json::json!({"rotary_pct": 0.1}),
                "rotary_pct/partial_rotary_factor (0.1) yields rotary_dim 1 for head_dim 16; rotary_dim must be positive and even",
            ),
            (
                serde_json::json!({"rotary_pct": 0.2}),
                "rotary_pct/partial_rotary_factor (0.2) yields rotary_dim 3 for head_dim 16; rotary_dim must be positive and even",
            ),
            (
                serde_json::json!({"rotary_emb_base": 0.0}),
                "rotary_emb_base/rope_theta must be a positive finite number, got 0",
            ),
            (
                serde_json::json!({"head_dim": 15}),
                "head_dim 15 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"head_dim": 130}),
                "head_dim 130 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"gpt_neox\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
            (
                serde_json::json!({"hidden_act": "quick_gelu"}),
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(gpt_neox_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn gpt_neox_options_do_not_reach_other_families() {
        let spec = refused(serde_json::json!({
            "rotary_pct": 0.0,
            "rotary_emb_base": -1.0,
            "use_parallel_residual": true,
            "attention_bias": true
        }))
        .expect("qwen2 ignores GPT-NeoX keys");
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.partial_rotary_factor, 1.0);
        assert!(!spec.parallel_residual);
    }

    fn bloom_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["BloomForCausalLM"],
            "apply_residual_connection_post_layernorm": false,
            "attention_dropout": 0.0,
            "hidden_dropout": 0.0,
            "layer_norm_epsilon": 1e-5,
            "model_type": "bloom",
            "n_embed": 64,
            "n_head": 4,
            "n_inner": null,
            "n_layer": 2,
            "tie_word_embeddings": true,
            "vocab_size": 250880
        })
    }

    #[test]
    fn bloom_spec_reads_keys_and_defaults() {
        let cfg = config(bloom_config());
        let spec = family_spec(&cfg).expect("bloom spec");
        assert_eq!(spec.architecture, Architecture::Bloom);
        assert_eq!(spec.names, BLOOM_NAMES);
        assert_eq!(spec.act, Act::GeluTanh);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Alibi);
        assert!(!spec.gated_mlp);
        assert!(!spec.parallel_residual);
        assert!(!spec.has_rope(0));
        assert!(!spec.has_window());
        assert_eq!(spec.attention_scale, None);
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), None);
        assert_eq!(spec.check_positions(&cfg, 100_000, "--seq-len"), Ok(()));

        let mut omitted = bloom_config();
        let obj = omitted.as_object_mut().expect("object");
        for key in [
            "apply_residual_connection_post_layernorm",
            "attention_dropout",
            "hidden_dropout",
            "layer_norm_epsilon",
            "n_inner",
            "tie_word_embeddings",
            "vocab_size",
        ] {
            obj.remove(key);
        }
        let omitted_cfg = config(omitted);
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted bloom spec");
        assert_eq!(omitted_cfg.intermediate_size, 256);
        assert_eq!(omitted_cfg.vocab_size, 250_880);
        assert_eq!(omitted_cfg.norm_eps, 1e-5);
        assert_eq!(omitted_cfg.tie_word_embeddings, Some(true));
        assert_eq!(omitted_spec.act, Act::GeluTanh);
        assert_eq!(omitted_spec.positions, Positions::Alibi);
    }

    #[test]
    fn bloom_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"apply_residual_connection_post_layernorm": true}),
                "apply_residual_connection_post_layernorm true is not supported: post-LN BLOOM layers are not computed",
            ),
            (
                serde_json::json!({"n_inner": 128}),
                "n_inner (128) is not supported: BLOOM always uses 4 * hidden_size (256)",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"bloom\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(bloom_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn bloom_options_do_not_reach_other_families() {
        let spec = refused(serde_json::json!({
            "apply_residual_connection_post_layernorm": true
        }))
        .expect("qwen2 ignores BLOOM keys");
        assert_eq!(spec.architecture, Architecture::Llama);
    }

    fn starcoder2_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["Starcoder2ForCausalLM"],
            "attention_dropout": 0.0,
            "embedding_dropout": 0.0,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 32,
            "intermediate_size": 64,
            "max_position_embeddings": 64,
            "mlp_type": "default",
            "model_type": "starcoder2",
            "norm_epsilon": 1e-5,
            "norm_type": "layer_norm",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "residual_dropout": 0.0,
            "rope_theta": 100000.0,
            "sliding_window": 4,
            "tie_word_embeddings": true,
            "use_bias": true,
            "vocab_size": 64
        })
    }

    #[test]
    fn starcoder2_spec_reads_keys_and_defaults() {
        let cfg = config(starcoder2_config());
        let spec = family_spec(&cfg).expect("starcoder2 spec");
        assert_eq!(spec.architecture, Architecture::Starcoder2);
        assert_eq!(spec.names, STARCODER2_NAMES);
        assert_eq!(spec.act, Act::GeluTanh);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(!spec.gated_mlp);
        assert!(!spec.parallel_residual);
        assert_eq!(spec.partial_rotary_factor, 1.0);
        assert_eq!(spec.rotary_dim(8), 8);
        assert!(spec.has_rope(0));
        assert_eq!(spec.rope_theta, 100_000.0);
        assert!(spec.has_window());
        assert_eq!(spec.window(0), Some(4));
        assert_eq!(spec.window(1), Some(4));
        assert_eq!(spec.window(2), None);
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), None);
        assert_eq!(spec.check_positions(&cfg, 1 << 20, "--seq-len"), Ok(()));

        let omitted_cfg = config(serde_json::json!({"model_type": "starcoder2"}));
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted starcoder2 spec");
        assert_eq!(omitted_cfg.num_key_value_heads, Some(2));
        assert_eq!(omitted_cfg.sliding_window, None);
        assert_eq!(omitted_cfg.norm_eps, 1e-5);
        assert_eq!(omitted_cfg.tie_word_embeddings, Some(true));
        assert_eq!(omitted_spec.act, Act::GeluTanh);
        assert_eq!(omitted_spec.rope_theta, 10_000.0);
        assert!(!omitted_spec.has_window());
        assert_eq!(omitted_spec.window(0), None);
    }

    #[test]
    fn starcoder2_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"norm_type": "rms_norm"}),
                "norm_type \"rms_norm\" is not supported: only \"layer_norm\" is supported",
            ),
            (
                serde_json::json!({"mlp_type": "swiglu"}),
                "mlp_type \"swiglu\" is not supported: only \"default\" is supported",
            ),
            (
                serde_json::json!({"sliding_window": 0}),
                "sliding_window 0 is not supported: it must be between 1 and 4294967295",
            ),
            (
                serde_json::json!({"sliding_window": 4_294_967_296u64}),
                "sliding_window 4294967296 is not supported: it must be between 1 and 4294967295",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"starcoder2\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
            (
                serde_json::json!({"hidden_act": "quick_gelu"}),
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention"]}),
                "layer_types has 1 entries for 2 layers",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention", "chunked"]}),
                "layer 1 is \"chunked\"; only full and sliding attention are supported",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention", "conv"]}),
                "layer 1 is \"conv\"; only full and sliding attention are supported",
            ),
            (
                serde_json::json!({"sliding_window": null, "layer_types": ["full_attention", "sliding_attention"]}),
                "layer 1 is \"sliding_attention\" but sliding_window is null",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(starcoder2_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn starcoder2_layer_types_and_options_stay_scoped() {
        let with_types = spec_of(with(
            starcoder2_config(),
            serde_json::json!({"layer_types": ["full_attention", "sliding_attention"]}),
        ));
        assert_eq!(with_types.window(0), Some(4));
        assert_eq!(with_types.window(1), Some(4));
        assert_eq!(with_types.layer(0), Ok(LayerKind::Attention));
        assert_eq!(with_types.layer(1), Ok(LayerKind::Attention));

        let other = refused(serde_json::json!({
            "norm_type": "rms_norm",
            "mlp_type": "swiglu",
            "use_bias": false
        }))
        .expect("qwen2 ignores StarCoder2 keys");
        assert_eq!(other.architecture, Architecture::Llama);
    }

    fn phi_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["PhiForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 50256,
            "embd_pdrop": 0.0,
            "eos_token_id": 50256,
            "hidden_act": "gelu_new",
            "hidden_size": 40,
            "intermediate_size": 64,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 64,
            "model_type": "phi",
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.4,
            "qk_layernorm": false,
            "resid_pdrop": 0.0,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "vocab_size": 64
        })
    }

    #[test]
    fn phi_spec_reads_keys_defaults_and_rope_precedence() {
        let cfg = config(phi_config());
        let spec = family_spec(&cfg).expect("phi spec");
        assert_eq!(spec.architecture, Architecture::Phi);
        assert_eq!(spec.names, PHI_NAMES);
        assert_eq!(spec.act, Act::GeluTanh);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(!spec.gated_mlp);
        assert!(spec.parallel_residual);
        assert_eq!(spec.partial_rotary_factor, 0.4);
        assert_eq!(spec.rotary_dim(20), 8);
        assert!(spec.has_rope(0));
        assert_eq!(spec.rope_theta, 10_000.0);
        assert!(!spec.has_window());
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), None);
        assert_eq!(spec.check_positions(&cfg, 1 << 20, "--seq-len"), Ok(()));

        // Omitted optional keys take transformers 5.27.1 defaults.
        let omitted_cfg = config(serde_json::json!({"model_type": "phi"}));
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted phi spec");
        assert_eq!(omitted_cfg.norm_eps, 1e-5);
        assert_eq!(omitted_cfg.tie_word_embeddings, Some(false));
        assert_eq!(omitted_spec.act, Act::GeluTanh);
        assert_eq!(omitted_spec.partial_rotary_factor, 0.5);
        assert_eq!(omitted_spec.rotary_dim(64), 32);
        assert_eq!(omitted_spec.rope_theta, 10_000.0);
        assert!(omitted_spec.parallel_residual);

        // rope_parameters supplies partial_rotary_factor when top-level is absent
        // and overrides top-level rope_theta.
        let mut from_params = phi_config();
        from_params
            .as_object_mut()
            .expect("object")
            .remove("partial_rotary_factor");
        let new_rope = spec_of(with(
            from_params,
            serde_json::json!({
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 50000.0,
                    "partial_rotary_factor": 0.5
                }
            }),
        ));
        assert_eq!(new_rope.rope_theta, 50_000.0);
        assert_eq!(new_rope.partial_rotary_factor, 0.5);
        assert_eq!(new_rope.rotary_dim(20), 10);
    }

    // config.json of huggingface.co/microsoft at the commits phi-1 d4c0adcb065e84e00ca814e35cba3012ea9841ab,
    // phi-1_5 77aa61eeac94fbf33d492b9f2744c98b42d5b5eb and phi-2 810d367871c1d460086d9f82db8696f2e0a0fcd0.
    #[test]
    fn phi_configs_as_published_load() {
        let phi_1 = r#"{
          "_name_or_path": "microsoft/phi-1",
          "architectures": [
            "PhiForCausalLM"
          ],
          "attention_dropout": 0.0,
          "bos_token_id": null,
          "embd_pdrop": 0.0,
          "eos_token_id": null,
          "hidden_act": "gelu_new",
          "hidden_size": 2048,
          "initializer_range": 0.02,
          "intermediate_size": 8192,
          "layer_norm_eps": 1e-05,
          "max_position_embeddings": 2048,
          "model_type": "phi",
          "num_attention_heads": 32,
          "num_hidden_layers": 24,
          "num_key_value_heads": null,
          "partial_rotary_factor": 0.5,
          "qk_layernorm": false,
          "resid_pdrop": 0.0,
          "rope_scaling": null,
          "rope_theta": 10000.0,
          "tie_word_embeddings": false,
          "torch_dtype": "float32",
          "transformers_version": "4.37.0",
          "use_cache": true,
          "vocab_size": 51200
        }"#;
        let phi_1_5 = r#"{
          "_name_or_path": "microsoft/phi-1_5",
          "architectures": [
            "PhiForCausalLM"
          ],
          "attention_dropout": 0.0,
          "bos_token_id": null,
          "embd_pdrop": 0.0,
          "eos_token_id": null,
          "hidden_act": "gelu_new",
          "hidden_size": 2048,
          "initializer_range": 0.02,
          "intermediate_size": 8192,
          "layer_norm_eps": 1e-05,
          "max_position_embeddings": 2048,
          "model_type": "phi",
          "num_attention_heads": 32,
          "num_hidden_layers": 24,
          "num_key_value_heads": null,
          "partial_rotary_factor": 0.5,
          "qk_layernorm": false,
          "resid_pdrop": 0.0,
          "rope_scaling": null,
          "rope_theta": 10000.0,
          "tie_word_embeddings": false,
          "torch_dtype": "float16",
          "transformers_version": "4.37.0",
          "use_cache": true,
          "vocab_size": 51200
        }"#;
        let phi_2 = r#"{
          "_name_or_path": "microsoft/phi-2",
          "architectures": [
            "PhiForCausalLM"
          ],
          "attention_dropout": 0.0,
          "bos_token_id": 50256,
          "embd_pdrop": 0.0,
          "eos_token_id": 50256,
          "hidden_act": "gelu_new",
          "hidden_size": 2560,
          "initializer_range": 0.02,
          "intermediate_size": 10240,
          "layer_norm_eps": 1e-05,
          "max_position_embeddings": 2048,
          "model_type": "phi",
          "num_attention_heads": 32,
          "num_hidden_layers": 32,
          "num_key_value_heads": 32,
          "partial_rotary_factor": 0.4,
          "qk_layernorm": false,
          "resid_pdrop": 0.1,
          "rope_scaling": null,
          "rope_theta": 10000.0,
          "tie_word_embeddings": false,
          "torch_dtype": "float16",
          "transformers_version": "4.37.0",
          "use_cache": true,
          "vocab_size": 51200
        }"#;

        let cases = [
            ("phi-1", phi_1, 2048usize, 24usize, 32usize),
            ("phi-1_5", phi_1_5, 2048, 24, 32),
            ("phi-2", phi_2, 2560, 32, 32),
        ];
        for (name, file, hidden_size, layers, rotary_dim) in cases {
            let cfg = ferrotensor_loader::ModelLoader::config_from_bytes(
                std::path::Path::new("config.json"),
                file.as_bytes(),
            )
            .expect(name);
            let spec = family_spec(&cfg).expect(name);
            assert_eq!(cfg.hidden_size, hidden_size, "{name}: hidden_size");
            assert_eq!(
                cfg.intermediate_size,
                4 * hidden_size,
                "{name}: intermediate_size"
            );
            assert_eq!(cfg.num_hidden_layers, layers, "{name}: num_hidden_layers");
            assert_eq!(cfg.num_attention_heads, 32, "{name}: num_attention_heads");
            assert_eq!(cfg.vocab_size, 51200, "{name}: vocab_size");
            assert_eq!(cfg.norm_eps, 1e-5, "{name}: norm_eps");
            assert_eq!(
                cfg.tie_word_embeddings,
                Some(false),
                "{name}: tie_word_embeddings"
            );
            assert_eq!(spec.architecture, Architecture::Phi, "{name}: architecture");
            assert_eq!(spec.act, Act::GeluTanh, "{name}: act");
            assert!(spec.parallel_residual, "{name}: parallel_residual");
            assert_eq!(
                spec.rotary_dim(hidden_size / 32),
                rotary_dim,
                "{name}: rotary_dim"
            );
        }
    }

    #[test]
    fn phi_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"qk_layernorm": true}),
                "qk_layernorm true is not supported for phi: per-head LayerNorm is not computed",
            ),
            (
                serde_json::json!({"tie_word_embeddings": true}),
                "tie_word_embeddings true is not supported for phi: lm_head.weight and lm_head.bias must both be present",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 0.0}),
                "partial_rotary_factor must be in (0.0, 1.0], got 0",
            ),
            (
                serde_json::json!({"partial_rotary_factor": -0.5}),
                "partial_rotary_factor must be in (0.0, 1.0], got -0.5",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 1.5}),
                "partial_rotary_factor must be in (0.0, 1.0], got 1.5",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 0.01}),
                "partial_rotary_factor (0.01) yields rotary_dim 0 for head_dim 20; rotary_dim must be positive and even",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 0.25}),
                "partial_rotary_factor (0.25) yields rotary_dim 5 for head_dim 20; rotary_dim must be positive and even",
            ),
            (
                serde_json::json!({"rope_theta": 0.0}),
                "rope_theta must be a positive finite number, got 0",
            ),
            (
                serde_json::json!({"rope_theta": -1.0}),
                "rope_theta must be a positive finite number, got -1",
            ),
            (
                serde_json::json!({"head_dim": 15}),
                "head_dim 15 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"head_dim": 130}),
                "head_dim 130 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"phi\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
            (
                serde_json::json!({"hidden_act": "quick_gelu"}),
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention"]}),
                "layer_types has 1 entries for 2 layers",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention", "sliding_attention"]}),
                "layer 1 is \"sliding_attention\"; only full attention is supported",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(phi_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn phi_options_do_not_reach_other_families() {
        let spec = refused(serde_json::json!({
            "partial_rotary_factor": 0.0,
            "qk_layernorm": true,
            "layer_norm_eps": 1e-6
        }))
        .expect("qwen2 ignores Phi keys");
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.partial_rotary_factor, 1.0);
        assert!(!spec.parallel_residual);
    }

    fn falcon_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["FalconForCausalLM"],
            "activation": "gelu",
            "alibi": false,
            "apply_residual_connection_post_layernorm": false,
            "attention_dropout": 0.0,
            "bias": false,
            "ffn_hidden_size": 128,
            "hidden_dropout": 0.0,
            "hidden_size": 32,
            "layer_norm_epsilon": 1e-5,
            "max_position_embeddings": 64,
            "model_type": "falcon",
            "multi_query": true,
            "new_decoder_architecture": false,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "parallel_attn": true,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "vocab_size": 64
        })
    }

    #[test]
    fn falcon_spec_reads_keys_defaults_and_rope_precedence() {
        let cfg = config(falcon_config());
        let spec = family_spec(&cfg).expect("falcon spec");
        assert_eq!(spec.architecture, Architecture::Falcon);
        assert_eq!(spec.names, FALCON_NAMES);
        assert_eq!(spec.names.ffn_norm, "");
        assert_eq!(spec.act, Act::GeluErf);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(!spec.gated_mlp);
        assert!(spec.parallel_residual);
        assert_eq!(spec.partial_rotary_factor, 1.0);
        assert_eq!(spec.rotary_dim(8), 8);
        assert!(spec.has_rope(0));
        assert_eq!(spec.rope_theta, 10_000.0);
        assert!(!spec.has_window());
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), None);
        assert_eq!(spec.check_positions(&cfg, 1 << 20, "--seq-len"), Ok(()));

        // Omitted optional keys take transformers 5.27.1 defaults.
        let omitted_cfg = config(serde_json::json!({"model_type": "falcon"}));
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted falcon spec");
        assert_eq!(omitted_cfg.vocab_size, 65_024);
        assert_eq!(omitted_cfg.hidden_size, 4_544);
        assert_eq!(omitted_cfg.intermediate_size, 18_176);
        assert_eq!(omitted_cfg.num_hidden_layers, 32);
        assert_eq!(omitted_cfg.num_attention_heads, 71);
        assert_eq!(omitted_cfg.num_key_value_heads, Some(1));
        assert_eq!(omitted_cfg.max_position_embeddings, Some(2_048));
        assert_eq!(omitted_cfg.norm_eps, 1e-5);
        assert_eq!(omitted_cfg.tie_word_embeddings, Some(true));
        assert_eq!(omitted_spec.act, Act::GeluErf);
        assert_eq!(omitted_spec.rope_theta, 10_000.0);
        assert!(omitted_spec.parallel_residual);
        assert_eq!(omitted_spec.partial_rotary_factor, 1.0);
        assert_eq!(omitted_spec.rotary_dim(64), 64);

        // Explicit num_kv_heads and num_key_value_heads are overridden to 1.
        let mqa_cfg = config(with(
            falcon_config(),
            serde_json::json!({"num_kv_heads": 4, "num_key_value_heads": 4}),
        ));
        assert_eq!(mqa_cfg.num_key_value_heads, Some(1));
        assert!(family_spec(&mqa_cfg).is_ok());

        // rope_parameters overrides top-level rope_theta.
        let new_rope = spec_of(with(
            falcon_config(),
            serde_json::json!({
                "rope_parameters": {"rope_type": "default", "rope_theta": 50000.0}
            }),
        ));
        assert_eq!(new_rope.rope_theta, 50_000.0);

        // Explicit non-4x ffn_hidden_size is preserved.
        let custom_ffn = config(with(
            falcon_config(),
            serde_json::json!({"ffn_hidden_size": 48}),
        ));
        assert_eq!(custom_ffn.intermediate_size, 48);
        assert!(family_spec(&custom_ffn).is_ok());

        // num_ln_in_parallel_attn: 1 is accepted.
        let one_ln = config(with(
            falcon_config(),
            serde_json::json!({"num_ln_in_parallel_attn": 1}),
        ));
        assert!(family_spec(&one_ln).is_ok());
    }

    // config.json of huggingface.co/tiiuae at the commits falcon-7b ec89142b67d748a1865ea4451372db8313ada0d8,
    // falcon-40b 05ab2ee8d6b593bdbab17d728de5c028a7a94d83, falcon-rw-1b e4b9872bb803165eb22f0a867d4e6a64d34fce19
    // and falcon-rw-7b 7cc3a731c0e3a7d3ece6500f3a018aa9432156ea.
    #[test]
    fn falcon_configs_as_published_load_or_are_refused() {
        let falcon_7b = r#"{
  "alibi": false,
  "apply_residual_connection_post_layernorm": false,
  "architectures": [
    "FalconForCausalLM"
  ],
  "attention_dropout": 0.0,
  "auto_map": {
    "AutoConfig": "configuration_falcon.FalconConfig",
    "AutoModel": "modeling_falcon.FalconModel",
    "AutoModelForSequenceClassification": "modeling_falcon.FalconForSequenceClassification",
    "AutoModelForTokenClassification": "modeling_falcon.FalconForTokenClassification",
    "AutoModelForQuestionAnswering": "modeling_falcon.FalconForQuestionAnswering",
    "AutoModelForCausalLM": "modeling_falcon.FalconForCausalLM"
  },
  "bias": false,
  "bos_token_id": 11,
  "eos_token_id": 11,
  "hidden_dropout": 0.0,
  "hidden_size": 4544,
  "initializer_range": 0.02,
  "layer_norm_epsilon": 1e-05,
  "model_type": "falcon",
  "multi_query": true,
  "new_decoder_architecture": false,
  "num_attention_heads": 71,
  "num_hidden_layers": 32,
  "parallel_attn": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.27.4",
  "use_cache": true,
  "vocab_size": 65024
}"#;
        let falcon_40b = r#"{
  "alibi": false,
  "apply_residual_connection_post_layernorm": false,
  "architectures": [
    "FalconForCausalLM"
  ],
  "attention_dropout": 0.0,
  "auto_map": {
    "AutoConfig": "configuration_falcon.FalconConfig",
    "AutoModel": "modeling_falcon.FalconModel",
    "AutoModelForSequenceClassification": "modeling_falcon.FalconForSequenceClassification",
    "AutoModelForTokenClassification": "modeling_falcon.FalconForTokenClassification",
    "AutoModelForQuestionAnswering": "modeling_falcon.FalconForQuestionAnswering",
    "AutoModelForCausalLM": "modeling_falcon.FalconForCausalLM"
  },
  "bias": false,
  "bos_token_id": 11,
  "eos_token_id": 11,
  "hidden_dropout": 0.0,
  "hidden_size": 8192,
  "initializer_range": 0.02,
  "layer_norm_epsilon": 1e-05,
  "model_type": "falcon",
  "new_decoder_architecture": true,
  "num_attention_heads": 128,
  "num_hidden_layers": 60,
  "num_kv_heads": 8,
  "parallel_attn": true,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.27.4",
  "use_cache": true,
  "vocab_size": 65024
}"#;
        let falcon_rw_1b = r#"{
  "alibi": true,
  "apply_residual_connection_post_layernorm": false,
  "architectures": [
    "FalconForCausalLM"
  ],
  "attention_dropout": 0.0,
  "auto_map": {
    "AutoConfig": "configuration_falcon.FalconConfig",
    "AutoModel": "modeling_falcon.FalconModel",
    "AutoModelForSequenceClassification": "modeling_falcon.FalconForSequenceClassification",
    "AutoModelForTokenClassification": "modeling_falcon.FalconForTokenClassification",
    "AutoModelForQuestionAnswering": "modeling_falcon.FalconForQuestionAnswering",
    "AutoModelForCausalLM": "modeling_falcon.FalconForCausalLM"
  },
  "bias": true,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "hidden_dropout": 0.0,
  "hidden_size": 2048,
  "initializer_range": 0.02,
  "layer_norm_epsilon": 1e-05,
  "model_type": "falcon",
  "multi_query": false,
  "new_decoder_architecture": false,
  "num_attention_heads": 32,
  "num_hidden_layers": 24,
  "parallel_attn": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.27.4",
  "use_cache": true,
  "vocab_size": 50304
}"#;
        let falcon_rw_7b = r#"{
  "alibi": true,
  "apply_residual_connection_post_layernorm": false,
  "architectures": [
    "FalconForCausalLM"
  ],
  "auto_map": {
    "AutoConfig": "configuration_falcon.FalconConfig",
    "AutoModel": "modeling_falcon.FalconModel",
    "AutoModelForSequenceClassification": "modeling_falcon.FalconForSequenceClassification",
    "AutoModelForTokenClassification": "modeling_falcon.FalconForTokenClassification",
    "AutoModelForQuestionAnswering": "modeling_falcon.FalconForQuestionAnswering",
    "AutoModelForCausalLM": "modeling_falcon.FalconForCausalLM"
  },
  "attention_dropout": 0.0,
  "bias": true,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "hidden_dropout": 0.0,
  "hidden_size": 4096,
  "initializer_range": 0.02,
  "layer_norm_epsilon": 1e-05,
  "model_type": "falcon",
  "multi_query": false,
  "new_decoder_architecture": false,
  "num_attention_heads": 64,
  "num_hidden_layers": 36,
  "parallel_attn": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.27.4",
  "use_cache": true,
  "vocab_size": 65024
}"#;
        let cfg = ferrotensor_loader::ModelLoader::config_from_bytes(
            std::path::Path::new("config.json"),
            falcon_7b.as_bytes(),
        )
        .expect("falcon-7b");
        assert_eq!(cfg.hidden_size, 4544, "falcon-7b: hidden_size");
        assert_eq!(cfg.num_hidden_layers, 32, "falcon-7b: num_hidden_layers");
        assert_eq!(
            cfg.num_attention_heads, 71,
            "falcon-7b: num_attention_heads"
        );
        assert_eq!(
            cfg.intermediate_size,
            4 * 4544,
            "falcon-7b: intermediate_size"
        );
        assert_eq!(cfg.vocab_size, 65024, "falcon-7b: vocab_size");
        assert_eq!(cfg.norm_eps, 1e-5, "falcon-7b: norm_eps");
        let spec = family_spec(&cfg).expect("falcon-7b");
        assert_eq!(
            spec.architecture,
            Architecture::Falcon,
            "falcon-7b: architecture"
        );
        assert_eq!(spec.act, Act::GeluErf, "falcon-7b: act");
        assert!(spec.parallel_residual, "falcon-7b: parallel_residual");

        let refused = [
            ("falcon-40b", falcon_40b, "new_decoder_architecture true"),
            ("falcon-rw-1b", falcon_rw_1b, "multi_query false"),
            ("falcon-rw-7b", falcon_rw_7b, "multi_query false"),
        ];
        for (name, file, option) in refused {
            let cfg = ferrotensor_loader::ModelLoader::config_from_bytes(
                std::path::Path::new("config.json"),
                file.as_bytes(),
            )
            .expect(name);
            let message = family_spec(&cfg).expect_err(name).to_string();
            assert!(message.contains(option), "{name}: {message}");
        }
    }

    #[test]
    fn falcon_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"new_decoder_architecture": true}),
                "new_decoder_architecture true is not supported for falcon: only the falcon-7b form is supported",
            ),
            (
                serde_json::json!({"multi_query": false}),
                "multi_query false is not supported for falcon: only the multi-query falcon-7b form is supported",
            ),
            (
                serde_json::json!({"parallel_attn": false}),
                "parallel_attn false is not supported for falcon: only the parallel-attention falcon-7b form is supported",
            ),
            (
                serde_json::json!({"alibi": true}),
                "alibi true is not supported for falcon: Falcon ALiBi is not computed",
            ),
            (
                serde_json::json!({"bias": true}),
                "bias true is not supported for falcon: only bias-free falcon-7b checkpoints are supported",
            ),
            (
                serde_json::json!({"num_ln_in_parallel_attn": 2}),
                "num_ln_in_parallel_attn (2) is not supported for falcon: only 1 (or omitted/null) is supported",
            ),
            (
                serde_json::json!({"num_ln_in_parallel_attn": 0}),
                "num_ln_in_parallel_attn (0) is not supported for falcon: only 1 (or omitted/null) is supported",
            ),
            (
                serde_json::json!({"apply_residual_connection_post_layernorm": true}),
                "apply_residual_connection_post_layernorm true is not supported for falcon: post-LN Falcon layers are not computed",
            ),
            (
                serde_json::json!({"activation": "quick_gelu"}),
                "activation \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"rope_theta": 0.0}),
                "rope_theta must be a positive finite number, got 0",
            ),
            (
                serde_json::json!({"rope_theta": -1.0}),
                "rope_theta must be a positive finite number, got -1",
            ),
            (
                serde_json::json!({"head_dim": 15}),
                "head_dim 15 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"head_dim": 130}),
                "head_dim 130 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"falcon\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention"]}),
                "layer_types has 1 entries for 2 layers",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention", "sliding_attention"]}),
                "layer 1 is \"sliding_attention\"; only full attention is supported",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(falcon_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }
    }

    #[test]
    fn falcon_options_do_not_reach_other_families() {
        let spec = refused(serde_json::json!({
            "multi_query": false,
            "parallel_attn": false,
            "new_decoder_architecture": true,
            "alibi": true,
            "bias": true,
            "num_ln_in_parallel_attn": 2,
            "apply_residual_connection_post_layernorm": true
        }))
        .expect("qwen2 ignores Falcon keys");
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.partial_rotary_factor, 1.0);
        assert!(!spec.parallel_residual);
    }

    fn stablelm_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["StableLmForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 0,
            "eos_token_id": 0,
            "hidden_act": "silu",
            "hidden_dropout": 0.0,
            "hidden_size": 64,
            "intermediate_size": 128,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "model_type": "stablelm",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "qk_layernorm": false,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "use_parallel_residual": false,
            "use_qkv_bias": true,
            "vocab_size": 96
        })
    }

    #[test]
    fn stablelm_spec_reads_keys_defaults_and_rope_precedence() {
        let cfg = config(stablelm_config());
        let spec = family_spec(&cfg).expect("stablelm spec");
        assert_eq!(spec.architecture, Architecture::StableLm);
        assert_eq!(spec.names, STABLELM_NAMES);
        assert_eq!(spec.act, Act::Silu);
        assert_eq!(spec.norm, NormKind::Layer);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(spec.gated_mlp);
        assert!(!spec.parallel_residual);
        assert_eq!(spec.partial_rotary_factor, 0.25);
        assert_eq!(spec.rotary_dim(16), 4);
        assert!(spec.has_rope(0));
        assert_eq!(spec.rope_theta, 10_000.0);
        assert!(!spec.has_window());
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), None);
        assert_eq!(spec.check_positions(&cfg, 1 << 20, "--seq-len"), Ok(()));

        // Omitted optional keys take transformers 5.27.1 defaults.
        let omitted_cfg = config(serde_json::json!({"model_type": "stablelm"}));
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted stablelm spec");
        assert_eq!(omitted_cfg.vocab_size, 50_304);
        assert_eq!(omitted_cfg.hidden_size, 2_560);
        assert_eq!(omitted_cfg.intermediate_size, 6_912);
        assert_eq!(omitted_cfg.num_hidden_layers, 32);
        assert_eq!(omitted_cfg.num_attention_heads, 32);
        assert_eq!(omitted_cfg.num_key_value_heads, Some(32));
        assert_eq!(omitted_cfg.max_position_embeddings, Some(4_096));
        assert_eq!(omitted_cfg.norm_eps, 1e-5);
        assert_eq!(omitted_cfg.tie_word_embeddings, Some(false));
        assert_eq!(omitted_cfg.use_qkv_bias, None);
        assert_eq!(omitted_cfg.qk_layernorm, None);
        assert_eq!(omitted_cfg.use_parallel_residual, None);
        assert_eq!(omitted_spec.act, Act::Silu);
        assert_eq!(omitted_spec.partial_rotary_factor, 0.25);
        assert_eq!(omitted_spec.rotary_dim(80), 20);
        assert_eq!(omitted_spec.rope_theta, 10_000.0);
        assert!(!omitted_spec.parallel_residual);

        // use_parallel_residual: true sets parallel_residual on the spec.
        let parallel = spec_of(with(
            stablelm_config(),
            serde_json::json!({"use_parallel_residual": true}),
        ));
        assert!(parallel.parallel_residual);

        // rope_parameters supplies partial_rotary_factor when top-level is absent
        // and overrides top-level rope_theta.
        let mut from_params = stablelm_config();
        from_params
            .as_object_mut()
            .expect("object")
            .remove("partial_rotary_factor");
        let new_rope = spec_of(with(
            from_params,
            serde_json::json!({
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 50000.0,
                    "partial_rotary_factor": 0.5
                }
            }),
        ));
        assert_eq!(new_rope.rope_theta, 50_000.0);
        assert_eq!(new_rope.partial_rotary_factor, 0.5);
        assert_eq!(new_rope.rotary_dim(16), 8);
    }

    #[test]
    fn stablelm_sizes_as_published_load_or_are_refused() {
        // The sizes of the published config files. The two small models have neither
        // `qk_layernorm` nor `use_parallel_residual`.
        let cases = [
            (
                "stablelm-2-1_6b",
                serde_json::json!({
                    "model_type": "stablelm",
                    "hidden_size": 2048,
                    "intermediate_size": 5632,
                    "num_hidden_layers": 24,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 32,
                    "vocab_size": 100352,
                    "max_position_embeddings": 4096,
                    "use_qkv_bias": true,
                }),
                16,
            ),
            (
                "stablelm-3b-4e1t",
                serde_json::json!({
                    "model_type": "stablelm",
                    "hidden_size": 2560,
                    "intermediate_size": 6912,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 32,
                    "vocab_size": 50304,
                    "max_position_embeddings": 4096,
                    "use_qkv_bias": false,
                }),
                20,
            ),
        ];

        for (name, settings, rotary_part) in cases {
            let mut value = stablelm_config();
            let obj = value.as_object_mut().expect(name);
            obj.remove("qk_layernorm");
            obj.remove("use_parallel_residual");
            obj.extend(settings.as_object().expect(name).clone());
            let cfg = config(value);
            let spec = family_spec(&cfg).expect(name);
            assert_eq!(spec.architecture, Architecture::StableLm, "{name}");
            assert_eq!(spec.act, Act::Silu, "{name}");
            assert!(!spec.parallel_residual, "{name}");
            let head = cfg.hidden_size / cfg.num_attention_heads;
            assert_eq!(spec.rotary_dim(head), rotary_part, "{name}");
            assert_eq!(
                spec.check_positions(&cfg, 4096, "--seq-len"),
                Ok(()),
                "{name}"
            );
        }

        let mut value = stablelm_config();
        value.as_object_mut().expect("stablelm-2-12b").extend(
            serde_json::json!({
                "model_type": "stablelm",
                "hidden_size": 5120,
                "intermediate_size": 13824,
                "num_hidden_layers": 40,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 100352,
                "max_position_embeddings": 4096,
                "use_qkv_bias": false,
                "qk_layernorm": true,
                "use_parallel_residual": true,
            })
            .as_object()
            .expect("stablelm-2-12b")
            .clone(),
        );
        let cfg = config(value);
        let message = family_spec(&cfg).expect_err("stablelm-2-12b").to_string();
        assert!(
            message.contains("qk_layernorm true"),
            "stablelm-2-12b: {message}"
        );
    }

    #[test]
    fn stablelm_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"qk_layernorm": true}),
                "qk_layernorm true is not supported for stablelm: per-head bias-free LayerNorm (StableLmLayerNormPerHead) is not computed",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 0.0}),
                "partial_rotary_factor must be in (0.0, 1.0], got 0",
            ),
            (
                serde_json::json!({"partial_rotary_factor": -0.5}),
                "partial_rotary_factor must be in (0.0, 1.0], got -0.5",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 1.5}),
                "partial_rotary_factor must be in (0.0, 1.0], got 1.5",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 0.01}),
                "partial_rotary_factor (0.01) yields rotary_dim 0 for head_dim 16; rotary_dim must be positive and even",
            ),
            (
                serde_json::json!({"partial_rotary_factor": 0.2}),
                "partial_rotary_factor (0.2) yields rotary_dim 3 for head_dim 16; rotary_dim must be positive and even",
            ),
            (
                serde_json::json!({"rope_theta": 0.0}),
                "rope_theta must be a positive finite number, got 0",
            ),
            (
                serde_json::json!({"rope_theta": -1.0}),
                "rope_theta must be a positive finite number, got -1",
            ),
            (
                serde_json::json!({"head_dim": 15}),
                "head_dim 15 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"head_dim": 130}),
                "head_dim 130 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"head_dim": 8}),
                "num_attention_heads (4) * head_dim (8) must equal hidden_size (64) for StableLM",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"stablelm\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
            (
                serde_json::json!({"hidden_act": "quick_gelu"}),
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention"]}),
                "layer_types has 1 entries for 2 layers",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention", "sliding_attention"]}),
                "layer 1 is \"sliding_attention\"; only full attention is supported",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(stablelm_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }

        for bad in [f64::NAN, f64::INFINITY] {
            let mut cfg = config(stablelm_config());
            cfg.rope_theta = Some(bad);
            assert_eq!(
                family_spec(&cfg),
                Err(BuildError::Other(format!(
                    "rope_theta must be a positive finite number, got {bad}"
                )))
            );

            let mut cfg = config(stablelm_config());
            cfg.partial_rotary_factor = Some(bad);
            assert_eq!(
                family_spec(&cfg),
                Err(BuildError::Other(format!(
                    "partial_rotary_factor must be in (0.0, 1.0], got {bad}"
                )))
            );
        }
    }

    #[test]
    fn stablelm_options_do_not_reach_other_families() {
        let spec = refused(serde_json::json!({
            "use_qkv_bias": true,
            "qk_layernorm": true,
            "use_parallel_residual": true,
            "layer_norm_eps": 1e-6,
            "partial_rotary_factor": 0.0
        }))
        .expect("qwen2 ignores StableLM keys");
        assert_eq!(spec.architecture, Architecture::Llama);
        assert_eq!(spec.partial_rotary_factor, 1.0);
        assert!(!spec.parallel_residual);
    }

    fn olmo2_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["Olmo2ForCausalLM"],
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": 1,
            "eos_token_id": 50279,
            "hidden_act": "silu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "max_position_embeddings": 128,
            "model_type": "olmo2",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "vocab_size": 96
        })
    }

    #[test]
    fn olmo2_spec_reads_keys_defaults_and_rope_precedence() {
        let cfg = config(olmo2_config());
        let spec = family_spec(&cfg).expect("olmo2 spec");
        assert_eq!(spec.architecture, Architecture::Olmo2);
        assert_eq!(spec.names, OLMO2_NAMES);
        assert_eq!(spec.act, Act::Silu);
        assert_eq!(spec.norm, NormKind::Rms);
        assert_eq!(spec.positions, Positions::Rope);
        assert!(spec.gated_mlp);
        assert!(!spec.parallel_residual);
        assert!(spec.post_norm);
        assert_eq!(spec.partial_rotary_factor, 1.0);
        assert_eq!(spec.rotary_dim(16), 16);
        assert!(spec.has_rope(0));
        assert_eq!(spec.rope_theta, 10_000.0);
        assert!(!spec.has_window());
        assert_eq!(spec.layer(0), Ok(LayerKind::Attention));
        assert_eq!(spec.position_limit(&cfg), None);
        assert_eq!(spec.check_positions(&cfg, 1 << 20, "--seq-len"), Ok(()));

        let omitted_cfg = config(serde_json::json!({"model_type": "olmo2"}));
        let omitted_spec = family_spec(&omitted_cfg).expect("omitted olmo2 spec");
        assert_eq!(omitted_cfg.vocab_size, 50_304);
        assert_eq!(omitted_cfg.hidden_size, 4_096);
        assert_eq!(omitted_cfg.intermediate_size, 11_008);
        assert_eq!(omitted_cfg.num_hidden_layers, 32);
        assert_eq!(omitted_cfg.num_attention_heads, 32);
        assert_eq!(omitted_cfg.num_key_value_heads, None);
        assert_eq!(omitted_cfg.max_position_embeddings, Some(2_048));
        assert_eq!(omitted_cfg.norm_eps, 1e-5);
        assert_eq!(omitted_cfg.tie_word_embeddings, Some(false));
        assert_eq!(omitted_cfg.attention_bias, None);
        assert_eq!(omitted_spec.act, Act::Silu);
        assert_eq!(omitted_spec.rope_theta, 10_000.0);
        assert!(omitted_spec.post_norm);
        assert!(!omitted_spec.parallel_residual);

        let new_rope = spec_of(with(
            olmo2_config(),
            serde_json::json!({
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 500000.0
                }
            }),
        ));
        assert_eq!(new_rope.rope_theta, 500_000.0);
    }

    #[test]
    fn olmo2_sizes_as_published_load_or_are_refused() {
        let cases = [
            ("olmo2-1b", 2048, 8192, 16, 16, 16),
            ("olmo2-7b", 4096, 11008, 32, 32, 32),
            ("olmo2-13b", 5120, 13824, 40, 40, 40),
            ("olmo2-32b", 5120, 27648, 64, 40, 8),
        ];
        for (name, hidden, intermediate, layers, heads, kv_heads) in cases {
            let cfg = config(with(
                olmo2_config(),
                serde_json::json!({
                    "hidden_size": hidden,
                    "intermediate_size": intermediate,
                    "num_hidden_layers": layers,
                    "num_attention_heads": heads,
                    "num_key_value_heads": kv_heads,
                    "vocab_size": 100352,
                    "max_position_embeddings": 4096,
                    "rope_theta": 500000.0
                }),
            ));
            let spec = family_spec(&cfg).expect(name);
            assert_eq!(spec.architecture, Architecture::Olmo2, "{name}");
            assert_eq!(spec.act, Act::Silu, "{name}");
            assert_eq!(spec.norm, NormKind::Rms, "{name}");
            assert_eq!(spec.rope_theta, 500_000.0, "{name}");
            assert_eq!(spec.rotary_dim(hidden / heads), hidden / heads, "{name}");
            assert_eq!(
                spec.check_positions(&cfg, 4096, "--seq-len"),
                Ok(()),
                "{name}"
            );
        }
    }

    #[test]
    fn olmo2_unsupported_options_are_refused_by_name() {
        let cases = [
            (
                serde_json::json!({"rope_theta": 0.0}),
                "rope_theta must be a positive finite number, got 0",
            ),
            (
                serde_json::json!({"rope_theta": -1.0}),
                "rope_theta must be a positive finite number, got -1",
            ),
            (
                serde_json::json!({"head_dim": 15}),
                "head_dim 15 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"head_dim": 130}),
                "head_dim 130 is not supported (RoPE needs an even size, and the attention kernel handles at most 128)",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window is not supported for model_type \"olmo2\": only mistral, phi3, qwen2 and smollm3 apply a window",
            ),
            (
                serde_json::json!({"hidden_act": "quick_gelu"}),
                "hidden_act \"quick_gelu\" is not supported: the MLP computes gelu_new, gelu_pytorch_tanh, gelu_fast, gelu, relu or silu",
            ),
            (
                serde_json::json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0}}),
                "rope_parameters type \"yarn\" is not supported: only \"default\" and \"llama3\" RoPE are",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention"]}),
                "layer_types has 1 entries for 2 layers",
            ),
            (
                serde_json::json!({"layer_types": ["full_attention", "sliding_attention"]}),
                "layer 1 is \"sliding_attention\"; only full attention is supported",
            ),
        ];
        for (changes, message) in cases {
            let result = family_spec(&config(with(olmo2_config(), changes)));
            assert_eq!(result, Err(BuildError::Other(message.into())), "{message}");
        }

        for bad in [f64::NAN, f64::INFINITY] {
            let mut cfg = config(olmo2_config());
            cfg.rope_theta = Some(bad);
            assert_eq!(
                family_spec(&cfg),
                Err(BuildError::Other(format!(
                    "rope_theta must be a positive finite number, got {bad}"
                )))
            );
        }
    }
}
