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

/// Weight-naming family of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    /// Llama / Mistral / SmolLM2 / Qwen2 / Qwen3 naming; every block is attention.
    Llama,
    /// Liquid LFM2 naming; conv and attention blocks per `layer_types`.
    Lfm2,
    /// GPT-2 naming: LayerNorm with a bias, learned position embeddings, no
    /// RoPE, biases on every projection and a plain two-matrix MLP. The
    /// checkpoint stores q, k and v as one `c_attn` tensor; the model
    /// splits it into three projections.
    Gpt2,
    /// BERT, RoBERTa and XLM-RoBERTa naming: an encoder with learned
    /// positions, LayerNorm after each sub-layer and attention over both
    /// directions. It has no language-model head, so the decoder builder
    /// refuses it.
    Bert,
}

impl Architecture {
    /// The tensor names of this family.
    #[must_use]
    pub fn names(self) -> &'static Names {
        match self {
            Self::Llama => &LLAMA_NAMES,
            Self::Lfm2 => &LFM2_NAMES,
            Self::Gpt2 => &GPT2_NAMES,
            Self::Bert => &BERT_NAMES,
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

/// Llama, Mistral, SmolLM2, Qwen2 and Qwen3 names.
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

/// BERT, RoBERTa and XLM-RoBERTa names, relative to the optional `roberta.` or
/// `bert.` prefix. The norm after the attention is `attention.output.LayerNorm`
/// and the norm after the MLP is `output.LayerNorm`; both are post-norms. The
/// empty `mlp` name says the MLP sits directly in the layer, and the empty
/// gate name that it has no gate; the encoder has no head norms and no final
/// norm.
pub(crate) const BERT_NAMES: Names = Names {
    layers: "encoder.layer",
    operator_norm: "attention.output.LayerNorm",
    ffn_norm: "output.LayerNorm",
    attn: "attention",
    attn_proj: ["self.query", "self.key", "self.value", "output.dense"],
    head_norms: ["", ""],
    mlp: "",
    mlp_proj: ["", "intermediate.dense", "output.dense"],
    final_norms: &[],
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
    /// The `layer_types` of the config, one per layer, or empty.
    layer_types: Vec<String>,
    /// The attention window of each layer, in tokens; empty when no layer has
    /// one. A layer past the end of the list has none.
    windows: Vec<Option<u32>>,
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
            Architecture::Llama | Architecture::Gpt2 | Architecture::Bert => {
                match layer_type.filter(|t| *t != "full_attention") {
                    None => Ok(LayerKind::Attention),
                    // Only a family that reads the window gets here with a window
                    // set; `family_spec` has checked the type against it.
                    Some("sliding_attention") if self.window(index).is_some() => {
                        Ok(LayerKind::Attention)
                    }
                    Some(t) => Err(BuildError(format!(
                        "layer {index} is {t:?}; only full attention is supported"
                    ))),
                }
            }
            Architecture::Lfm2 => match layer_type.unwrap_or("full_attention") {
                "conv" => Ok(LayerKind::Conv),
                "full_attention" | "attention" => Ok(LayerKind::Attention),
                other => Err(BuildError(format!(
                    "unknown layer type {other:?} at layer {index}"
                ))),
            },
        }
    }

    /// Whether this is an encoder (BERT, RoBERTa, XLM-RoBERTa).
    pub fn is_encoder(&self) -> bool {
        self.architecture == Architecture::Bert
    }

    /// Refuses an encoder for a command that needs a decoder: it has no
    /// language-model head and its attention looks both ways.
    ///
    /// # Errors
    /// A [`BuildError`] naming the `model_type` of `config` when this spec is
    /// an encoder.
    pub fn refuse_encoder(&self, config: &Lfm2Config) -> Result<(), BuildError> {
        if !self.is_encoder() {
            return Ok(());
        }
        Err(BuildError(format!(
            "model_type {} is an encoder: use ferrotensor embed",
            config.model_type.as_deref().unwrap_or("(none)")
        )))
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

    /// How many positions the model can run when it has a learned position
    /// table (GPT-2: `n_positions`); `None` for a family that rotates q and k
    /// with RoPE, which has no hard limit.
    pub fn position_limit(&self, config: &Lfm2Config) -> Option<usize> {
        (self.positions == Positions::Learned)
            .then_some(config.max_position_embeddings)
            .flatten()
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
            Some(limit) if tokens > limit => Err(BuildError(format!(
                "{what} {tokens} is longer than the {limit} learned position embeddings of the model (n_positions)"
            ))),
            _ => Ok(()),
        }
    }
}

/// The window of each layer, as `transformers` 5.20.2 decides it, for the
/// families that apply one: Mistral, Phi-3 and Qwen2. Other families get an
/// empty list, and `family_spec` refuses their `use_sliding_window: true`.
///
/// Mistral and Phi-3 window every layer whenever `sliding_window` is set; they
/// have no `use_sliding_window` and ignore `layer_types`. Qwen2 has the window
/// only when `use_sliding_window` is true, and then on the layers its
/// `layer_types` call `sliding_attention`; without `layer_types` these are the
/// layers from `max_window_layers` on.
fn layer_windows(config: &Lfm2Config) -> Result<Vec<Option<u32>>, BuildError> {
    let (window, sliding) = match config.model_type.as_deref() {
        Some("mistral" | "phi3") => (config.sliding_window, vec![true; config.num_hidden_layers]),
        Some("qwen2") => qwen2_sliding_layers(config)?,
        _ => return Ok(Vec::new()),
    };
    let Some(window) = window else {
        return Ok(Vec::new());
    };
    let window = match u32::try_from(window) {
        Ok(window) if window > 0 => window,
        _ => {
            return Err(BuildError(format!(
                "sliding_window {window} is not supported: it must be between 1 and {}",
                u32::MAX
            )))
        }
    };
    Ok(sliding.into_iter().map(|s| s.then_some(window)).collect())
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
    if config.layer_types.len() != layers {
        return Err(BuildError(format!(
            "layer_types has {} entries for {layers} layers",
            config.layer_types.len()
        )));
    }
    let mut sliding = Vec::with_capacity(layers);
    for (index, layer_type) in config.layer_types.iter().enumerate() {
        sliding.push(match layer_type.as_str() {
            "full_attention" => false,
            "sliding_attention" if window.is_some() => true,
            "sliding_attention" => {
                return Err(BuildError(format!(
                    "layer {index} is \"sliding_attention\" but the config has no window: \
                     use_sliding_window is not true or sliding_window is null"
                )))
            }
            other => {
                return Err(BuildError(format!(
                    "layer {index} is {other:?}; only full and sliding attention are supported"
                )))
            }
        });
    }
    Ok((window, sliding))
}

/// `max_window_layers` of a Qwen2 config that does not set it.
const QWEN2_MAX_WINDOW_LAYERS: usize = 28;

/// Whether the `model_type` of `config` is `bert`, `roberta` or
/// `xlm-roberta`, which [`family_spec`] reads as an encoder. A command that
/// only has to turn an encoder away can ask this without [`family_spec`]
/// refusing other config options of a decoder.
pub fn is_encoder_type(config: &Lfm2Config) -> bool {
    matches!(
        config.model_type.as_deref(),
        Some("bert" | "roberta" | "xlm-roberta")
    )
}

/// Rows in the token-type table of an encoder: `type_vocab_size`, or 2 when
/// the config leaves it out, as `transformers` does.
pub fn encoder_type_vocab_size(config: &Lfm2Config) -> usize {
    config.type_vocab_size.unwrap_or(2)
}

/// The id that pads a batch of an encoder and sets its RoBERTa position ids:
/// `pad_token_id`, or when the config leaves it out the default of
/// `transformers`, 0 for `bert` and 1 for `roberta` and `xlm-roberta`.
pub fn encoder_pad_token_id(config: &Lfm2Config) -> u32 {
    let default = if config.model_type.as_deref() == Some("bert") {
        0
    } else {
        1
    };
    config.pad_token_id.unwrap_or(default)
}

/// Reads the family of `config` and refuses what the forward pass does not
/// compute: an unknown MLP activation (any family supports `silu`/`swish`,
/// `gelu_new`/`gelu_pytorch_tanh`/`gelu_fast`, `gelu` and `relu`), a RoPE
/// scheme other than `default` and `llama3`, a window for a family other than
/// Mistral, Phi-3 and Qwen2, and the GPT-2 options
/// `scale_attn_by_inverse_layer_idx`, `reorder_and_upcast_attn` and
/// `scale_attn_weights: false`.
///
/// `model_type: bert`, `roberta` or `xlm-roberta` means a BERT-style encoder
/// (see [`refuse_encoder_options`] for what it refuses). `model_type: gpt2`
/// means GPT-2. `model_type: lfm2`, a `conv` entry in
/// `layer_types`, or `layer_types` without a `model_type` mean LFM2;
/// everything else is Llama-style.
/// `layer_types` alone does not mean LFM2: recent `transformers` versions
/// also write it (`full_attention` / `sliding_attention`) into Qwen3 and
/// other configs.
///
/// # Errors
/// A [`BuildError`] naming the config field and its value.
pub fn family_spec(config: &Lfm2Config) -> Result<FamilySpec, BuildError> {
    let model_type = config.model_type.as_deref();
    let bert = is_encoder_type(config);
    let gpt2 = !bert && model_type == Some("gpt2");
    let lfm2 = !bert
        && !gpt2
        && (model_type.is_some_and(|t| t.eq_ignore_ascii_case("lfm2"))
            || config.layer_types.iter().any(|t| t == "conv")
            || (model_type.is_none() && !config.layer_types.is_empty()));
    let (architecture, names) = if bert {
        (Architecture::Bert, BERT_NAMES)
    } else if gpt2 {
        (Architecture::Gpt2, GPT2_NAMES)
    } else if lfm2 {
        (Architecture::Lfm2, LFM2_NAMES)
    } else {
        (Architecture::Llama, LLAMA_NAMES)
    };

    let act = if bert {
        parse_act(config.hidden_act.as_deref(), Act::GeluErf, "hidden_act")?
    } else if gpt2 {
        parse_act(
            config.hidden_act.as_deref(),
            Act::GeluTanh,
            "activation_function",
        )?
    } else {
        parse_act(config.hidden_act.as_deref(), Act::Silu, "hidden_act")?
    };
    if gpt2 {
        refuse_gpt2_attention_options(config)?;
    }
    if bert {
        refuse_encoder_options(config)?;
    }

    let rope = rope_scaling(config).map_err(BuildError)?;
    // An encoder has no RoPE, so a scaling would be silently ignored.
    if bert && rope.is_some() {
        return Err(BuildError(
            "rope_scaling is not supported for an encoder: it has no RoPE".into(),
        ));
    }
    let rope_theta = config
        .rope_theta
        .or_else(|| config.rope_parameters.as_ref()?.rope_theta)
        .unwrap_or(10000.0);

    // Mistral, Phi-3 and Qwen2 get their windows here. Another family that
    // asks for one is refused, since it would otherwise attend to the whole
    // sequence.
    let windows = if lfm2 || bert {
        Vec::new()
    } else {
        layer_windows(config)?
    };
    let reads_window = matches!(model_type, Some("mistral" | "phi3" | "qwen2"));
    if config.use_sliding_window == Some(true) && !reads_window {
        let family = model_type.map_or_else(|| "(none)".to_owned(), |t| format!("{t:?}"));
        return Err(BuildError(format!(
            "use_sliding_window is not supported for model_type {family}: \
             only mistral, phi3 and qwen2 apply a window"
        )));
    }

    Ok(FamilySpec {
        architecture,
        names,
        act,
        norm: if gpt2 || bert {
            NormKind::Layer
        } else {
            NormKind::Rms
        },
        positions: if gpt2 || bert {
            Positions::Learned
        } else {
            Positions::Rope
        },
        gated_mlp: !gpt2 && !bert,
        rope,
        rope_theta,
        layer_types: if bert {
            Vec::new()
        } else {
            config.layer_types.clone()
        },
        windows,
    })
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
        Some(other) => Err(BuildError(format!(
            "{field} {other:?} is not supported: the MLP computes gelu_new, \
             gelu_pytorch_tanh, gelu_fast, gelu, relu or silu"
        ))),
    }
}

/// Refuses the GPT-2 attention options that change the scores in a way the
/// attention kernels do not compute: they would run, and give wrong logits.
fn refuse_gpt2_attention_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if config.scale_attn_by_inverse_layer_idx == Some(true) {
        return Err(BuildError(
            "scale_attn_by_inverse_layer_idx is not supported: \
             the attention scores would also be divided by the layer index plus one"
                .into(),
        ));
    }
    if config.reorder_and_upcast_attn == Some(true) {
        return Err(BuildError(
            "reorder_and_upcast_attn is not supported: \
             attention computes its scores the usual way, not upcast to f32 and reordered"
                .into(),
        ));
    }
    if config.scale_attn_weights == Some(false) {
        return Err(BuildError(
            "scale_attn_weights false is not supported: \
             attention divides its scores by the square root of the head size"
                .into(),
        ));
    }
    Ok(())
}

/// Refuses the encoder options whose computation the kernels lack, and a
/// config value an encoder cannot run with.
fn refuse_encoder_options(config: &Lfm2Config) -> Result<(), BuildError> {
    if let Some(kind) = config
        .position_embedding_type
        .as_deref()
        .filter(|kind| *kind != "absolute")
    {
        return Err(BuildError(format!(
            "position_embedding_type {kind:?} is not supported: only absolute \
             position embeddings are computed, not a learned distance term"
        )));
    }
    if config.is_decoder == Some(true) {
        return Err(BuildError(
            "is_decoder true is not supported: a decoder BERT is causal and has a \
             language-model head"
                .into(),
        ));
    }
    if config.add_cross_attention == Some(true) {
        return Err(BuildError(
            "add_cross_attention true is not supported: it needs a second input sequence".into(),
        ));
    }
    if encoder_type_vocab_size(config) == 0 {
        return Err(BuildError(
            "type_vocab_size must be 1 or more: with no token-type row there is nothing to add"
                .into(),
        ));
    }
    let heads = config.num_attention_heads;
    if config.hidden_size.checked_rem(heads) != Some(0) {
        return Err(BuildError(format!(
            "num_attention_heads {heads} does not divide hidden_size {}",
            config.hidden_size
        )));
    }
    let head_size = config.hidden_size.checked_div(heads).unwrap_or(0);
    if head_size.checked_rem(2) != Some(0) || head_size > 128 {
        return Err(BuildError(format!(
            "num_attention_heads {heads} gives a head size of {head_size}: \
             the attention kernel takes an even head size of at most 128"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn config(json: serde_json::Value) -> Lfm2Config {
        serde_json::from_value(json).expect("config")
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
            Err(BuildError(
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
            Err(BuildError("unknown layer type \"mamba\" at layer 1".into()))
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
                Err(BuildError(message.into())),
                "{changes}"
            );
        }
    }

    #[test]
    fn a_window_is_refused_for_the_families_that_do_not_read_one() {
        let message = |json: serde_json::Value| family_spec(&config(json)).expect_err("refused").0;
        assert_eq!(
            message(with(
                llama_config(),
                serde_json::json!({"use_sliding_window": true, "sliding_window": 128})
            )),
            "use_sliding_window is not supported for model_type \"llama\": \
             only mistral, phi3 and qwen2 apply a window"
        );
        assert_eq!(
            message(with(
                qwen3_config(),
                serde_json::json!({"use_sliding_window": true})
            )),
            "use_sliding_window is not supported for model_type \"qwen3\": \
             only mistral, phi3 and qwen2 apply a window"
        );
        assert_eq!(
            message(with(
                llama_config(),
                serde_json::json!({"model_type": null, "use_sliding_window": true})
            )),
            "use_sliding_window is not supported for model_type (none): \
             only mistral, phi3 and qwen2 apply a window"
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
            Err(BuildError(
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
            Err(BuildError(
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
            Err(BuildError(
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
            Err(BuildError(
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
            assert_eq!(result, Err(BuildError(message.into())), "{message}");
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

    /// The `config.json` of the small XLM-RoBERTa test model.
    fn xlmr_tiny_config() -> serde_json::Value {
        serde_json::json!({
            "add_cross_attention": false,
            "architectures": ["XLMRobertaModel"],
            "attention_probs_dropout_prob": 0.0,
            "bos_token_id": 0,
            "classifier_dropout": null,
            "dtype": "float32",
            "eos_token_id": 2,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.0,
            "hidden_size": 32,
            "initializer_range": 0.02,
            "intermediate_size": 64,
            "is_decoder": false,
            "layer_norm_eps": 1e-05,
            "max_position_embeddings": 66,
            "model_type": "xlm-roberta",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "pad_token_id": 1,
            "tie_word_embeddings": true,
            "transformers_version": "5.20.2",
            "type_vocab_size": 1,
            "use_cache": true,
            "vocab_size": 120
        })
    }

    /// The `config.json` of BAAI/bge-m3.
    fn bge_m3_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["XLMRobertaModel"],
            "attention_probs_dropout_prob": 0.1,
            "bos_token_id": 0,
            "classifier_dropout": null,
            "eos_token_id": 2,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1,
            "hidden_size": 1024,
            "initializer_range": 0.02,
            "intermediate_size": 4096,
            "layer_norm_eps": 1e-05,
            "max_position_embeddings": 8194,
            "model_type": "xlm-roberta",
            "num_attention_heads": 16,
            "num_hidden_layers": 24,
            "output_past": true,
            "pad_token_id": 1,
            "position_embedding_type": "absolute",
            "torch_dtype": "float32",
            "transformers_version": "4.33.0",
            "type_vocab_size": 1,
            "use_cache": true,
            "vocab_size": 250002
        })
    }

    /// The `config.json` of bert-base-uncased.
    fn bert_base_config() -> serde_json::Value {
        serde_json::json!({
            "architectures": ["BertForMaskedLM"],
            "attention_probs_dropout_prob": 0.1,
            "classifier_dropout": null,
            "gradient_checkpointing": false,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1,
            "hidden_size": 768,
            "initializer_range": 0.02,
            "intermediate_size": 3072,
            "layer_norm_eps": 1e-12,
            "max_position_embeddings": 512,
            "model_type": "bert",
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "pad_token_id": 0,
            "position_embedding_type": "absolute",
            "transformers_version": "4.6.0.dev0",
            "type_vocab_size": 2,
            "use_cache": true,
            "vocab_size": 30522
        })
    }

    fn encoder_refusal(changes: serde_json::Value) -> String {
        family_spec(&config(with(xlmr_tiny_config(), changes)))
            .expect_err("refused")
            .0
    }

    #[test]
    fn bert_roberta_and_xlm_roberta_are_one_encoder_family() {
        for (json, model_type) in [
            (bert_base_config(), "bert"),
            (xlmr_tiny_config(), "xlm-roberta"),
            (bge_m3_config(), "xlm-roberta"),
            (
                with(
                    xlmr_tiny_config(),
                    serde_json::json!({"model_type": "roberta"}),
                ),
                "roberta",
            ),
        ] {
            let config = config(json);
            assert_eq!(config.model_type.as_deref(), Some(model_type));
            let spec = family_spec(&config).expect(model_type);
            assert_eq!(spec.architecture, Architecture::Bert, "{model_type}");
            assert_eq!(spec.names, BERT_NAMES, "{model_type}");
            assert_eq!(spec.act, Act::GeluErf, "{model_type}");
            assert_eq!(spec.norm, NormKind::Layer, "{model_type}");
            assert_eq!(spec.positions, Positions::Learned, "{model_type}");
            assert!(!spec.gated_mlp, "{model_type}");
            assert_eq!(spec.rope, None, "{model_type}");
            assert!(!spec.has_window(), "{model_type}");
            assert!(spec.is_encoder(), "{model_type}");
            assert_eq!(spec.layer(0), Ok(LayerKind::Attention), "{model_type}");
            assert_eq!(
                spec.position_limit(&config),
                config.max_position_embeddings,
                "{model_type}"
            );
        }
    }

    #[test]
    fn the_encoder_names_are_those_of_the_hugging_face_tensors() {
        let names = Architecture::Bert.names();
        assert_eq!(names.layers, "encoder.layer");
        assert_eq!(names.operator_norm, "attention.output.LayerNorm");
        assert_eq!(names.ffn_norm, "output.LayerNorm");
        assert_eq!(names.attn, "attention");
        assert_eq!(
            names.attn_proj,
            ["self.query", "self.key", "self.value", "output.dense"]
        );
        assert_eq!(names.mlp, "");
        assert_eq!(names.mlp_proj, ["", "intermediate.dense", "output.dense"]);
        assert!(names.final_norms.is_empty());
    }

    #[test]
    fn the_encoder_keeps_the_default_gelu_and_takes_the_other_activations() {
        let mut json = xlmr_tiny_config();
        json.as_object_mut().expect("object").remove("hidden_act");
        assert_eq!(spec_of(json).act, Act::GeluErf);
        let spec = spec_of(with(
            xlmr_tiny_config(),
            serde_json::json!({"hidden_act": "gelu_new"}),
        ));
        assert_eq!(spec.act, Act::GeluTanh);
        let e = encoder_refusal(serde_json::json!({"hidden_act": "mish"}));
        assert!(e.contains("hidden_act") && e.contains("mish"), "{e}");
    }

    #[test]
    fn each_refused_encoder_key_gives_a_build_error_that_names_it() {
        for (changes, key) in [
            (
                serde_json::json!({"position_embedding_type": "relative_key"}),
                "position_embedding_type",
            ),
            (
                serde_json::json!({"position_embedding_type": "relative_key_query"}),
                "position_embedding_type",
            ),
            (serde_json::json!({"is_decoder": true}), "is_decoder"),
            (
                serde_json::json!({"add_cross_attention": true}),
                "add_cross_attention",
            ),
            (serde_json::json!({"type_vocab_size": 0}), "type_vocab_size"),
            (
                serde_json::json!({"rope_scaling": {"rope_type": "llama3", "factor": 8.0,
                    "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192}}),
                "rope_scaling",
            ),
            (
                serde_json::json!({"use_sliding_window": true}),
                "use_sliding_window",
            ),
            // 32 / 3 does not divide, 32 / 32 is a head size of 1 (odd), and
            // a head size of 130 is past the kernel's 128.
            (
                serde_json::json!({"num_attention_heads": 3}),
                "num_attention_heads",
            ),
            (
                serde_json::json!({"num_attention_heads": 32}),
                "num_attention_heads",
            ),
            (
                serde_json::json!({"hidden_size": 260, "num_attention_heads": 2}),
                "num_attention_heads",
            ),
        ] {
            let e = encoder_refusal(changes.clone());
            assert!(e.contains(key), "{changes}: {e}");
        }
        // An absolute position type, a head size of 128 and a missing
        // is_decoder are fine.
        assert!(family_spec(&config(with(
            xlmr_tiny_config(),
            serde_json::json!({"position_embedding_type": "absolute"})
        )))
        .is_ok());
        assert!(family_spec(&config(with(
            xlmr_tiny_config(),
            serde_json::json!({"hidden_size": 256, "num_attention_heads": 2})
        )))
        .is_ok());
    }

    /// `config` without the given keys.
    fn without(mut json: serde_json::Value, keys: &[&str]) -> serde_json::Value {
        if let Some(object) = json.as_object_mut() {
            for key in keys {
                object.remove(*key);
            }
        }
        json
    }

    #[test]
    fn a_missing_type_vocab_size_and_pad_token_id_take_the_transformers_defaults() {
        for (json, pad) in [
            (bert_base_config(), 0),
            (xlmr_tiny_config(), 1),
            (
                with(
                    xlmr_tiny_config(),
                    serde_json::json!({"model_type": "roberta"}),
                ),
                1,
            ),
        ] {
            let kind = config(json.clone()).model_type;
            let bare = config(without(json.clone(), &["type_vocab_size", "pad_token_id"]));
            // The spec is built, where it used to be refused.
            assert!(family_spec(&bare).expect("spec").is_encoder(), "{kind:?}");
            assert_eq!(encoder_type_vocab_size(&bare), 2, "{kind:?}");
            assert_eq!(encoder_pad_token_id(&bare), pad, "{kind:?}");
            // A value that is given wins over the default.
            let given = config(with(
                json,
                serde_json::json!({"type_vocab_size": 5, "pad_token_id": 7}),
            ));
            assert_eq!(encoder_type_vocab_size(&given), 5, "{kind:?}");
            assert_eq!(encoder_pad_token_id(&given), 7, "{kind:?}");
        }
    }

    #[test]
    fn a_type_vocab_size_of_zero_is_still_refused_with_the_other_key_missing() {
        let e = family_spec(&config(with(
            without(xlmr_tiny_config(), &["pad_token_id"]),
            serde_json::json!({"type_vocab_size": 0}),
        )))
        .expect_err("refused")
        .0;
        assert!(e.contains("type_vocab_size"), "{e}");
    }

    #[test]
    fn a_decoder_command_refuses_an_encoder_and_takes_every_other_family() {
        let encoder_config = config(xlmr_tiny_config());
        let encoder = family_spec(&encoder_config).expect("spec");
        assert_eq!(
            encoder.refuse_encoder(&encoder_config),
            Err(BuildError(
                "model_type xlm-roberta is an encoder: use ferrotensor embed".into()
            ))
        );
        for json in [
            llama_config(),
            qwen2_5_config(),
            qwen3_config(),
            mistral_config(),
            lfm2_config(),
            gpt2_config(),
        ] {
            let config = config(json);
            let spec = family_spec(&config).expect("spec");
            assert!(!spec.is_encoder());
            assert_eq!(spec.refuse_encoder(&config), Ok(()));
        }
    }

    #[test]
    fn the_encoder_arm_does_not_change_the_other_families() {
        // An encoder's keys on a Llama or GPT-2 config are ignored, and
        // `gpt2` with BERT-style keys stays GPT-2.
        let llama = spec_of(with(
            llama_config(),
            serde_json::json!({"is_decoder": true, "type_vocab_size": 0}),
        ));
        assert_eq!(llama.architecture, Architecture::Llama);
        let gpt2 = spec_of(with(gpt2_config(), serde_json::json!({"pad_token_id": 1})));
        assert_eq!(gpt2.architecture, Architecture::Gpt2);
    }
}
