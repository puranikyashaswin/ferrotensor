//! The configuration of the text models of Qwen3.5, with and without experts, and of Qwen3
//! with experts, which has the same parts but the recurrent ones.
//!
//! The released `config.json` of Qwen3.5 nests the text model under `text_config`, beside
//! the vision encoder's; a checkpoint of the text model alone has the same fields at the
//! top. The fields every decoder has read as an [`Lfm2Config`];
//! [`Qwen35TextConfig`] holds the others.

use crate::{Lfm2Config, LoaderError};
use serde::Deserialize;
use std::path::Path;

/// The `model_type` of the configs that [`load_qwen35_config`] reads: the released ones, and
/// those of the text models alone.
pub const QWEN35_MODEL_TYPES: [&str; 5] = [
    "qwen3_5",
    "qwen3_5_text",
    "qwen3_5_moe",
    "qwen3_5_moe_text",
    QWEN3_MOE,
];

const QWEN3_MOE: &str = "qwen3_moe";

/// What these text models have beyond the usual fields of a decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35TextConfig {
    /// Whether each layer is a Gated DeltaNet and not attention.
    pub recurrent: Vec<bool>,
    /// The sizes of the Gated DeltaNet layers, for a model that has some.
    pub delta: Option<DeltaNetConfig>,
    /// Whether the model is of the kind of Qwen3.5: its query projection also gives a gate
    /// for the output of the attention, and the weights of its norms are stored less 1.
    /// Qwen3 has neither.
    pub gated: bool,
    /// The experts in place of every feed-forward, for a model that has them.
    pub experts: Option<ExpertsConfig>,
    /// Values at the start of a query or key head that RoPE turns.
    pub rotary_dim: usize,
    /// The RoPE base frequency.
    pub rope_theta: f64,
}

/// The sizes of a Gated DeltaNet layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct DeltaNetConfig {
    /// Taps of its causal convolution.
    #[serde(rename = "linear_conv_kernel_dim")]
    pub taps: usize,
    /// Values of a query or key head.
    #[serde(rename = "linear_key_head_dim")]
    pub key_dim: usize,
    /// Values of a value head.
    #[serde(rename = "linear_value_head_dim")]
    pub value_dim: usize,
    /// Query heads, and key heads.
    #[serde(rename = "linear_num_key_heads")]
    pub key_heads: usize,
    /// Value heads, a multiple of the key heads.
    #[serde(rename = "linear_num_value_heads")]
    pub value_heads: usize,
}

/// The experts of a layer, of which every token takes a few.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertsConfig {
    /// How many there are.
    pub count: usize,
    /// How many a token takes.
    pub top_k: usize,
    /// The inner width of each.
    pub inter: usize,
    /// Whether one more of the same width serves every token.
    pub shared: bool,
}

#[derive(Deserialize)]
struct Released {
    model_type: Option<String>,
    text_config: Option<serde_json::Value>,
    tie_word_embeddings: Option<bool>,
    quantization_config: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Fields {
    #[serde(default)]
    layer_types: Vec<String>,
    hidden_act: Option<String>,
    attn_output_gate: Option<bool>,
    attention_bias: Option<bool>,
    output_gate_type: Option<String>,
    use_sliding_window: Option<bool>,
    rope_parameters: Option<Rope>,
    rope_scaling: Option<serde_json::Value>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    num_experts: Option<usize>,
    num_local_experts: Option<usize>,
    num_experts_per_tok: Option<usize>,
    moe_intermediate_size: Option<usize>,
    shared_expert_intermediate_size: Option<usize>,
    norm_topk_prob: Option<bool>,
    decoder_sparse_step: Option<usize>,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
}

#[derive(Default, Deserialize)]
struct Rope {
    rope_type: Option<String>,
    /// The older name of the same.
    #[serde(rename = "type")]
    kind: Option<String>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
}

impl Fields {
    /// The layers that are recurrent, of `layers`. Qwen3 does not name the kinds.
    fn recurrent(&self, layers: usize, named: bool) -> Result<Vec<bool>, String> {
        if self.layer_types.is_empty() && !named {
            return Ok(vec![false; layers]);
        }
        if self.layer_types.len() != layers {
            return Err(format!(
                "layer_types has {} entries for {layers} layers",
                self.layer_types.len()
            ));
        }
        let kind = |(i, kind): (usize, &String)| match kind.as_str() {
            "linear_attention" => Ok(true),
            "full_attention" => Ok(false),
            other => Err(format!("layer {i} has layer type {other:?}")),
        };
        self.layer_types.iter().enumerate().map(kind).collect()
    }

    /// The experts, whose weights the model divides by their sum when `normalised`.
    fn experts(&self, normalised: bool) -> Result<Option<ExpertsConfig>, String> {
        if let (Some(a), Some(b)) = (self.num_experts, self.num_local_experts) {
            if a != b {
                return Err(format!(
                    "num_experts ({a}) and num_local_experts ({b}) disagree"
                ));
            }
        }
        let Some(count) = self
            .num_experts
            .or(self.num_local_experts)
            .filter(|n| *n > 0)
        else {
            return Ok(None);
        };
        let sizes = self.num_experts_per_tok.zip(self.moe_intermediate_size);
        let (top_k, inter) =
            sizes.ok_or("num_experts without num_experts_per_tok or moe_intermediate_size")?;
        if top_k == 0 || top_k > count {
            return Err(format!("{top_k} experts of {count} for a token"));
        }
        if !normalised {
            return Err("experts whose weights do not add up to 1 are not supported".into());
        }
        if !self.mlp_only_layers.is_empty() || self.decoder_sparse_step.is_some_and(|n| n != 1) {
            return Err("layers without experts among those with them are not supported".into());
        }
        let shared = self.shared_expert_intermediate_size.unwrap_or(0);
        if shared != 0 && shared != inter {
            return Err(format!(
                "a shared expert of width {shared} beside experts of {inter} is not supported"
            ));
        }
        Ok(Some(ExpertsConfig {
            count,
            top_k,
            inter,
            shared: shared != 0,
        }))
    }

    /// The RoPE base frequency and the share of a head that is turned.
    fn rope(&self, gated: bool) -> Result<(f64, f64), String> {
        let none = Rope::default();
        let rope = self.rope_parameters.as_ref().unwrap_or(&none);
        let kind = rope.rope_type.as_deref().or(rope.kind.as_deref());
        let kind = kind.unwrap_or("default");
        if kind != "default" || self.rope_scaling.as_ref().is_some_and(|s| !s.is_null()) {
            return Err(format!("scaled RoPE ({kind}) is not supported"));
        }
        let theta = rope.rope_theta.or(self.rope_theta);
        let theta = theta.ok_or("rope_theta is not set")?;
        // transformers defaults Qwen3.5 (gated) to 0.25 and Qwen3-MoE to 1.0.
        let default_rotary = if gated { 0.25 } else { 1.0 };
        let turned = rope
            .partial_rotary_factor
            .or(self.partial_rotary_factor)
            .unwrap_or(default_rotary);
        Ok((theta, turned))
    }
}

/// Reads the `config.json` of a model of [`QWEN35_MODEL_TYPES`]: the fields of a decoder
/// and those of [`Qwen35TextConfig`].
///
/// # Errors
/// When the file cannot be read or parsed, is of another model, or asks for something that
/// the model code does not compute.
pub fn load_qwen35_config(path: &Path) -> Result<(Lfm2Config, Qwen35TextConfig), LoaderError> {
    parse(path, &std::fs::read(path)?)
}

fn parse(path: &Path, bytes: &[u8]) -> Result<(Lfm2Config, Qwen35TextConfig), LoaderError> {
    let bad = |msg: String| crate::json_error(path, msg);
    let unread = |e: serde_json::Error| crate::json_error(path, e);
    let whole: serde_json::Value = serde_json::from_slice(bytes).map_err(unread)?;
    let released = Released::deserialize(&whole).map_err(unread)?;
    let kind = released.model_type.unwrap_or_default();
    if !QWEN35_MODEL_TYPES.contains(&&*kind) {
        return Err(bad(format!("model_type is {kind:?}, not \"qwen3_5\"")));
    }
    let gated = kind != QWEN3_MOE;
    let mut text = released.text_config.unwrap_or(whole);
    let fields = Fields::deserialize(&text).map_err(unread)?;
    if let (Some(text), Some(inter)) = (text.as_object_mut(), fields.moe_intermediate_size) {
        // A model with experts in every layer has no other width to name.
        text.entry("intermediate_size").or_insert(inter.into());
    }
    let mut decoder = Lfm2Config::deserialize(&text).map_err(unread)?;
    decoder.tie_word_embeddings = decoder.tie_word_embeddings.or(released.tie_word_embeddings);
    // It stands beside the text model, and the builder refuses what is quantized already.
    decoder.quantization_config = decoder.quantization_config.or(released.quantization_config);
    let decoder = crate::finish_config(path, decoder)?;
    if let Some(act) = fields.hidden_act.as_deref().filter(|act| *act != "silu") {
        return Err(bad(format!("hidden_act {act:?} is not supported")));
    }
    if fields.attention_bias == Some(true) {
        return Err(bad("attention_bias is not supported".into()));
    }
    if gated && fields.attn_output_gate == Some(false) {
        return Err(bad(
            "attention without an output gate is not supported".into()
        ));
    }
    // What a recurrent layer does to the gate of its output.
    let gate = fields.output_gate_type.as_deref().unwrap_or("swish");
    if !["swish", "silu"].contains(&gate) {
        return Err(bad(format!("output_gate_type {gate:?} is not supported")));
    }
    if fields.use_sliding_window == Some(true) {
        return Err(bad("a sliding window is not supported".into()));
    }
    let recurrent = fields.recurrent(decoder.num_hidden_layers, gated);
    let recurrent = recurrent.map_err(bad)?;
    // Qwen3.5 MoE omits norm_topk_prob because its router always normalises, but an explicit
    // `false` must still be refused; Qwen3-MoE requires explicit `true`.
    let normalised = fields.norm_topk_prob.unwrap_or(gated);
    let experts = fields.experts(normalised).map_err(bad)?;
    let (rope_theta, turned) = fields.rope(gated).map_err(bad)?;
    if !turned.is_finite() || !(0.0..=1.0).contains(&turned) {
        return Err(bad(format!(
            "partial_rotary_factor {turned} must be finite and in 0..=1"
        )));
    }
    let head_dim = decoder
        .head_dim
        .unwrap_or(decoder.hidden_size / decoder.num_attention_heads);
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(bad(format!(
            "head_dim {head_dim} must be a positive even number"
        )));
    }
    // As the reference has it: the whole part of the product.
    let rotary_dim = (head_dim as f64 * turned) as usize;
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(bad(format!(
            "RoPE cannot turn {rotary_dim} of the {head_dim} values of a head"
        )));
    }
    let delta = if recurrent.contains(&true) {
        let delta = DeltaNetConfig::deserialize(&text).map_err(unread)?;
        if delta.key_heads == 0 || !delta.value_heads.is_multiple_of(delta.key_heads) {
            return Err(bad(format!(
                "linear_num_value_heads ({}) is not a multiple of linear_num_key_heads ({})",
                delta.value_heads, delta.key_heads
            )));
        }
        Some(delta)
    } else {
        None
    };
    let model = Qwen35TextConfig {
        recurrent,
        delta,
        gated,
        experts,
        rotary_dim,
        rope_theta,
    };
    Ok((decoder, model))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fields of Qwen3.5-0.8B with fewer layers.
    fn text() -> serde_json::Value {
        json!({
            "model_type": "qwen3_5_text", "hidden_size": 1024, "intermediate_size": 3584,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256,
            "num_hidden_layers": 4, "vocab_size": 248_320, "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 16, "attn_output_gate": true,
            "output_gate_type": "swish",
            "rope_parameters": {"rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
                "mrope_interleaved": true, "mrope_section": [11, 11, 10]},
            "tie_word_embeddings": true, "eos_token_id": 248_044
        })
    }

    /// Those of Qwen3-30B-A3B with fewer layers.
    fn qwen3_with_experts() -> serde_json::Value {
        json!({
            "model_type": "qwen3_moe", "hidden_size": 2048, "intermediate_size": 6144,
            "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
            "num_hidden_layers": 3, "vocab_size": 151_936, "rms_norm_eps": 1e-6,
            "rope_theta": 1_000_000.0, "rope_scaling": null, "norm_topk_prob": true,
            "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768,
            "decoder_sparse_step": 1, "mlp_only_layers": [], "use_sliding_window": false,
            "sliding_window": null, "tie_word_embeddings": false
        })
    }

    fn read(config: &serde_json::Value) -> Result<(Lfm2Config, Qwen35TextConfig), String> {
        let bytes = serde_json::to_vec(config).unwrap();
        parse(Path::new("config.json"), &bytes).map_err(|e| e.to_string())
    }

    #[test]
    fn the_text_model_reads_alone_and_beside_a_vision_encoder() {
        let (decoder, model) = read(&text()).unwrap();
        assert_eq!((decoder.hidden_size, decoder.head_dim), (1024, Some(256)));
        assert_eq!(model.recurrent, [true, true, true, false]);
        assert_eq!((model.rotary_dim, model.rope_theta), (64, 10_000_000.0));
        let delta = model.delta.unwrap();
        assert_eq!((delta.taps, delta.value_heads), (4, 16));
        assert!(model.gated && model.experts.is_none());
        let mut nested = text();
        let tied = nested
            .as_object_mut()
            .unwrap()
            .remove("tie_word_embeddings");
        assert!(tied.is_some());
        let released = json!({
            "model_type": "qwen3_5", "text_config": nested, "vision_config": {"depth": 12},
            "tie_word_embeddings": true
        });
        let (decoder, again) = read(&released).unwrap();
        assert_eq!(again, model);
        assert_eq!(decoder.tie_word_embeddings, Some(true));
    }

    #[test]
    fn models_with_experts_read() {
        let mut config = text();
        let fields = config.as_object_mut().unwrap();
        fields.remove("intermediate_size");
        for (name, value) in [
            ("model_type", json!("qwen3_5_moe_text")),
            ("num_experts", json!(256)),
            ("num_experts_per_tok", json!(8)),
            ("moe_intermediate_size", json!(512)),
            ("shared_expert_intermediate_size", json!(512)),
        ] {
            fields.insert(name.into(), value);
        }
        let mut experts = ExpertsConfig {
            count: 256,
            top_k: 8,
            inter: 512,
            shared: true,
        };
        let (decoder, model) = read(&config).unwrap();
        assert_eq!(decoder.intermediate_size, 512);
        assert_eq!(model.experts, Some(experts));
        config["shared_expert_intermediate_size"] = json!(1024);
        assert!(read(&config).unwrap_err().contains("shared expert"));
        // Qwen3 with experts has attention only and does not name the kinds of its layers.
        let (decoder, model) = read(&qwen3_with_experts()).unwrap();
        assert_eq!(model.recurrent, [false; 3]);
        assert!(!model.gated && model.delta.is_none());
        assert_eq!((model.rotary_dim, model.rope_theta), (128, 1_000_000.0));
        (experts.count, experts.inter, experts.shared) = (128, 768, false);
        assert_eq!(model.experts, Some(experts));
        assert_eq!(decoder.intermediate_size, 6144);
    }

    #[test]
    fn what_the_model_does_not_compute_is_refused() {
        for (config, field, value, says) in [
            (text(), "model_type", json!("llama"), "model_type"),
            (
                text(),
                "layer_types",
                json!(["full_attention"]),
                "1 entries for 4 layers",
            ),
            (
                text(),
                "layer_types",
                json!([
                    "linear_attention",
                    "linear_attention",
                    "sliding_attention",
                    "full_attention"
                ]),
                "layer 2 has layer type \"sliding_attention\"",
            ),
            (text(), "num_experts", json!(256), "num_experts_per_tok"),
            (text(), "hidden_act", json!("gelu"), "gelu"),
            (text(), "attention_bias", json!(true), "attention_bias"),
            (text(), "output_gate_type", json!("sigmoid"), "sigmoid"),
            (text(), "attn_output_gate", json!(false), "output gate"),
            (
                text(),
                "linear_num_value_heads",
                json!(17),
                "not a multiple",
            ),
            (
                text(),
                "rope_parameters",
                json!({"rope_type": "yarn", "rope_theta": 1e4}),
                "yarn",
            ),
            (
                text(),
                "rope_parameters",
                json!({"type": "linear", "factor": 2.0, "rope_theta": 1e4}),
                "linear",
            ),
            (
                qwen3_with_experts(),
                "norm_topk_prob",
                json!(false),
                "add up to 1",
            ),
            (
                qwen3_with_experts(),
                "mlp_only_layers",
                json!([1]),
                "layers without experts",
            ),
            (
                qwen3_with_experts(),
                "use_sliding_window",
                json!(true),
                "sliding window",
            ),
            (
                qwen3_with_experts(),
                "rope_scaling",
                json!({"type": "linear", "factor": 2.0}),
                "scaled RoPE",
            ),
        ] {
            let mut config = config;
            config[field] = value;
            let error = read(&config).unwrap_err();
            assert!(error.contains(says), "{field}: {error}");
        }
    }

    #[test]
    fn partial_rotary_factor_defaults_to_quarter_and_reads_top_level() {
        let mut omitted = text();
        omitted["rope_parameters"]
            .as_object_mut()
            .unwrap()
            .remove("partial_rotary_factor");
        let (_, model) = read(&omitted).unwrap();
        assert_eq!(
            model.rotary_dim, 64,
            "Qwen3.5 default partial_rotary_factor"
        );

        let mut top = omitted;
        top["partial_rotary_factor"] = json!(0.5);
        let (_, model) = read(&top).unwrap();
        assert_eq!(model.rotary_dim, 128, "top-level partial_rotary_factor");

        let (_, q3) = read(&qwen3_with_experts()).unwrap();
        assert_eq!(
            q3.rotary_dim, 128,
            "Qwen3-MoE default partial_rotary_factor"
        );
    }

    #[test]
    fn qwen35_moe_refuses_unnormalised_topk_prob() {
        let mut config = text();
        let fields = config.as_object_mut().unwrap();
        for (name, value) in [
            ("model_type", json!("qwen3_5_moe_text")),
            ("num_experts", json!(12)),
            ("num_experts_per_tok", json!(3)),
            ("moe_intermediate_size", json!(64)),
            ("shared_expert_intermediate_size", json!(64)),
            ("norm_topk_prob", json!(false)),
        ] {
            fields.insert(name.into(), value);
        }
        let err = read(&config).unwrap_err();
        assert!(err.contains("add up to 1"), "{err}");
    }

    #[test]
    fn qwen3_moe_reads_num_local_experts() {
        let mut config = qwen3_with_experts();
        let fields = config.as_object_mut().unwrap();
        fields.remove("num_experts");
        fields.insert("num_local_experts".into(), json!(128));
        let (_, model) = read(&config).unwrap();
        assert_eq!(model.experts.unwrap().count, 128);

        let mut both = config.clone();
        both["num_experts"] = json!(128);
        assert_eq!(read(&both).unwrap().1.experts.unwrap().count, 128);
        both["num_experts"] = json!(64);
        assert!(read(&both).unwrap_err().contains("disagree"));
    }
}
