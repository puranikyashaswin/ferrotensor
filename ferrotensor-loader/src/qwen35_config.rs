//! The configuration of the text model of Qwen3.5.
//!
//! The released `config.json` nests the text model under `text_config`, beside the vision
//! encoder's; a checkpoint of the text model alone has the same fields at the top. The
//! fields every decoder has read as an [`Lfm2Config`](crate::Lfm2Config);
//! [`Qwen35TextConfig`] holds the others.

use crate::{Lfm2Config, LoaderError};
use serde::Deserialize;
use std::path::Path;

/// The `model_type` of the configs that [`load_qwen35_config`] reads: the released one, and
/// that of the text model alone.
pub const QWEN35_MODEL_TYPES: [&str; 2] = ["qwen3_5", "qwen3_5_text"];

/// What the text model of Qwen3.5 has beyond the usual fields of a decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35TextConfig {
    /// Whether each layer is a Gated DeltaNet and not attention.
    pub recurrent: Vec<bool>,
    /// The sizes of the Gated DeltaNet layers.
    pub delta: DeltaNetConfig,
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

#[derive(Deserialize)]
struct Released {
    model_type: Option<String>,
    text_config: Option<serde_json::Value>,
    tie_word_embeddings: Option<bool>,
}

#[derive(Deserialize)]
struct Fields {
    layer_types: Vec<String>,
    #[serde(flatten)]
    delta: DeltaNetConfig,
    attn_output_gate: Option<bool>,
    rope_parameters: Rope,
    num_experts: Option<usize>,
}

#[derive(Deserialize)]
struct Rope {
    rope_type: Option<String>,
    rope_theta: f64,
    partial_rotary_factor: Option<f64>,
}

/// Reads the `config.json` of a Qwen3.5 model without experts: the fields of a decoder and
/// those of [`Qwen35TextConfig`].
///
/// # Errors
/// When the file cannot be read or parsed, is of another model, or asks for something that
/// the model code does not compute.
pub fn load_qwen35_config(path: &Path) -> Result<(Lfm2Config, Qwen35TextConfig), LoaderError> {
    parse(path, &std::fs::read(path)?)
}

fn parse(path: &Path, bytes: &[u8]) -> Result<(Lfm2Config, Qwen35TextConfig), LoaderError> {
    let bad = |msg: String| crate::json_error(path, msg);
    let whole: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| crate::json_error(path, e))?;
    let released = Released::deserialize(&whole).map_err(|e| crate::json_error(path, e))?;
    let known = released.model_type.as_deref();
    if !known.is_some_and(|kind| QWEN35_MODEL_TYPES.contains(&kind)) {
        return Err(bad(format!("model_type is {known:?}, not \"qwen3_5\"")));
    }
    let text = released.text_config.unwrap_or(whole);
    let mut decoder = Lfm2Config::deserialize(&text).map_err(|e| crate::json_error(path, e))?;
    decoder.tie_word_embeddings = decoder.tie_word_embeddings.or(released.tie_word_embeddings);
    let decoder = crate::finish_config(path, decoder)?;
    let fields = Fields::deserialize(&text).map_err(|e| crate::json_error(path, e))?;
    let layers = decoder.num_hidden_layers;
    if fields.layer_types.len() != layers {
        return Err(bad(format!(
            "layer_types has {} entries for {layers} layers",
            fields.layer_types.len()
        )));
    }
    let recurrent = |(i, kind): (usize, &String)| match kind.as_str() {
        "linear_attention" => Ok(true),
        "full_attention" => Ok(false),
        other => Err(bad(format!("layer {i} has layer type {other:?}"))),
    };
    let recurrent = fields.layer_types.iter().enumerate().map(recurrent);
    let recurrent: Vec<bool> = recurrent.collect::<Result<_, _>>()?;
    if fields.num_experts.is_some_and(|n| n > 0) {
        return Err(bad("the model has experts, which are not supported".into()));
    }
    if fields.attn_output_gate == Some(false) {
        return Err(bad(
            "attention without an output gate is not supported".into()
        ));
    }
    let rope = fields.rope_parameters;
    if rope
        .rope_type
        .as_deref()
        .is_some_and(|kind| kind != "default")
    {
        return Err(bad(format!(
            "rope_type {:?} is not supported",
            rope.rope_type
        )));
    }
    let head_dim = decoder
        .head_dim
        .unwrap_or(decoder.hidden_size / decoder.num_attention_heads);
    // As the reference has it: the whole part of the product.
    let rotary_dim = (head_dim as f64 * rope.partial_rotary_factor.unwrap_or(1.0)) as usize;
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(bad(format!(
            "RoPE cannot turn {rotary_dim} of the {head_dim} values of a head"
        )));
    }
    let delta = fields.delta;
    if delta.key_heads == 0 || !delta.value_heads.is_multiple_of(delta.key_heads) {
        return Err(bad(format!(
            "linear_num_value_heads ({}) is not a multiple of linear_num_key_heads ({})",
            delta.value_heads, delta.key_heads
        )));
    }
    let model = Qwen35TextConfig {
        recurrent,
        delta,
        rotary_dim,
        rope_theta: rope.rope_theta,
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
            "rope_parameters": {"rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25,
                "mrope_interleaved": true, "mrope_section": [11, 11, 10]},
            "tie_word_embeddings": true, "eos_token_id": 248_044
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
        assert_eq!((model.delta.taps, model.delta.value_heads), (4, 16));
        let mut nested = text();
        nested
            .as_object_mut()
            .unwrap()
            .remove("tie_word_embeddings");
        let released = json!({
            "model_type": "qwen3_5", "text_config": nested, "vision_config": {"depth": 12},
            "tie_word_embeddings": true
        });
        let (decoder, again) = read(&released).unwrap();
        assert_eq!(again, model);
        assert_eq!(decoder.tie_word_embeddings, Some(true));
    }

    #[test]
    fn what_the_model_does_not_compute_is_refused() {
        for (field, value, says) in [
            ("model_type", json!("llama"), "model_type"),
            (
                "layer_types",
                json!(["full_attention"]),
                "1 entries for 4 layers",
            ),
            ("num_experts", json!(256), "experts"),
            ("attn_output_gate", json!(false), "output gate"),
            ("linear_num_value_heads", json!(17), "not a multiple"),
            (
                "rope_parameters",
                json!({"rope_type": "yarn", "rope_theta": 1e4}),
                "yarn",
            ),
        ] {
            let mut config = text();
            config[field] = value;
            let error = read(&config).unwrap_err();
            assert!(error.contains(says), "{field}: {error}");
        }
    }
}
