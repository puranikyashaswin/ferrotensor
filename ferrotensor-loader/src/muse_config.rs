//! The configuration of Muse Glimmer 1.5's text model.
//!
//! The released `config.json` nests the text model under `text_config`, beside
//! the vision encoder's `vision_config`. The fields every decoder has read as
//! an [`Lfm2Config`](crate::Lfm2Config); [`MuseTextConfig`] holds the ones only
//! Muse has.

use crate::{Lfm2Config, LoaderError};
use serde::Deserialize;
use std::path::Path;

/// The text-model fields that only Muse Glimmer has.
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct MuseTextConfig {
    /// The factor the query heads are multiplied by after their RMSNorm.
    pub qk_scale_factor: f32,
    /// The factor the logits are multiplied by before the softcap.
    pub output_multiplier: f32,
    /// `cap * tanh(logits / cap)` with this cap, or no cap.
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    /// Epsilon of the norms after attention and after the feed-forward.
    pub post_norm_eps: f32,
    /// Epsilon of every other norm.
    pub rms_norm_eps: f32,
    /// The RoPE base of each layer; 0 for a layer without position encoding.
    pub layer_rope_theta: Vec<f64>,
    /// `sliding_attention` or `full_attention`, one per layer.
    pub layer_types: Vec<String>,
    /// Positions a sliding layer attends to, the current one included.
    #[serde(default)]
    pub sliding_window: Option<usize>,
}

#[derive(Deserialize)]
struct MuseTextOptions {
    #[serde(default)]
    hidden_activation: Option<String>,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    attention_bias: Option<bool>,
    #[serde(default)]
    rope_parameters: Option<MuseRopeOptions>,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct MuseRopeOptions {
    #[serde(default)]
    rope_type: Option<String>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct Released {
    #[serde(default)]
    model_type: Option<String>,
    text_config: serde_json::Value,
}

/// Reads a Muse Glimmer `config.json`: the decoder fields of its `text_config`
/// and the Muse fields.
///
/// # Errors
///
/// When the file cannot be read or parsed, is not a Muse Glimmer config, uses
/// an unsupported activation, attention bias, or scaled RoPE, its per-layer
/// lists do not have one entry per layer, or a sliding layer has no window.
pub fn load_muse_config(path: &Path) -> Result<(Lfm2Config, MuseTextConfig), LoaderError> {
    let bad = |msg: String| {
        LoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: {msg}", path.display()),
        ))
    };
    let bytes = std::fs::read(path)?;
    let released: Released = serde_json::from_slice(&bytes)?;
    if released.model_type.as_deref() != Some("muse_glimmer") {
        return Err(bad(format!(
            "model_type is {:?}, not \"muse_glimmer\"",
            released.model_type
        )));
    }
    let options: MuseTextOptions = serde_json::from_value(released.text_config.clone())?;
    if let Some(act) = options
        .hidden_activation
        .as_deref()
        .or(options.hidden_act.as_deref())
    {
        if act != "silu" {
            return Err(bad(format!(
                "hidden_activation {act:?} is not supported; only \"silu\" is supported"
            )));
        }
    }
    if options.attention_bias == Some(true) {
        return Err(bad("attention_bias true is not supported".into()));
    }
    if let Some(rope_type) = options
        .rope_parameters
        .as_ref()
        .and_then(|r| r.rope_type.as_deref().or(r.kind.as_deref()))
    {
        if rope_type != "default" {
            return Err(bad(format!(
                "rope_type {rope_type:?} is not supported; only \"default\" is supported"
            )));
        }
    }
    if let Some(scaling) = options.rope_scaling.as_ref().filter(|v| !v.is_null()) {
        let is_default = scaling
            .get("rope_type")
            .or_else(|| scaling.get("type"))
            .and_then(serde_json::Value::as_str)
            == Some("default");
        if !is_default {
            return Err(bad(format!("rope_scaling {scaling} is not supported")));
        }
    }
    let decoder: Lfm2Config = serde_json::from_value(released.text_config.clone())?;
    let decoder = crate::finish_config(path, decoder)?;
    let muse: MuseTextConfig = serde_json::from_value(released.text_config)?;
    let layers = decoder.num_hidden_layers;
    if muse.layer_rope_theta.len() != layers || muse.layer_types.len() != layers {
        return Err(bad(format!(
            "{layers} layers, but {} layer_rope_theta and {} layer_types",
            muse.layer_rope_theta.len(),
            muse.layer_types.len()
        )));
    }
    for (i, t) in muse.layer_types.iter().enumerate() {
        match t.as_str() {
            "full_attention" => {}
            "sliding_attention" if muse.sliding_window.is_some_and(|w| w > 0) => {}
            "sliding_attention" => {
                return Err(bad(format!(
                    "layer {i} slides, but sliding_window is not set"
                )))
            }
            other => return Err(bad(format!("layer {i} has layer type {other:?}"))),
        }
    }
    Ok((decoder, muse))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const BASE_MUSE: &str = r#"{
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 300,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hidden_activation": "silu",
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.2,
            "final_logit_softcapping": 20.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0.0],
            "sliding_window": 8,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "max_position_embeddings": 4096,
            "attention_bias": false,
            "tie_word_embeddings": false
        }
    }"#;

    fn load_str(text: &str) -> Result<(Lfm2Config, MuseTextConfig), String> {
        let dir = std::env::temp_dir().join(format!(
            "ft-muse-cfg-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("config.json");
        std::fs::write(&path, text).unwrap();
        let res = load_muse_config(&path).map_err(|e| e.to_string());
        let _ = std::fs::remove_dir_all(&dir);
        res
    }

    #[test]
    fn valid_muse_config_parses() {
        let (dec, muse) = load_str(BASE_MUSE).unwrap();
        assert_eq!(dec.num_hidden_layers, 2);
        assert_eq!(muse.layer_types.len(), 2);
    }

    #[test]
    fn unsupported_activation_bias_and_rope_are_refused_by_name() {
        for (from, to, needle) in [
            (
                r#""hidden_activation": "silu""#,
                r#""hidden_activation": "gelu""#,
                "gelu",
            ),
            (
                r#""attention_bias": false"#,
                r#""attention_bias": true"#,
                "attention_bias",
            ),
            (
                r#""rope_type": "default""#,
                r#""rope_type": "yarn""#,
                "yarn",
            ),
            (r#""rope_type": "default""#, r#""type": "yarn""#, "yarn"),
            (
                r#""tie_word_embeddings": false"#,
                r#""tie_word_embeddings": false, "rope_scaling": {"type": "linear", "factor": 2.0}"#,
                "rope_scaling",
            ),
        ] {
            assert!(BASE_MUSE.contains(from), "{from}");
            let err = load_str(&BASE_MUSE.replacen(from, to, 1)).unwrap_err();
            assert!(err.contains(needle), "expected {needle:?} in: {err}");
        }
    }
}
