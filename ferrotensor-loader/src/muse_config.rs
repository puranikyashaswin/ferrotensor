//! The configuration of Muse Glimmer 1.5's text model.
//!
//! The released `config.json` nests the text model under `text_config`, beside
//! the vision encoder's `vision_config`. The fields every decoder has read as
//! an [`Lfm2Config`]; [`MuseTextConfig`] holds the ones only
//! Muse has.

use crate::{Lfm2Config, LoaderError};
use serde::Deserialize;
use std::path::Path;

/// The text-model fields that only Muse Glimmer has. [`load_muse_config`] refuses values
/// that the released arithmetic does not know.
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
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
}

/// Reads a Muse Glimmer `config.json`: the decoder fields of its `text_config`, with
/// the `quantization_config` that stands beside it, and the Muse fields.
///
/// # Errors
///
/// When the file cannot be read or parsed, is not a Muse Glimmer config, uses
/// an unsupported activation, attention bias, or scaled RoPE, its per-layer
/// lists do not have one entry per layer, a sliding layer has no window, or a RoPE
/// base, a factor or the softcap has a value that the model cannot compute with.
pub fn load_muse_config(path: &Path) -> Result<(Lfm2Config, MuseTextConfig), LoaderError> {
    parse(path, &std::fs::read(path)?)
}

/// The configuration in `bytes`, which `path` names in errors.
fn parse(path: &Path, bytes: &[u8]) -> Result<(Lfm2Config, MuseTextConfig), LoaderError> {
    let bad = |msg: String| {
        LoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: {msg}", path.display()),
        ))
    };
    let released: Released = serde_json::from_slice(bytes)?;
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
    let mut decoder = crate::finish_config(path, decoder)?;
    decoder.quantization_config = released.quantization_config;
    let muse: MuseTextConfig = serde_json::from_value(released.text_config)?;
    let layers = decoder.num_hidden_layers;
    if muse.layer_rope_theta.len() != layers || muse.layer_types.len() != layers {
        return Err(bad(format!(
            "{layers} layers, but {} layer_rope_theta and {} layer_types",
            muse.layer_rope_theta.len(),
            muse.layer_types.len()
        )));
    }
    for (i, theta) in muse.layer_rope_theta.iter().enumerate() {
        if !(theta.is_finite() && *theta >= 0.0) {
            return Err(bad(format!(
                "layer_rope_theta of layer {i} is {theta}: a RoPE base, or 0 for no positions"
            )));
        }
    }
    for (name, value) in [
        ("qk_scale_factor", Some(muse.qk_scale_factor)),
        ("output_multiplier", Some(muse.output_multiplier)),
        ("final_logit_softcapping", muse.final_logit_softcapping),
    ] {
        if let Some(value) = value.filter(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(bad(format!("{name} is {value}, not a number above 0")));
        }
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

/// Refuses a `quantization_config` that is not the one of Meta's INT4 builds, whose
/// 4-bit codes have a scale and a fractional zero point for every 256 weights: other
/// ways to pack 4 bits use the same names of tensors.
///
/// # Errors
///
/// A sentence with the first setting that differs.
pub fn check_packing(quantization: Option<&serde_json::Value>) -> Result<(), String> {
    for (key, want) in [
        ("quant_method", serde_json::json!("fractional_q4")),
        ("format", serde_json::json!("packed")),
        ("bits", serde_json::json!(4)),
        ("group_size", serde_json::json!(256)),
    ] {
        let got = quantization.and_then(|q| q.get(key));
        if got != Some(&want) {
            let got = got.map_or_else(|| "nothing".to_string(), ToString::to_string);
            return Err(format!(
                "the weights are packed, and quantization_config gives {got} for {key}: only {want} is supported"
            ));
        }
    }
    Ok(())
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

    fn load(text: &str) -> Result<(Lfm2Config, MuseTextConfig), String> {
        parse(Path::new("config.json"), text.as_bytes()).map_err(|e| e.to_string())
    }

    #[test]
    fn only_the_packing_of_the_int4_builds_is_accepted() {
        let released = r#"{"quant_method": "fractional_q4", "format": "packed", "bits": 4,
            "group_size": 256, "packed_layout": "see packed_quant_config.json"}"#;
        let check = |text: &str| {
            let config = format!(r#""model_type": "muse_glimmer", "quantization_config": {text},"#);
            let text = BASE_MUSE.replacen(r#""model_type": "muse_glimmer","#, &config, 1);
            check_packing(load(&text).unwrap().0.quantization_config.as_ref())
        };
        assert_eq!(check(released), Ok(()));
        for (from, to, name) in [
            ("fractional_q4", "gptq", "quant_method"),
            (r#""packed""#, r#""dense""#, "format"),
            (r#""bits": 4"#, r#""bits": 8"#, "bits"),
            ("256", "128", "group_size"),
        ] {
            assert!(released.contains(from), "{from}");
            let err = check(&released.replacen(from, to, 1)).unwrap_err();
            assert!(err.contains(name), "{name}: {err}");
        }
        assert!(check("null").unwrap_err().contains("nothing"));
    }

    #[test]
    fn valid_muse_config_parses() {
        let (dec, muse) = load(BASE_MUSE).unwrap();
        assert_eq!(dec.num_hidden_layers, 2);
        assert_eq!(muse.layer_types.len(), 2);
    }

    #[test]
    fn settings_that_the_model_does_not_compute_are_refused_by_name() {
        let mut wrong = Vec::new();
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
            (r#""muse_glimmer","#, r#""muse_other","#, "muse_other"),
            ("[500000.0, 0.0]", "[500000.0]", "layer_rope_theta"),
            ("[500000.0, 0.0]", "[500000.0, -1.0]", "layer_rope_theta"),
            (r#""sliding_window": 8,"#, "", "sliding_window"),
            (
                r#""sliding_attention", "#,
                r#""chunked_attention", "#,
                "chunked_attention",
            ),
            (
                r#""final_logit_softcapping": 20.0"#,
                r#""final_logit_softcapping": 0"#,
                "final_logit_softcapping",
            ),
            (
                r#""output_multiplier": 0.2"#,
                r#""output_multiplier": -0.2"#,
                "output_multiplier",
            ),
            (
                r#""qk_scale_factor": 3.87"#,
                r#""qk_scale_factor": 0.0"#,
                "qk_scale_factor",
            ),
        ] {
            assert!(BASE_MUSE.contains(from), "{from}");
            match load(&BASE_MUSE.replacen(from, to, 1)) {
                Err(err) if err.contains(needle) => {}
                other => wrong.push(format!("{to}: {:?}", other.err())),
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
