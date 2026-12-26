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
/// When the file cannot be read or parsed, is not a Muse Glimmer config, or
/// its per-layer lists do not have one entry per layer, or a sliding layer has
/// no window.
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
