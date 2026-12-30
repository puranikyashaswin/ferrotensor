//! The configuration of a DFlash-2 draft head, such as the ones published for
//! Muse Glimmer 1.5: a few decoder layers that propose the next tokens of a
//! larger model in one pass, from the outputs of some of its layers.
//!
//! The fields every decoder has are read as an [`Lfm2Config`]; [`DraftConfig`]
//! holds the ones only a draft head has. An option that changes the arithmetic and
//! that the released heads do not set is refused by name.

use crate::{Lfm2Config, LoaderError};
use serde::Deserialize;
use std::path::Path;

/// The fields that only a draft head has.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftConfig {
    /// The RoPE base of every layer.
    pub rope_theta: f64,
    /// Positions of the context a row attends to, its own included.
    pub sliding_window: usize,
    /// Rows of a pass: the last accepted token and a mask token for each token to
    /// draft.
    pub block_size: usize,
    /// The token that stands for one to draft.
    pub mask_token_id: u32,
    /// The layers of the larger model whose outputs the head reads, from 0.
    pub target_layer_ids: Vec<usize>,
    /// Channels that share a coefficient of the convolutions.
    pub conv_group_size: usize,
    /// Width of the tables that score pairs of neighbouring tokens.
    pub selector_rank: usize,
    /// Candidates of each row among which the pairs decide.
    pub selector_top_k: usize,
}

#[derive(Deserialize)]
struct Released {
    architectures: Vec<String>,
    hidden_act: String,
    attention_bias: bool,
    #[serde(default)]
    is_causal: Option<bool>,
    layer_types: Vec<String>,
    num_target_layers: usize,
    rope_parameters: Rope,
    sliding_window: usize,
    dflash_config: Dflash,
}

#[derive(Deserialize)]
struct Rope {
    rope_theta: f64,
    rope_type: String,
}

// Every option of this section changes what the head computes, so one that is not
// here is an error.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Dflash {
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
}

/// Reads the `config.json` of a draft head: its decoder fields and the fields of
/// its own.
///
/// # Errors
///
/// When the file cannot be read or parsed, is not of a DFlash-2 head, sets an
/// option this crate does not know, or holds sizes that do not fit each other.
pub fn load_draft_config(path: &Path) -> Result<(Lfm2Config, DraftConfig), LoaderError> {
    parse(path, &std::fs::read(path)?)
}

/// The configuration in `bytes`, which `path` names in errors.
fn parse(path: &Path, bytes: &[u8]) -> Result<(Lfm2Config, DraftConfig), LoaderError> {
    let decoder: Lfm2Config = serde_json::from_slice(bytes)?;
    let decoder = crate::finish_config(path, decoder)?;
    let released: Released = serde_json::from_slice(bytes)?;
    let draft = checked(&decoder, released).map_err(|msg| {
        LoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{}: {msg}", path.display()),
        ))
    })?;
    Ok((decoder, draft))
}

fn checked(decoder: &Lfm2Config, r: Released) -> Result<DraftConfig, String> {
    let d = r.dflash_config;
    let need = |holds: bool, what: String| if holds { Ok(()) } else { Err(what) };
    need(
        r.architectures == ["DFlash2DraftModel"],
        format!(
            "architectures is {:?}, not a DFlash-2 head",
            r.architectures
        ),
    )?;
    need(
        r.is_causal == Some(false),
        "a head whose rows do not see the later ones is not supported".into(),
    )?;
    need(
        r.hidden_act == "silu" && !r.attention_bias && r.rope_parameters.rope_type == "default",
        format!(
            "hidden_act {:?}, attention_bias {} and rope_type {:?} are not supported",
            r.hidden_act, r.attention_bias, r.rope_parameters.rope_type
        ),
    )?;
    let theta = r.rope_parameters.rope_theta;
    need(
        theta.is_finite() && theta > 0.0,
        format!("rope_theta is {theta}, not a number above 0"),
    )?;
    need(
        r.layer_types.len() == decoder.num_hidden_layers
            && r.layer_types.iter().all(|t| t == "sliding_attention")
            && r.sliding_window > 0,
        format!(
            "{} layers of types {:?} and a window of {}: every layer must slide",
            decoder.num_hidden_layers, r.layer_types, r.sliding_window
        ),
    )?;
    need(
        d.conv_kernel_size == 2,
        format!("convolutions of {} rows, not 2", d.conv_kernel_size),
    )?;
    need(
        d.conv_group_size > 0
            && d.conv_group_size.is_multiple_of(4)
            && decoder.hidden_size.is_multiple_of(d.conv_group_size),
        format!(
            "conv_group_size {} must be a multiple of 4 that divides the hidden size {}",
            d.conv_group_size, decoder.hidden_size
        ),
    )?;
    let ascending = d.target_layer_ids.windows(2).all(|w| w[0] < w[1]);
    let last = d.target_layer_ids.last();
    need(
        ascending && last.is_some_and(|&l| l < r.num_target_layers),
        format!(
            "target_layer_ids {:?} of {} layers",
            d.target_layer_ids, r.num_target_layers
        ),
    )?;
    need(
        d.block_size >= 2 && (d.mask_token_id as usize) < decoder.vocab_size,
        format!(
            "blocks of {} with mask token {} of {}",
            d.block_size, d.mask_token_id, decoder.vocab_size
        ),
    )?;
    need(
        d.selector_rank > 0 && (1..=decoder.vocab_size).contains(&d.selector_top_k),
        format!(
            "{} candidates scored in {} dimensions",
            d.selector_top_k, d.selector_rank
        ),
    )?;
    Ok(DraftConfig {
        rope_theta: r.rope_parameters.rope_theta,
        sliding_window: r.sliding_window,
        block_size: d.block_size,
        mask_token_id: d.mask_token_id,
        target_layer_ids: d.target_layer_ids,
        conv_group_size: d.conv_group_size,
        selector_rank: d.selector_rank,
        selector_top_k: d.selector_top_k,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// The published configuration of Muse Glimmer 1.5's INT4 head.
    const MUSE: &str = r#"{
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
        "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 202048, "max_position_embeddings": 1048576,
        "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false,
        "is_causal": false, "num_target_layers": 52, "bos_token_id": 200000,
        "eos_token_id": [200001, 200008], "pad_token_id": 200018,
        "dflash_config": {"block_size": 16, "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49], "conv_kernel_size": 2,
            "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
        "dtype": "bfloat16", "sliding_window": 2048, "use_sliding_window": true,
        "max_window_layers": 5,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
            "sliding_attention", "sliding_attention"],
        "use_cache": false,
        "quantization_config": {"quant_method": "fractional_q4", "bits": 4,
            "group_size": 256, "format": "packed",
            "packed_layout": "see packed_quant_config.json"}
    }"#;

    fn load(text: &str) -> Result<(Lfm2Config, DraftConfig), String> {
        parse(Path::new("config.json"), text.as_bytes()).map_err(|e| e.to_string())
    }

    #[test]
    fn the_published_head_of_muse_parses() {
        let (decoder, draft) = load(MUSE).unwrap();
        assert_eq!((decoder.hidden_size, decoder.num_hidden_layers), (6656, 5));
        assert_eq!(
            (decoder.num_attention_heads, decoder.num_key_value_heads),
            (32, Some(8))
        );
        assert_eq!((decoder.head_dim, decoder.norm_eps), (Some(128), 1e-5));
        assert_eq!(
            draft,
            DraftConfig {
                rope_theta: 500_000.0,
                sliding_window: 2048,
                block_size: 16,
                mask_token_id: 201_818,
                target_layer_ids: vec![1, 13, 25, 37, 49],
                conv_group_size: 16,
                selector_rank: 256,
                selector_top_k: 16,
            }
        );
    }

    #[test]
    fn what_the_head_would_compute_differently_is_refused() {
        for (from, to, names) in [
            ("DFlash2DraftModel", "DFlashDraftModel", "DFlashDraftModel"),
            (
                r#""is_causal": false"#,
                r#""is_causal": true"#,
                "later ones",
            ),
            (r#""is_causal": false,"#, "", "later ones"),
            (r#""hidden_act": "silu""#, r#""hidden_act": "gelu""#, "gelu"),
            (
                r#""rope_type": "default""#,
                r#""rope_type": "yarn""#,
                "yarn",
            ),
            (
                r#""rope_theta": 500000.0"#,
                r#""rope_theta": -500000.0"#,
                "rope_theta",
            ),
            (
                r#"["sliding_attention", "#,
                r#"["full_attention", "#,
                "must slide",
            ),
            (
                r#""conv_kernel_size": 2"#,
                r#""conv_kernel_size": 3"#,
                "of 3 rows",
            ),
            (
                r#""conv_group_size": 16"#,
                r#""conv_group_size": 15"#,
                "conv_group_size 15",
            ),
            (
                r#""conv_group_size": 16"#,
                r#""conv_group_size": 2"#,
                "conv_group_size 2",
            ),
            ("[1, 13, 25, 37, 49]", "[1, 13, 25, 37, 52]", "52 layers"),
            ("[1, 13, 25, 37, 49]", "[13, 1, 25, 37, 49]", "target_layer"),
            ("201818", "202048", "mask token 202048"),
            // Options of other heads, each of which changes the arithmetic.
            (
                r#""block_size": 16"#,
                r#""block_size": 16, "input_embedding_scale": 2.0"#,
                "input_embedding_scale",
            ),
            (
                r#""block_size": 16"#,
                r#""block_size": 16, "sample_from_anchor": true"#,
                "sample_from_anchor",
            ),
        ] {
            assert!(MUSE.contains(from), "{from}");
            let error = load(&MUSE.replacen(from, to, 1)).unwrap_err();
            assert!(error.contains(names), "{to}: {error}");
        }
    }
}
