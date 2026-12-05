//! The names of the tensors of a Qwen4 checkpoint, and the names the pack
//! and the runtime use for them.
//!
//! The real checkpoint (`Qwen/Qwen4-35B-A3B`) is a multimodal one: the text
//! model lives under `model.language_model.`, the vision tower under
//! `model.visual.`, and the draft head for multi-token prediction under
//! `mtp.`. A text-only checkpoint names the same tensors `model.layers.N...`.
//! The pack writer, the pack reader and the runtime all use one name for a
//! tensor, the text-only one, and [`pack_name`] is the only place that maps a
//! checkpoint name to it.

use std::collections::BTreeMap;

/// Prefix of the text model in a multimodal checkpoint.
pub const LANGUAGE_PREFIX: &str = "model.language_model.";
/// Prefix of the vision tower.
pub const VISUAL_PREFIX: &str = "model.visual.";
/// Prefix of the multi-token-prediction head.
pub const MTP_PREFIX: &str = "mtp.";
/// Why the vision tower is not packed.
pub const VISUAL_REASON: &str = "vision tower: the runtime is text only";

/// What a checkpoint tensor becomes in the pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackName {
    /// Stored under this name.
    Keep(String),
    /// Not stored, for this reason.
    Skip(&'static str),
}

/// The pack name of the checkpoint tensor `checkpoint`.
///
/// `model.language_model.X` becomes `model.X`, the vision tower is skipped,
/// and every other name (`lm_head.weight`, `mtp.*`, the text-only
/// `model.layers.N...`) is kept as it is, so no tensor is dropped by a name
/// this function does not know.
#[must_use]
pub fn pack_name(checkpoint: &str) -> PackName {
    if checkpoint.starts_with(VISUAL_PREFIX) {
        PackName::Skip(VISUAL_REASON)
    } else if let Some(rest) = checkpoint.strip_prefix(LANGUAGE_PREFIX) {
        PackName::Keep(format!("model.{rest}"))
    } else {
        PackName::Keep(checkpoint.to_string())
    }
}

/// The checkpoint name of every pack name among `checkpoint_names`.
///
/// # Errors
///
/// Returns a message when two checkpoint tensors map to one pack name.
pub fn pack_names<'a>(
    checkpoint_names: impl IntoIterator<Item = &'a str>,
) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for name in checkpoint_names {
        if let PackName::Keep(pack) = pack_name(name) {
            if let Some(other) = map.insert(pack.clone(), name.to_string()) {
                return Err(format!(
                    "the checkpoint tensors {other} and {name} are both {pack} in the pack"
                ));
            }
        }
    }
    Ok(map)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn maps_the_real_prefixes() {
        let keep = |s: &str| PackName::Keep(s.to_string());
        assert_eq!(
            pack_name("model.language_model.layers.3.mlp.experts.down_proj"),
            keep("model.layers.3.mlp.experts.down_proj")
        );
        assert_eq!(
            pack_name("model.language_model.hyper_connection_mixer.hc_norm.weight"),
            keep("model.hyper_connection_mixer.hc_norm.weight")
        );
        assert_eq!(pack_name("lm_head.weight"), keep("lm_head.weight"));
        assert_eq!(
            pack_name("mtp.layers.0.mlp.gate.weight"),
            keep("mtp.layers.0.mlp.gate.weight")
        );
        assert_eq!(
            pack_name("model.layers.0.input_layernorm.weight"),
            keep("model.layers.0.input_layernorm.weight")
        );
        assert_eq!(
            pack_name("model.visual.blocks.0.attn.qkv.weight"),
            PackName::Skip(VISUAL_REASON)
        );
    }

    #[test]
    fn refuses_two_names_for_one_tensor() {
        let err = pack_names([
            "model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.gate.weight",
        ])
        .unwrap_err();
        assert!(err.contains("both"), "{err}");
        let ok = pack_names(["a.weight", "model.visual.x"]).unwrap();
        assert_eq!(ok.len(), 1);
    }
}
