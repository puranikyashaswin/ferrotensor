//! The settings of DeepSeek-V4.1-Flash's text model.

use serde::Deserialize;

/// The model's sizes and settings, under the names of the released inference code.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TextConfig {
    /// Number of tokens in the model vocabulary.
    pub vocab_size: usize,
    /// Model hidden dimension.
    pub dim: usize,
    /// Number of transformer decoder layers.
    pub n_layers: usize,
    /// Intermediate dimension of each MoE expert.
    pub moe_inter_dim: usize,
    /// Total number of routed experts per layer.
    pub n_routed_experts: usize,
    /// Number of routed experts selected per token.
    pub n_activated_experts: usize,
    /// Multiplier applied to normalized router weights.
    pub route_scale: f32,
    /// Positive clamp applied to expert SwiGLU gate and up products; 0 disables clamping.
    pub swiglu_limit: f32,
    /// Number of attention query heads.
    pub n_heads: usize,
    /// Dimension of each attention head and shared key-value vector.
    pub head_dim: usize,
    /// Trailing dimensions per head rotated by RoPE.
    pub rope_head_dim: usize,
    /// Low-rank dimension of the query projection.
    pub q_lora_rank: usize,
    /// Number of head groups in the low-rank output projection.
    pub o_groups: usize,
    /// Per-group low-rank dimension of the output projection.
    pub o_lora_rank: usize,
    /// Epsilon used inside RMSNorm layers.
    pub norm_eps: f32,
    /// Local sliding attention window size in tokens.
    pub window_size: usize,
    /// For each layer how many positions a place of its store stands for; 0 for a layer
    /// that reads its window only.
    pub compress_ratios: Vec<usize>,
    /// Layer indices that build a new compressed KV store.
    pub kv_source_layers: Vec<usize>,
    /// Layer indices that run the store indexer to select store positions.
    pub index_source_layers: Vec<usize>,
    /// Base RoPE frequency for local window layers.
    pub rope_theta: f64,
    /// Base RoPE frequency for compressed store layers.
    pub compress_rope_theta: f64,
    /// Base context length before YaRN RoPE scaling.
    pub original_seq_len: usize,
    /// YaRN context extension factor for store layers.
    pub rope_factor: f64,
    /// YaRN high-frequency boundary parameter.
    pub beta_fast: f64,
    /// YaRN low-frequency boundary parameter.
    pub beta_slow: f64,
    /// Number of heads in the store indexer.
    pub index_n_heads: usize,
    /// Head dimension in the store indexer.
    pub index_head_dim: usize,
    /// Number of store positions selected by the indexer per query.
    pub index_topk: usize,
    /// The layer whose index also chooses blocks for the ones after it; below 0 for none.
    pub candidate_source_layer: i64,
    /// Number of candidate blocks kept at the second-level index filter.
    pub candidate_topk_blocks: usize,
    /// Number of store positions per candidate block.
    pub candidate_block_size: usize,
    /// Number of copies in the hyper-connected residual stream.
    pub hc_mult: usize,
    /// Sinkhorn normalization iterations for residual mixing matrices.
    pub hc_sinkhorn_iters: usize,
    /// Epsilon added during residual mixing and Sinkhorn normalization.
    pub hc_eps: f32,
    /// Layer indices that apply Engram n-gram table lookups.
    pub engram_layer_ids: Vec<usize>,
    /// Largest n-gram length hashed by Engram layers.
    pub engram_max_ngram_size: usize,
    /// Lower bound on prime bucket sizes in Engram lookup tables.
    pub engram_vocab_size: u64,
    /// Number of hash heads per n-gram length in Engram layers.
    pub engram_n_heads: usize,
    /// Embedding width of each row in an Engram lookup table.
    pub engram_head_dim: usize,
}

impl TextConfig {
    /// The settings in the text of a configuration file, under the names of the released
    /// inference code. Fields this model does not have are left alone.
    ///
    /// # Errors
    /// What is missing or has the wrong type, and settings that contradict each other.
    pub fn read(json: &str) -> Result<Self, String> {
        let config: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let c = &config;
        if c.vocab_size == 0 || c.dim == 0 || c.moe_inter_dim == 0 {
            return Err(format!(
                "vocab_size {}, dim {} and moe_inter_dim {} must be above 0",
                c.vocab_size, c.dim, c.moe_inter_dim
            ));
        }
        if c.q_lora_rank == 0 || c.o_lora_rank == 0 {
            return Err(format!(
                "q_lora_rank {} and o_lora_rank {} must be above 0",
                c.q_lora_rank, c.o_lora_rank
            ));
        }
        if c.compress_ratios.len() < c.n_layers {
            let ratios = c.compress_ratios.len();
            return Err(format!(
                "{} layers and {ratios} compress_ratios",
                c.n_layers
            ));
        }
        if c.o_groups == 0 || !(c.n_heads * c.head_dim).is_multiple_of(c.o_groups) {
            return Err(format!(
                "{} heads of {} values in {} groups",
                c.n_heads, c.head_dim, c.o_groups
            ));
        }
        let turned = c.rope_head_dim;
        if turned == 0 || !turned.is_multiple_of(2) || turned > c.head_dim {
            return Err(format!("{turned} turned values in heads of {}", c.head_dim));
        }
        if c.n_layers == 0 || c.window_size == 0 {
            return Err(format!(
                "{} layers with a window of {}",
                c.n_layers, c.window_size
            ));
        }
        if !(1..=c.n_routed_experts).contains(&c.n_activated_experts) {
            let (some, all) = (c.n_activated_experts, c.n_routed_experts);
            return Err(format!("{some} of {all} experts at once"));
        }
        if !c.index_source_layers.is_empty() && (c.index_n_heads == 0 || c.index_head_dim == 0) {
            return Err(format!(
                "index layers need index_n_heads and index_head_dim above 0 (got {}, {})",
                c.index_n_heads, c.index_head_dim
            ));
        }
        if !c.engram_layer_ids.is_empty() && c.engram_head_dim == 0 {
            return Err("engram layers need engram_head_dim above 0".to_string());
        }
        Ok(config)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::TextConfig;

    const SMALL: &str = r#"{"vocab_size": 96, "dim": 64, "n_layers": 2, "moe_inter_dim": 32,
        "n_routed_experts": 8, "n_activated_experts": 2, "route_scale": 1.5, "swiglu_limit": 10.0,
        "n_heads": 4, "head_dim": 32, "rope_head_dim": 16, "q_lora_rank": 32, "o_groups": 2,
        "o_lora_rank": 32, "norm_eps": 1e-20, "window_size": 8, "compress_ratios": [0, 2, 0],
        "kv_source_layers": [1], "index_source_layers": [1], "rope_theta": 10000,
        "compress_rope_theta": 160000, "original_seq_len": 16, "rope_factor": 16, "beta_fast": 32,
        "beta_slow": 1, "index_n_heads": 4, "index_head_dim": 32, "index_topk": 6,
        "candidate_source_layer": -1, "candidate_topk_blocks": 0, "candidate_block_size": 0,
        "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "engram_layer_ids": [1],
        "engram_max_ngram_size": 4, "engram_vocab_size": 50, "engram_n_heads": 2,
        "engram_head_dim": 32, "a_field_of_another_part": 1}"#;

    #[test]
    fn settings_that_contradict_each_other_are_refused() {
        let config = TextConfig::read(SMALL).expect("settings");
        assert_eq!((config.dim, config.compress_ratios[1]), (64, 2));
        let few = SMALL.replace("[0, 2, 0]", "[0]");
        assert!(TextConfig::read(&few).is_err_and(|e| e.contains("compress_ratios")));
        let odd = SMALL.replace("\"o_groups\": 2", "\"o_groups\": 3");
        assert!(TextConfig::read(&odd).is_err_and(|e| e.contains("3 groups")));
        assert!(TextConfig::read("{}").is_err());
        for bad in [
            SMALL.replace("\"n_layers\": 2", "\"n_layers\": 0"),
            SMALL.replace("\"window_size\": 8", "\"window_size\": 0"),
            SMALL.replace("\"rope_head_dim\": 16", "\"rope_head_dim\": 0"),
            SMALL.replace("\"rope_head_dim\": 16", "\"rope_head_dim\": 15"),
            SMALL.replace("\"rope_head_dim\": 16", "\"rope_head_dim\": 64"),
            SMALL.replace("\"n_activated_experts\": 2", "\"n_activated_experts\": 0"),
            SMALL.replace("\"n_activated_experts\": 2", "\"n_activated_experts\": 9"),
            SMALL.replace("\"engram_head_dim\": 32", "\"engram_head_dim\": 0"),
        ] {
            assert!(TextConfig::read(&bad).is_err(), "{bad}");
        }
    }
}
