//! The settings of DeepSeek-V4.1-Flash's text model.

use serde::Deserialize;

/// The model's sizes and settings, under the names of the released inference code.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[allow(missing_docs)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub moe_inter_dim: usize,
    pub n_routed_experts: usize,
    pub n_activated_experts: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub norm_eps: f32,
    pub window_size: usize,
    /// For each layer how many positions a place of its store stands for; 0 for a layer
    /// that reads its window only.
    pub compress_ratios: Vec<usize>,
    pub kv_source_layers: Vec<usize>,
    pub index_source_layers: Vec<usize>,
    pub rope_theta: f64,
    pub compress_rope_theta: f64,
    pub original_seq_len: usize,
    pub rope_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    /// The layer whose index also chooses blocks for the ones after it; below 0 for none.
    pub candidate_source_layer: i64,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: u64,
    pub engram_n_heads: usize,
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
        ] {
            assert!(TextConfig::read(&bad).is_err(), "{bad}");
        }
    }
}
