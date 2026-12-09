//! The `config.json` of a Qwen4 mixture-of-experts model, read once and
//! checked against what the decode loop runs.
//!
//! [`Qwen4Config::from_json`] either returns the settings or refuses the file
//! with a message, so a model the loop cannot compute fails to load instead of
//! giving wrong logits. Every refusal names the field it guards.

use serde_json::Value;

/// The kind of attention of one decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    /// Gated DeltaNet (`linear_attention`).
    Linear,
    /// Full attention with the sparse indexer (`indexed_attention`, which
    /// the real checkpoints also write as `full_attention`). While a sequence
    /// is at most [`Qwen4Config::dense_tokens`] long the indexer keeps every
    /// key, so the layer is dense attention; past that it keeps the top
    /// groups of keys per query.
    Attention,
}

/// The settings of the sparse indexer (QSA) of a full-attention layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4Indexer {
    /// Query heads of the indexer.
    pub heads: usize,
    /// Values per indexer head, for the queries and the one key head.
    pub head_dim: usize,
    /// Consecutive tokens whose keys are averaged into one scored group.
    pub group: usize,
    /// Tokens a query keeps from complete groups: `budget / group` groups.
    pub budget: usize,
}

/// Seed of the n-gram hash when `config.json` names none, as in `Qwen4MoeConfig`.
const DEFAULT_SEED: u64 = 1234;

/// The settings of a `qwen4_moe` model.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4Config {
    /// Width of the residual stream of one hyper-connection stream.
    pub hidden: usize,
    /// Decoder layers.
    pub layers: usize,
    /// Attention kind of every layer.
    pub layer_kinds: Vec<Qwen4LayerKind>,
    /// Vocabulary size.
    pub vocab: usize,
    /// Epsilon of the RMS norms.
    pub eps: f32,
    /// Hyper-connection streams.
    pub hc_streams: usize,
    /// Rank of the hyper-connection mixing.
    pub hc_lowrank: usize,
    /// Query heads of a full-attention layer.
    pub heads: usize,
    /// Key-value heads of a full-attention layer.
    pub kv_heads: usize,
    /// Values per attention head.
    pub head_dim: usize,
    /// Dimensions of a head that RoPE turns.
    pub rot_dim: usize,
    /// RoPE base.
    pub rope_theta: f64,
    /// Key heads of a Gated DeltaNet layer.
    pub linear_key_heads: usize,
    /// Value heads of a Gated DeltaNet layer.
    pub linear_value_heads: usize,
    /// Values per key head.
    pub linear_key_dim: usize,
    /// Values per value head.
    pub linear_value_dim: usize,
    /// Taps of the causal convolution of a Gated DeltaNet layer.
    pub linear_conv_taps: usize,
    /// Routed experts per layer.
    pub experts: usize,
    /// Experts a token is sent to.
    pub top_k: usize,
    /// Width of a routed expert.
    pub moe_inter: usize,
    /// Width of the shared expert.
    pub shared_inter: usize,
    /// Whether the picked probabilities are divided by their sum.
    pub norm_topk_prob: bool,
    /// Layers `l` for which layer `l - 1` runs the n-gram layer first.
    pub ple_layer_ids: Vec<usize>,
    /// Width of one n-gram head embedding.
    pub ple_embed_dim: usize,
    /// Taps of the dilated convolution of the n-gram layer.
    pub ple_conv_taps: usize,
    /// Length of the hashed token windows.
    pub ngram_size: usize,
    /// Hash heads of one window length.
    pub heads_per_ngram: usize,
    /// Seed of the hash constants.
    pub seed: u64,
    /// Token that starts and resets a sequence.
    pub eos: u32,
    /// Base of the head vocabulary sizes.
    pub ngram_vocab_base: usize,
    /// The table rows are padded to a multiple of this.
    pub ngram_vocab_divisor: usize,
    /// Shards the n-gram table is split into.
    pub ngram_shards: usize,
    /// The sparse indexer of every full-attention layer.
    pub indexer: Qwen4Indexer,
    /// Positions of the model.
    pub max_positions: usize,
    /// Whether the head shares the embedding table.
    pub tie_word_embeddings: bool,
    /// Layers of the draft head for multi-token prediction (`mtp.*`). The
    /// pack stores its tensors; the decode loop does not run it.
    pub mtp_layers: usize,
}

impl Qwen4Config {
    /// The indexer budget of the released Qwen4-35B-A3B in tokens: the
    /// shortest sequence the library builds by default, because up to there
    /// every layer is dense attention and no indexer weights are loaded.
    pub const QSA_BUDGET_TOKENS: usize = 2048;

    /// Tokens up to which the sparse indexer keeps every key, so that dense
    /// attention equals it: the budget plus the unfinished group that a query
    /// always keeps (a sequence of `n` tokens has `n / group` complete groups
    /// and the indexer keeps `budget / group` of them).
    #[must_use]
    pub fn dense_tokens(&self) -> usize {
        self.indexer.budget + self.indexer.group - 1
    }

    /// Reads and checks a `config.json` (a text model, or a multimodal file
    /// with a `text_config`).
    ///
    /// # Errors
    ///
    /// Returns a message naming the field when a value is missing, wrong, or
    /// asks for what the decode loop does not run: an
    /// activation other than SiLU, a gate other than sigmoid, an indexer with
    /// more than one key head or a budget that is not a multiple of its
    /// group size.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| format!("config.json is not JSON: {e}"))?;
        let c = root.get("text_config").unwrap_or(&root);
        let model_type = c
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !model_type.starts_with("qwen4_moe") {
            return Err(format!("model_type {model_type:?} is not qwen4_moe"));
        }
        let uint = |key: &str| -> Result<usize, String> {
            c.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("config.json: {key} is missing or not a whole number"))
        };
        let uint_or = |key: &str, default: usize| -> Result<usize, String> {
            if c.get(key).is_none_or(Value::is_null) {
                Ok(default)
            } else {
                uint(key)
            }
        };
        if let Some(act) = c.get("hidden_act").and_then(Value::as_str) {
            if act != "silu" {
                return Err(format!("hidden_act {act:?} is not run (only silu)"));
            }
        }
        if let Some(gate) = c.get("output_gate_type").and_then(Value::as_str) {
            if gate != "sigmoid" {
                return Err(format!(
                    "output_gate_type {gate:?} is not run (only sigmoid)"
                ));
            }
        }
        // The defaults are those of Qwen4MoeConfig, which gives every
        // attention layer an indexer.
        let indexer = Qwen4Indexer {
            heads: uint_or("indexer_n_heads", 4)?,
            head_dim: uint_or("indexer_head_dim", 256)?,
            group: uint_or("indexer_compress_ratio", 4)?,
            budget: uint_or("indexer_budget", Self::QSA_BUDGET_TOKENS)?,
        };
        let indexer_kv_heads = uint_or("indexer_kv_heads", 1)?;
        if indexer_kv_heads != 1 {
            return Err(format!(
                "indexer_kv_heads {indexer_kv_heads}: the indexer has one key head"
            ));
        }
        let layers = uint("num_hidden_layers")?;
        let layer_kinds = c
            .get("layer_types")
            .and_then(Value::as_array)
            .ok_or("config.json: layer_types is missing")?
            .iter()
            .map(|t| match t.as_str() {
                Some("linear_attention") => Ok(Qwen4LayerKind::Linear),
                Some("indexed_attention" | "full_attention") => Ok(Qwen4LayerKind::Attention),
                other => Err(format!("layer type {other:?} is not run")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if layer_kinds.len() != layers {
            return Err(format!(
                "layer_types has {} entries for {layers} layers",
                layer_kinds.len()
            ));
        }
        let rope = c.get("rope_parameters");
        let rope_f64 = |key: &str, default: f64| {
            rope.and_then(|r| r.get(key))
                .and_then(Value::as_f64)
                .or_else(|| c.get(key).and_then(Value::as_f64))
                .unwrap_or(default)
        };
        if let Some(kind) = rope
            .and_then(|r| r.get("rope_type"))
            .and_then(Value::as_str)
        {
            if kind != "default" {
                return Err(format!("rope_type {kind:?} is not run (only default)"));
            }
        }
        let head_dim = uint("head_dim")?;
        let partial = rope_f64("partial_rotary_factor", 1.0);
        let rot_dim = (head_dim as f64 * partial).round() as usize;
        let eos = match c.get("eos_token_id") {
            Some(Value::Array(a)) => a.first().and_then(Value::as_u64),
            Some(v) => v.as_u64(),
            None => None,
        }
        .and_then(|v| u32::try_from(v).ok())
        .ok_or("config.json: eos_token_id is missing")?;
        let ple_layer_ids = c
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()))
                    .collect::<Option<Vec<_>>>()
            })
            .unwrap_or(Some(Vec::new()))
            .ok_or("config.json: ple_layer_ids holds a value that is not a whole number")?;
        let config = Self {
            hidden: uint("hidden_size")?,
            layers,
            layer_kinds,
            vocab: uint("vocab_size")?,
            eps: c
                .get("rms_norm_eps")
                .and_then(Value::as_f64)
                .unwrap_or(1e-6) as f32,
            hc_streams: uint("hc_count")?,
            hc_lowrank: uint("hc_lowrank")?,
            heads: uint("num_attention_heads")?,
            kv_heads: uint("num_key_value_heads")?,
            head_dim,
            rot_dim,
            rope_theta: rope_f64("rope_theta", 1e7),
            linear_key_heads: uint("linear_num_key_heads")?,
            linear_value_heads: uint("linear_num_value_heads")?,
            linear_key_dim: uint("linear_key_head_dim")?,
            linear_value_dim: uint("linear_value_head_dim")?,
            linear_conv_taps: uint("linear_conv_kernel_dim")?,
            experts: uint("num_experts")?,
            top_k: uint("num_experts_per_tok")?,
            moe_inter: uint("moe_intermediate_size")?,
            shared_inter: uint("shared_expert_intermediate_size")?,
            norm_topk_prob: c
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            ple_layer_ids,
            ple_embed_dim: uint_or("ple_embed_dim", 0)?,
            ple_conv_taps: uint_or("ple_conv_kernel_size", 0)?,
            ngram_size: uint_or("ngram_size", 0)?,
            heads_per_ngram: uint_or("heads_per_ngram", 0)?,
            // Qwen4MoeConfig defaults the seed to 1234, and the released
            // config.json leaves it out; the n-gram layer multipliers in the
            // checkpoint are built from that default.
            seed: c
                .get("seed")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_SEED),
            eos,
            ngram_vocab_base: uint_or("ngram_vocab_size_base", 0)?,
            ngram_vocab_divisor: uint_or("make_ngram_vocab_size_divisible_by", 1)?,
            ngram_shards: uint_or("split_ngram_parts", 1)?,
            indexer,
            max_positions: uint_or("max_position_embeddings", 0)?,
            tie_word_embeddings: c
                .get("tie_word_embeddings")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            mtp_layers: uint_or("mtp_num_hidden_layers", 0)?,
        };
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<(), String> {
        let positive = [
            ("hidden_size", self.hidden),
            ("hc_count", self.hc_streams),
            ("num_experts", self.experts),
            ("num_experts_per_tok", self.top_k),
            ("head_dim", self.head_dim),
            ("num_attention_heads", self.heads),
            ("num_key_value_heads", self.kv_heads),
        ];
        for (name, value) in positive {
            if value == 0 {
                return Err(format!("config.json: {name} is 0"));
            }
        }
        if self.top_k > self.experts {
            return Err(format!(
                "num_experts_per_tok {} is above num_experts {}",
                self.top_k, self.experts
            ));
        }
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(format!(
                "num_attention_heads {} is not a multiple of num_key_value_heads {}",
                self.heads, self.kv_heads
            ));
        }
        if self.rot_dim > self.head_dim || !self.rot_dim.is_multiple_of(2) {
            return Err(format!(
                "rotary dimension {} does not fit head_dim {}",
                self.rot_dim, self.head_dim
            ));
        }
        let ix = self.indexer;
        for (name, value) in [
            ("indexer_n_heads", ix.heads),
            ("indexer_head_dim", ix.head_dim),
            ("indexer_compress_ratio", ix.group),
            ("indexer_budget", ix.budget),
        ] {
            if value == 0 {
                return Err(format!("config.json: {name} is 0"));
            }
        }
        if !ix.budget.is_multiple_of(ix.group) {
            return Err(format!(
                "indexer_budget {} is not a multiple of indexer_compress_ratio {}",
                ix.budget, ix.group
            ));
        }
        if self.rot_dim > ix.head_dim {
            return Err(format!(
                "rotary dimension {} does not fit indexer_head_dim {}",
                self.rot_dim, ix.head_dim
            ));
        }
        for &l in &self.ple_layer_ids {
            if l == 0 || l > self.layers {
                return Err(format!(
                    "ple_layer_ids holds {l}, outside 1..={}",
                    self.layers
                ));
            }
        }
        if self.ple_layer_ids.len() > 1 {
            return Err("more than one n-gram layer is not built".to_string());
        }
        Ok(())
    }

    /// Whether layer `layer` runs the n-gram layer before its attention.
    #[must_use]
    pub fn has_ple(&self, layer: usize) -> bool {
        self.ple_layer_ids.contains(&(layer + 1))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const TINY: &str = r#"{"model_type":"qwen4_moe_text","hidden_size":128,"num_hidden_layers":4,
      "layer_types":["linear_attention","linear_attention","linear_attention","indexed_attention"],
      "vocab_size":256,"hc_count":4,"hc_lowrank":16,"num_attention_heads":1,"num_key_value_heads":1,
      "head_dim":256,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"rope_type":"default"},
      "linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":16,
      "linear_value_head_dim":16,"linear_conv_kernel_dim":4,"num_experts":8,"num_experts_per_tok":2,
      "moe_intermediate_size":16,"shared_expert_intermediate_size":16,"ple_layer_ids":[2],
      "ple_embed_dim":32,"ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":8,"seed":1234,
      "eos_token_id":1,"ngram_vocab_size_base":64,"make_ngram_vocab_size_divisible_by":512,
      "split_ngram_parts":128,"mtp_num_hidden_layers":0,"indexer_budget":2048,"hidden_act":"silu",
      "output_gate_type":"sigmoid"}"#;

    #[test]
    fn reads_the_tiny_config() {
        let c = Qwen4Config::from_json(TINY).unwrap();
        assert_eq!((c.hidden, c.rot_dim, c.top_k), (128, 64, 2));
        assert_eq!(c.layer_kinds[3], Qwen4LayerKind::Attention);
        assert!(c.has_ple(1) && !c.has_ple(0) && !c.has_ple(2));
        assert_eq!(c.rope_theta, 1e7);
        // The tiny config names only the budget; the other fields default.
        assert_eq!(
            c.indexer,
            Qwen4Indexer {
                heads: 4,
                head_dim: 256,
                group: 4,
                budget: 2048
            }
        );
        assert_eq!(c.dense_tokens(), 2051);
    }

    #[test]
    fn reads_the_real_config() {
        let c =
            Qwen4Config::from_json(include_str!("../tests/data/qwen4_real_config.json")).unwrap();
        assert_eq!(
            (c.hidden, c.layers, c.vocab, c.experts),
            (2048, 40, 248_320, 256)
        );
        assert_eq!((c.top_k, c.moe_inter, c.rot_dim), (8, 512, 64));
        assert_eq!(c.layer_kinds[3], Qwen4LayerKind::Attention);
        assert_eq!(c.layer_kinds[2], Qwen4LayerKind::Linear);
        assert_eq!(c.mtp_layers, 1);
        assert!(c.has_ple(1) && !c.has_ple(2));
        assert_eq!(
            (c.eos, c.ngram_shards, c.ple_embed_dim),
            (248_044, 128, 2048)
        );
        // The released config.json has no seed key; the default applies.
        assert_eq!(c.seed, 1234);
        assert_eq!(
            c.indexer,
            Qwen4Indexer {
                heads: 4,
                head_dim: 128,
                group: 4,
                budget: 2048
            }
        );
    }

    #[test]
    fn refuses_what_is_not_built() {
        let with = |from: &str, to: &str| Qwen4Config::from_json(&TINY.replace(from, to));
        let budget = with("\"indexer_budget\":2048", "\"indexer_budget\":2050");
        assert!(budget.unwrap_err().contains("indexer_budget"));
        let key_heads = with("\"indexer_budget\":2048", "\"indexer_kv_heads\":2");
        assert!(key_heads.unwrap_err().contains("indexer_kv_heads"));
        let rotary = with("\"indexer_budget\":2048", "\"indexer_head_dim\":32");
        assert!(rotary.unwrap_err().contains("indexer_head_dim"));
        let act = with("\"silu\"", "\"gelu\"");
        assert!(act.unwrap_err().contains("hidden_act"));
        let gate = with("\"sigmoid\"", "\"silu\"");
        assert!(gate.unwrap_err().contains("output_gate_type"));
        let kind = with("\"indexed_attention\"", "\"sliding_attention\"");
        assert!(kind.unwrap_err().contains("layer type"));
        assert!(Qwen4Config::from_json(&TINY.replace("qwen4_moe_text", "llama")).is_err());
    }
}
