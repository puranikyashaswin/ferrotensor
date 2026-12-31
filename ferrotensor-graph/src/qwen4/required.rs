//! The tensors the decode loop reads, by pack name and shape.
//!
//! [`required_tensors`] is the list that a checkpoint or a pack must satisfy
//! for [`super::Qwen4Model`] to build: the tests check it against the
//! headers of the real checkpoint, and against the names the model asks a
//! source for.

use super::ngram::NgramHasher;
use super::{NgramConfig, Qwen4Error};
use ferrotensor_loader::qwen4_config::{Qwen4Config, Qwen4LayerKind};

/// A tensor the model reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// Pack name.
    pub name: String,
    /// Dimensions as the checkpoint stores them.
    pub shape: Vec<usize>,
    /// Whether the first dimension may be larger (the shards of the n-gram
    /// table only have to hold enough rows together).
    pub first_dim_at_least: bool,
}

impl TensorSpec {
    fn new(name: impl Into<String>, shape: &[usize]) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
            first_dim_at_least: false,
        }
    }

    /// Whether a tensor of `shape` is what the model needs.
    #[must_use]
    pub fn accepts(&self, shape: &[usize]) -> bool {
        if self.first_dim_at_least {
            shape.len() == self.shape.len()
                && shape.first() >= self.shape.first()
                && shape[1..] == self.shape[1..]
        } else {
            shape == self.shape
        }
    }
}

/// Every tensor the decode loop reads, except the routed experts (their
/// geometry is `experts` of `moe_inter` by `hidden`, in every layer).
///
/// # Errors
///
/// Returns a [`Qwen4Error`] when the settings of the n-gram layer do not fit.
pub fn required_tensors(config: &Qwen4Config) -> Result<Vec<TensorSpec>, Qwen4Error> {
    let (hidden, streams, lowrank) = (config.hidden, config.hc_streams, config.hc_lowrank);
    let wide = streams * hidden;
    let mut out = vec![TensorSpec::new(
        "model.embed_tokens.weight",
        &[config.vocab, hidden],
    )];
    out.push(TensorSpec::new(
        if config.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        },
        &[config.vocab, hidden],
    ));
    let hc = |out: &mut Vec<TensorSpec>, name: &str, inject: bool| {
        out.push(TensorSpec::new(format!("{name}.hc_norm.weight"), &[wide]));
        out.push(TensorSpec::new(
            format!("{name}.input_mix_weight_down.weight"),
            &[lowrank, wide],
        ));
        out.push(TensorSpec::new(
            format!("{name}.input_mix_weight_up.weight"),
            &[wide, lowrank],
        ));
        if inject {
            out.push(TensorSpec::new(
                format!("{name}.block_inject_weight.weight"),
                &[streams, wide],
            ));
        }
    };
    hc(&mut out, "model.hyper_connection_mixer", false);
    for l in 0..config.layers {
        let p = format!("model.layers.{l}");
        hc(&mut out, &format!("{p}.attn_hyper_connection"), true);
        hc(&mut out, &format!("{p}.mlp_hyper_connection"), true);
        match config.layer_kinds[l] {
            Qwen4LayerKind::Linear => {
                let key = config.linear_key_heads * config.linear_key_dim;
                let value = config.linear_value_heads * config.linear_value_dim;
                let vheads = config.linear_value_heads;
                let a = format!("{p}.linear_attn");
                out.extend([
                    TensorSpec::new(
                        format!("{a}.in_proj_qkv.weight"),
                        &[2 * key + value, hidden],
                    ),
                    TensorSpec::new(format!("{a}.in_proj_z.weight"), &[value, hidden]),
                    TensorSpec::new(format!("{a}.in_proj_b.weight"), &[vheads, hidden]),
                    TensorSpec::new(format!("{a}.in_proj_a.weight"), &[vheads, hidden]),
                    TensorSpec::new(
                        format!("{a}.conv1d.weight"),
                        &[2 * key + value, 1, config.linear_conv_taps],
                    ),
                    TensorSpec::new(format!("{a}.A_log"), &[vheads]),
                    TensorSpec::new(format!("{a}.dt_bias"), &[vheads]),
                    TensorSpec::new(format!("{a}.norm.weight"), &[config.linear_value_dim]),
                    TensorSpec::new(format!("{a}.out_proj.weight"), &[hidden, value]),
                ]);
            }
            Qwen4LayerKind::Attention => {
                let (heads, kv, dim) = (config.heads, config.kv_heads, config.head_dim);
                let a = format!("{p}.self_attn");
                out.extend([
                    TensorSpec::new(format!("{a}.q_proj.weight"), &[heads * 2 * dim, hidden]),
                    TensorSpec::new(format!("{a}.k_proj.weight"), &[kv * dim, hidden]),
                    TensorSpec::new(format!("{a}.v_proj.weight"), &[kv * dim, hidden]),
                    TensorSpec::new(format!("{a}.o_proj.weight"), &[hidden, heads * dim]),
                    TensorSpec::new(format!("{a}.q_norm.weight"), &[dim]),
                    TensorSpec::new(format!("{a}.k_norm.weight"), &[dim]),
                ]);
            }
        }
        let m = format!("{p}.mlp");
        let shared = config.shared_inter;
        out.extend([
            TensorSpec::new(
                format!("{m}.shared_expert.gate_proj.weight"),
                &[shared, hidden],
            ),
            TensorSpec::new(
                format!("{m}.shared_expert.up_proj.weight"),
                &[shared, hidden],
            ),
            TensorSpec::new(
                format!("{m}.shared_expert.down_proj.weight"),
                &[hidden, shared],
            ),
            TensorSpec::new(format!("{m}.gate.weight"), &[config.experts, hidden]),
            TensorSpec::new(format!("{m}.shared_expert_gate.weight"), &[1, hidden]),
        ]);
        if config.has_ple(l) {
            let ngram = NgramConfig::from_model(config, l);
            let padded = NgramHasher::new(&ngram)?.padded_rows();
            let e = ngram.embed_dim;
            let ple = format!("{p}.ple");
            out.extend([
                TensorSpec::new(format!("{ple}.key_proj.weight"), &[wide, e]),
                TensorSpec::new(format!("{ple}.value_proj.weight"), &[hidden, e]),
                TensorSpec::new(format!("{ple}.norm_key.weight"), &[wide]),
                TensorSpec::new(format!("{ple}.norm_query.weight"), &[wide]),
                TensorSpec::new(format!("{ple}.norm_conv.weight"), &[wide]),
                TensorSpec::new(format!("{ple}.conv1d.weight"), &[wide, 1, ngram.conv_taps]),
            ]);
            let shards = config.ngram_shards.max(1);
            for s in 0..shards {
                out.push(TensorSpec {
                    name: format!("{ple}.ple_embedding.ngram_embedding.shard_{s}.weight"),
                    shape: vec![padded.div_ceil(shards), ngram.row_dim()],
                    first_dim_at_least: true,
                });
            }
        }
    }
    Ok(out)
}

/// The tensors of the indexers, which only a sequence of more than
/// [`dense_tokens`](Qwen4Config::dense_tokens) needs.
pub(super) fn indexer_tensors(config: &Qwen4Config) -> Vec<TensorSpec> {
    let ix = config.indexer;
    let of_layer = |l: usize| {
        let name = |part: &str| format!("model.layers.{l}.self_attn.indexer.{part}.weight");
        let outputs = (ix.heads + 1) * ix.head_dim;
        [
            TensorSpec::new(name("index_qk_proj"), &[outputs, config.hidden]),
            TensorSpec::new(name("q_layernorm"), &[ix.head_dim]),
            TensorSpec::new(name("k_layernorm"), &[ix.head_dim]),
        ]
    };
    let attends = |l: &usize| config.layer_kinds[*l] == Qwen4LayerKind::Attention;
    (0..config.layers)
        .filter(attends)
        .flat_map(of_layer)
        .collect()
}
