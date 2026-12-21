//! Muse Glimmer 1.5's text model, for inference.
//!
//! Each layer is `h = x + post_attn_norm(attn(input_norm(x)))` and then
//! `h + post_ff_norm(mlp(pre_ff_norm(h)))`. All four norms are "centered",
//! `x / rms(x) * (1 + w)`; the builder stores `1 + w` as the weight of an
//! ordinary RMSNorm (the sum is exact in f32, as in the reference, which adds in
//! f32 too). The attention is grouped-query attention with:
//! - an RMSNorm without weights on each query and key head, the query's
//!   carrying `qk_scale_factor` as its weight;
//! - RoPE on the layers whose `layer_rope_theta` is not 0, and no position
//!   encoding on the others;
//! - a sliding window on the sliding layers;
//! - an output gate ([`Attention::out_gate`]).
//!
//! The embedding is followed by an RMSNorm without weights, and the logits are
//! multiplied by `output_multiplier`. The softcap `cap * tanh(logits / cap)`
//! runs on the host ([`MuseModel::cap_logits`]); greedy decoding can skip it,
//! since it keeps the order of the logits.

use crate::{Attention, Embedding, KVCache, KVCacheLayer, Linear, RMSNorm, MLP};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

/// One decoder layer of Muse Glimmer.
pub struct MuseBlock {
    /// Norm before attention (`input_layernorm`, weights `1 + w`).
    pub input_norm: RMSNorm,
    /// Gated grouped-query attention.
    pub attn: Attention,
    /// Norm of the attention's output (`post_attention_layernorm`).
    pub post_attn_norm: RMSNorm,
    /// Norm before the feed-forward (`pre_feedforward_layernorm`).
    pub pre_ff_norm: RMSNorm,
    /// SwiGLU feed-forward.
    pub mlp: MLP,
    /// Norm of the feed-forward's output (`post_feedforward_layernorm`).
    pub post_ff_norm: RMSNorm,
}

impl MuseBlock {
    /// The layer on `x` (`[1, seq, hidden]`) whose first token is at `pos`.
    pub fn forward(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        pos: usize,
        cache: Option<&KVCacheLayer>,
    ) -> Tensor {
        let n = self.input_norm.forward(engine, x);
        let a = self.attn.forward(engine, &n, pos, cache, None);
        let h = Tensor::add(x, &self.post_attn_norm.forward(engine, &a), engine);
        let m = self.pre_ff_norm.forward(engine, &h);
        let f = self.mlp.forward(engine, &m);
        Tensor::add(&h, &self.post_ff_norm.forward(engine, &f), engine)
    }
}

/// Muse Glimmer's text model.
pub struct MuseModel {
    /// Token embeddings `[vocab, hidden]`. The lookup reads the table back
    /// from the GPU on each call, which suits small models and tests; the
    /// full model's 202,048-row table wants a host copy.
    pub embed_tokens: Embedding,
    /// RMSNorm without weights after the embedding.
    pub embed_norm: RMSNorm,
    /// Decoder layers.
    pub layers: Vec<MuseBlock>,
    /// Final norm (weights `w`, not centered).
    pub norm: RMSNorm,
    /// Projection to the vocabulary (not tied to the embedding).
    pub lm_head: Linear,
    /// The factor the logits are multiplied by.
    pub output_multiplier: f32,
    /// The softcap of the logits, if any.
    pub logit_cap: Option<f32>,
}

impl MuseModel {
    /// Logits `[1, seq, vocab]` for `ids`, the first at position `pos`, times
    /// `output_multiplier` and before the softcap. With `cache`, the keys and
    /// values are written at `pos` and attention reads the cache.
    pub fn forward(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: Option<&KVCache>,
    ) -> Tensor {
        let x = self.embed_tokens.forward(ctx, engine, ids);
        let mut x = self.embed_norm.forward(engine, &x);
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(engine, &x, pos, cache.map(|c| &c.layers[i]));
        }
        let x = self.norm.forward(engine, &x);
        Tensor::scale(
            &self.lm_head.forward(engine, &x),
            self.output_multiplier,
            engine,
        )
    }

    /// Applies the softcap in place to logits read back from
    /// [`forward`](Self::forward); without a cap they are left as they are.
    pub fn cap_logits(&self, logits: &mut [f32]) {
        if let Some(cap) = self.logit_cap {
            for v in logits {
                *v = cap * (*v / cap).tanh();
            }
        }
    }

    /// A KV cache of `max_seq` positions, f32, one layer per decoder layer.
    pub fn new_kv_cache(&self, ctx: &WgpuContext, max_seq: usize) -> KVCache {
        KVCache {
            layers: self
                .layers
                .iter()
                .map(|l| {
                    let shape = [1, max_seq, l.attn.num_kv_heads * l.attn.head_dim];
                    KVCacheLayer {
                        key: UnifiedTensor::zeros(ctx, &shape),
                        value: UnifiedTensor::zeros(ctx, &shape),
                    }
                })
                .collect(),
        }
    }
}
