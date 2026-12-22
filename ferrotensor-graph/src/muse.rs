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
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use std::sync::Arc;

/// Most tokens [`MuseModel::forward_last_row`] takes through the layers in one
/// pass: its buffers grow with the pass, by about half a megabyte a token for
/// the released model.
const PROMPT_PASS: usize = 4096;

/// Weights per scale and zero point in Meta's INT4 build.
pub const INT4_GROUP: usize = 256;

/// The token embedding table.
pub enum MuseEmbedding {
    /// A float table on the GPU, read back on each lookup (small models).
    Dense(Embedding),
    /// Meta's INT4 table kept on the host: 4-bit codes `[vocab, hidden / 2]`
    /// (the even column in the low nibble) with a scale and a fractional zero
    /// point per group of [`INT4_GROUP`] (`w = (q + offset) * scale`). A lookup
    /// decodes only its rows, rounded to bf16 as the released formula does,
    /// which gives back the trained values exactly.
    Int4 {
        /// The device the looked-up rows go to.
        ctx: Arc<WgpuContext>,
        /// Codes, two to a byte.
        codes: Vec<u8>,
        /// One scale per group, `[vocab, hidden / 256]`.
        scales: Vec<f32>,
        /// One zero point per group, the same shape.
        offsets: Vec<f32>,
        /// The embedding width.
        hidden: usize,
    },
}

/// `x` rounded to the nearest bf16, ties to even (finite values).
fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
}

impl MuseEmbedding {
    /// The rows of `ids` as `[1, ids.len(), hidden]`.
    pub fn forward(&self, ctx: &WgpuContext, engine: &ComputeEngine, ids: &[u32]) -> Tensor {
        let (arc, codes, scales, offsets, hidden) = match self {
            MuseEmbedding::Dense(e) => return e.forward(ctx, engine, ids),
            MuseEmbedding::Int4 {
                ctx,
                codes,
                scales,
                offsets,
                hidden,
            } => (ctx, codes, scales, offsets, *hidden),
        };
        let groups = hidden / INT4_GROUP;
        let mut out = Vec::with_capacity(ids.len() * hidden);
        for &id in ids {
            let row = id as usize;
            let bytes = &codes[row * hidden / 2..(row + 1) * hidden / 2];
            for i in 0..hidden {
                let byte = bytes[i / 2];
                let q = if i.is_multiple_of(2) {
                    byte & 15
                } else {
                    byte >> 4
                };
                let g = row * groups + i / INT4_GROUP;
                out.push(round_bf16((f32::from(q) + offsets[g]) * scales[g]));
            }
        }
        Tensor::frozen(
            arc.clone(),
            UnifiedTensor::new(ctx, &out, &[1, ids.len(), hidden]),
        )
    }
}

/// `parts`, each `[.., n]` for the rows of `x` (`[.., hidden]`), side by side
/// as `[.., sum of n]`, without a gradient.
fn join_columns(engine: &ComputeEngine, x: &Tensor, parts: &[Tensor]) -> Tensor {
    let width = |t: &Tensor| t.data.shape.last().copied().unwrap_or(0);
    let total = parts.iter().map(width).sum();
    let mut shape = x.data.shape.clone();
    let rows = shape.iter().product::<usize>() / width(x).max(1);
    if let Some(last) = shape.last_mut() {
        *last = total;
    }
    let out = UnifiedTensor::empty(&x.ctx, &shape);
    let mut first = 0;
    for part in parts {
        let bytes = width(part) * 4;
        for row in 0..rows {
            let to = (row * total + first) * 4;
            engine.copy_tensor_slice(&x.ctx, &part.data, row * bytes, &out, to, bytes);
        }
        first += width(part);
    }
    Tensor::frozen(x.ctx.clone(), out)
}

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
    /// Token embeddings: a float table, or Meta's INT4 table on the host.
    pub embed_tokens: MuseEmbedding,
    /// RMSNorm without weights after the embedding.
    pub embed_norm: RMSNorm,
    /// Decoder layers.
    pub layers: Vec<MuseBlock>,
    /// Final norm (weights `w`, not centered).
    pub norm: RMSNorm,
    /// Projection to the vocabulary (not tied to the embedding), as one weight,
    /// or in parts of whole output rows, in order, on a device whose storage
    /// bindings cannot hold it (4 bits of 202,048 rows are 0.69 GB).
    pub lm_head: Vec<Linear>,
    /// The factor the logits are multiplied by.
    pub output_multiplier: f32,
    /// The softcap of the logits, if any.
    pub logit_cap: Option<f32>,
}

/// Both passes run without a gradient graph, which would keep the buffers of
/// every layer alive until the pass ends.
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
        no_grad(|| self.head(engine, &self.blocks_output(ctx, engine, ids, pos, cache)))
    }

    /// The logits of the last of `ids` (one row of `vocab` values), as
    /// [`forward`](Self::forward) gives them, with the final norm and the head
    /// run on that position alone: a prompt is spared the vocabulary-sized
    /// product and the logits buffer of its other positions. The keys and
    /// values of all of `ids` still join `cache`, and with a cache a prompt of
    /// more than 4,096 tokens is read in parts of that size. `ids` must not be
    /// empty.
    pub fn forward_last_row(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: Option<&KVCache>,
    ) -> Tensor {
        self.forward_last_row_in_parts(ctx, engine, ids, pos, cache, PROMPT_PASS)
    }

    /// [`forward_last_row`](Self::forward_last_row) with at most `pass` tokens
    /// in one pass.
    #[doc(hidden)]
    pub fn forward_last_row_in_parts(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: Option<&KVCache>,
        pass: usize,
    ) -> Tensor {
        no_grad(|| {
            let (mut ids, mut pos) = (ids, pos);
            while cache.is_some() && ids.len() > pass.max(1) {
                let (part, rest) = ids.split_at(pass.max(1));
                self.blocks_output(ctx, engine, part, pos, cache);
                (ids, pos) = (rest, pos + part.len());
            }
            let x = self.blocks_output(ctx, engine, ids, pos, cache);
            let last = [ids.len().saturating_sub(1) as u32];
            // A single id has no other row to skip.
            if ids.len() < 2 {
                return self.head(engine, &x);
            }
            if let Some(row) = Tensor::gather_rows(&x, &last, engine) {
                return self.head(engine, &row);
            }
            let logits = self.head(engine, &x);
            Tensor::gather_rows(&logits, &last, engine).unwrap_or(logits)
        })
    }

    /// The embedding and every layer: hidden states `[1, seq, hidden]`.
    fn blocks_output(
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
        x
    }

    /// The final norm, the projection to the vocabulary and its factor.
    fn head(&self, engine: &ComputeEngine, x: &Tensor) -> Tensor {
        let x = self.norm.forward(engine, x);
        let logits = match &self.lm_head[..] {
            [whole] => whole.forward(engine, &x),
            parts => {
                let parts: Vec<Tensor> = parts.iter().map(|p| p.forward(engine, &x)).collect();
                join_columns(engine, &x, &parts)
            }
        };
        Tensor::scale(&logits, self.output_multiplier, engine)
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
