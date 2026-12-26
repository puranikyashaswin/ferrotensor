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
//!
//! The INT4 build's projections that read the same input are stored as one
//! matrix each ([`MuseJoined`]), and the steps between the products run as
//! few kernels as they can: one splits the joined row into normalised and
//! rotated heads and writes the cache, and one takes the norm after a sublayer,
//! the residual sum and the norm before the next sublayer.

use crate::paged::{LayerShape, LayerStep, PagedModel, Step};
use crate::{Attention, Embedding, KVCache, KVCacheLayer, Linear, RMSNorm, MLP};
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    AttentionOptions, ComputeEngine, MuseHeads, MuseRows, PagedHeads, UnifiedTensor, WgpuContext,
};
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
pub(crate) fn join_columns(engine: &ComputeEngine, x: &Tensor, parts: &[Tensor]) -> Tensor {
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

/// The projections of a layer that read the same input, side by side in one
/// weight. A layer that has them keeps no other copy: the projections of its
/// [`Attention`] and [`MLP`] that stand here are placeholders.
pub struct MuseJoined {
    /// `[hidden, q + k + v + gate]`: the attention's four input projections.
    pub qkvg: Linear,
    /// `[hidden, 2 * intermediate]`, the feed-forward's gate and then its up
    /// projection; `None` where one storage binding cannot hold both, and the
    /// layer keeps the two.
    pub gate_up: Option<Linear>,
    /// The factor on the normalised query heads (`qk_scale_factor`).
    pub q_scale: f32,
    /// The weights of the norms of the query and key heads, `[2, head_dim]`: that
    /// factor and ones.
    pub norms: UnifiedTensor,
    /// The epsilon of the query and key norms.
    pub eps: f32,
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
    /// The joined projections, for the INT4 build.
    pub joined: Option<MuseJoined>,
}

/// `[x + post(a), pre(x + post(a))]`, with the end of the sublayer that gave `a`
/// and the start of the next in one kernel where the device builds it.
#[expect(
    clippy::panic,
    reason = "the builder checks the norms' sizes, and the forward pass returns no Result"
)]
fn sandwich(
    engine: &ComputeEngine,
    [a, x]: [&Tensor; 2],
    post: &RMSNorm,
    pre: &RMSNorm,
) -> [Tensor; 2] {
    let ctx = &x.ctx;
    let shape = &x.data.shape;
    let n = shape.last().copied().unwrap_or(0);
    let fused = n.is_multiple_of(4) && post.bias.is_none() && pre.bias.is_none();
    if !fused || !engine.muse_layer_ready(ctx) {
        let sum = Tensor::add(x, &post.forward(engine, a), engine);
        let normed = pre.forward(engine, &sum);
        return [sum, normed];
    }
    let rows = shape.iter().product::<usize>() / n.max(1);
    let (sum, normed) = (
        UnifiedTensor::empty(ctx, shape),
        UnifiedTensor::empty(ctx, shape),
    );
    engine
        .muse_sandwich(
            ctx,
            [&a.data, &x.data, &sum, &normed],
            (&post.weight.data, post.eps),
            (&pre.weight.data, pre.eps),
            (rows, n),
        )
        .unwrap_or_else(|e| panic!("the norms around a residual sum: {e}"));
    [sum, normed].map(|t| Tensor::frozen(ctx.clone(), t))
}

/// Where the keys and values of a pass go and what its rows see.
#[derive(Clone, Copy)]
enum Past<'a> {
    /// The rows follow each other from a position on, against a cache in one piece
    /// or against themselves alone.
    Run(usize, Option<&'a KVCacheLayer>),
    /// The rows are those of a step over a cache in pages.
    Pages(LayerStep<'a>),
}

impl MuseBlock {
    /// The layer on `x` (`[1, seq, hidden]`), whose first token is at `pos`,
    /// given `normed`, its [`input_norm`](Self::input_norm) of `x`: the output
    /// and `next` of it, which is what the next layer or the head starts from.
    pub fn forward(
        &self,
        engine: &ComputeEngine,
        rows: [&Tensor; 2],
        next: &RMSNorm,
        pos: usize,
        cache: Option<&KVCacheLayer>,
    ) -> [Tensor; 2] {
        self.forward_with(engine, rows, next, Past::Run(pos, cache))
    }

    fn forward_with(
        &self,
        engine: &ComputeEngine,
        [x, normed]: [&Tensor; 2],
        next: &RMSNorm,
        past: Past<'_>,
    ) -> [Tensor; 2] {
        let a = match (&self.joined, past) {
            (Some(joined), Past::Run(pos, cache)) => {
                self.joined_attention(engine, joined, normed, pos, cache)
            }
            (Some(joined), Past::Pages(step)) => {
                self.joined_attention_paged(engine, joined, normed, step)
            }
            (None, Past::Run(pos, cache)) => self.attn.forward(engine, normed, pos, cache, None),
            (None, Past::Pages(step)) => self.attn.forward_paged(engine, normed, step),
        };
        let [h, m] = sandwich(engine, [&a, x], &self.post_attn_norm, &self.pre_ff_norm);
        let f = match self.joined.as_ref().and_then(|j| j.gate_up.as_ref()) {
            Some(gate_up) => self.joined_feed_forward(engine, gate_up, &m),
            None => self.mlp.forward(engine, &m),
        };
        sandwich(engine, [&f, &h], &self.post_ff_norm, next)
    }

    /// The gated attention of `normed` through the joined weight.
    #[expect(
        clippy::panic,
        reason = "a cache without room for the tokens is a caller error; the forward pass returns no Result"
    )]
    fn joined_attention(
        &self,
        engine: &ComputeEngine,
        joined: &MuseJoined,
        normed: &Tensor,
        pos: usize,
        cache: Option<&KVCacheLayer>,
    ) -> Tensor {
        let (ctx, attn) = (&normed.ctx, &self.attn);
        let seq = normed.data.shape[1];
        let rows = MuseRows {
            head_dim: attn.head_dim,
            q_heads: attn.n_heads,
            kv_heads: attn.num_kv_heads,
            rows: seq,
        };
        // Without a cache the keys and values of this pass get one of their own.
        let own;
        let (cache, cache_row) = match cache {
            Some(cache) => (cache, pos),
            None => {
                let shape = [1, seq, rows.kv_width()];
                own = KVCacheLayer {
                    key: UnifiedTensor::empty(ctx, &shape),
                    value: UnifiedTensor::empty(ctx, &shape),
                };
                (&own, 0)
            }
        };
        let heads = MuseHeads {
            pos,
            cache_row,
            theta: attn.rope.then_some(attn.rope_theta),
            q_scale: joined.q_scale,
            k_scale: 1.0,
            eps: joined.eps,
        };
        let row = joined.qkvg.forward(engine, normed);
        let shape = [1, seq, rows.q_width()];
        let q = UnifiedTensor::empty(ctx, &shape);
        engine
            .muse_qkv_split(
                ctx,
                &row.data,
                (&rows, &heads),
                &q,
                (&cache.key, &cache.value),
            )
            .unwrap_or_else(|e| panic!("the split of the joined projections: {e}"));
        let by_head =
            |t: &UnifiedTensor, heads: usize| t.reshaped(&[1, t.shape[1], heads, attn.head_dim]);
        let attended = UnifiedTensor::empty(ctx, &[1, seq, attn.n_heads, attn.head_dim]);
        engine.flash_attention_inference(
            ctx,
            [
                &by_head(&q, attn.n_heads),
                &by_head(&cache.key, attn.num_kv_heads),
                &by_head(&cache.value, attn.num_kv_heads),
                &attended,
            ],
            &AttentionOptions {
                causal: true,
                causal_offset: cache_row as u32,
                window: attn.window.unwrap_or(0),
                ..AttentionOptions::default()
            },
        );
        let gated = UnifiedTensor::empty(ctx, &shape);
        engine
            .muse_gate(ctx, &attended, (&row.data, &rows), &gated)
            .unwrap_or_else(|e| panic!("the gate of the attention: {e}"));
        attn.o_proj
            .forward(engine, &Tensor::frozen(ctx.clone(), gated))
    }

    /// [`joined_attention`](Self::joined_attention) of the rows of a step over a cache
    /// in pages.
    #[expect(
        clippy::panic,
        reason = "the cache is made for the model's layers, and the forward pass returns no Result"
    )]
    fn joined_attention_paged(
        &self,
        engine: &ComputeEngine,
        joined: &MuseJoined,
        normed: &Tensor,
        LayerStep { rows, cache, .. }: LayerStep<'_>,
    ) -> Tensor {
        let (ctx, attn) = (&normed.ctx, &self.attn);
        let layout = MuseRows {
            head_dim: attn.head_dim,
            q_heads: attn.n_heads,
            kv_heads: attn.num_kv_heads,
            rows: rows.len(),
        };
        let heads = PagedHeads {
            width: layout.width(),
            first: 0,
            q_heads: attn.n_heads,
            kv_heads: attn.num_kv_heads,
            theta: attn.rope.then_some(attn.rope_theta),
            norms: &joined.norms,
            eps: joined.eps,
        };
        let row = joined.qkvg.forward(engine, normed);
        let shape = [1, rows.len(), layout.q_width()];
        let q = UnifiedTensor::empty(ctx, &shape);
        let (k, v) = (&cache.key, &cache.value);
        engine
            .paged_split_heads(ctx, rows, &row.data, &heads, Some(&q), (k, v))
            .unwrap_or_else(|e| panic!("the split of the joined projections: {e}"));
        let attended = UnifiedTensor::empty(ctx, &shape);
        engine
            .paged_attention(ctx, rows, &q, (k, v, attn.num_kv_heads), &attended)
            .unwrap_or_else(|e| panic!("the attention over pages: {e}"));
        let gated = UnifiedTensor::empty(ctx, &shape);
        engine
            .muse_gate(ctx, &attended, (&row.data, &layout), &gated)
            .unwrap_or_else(|e| panic!("the gate of the attention: {e}"));
        attn.o_proj
            .forward(engine, &Tensor::frozen(ctx.clone(), gated))
    }

    /// The SwiGLU feed-forward of `m` through the joined weight `gate_up`.
    #[expect(
        clippy::panic,
        reason = "the builder checks the weights' sizes, and the forward pass returns no Result"
    )]
    fn joined_feed_forward(&self, engine: &ComputeEngine, gate_up: &Linear, m: &Tensor) -> Tensor {
        let ctx = &m.ctx;
        let (seq, inter) = (m.data.shape[1], gate_up.out_features() / 2);
        let both = gate_up.forward(engine, m);
        let hidden = UnifiedTensor::empty(ctx, &[1, seq, inter]);
        engine
            .silu_gate_split(ctx, &both.data, &hidden, (seq, inter))
            .unwrap_or_else(|e| panic!("the split of the feed-forward's gate: {e}"));
        self.mlp
            .down_proj
            .forward(engine, &Tensor::frozen(ctx.clone(), hidden))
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
    /// [`forward`](Self::forward) gives them, with the head run on that
    /// position alone: a prompt is spared the vocabulary-sized product and the
    /// logits buffer of its other positions. The keys and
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

    /// The pass through the layers alone: the output of the final norm for `ids`,
    /// the first at position `pos`, which [`logits`](Self::logits) projects to the
    /// vocabulary, and the outputs of the layers `keep` (indices from 0, in
    /// ascending order), which a draft head reads. All are `[1, seq, hidden]`. The
    /// whole of `ids` runs in one pass.
    pub fn hidden_states(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: Option<&KVCache>,
        keep: &[usize],
    ) -> (Tensor, Vec<Tensor>) {
        no_grad(|| self.run_layers(ctx, engine, ids, pos, cache, keep))
    }

    /// The logits of `normed`, outputs of the final norm, as
    /// [`forward`](Self::forward) gives them.
    pub fn logits(&self, engine: &ComputeEngine, normed: &Tensor) -> Tensor {
        no_grad(|| self.head(engine, normed))
    }

    /// The embedding, every layer and the final norm: `[1, seq, hidden]`.
    fn blocks_output(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: Option<&KVCache>,
    ) -> Tensor {
        self.run_layers(ctx, engine, ids, pos, cache, &[]).0
    }

    /// [`hidden_states`](Self::hidden_states) under whatever gradient mode the
    /// caller set.
    fn run_layers(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: Option<&KVCache>,
        keep: &[usize],
    ) -> (Tensor, Vec<Tensor>) {
        let past = |i: usize| Past::Run(pos, cache.map(|c| &c.layers[i]));
        self.run_layers_with(ctx, engine, ids, past, keep)
    }

    /// The layers on the embeddings of `ids`, layer `i` with the cache `past(i)`.
    fn run_layers_with<'a>(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
        past: impl Fn(usize) -> Past<'a>,
        keep: &[usize],
    ) -> (Tensor, Vec<Tensor>) {
        let x = self.embedded(ctx, engine, ids);
        let ([_, normed], kept) = self.run_on(engine, x, past, keep);
        (normed, kept)
    }

    /// The embeddings of `ids` as the first layer takes them.
    pub(crate) fn embedded(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        ids: &[u32],
    ) -> Tensor {
        let x = self.embed_tokens.forward(ctx, engine, ids);
        self.embed_norm.forward(engine, &x)
    }

    /// The layers on `x`, layer `i` with the cache `past(i)`: the output of the last as it
    /// is and through the final norm, and the outputs of the layers `keep`.
    fn run_on<'a>(
        &self,
        engine: &ComputeEngine,
        mut x: Tensor,
        past: impl Fn(usize) -> Past<'a>,
        keep: &[usize],
    ) -> ([Tensor; 2], Vec<Tensor>) {
        // The norm that follows layer `i`: the next layer's first, or the final one.
        let after = |i: usize| self.layers.get(i).map_or(&self.norm, |l| &l.input_norm);
        let mut normed = after(0).forward(engine, &x);
        let mut kept = Vec::with_capacity(keep.len());
        for (i, layer) in self.layers.iter().enumerate() {
            [x, normed] = layer.forward_with(engine, [&x, &normed], after(i + 1), past(i));
            if keep.contains(&i) {
                kept.push(x.clone());
            }
            // The GPU starts on the first layer while the host records the rest.
            if i == 0 {
                x.ctx.flush();
            }
        }
        ([x, normed], kept)
    }

    /// The projection of normed hidden states to the vocabulary, and its factor.
    fn head(&self, engine: &ComputeEngine, x: &Tensor) -> Tensor {
        Tensor::scale(
            &self.unscaled_logits(engine, x),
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

impl MuseModel {
    /// The layers on the rows of a step over a cache in pages: the output of the final
    /// norm, and the outputs of the layers `keep`, as
    /// [`hidden_states`](Self::hidden_states) gives them.
    pub(crate) fn step_states(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        keep: &[usize],
    ) -> (Tensor, Vec<Tensor>) {
        let past = |i: usize| Past::Pages(step.layer(i));
        self.run_layers_with(self.device(), engine, ids, past, keep)
    }

    /// The layers on the rows `x` of a step, for a part of the model whose first layer is
    /// layer `first` of the whole: their output, as it is and through the final norm.
    pub(crate) fn step_on(
        &self,
        engine: &ComputeEngine,
        x: Tensor,
        step: Step<'_>,
        first: usize,
    ) -> [Tensor; 2] {
        let past = |i: usize| Past::Pages(step.layer(first + i));
        self.run_on(engine, x, past, &[]).0
    }

    /// The logits of the rows `outputs` of the `rows` rows `normed`, outputs of the
    /// final norm: a prompt is spared the vocabulary-sized product of its other rows.
    pub(crate) fn step_logits(
        &self,
        engine: &ComputeEngine,
        normed: Tensor,
        (rows, outputs): (usize, &[u32]),
    ) -> Tensor {
        if outputs.len() == rows {
            return self.head(engine, &normed);
        }
        match Tensor::gather_rows(&normed, outputs, engine) {
            Some(picked) => self.head(engine, &picked),
            None => normed,
        }
    }

    /// The projection of normed rows to the vocabulary without the output multiplier.
    pub(crate) fn unscaled_logits(&self, engine: &ComputeEngine, x: &Tensor) -> Tensor {
        match &self.lm_head[..] {
            [whole] => whole.forward(engine, x),
            parts => {
                let parts: Vec<Tensor> = parts.iter().map(|p| p.forward(engine, x)).collect();
                join_columns(engine, x, &parts)
            }
        }
    }
}

impl PagedModel for MuseModel {
    fn device(&self) -> &Arc<WgpuContext> {
        &self.norm.weight.ctx
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        Ok(self.layers.iter().map(|l| l.attn.shape()).collect())
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        let normed = self.step_states(engine, ids, step, &[]).0;
        Ok(self.step_logits(engine, normed, (ids.len(), outputs)))
    }

    fn logit_cap(&self) -> Option<f32> {
        self.logit_cap
    }
}
