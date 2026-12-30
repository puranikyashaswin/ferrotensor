//! Muse Glimmer 1.5's text model, for inference.
//!
//! Each layer is `h = x + post_attn_norm(attn(input_norm(x)))` and then
//! `h + post_ff_norm(mlp(pre_ff_norm(h)))`. All four norms are "centered",
//! `x / rms(x) * (1 + w)`; the builder stores `1 + w` as the weight of an
//! ordinary RMSNorm (the sum is exact in f32, as in the reference, which adds in
//! f32 too). The attention is grouped-query attention with:
//! - an RMSNorm without weights on each query and key head, and a factor on the
//!   query's (`qk_scale_factor`);
//! - RoPE on the layers whose `layer_rope_theta` is not 0, and no position
//!   encoding on the others;
//! - a sliding window on the sliding layers;
//! - a gate: its output is multiplied by `sigmoid(gate_proj(x))`, `x` being the
//!   attention's input, before the output projection.
//!
//! The embedding is followed by an RMSNorm without weights, and the logits are
//! multiplied by `output_multiplier`. The softcap `cap * tanh(logits / cap)`
//! runs on the host ([`MuseModel::cap_logits`]); greedy decoding can skip it,
//! since it keeps the order of the logits.
//!
//! The projections that read the same input are stored as one matrix, and the
//! steps between the products run as few kernels as they can: one splits the
//! joined row into normalised and rotated heads and writes the cache, and one takes
//! the norm after a sublayer, the residual sum and the norm before the next one.

use crate::paged::{LayerShape, LayerStep, PagedModel, Step};
use crate::{KVCache, KVCacheLayer, Linear, RMSNorm};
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

/// The rows of the token embedding table, which stay on the host.
pub(crate) enum MuseTable {
    /// `[vocab, hidden]`.
    Float(Vec<f32>),
    /// Meta's INT4 table: `w = (code + offset) * scale`. A lookup decodes only its
    /// rows, rounded to bf16 as the released formula does, which gives back the
    /// trained values exactly.
    Int4 {
        /// 4-bit codes `[vocab, hidden / 2]`, the even column in the low nibble.
        codes: Vec<u8>,
        /// One scale per [`INT4_GROUP`] columns, `[vocab, hidden / 256]`.
        scales: Vec<f32>,
        /// One fractional zero point per group, the same shape.
        offsets: Vec<f32>,
    },
}

/// The token embedding table.
pub struct MuseEmbedding {
    /// The device the looked-up rows go to.
    pub(crate) ctx: Arc<WgpuContext>,
    /// Rows of the table.
    pub(crate) vocab: usize,
    /// Values of a row.
    pub(crate) hidden: usize,
    /// The rows.
    pub(crate) table: MuseTable,
}

/// `x` rounded to the nearest bf16, ties to even (finite values).
fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
}

impl MuseEmbedding {
    /// The rows of `ids` as `[1, ids.len(), hidden]`.
    ///
    /// # Errors
    /// A sentence when a token id is outside the table.
    pub fn forward(&self, ids: &[u32]) -> Result<Tensor, String> {
        let (vocab, hidden) = (self.vocab, self.hidden);
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(format!(
                "token id {bad} is outside the embedding table of {vocab} rows"
            ));
        }
        let mut out = Vec::with_capacity(ids.len() * hidden);
        for row in ids.iter().map(|&id| id as usize) {
            match &self.table {
                MuseTable::Float(values) => {
                    out.extend_from_slice(&values[row * hidden..][..hidden]);
                }
                MuseTable::Int4 {
                    codes,
                    scales,
                    offsets,
                } => {
                    let groups = hidden / INT4_GROUP;
                    let codes = &codes[row * hidden / 2..][..hidden / 2];
                    out.extend((0..hidden).map(|i| {
                        let code = codes[i / 2] >> (4 * (i % 2)) & 15;
                        let group = row * groups + i / INT4_GROUP;
                        round_bf16((f32::from(code) + offsets[group]) * scales[group])
                    }));
                }
            }
        }
        Ok(Tensor::frozen(
            self.ctx.clone(),
            UnifiedTensor::new(&self.ctx, &out, &[1, ids.len(), hidden]),
        ))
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

/// `silu(gate) * up` of the rows `m` (`[1, rows, hidden]`), with the gate and the up
/// projection as one weight or as two.
pub(crate) fn gated_up(
    engine: &ComputeEngine,
    gate_up: &[Linear],
    m: &Tensor,
) -> Result<Tensor, String> {
    match gate_up {
        [both] => {
            let (rows, inter) = (m.data.shape[1], both.out_features() / 2);
            let both = both.forward(engine, m);
            let out = UnifiedTensor::empty(&m.ctx, &[1, rows, inter]);
            engine
                .silu_gate_split(&m.ctx, &both.data, &out, (rows, inter))
                .map_err(|e| format!("the split of the feed-forward's gate: {e}"))?;
            Ok(Tensor::frozen(m.ctx.clone(), out))
        }
        [gate, up] => {
            let gate = Tensor::silu(&gate.forward(engine, m), engine);
            Ok(Tensor::mul(&gate, &up.forward(engine, m), engine))
        }
        other => Err(format!(
            "a feed-forward has a gate and an up projection, not {} weights",
            other.len()
        )),
    }
}

/// One decoder layer of Muse Glimmer.
pub struct MuseBlock {
    /// Norm before attention (`input_layernorm`, weights `1 + w`).
    pub input_norm: RMSNorm,
    /// The heads of the attention and its window.
    pub attention: LayerShape,
    /// The RoPE base, or `None` for a layer without position encoding.
    pub rope_theta: Option<f32>,
    /// `[hidden, q + k + v + gate]`: the attention's four input projections side by
    /// side.
    pub qkvg: Linear,
    /// The factor on the normalised query heads (`qk_scale_factor`).
    pub q_scale: f32,
    /// `[2, head_dim]`: that factor and ones, as the weights of the norms of the query
    /// and key heads.
    pub head_norms: UnifiedTensor,
    /// The attention's output projection.
    pub o_proj: Linear,
    /// Norm of the attention's output (`post_attention_layernorm`).
    pub post_attn_norm: RMSNorm,
    /// Norm before the feed-forward (`pre_feedforward_layernorm`).
    pub pre_ff_norm: RMSNorm,
    /// The feed-forward's gate and then its up projection as one weight
    /// `[hidden, 2 * intermediate]`, or the two apart where one storage binding
    /// cannot hold both.
    pub gate_up: Vec<Linear>,
    /// The feed-forward's output projection.
    pub down_proj: Linear,
    /// Norm of the feed-forward's output (`post_feedforward_layernorm`).
    pub post_ff_norm: RMSNorm,
}

/// `[x + post(a), pre(x + post(a))]`: the end of the sublayer that gave `a` and the
/// start of the next.
fn sandwich(
    engine: &ComputeEngine,
    [a, x]: [&Tensor; 2],
    post: &RMSNorm,
    pre: &RMSNorm,
) -> Result<[Tensor; 2], String> {
    let (ctx, shape) = (&x.ctx, &x.data.shape);
    let n = shape.last().copied().unwrap_or(0);
    let rows = shape.iter().product::<usize>() / n.max(1);
    let [sum, normed] = [(); 2].map(|()| UnifiedTensor::empty(ctx, shape));
    engine
        .muse_sandwich(
            ctx,
            [&a.data, &x.data, &sum, &normed],
            (&post.weight.data, post.eps),
            (&pre.weight.data, pre.eps),
            (rows, n),
        )
        .map_err(|e| format!("the norms around a residual sum: {e}"))?;
    Ok([sum, normed].map(|t| Tensor::frozen(ctx.clone(), t)))
}

/// Where the keys and values of a pass go and what its rows see.
#[derive(Clone, Copy)]
enum Past<'a> {
    /// The rows follow each other from a position on, against a cache in one piece.
    Run(usize, &'a KVCacheLayer),
    /// The rows are those of a step over a cache in pages.
    Pages(LayerStep<'a>),
}

impl MuseBlock {
    /// The layer on `x`, whose [`input_norm`](Self::input_norm) gave `normed`: its
    /// output, and that through the norm `next`.
    fn forward(
        &self,
        engine: &ComputeEngine,
        [x, normed]: [&Tensor; 2],
        next: &RMSNorm,
        past: Past<'_>,
    ) -> Result<[Tensor; 2], String> {
        let a = self.attend(engine, normed, past)?;
        let [h, m] = sandwich(engine, [&a, x], &self.post_attn_norm, &self.pre_ff_norm)?;
        let f = self
            .down_proj
            .forward(engine, &gated_up(engine, &self.gate_up, &m)?);
        sandwich(engine, [&f, &h], &self.post_ff_norm, next)
    }

    /// The gated attention of `normed`.
    fn attend(
        &self,
        engine: &ComputeEngine,
        normed: &Tensor,
        past: Past<'_>,
    ) -> Result<Tensor, String> {
        let ctx = &normed.ctx;
        let LayerShape {
            heads,
            kv_heads,
            head_dim,
            window,
            ..
        } = self.attention;
        let layout = MuseRows {
            head_dim,
            q_heads: heads,
            kv_heads,
            rows: normed.data.shape[1],
        };
        let row = self.qkvg.forward(engine, normed);
        let shape = [1, layout.rows, layout.q_width()];
        let [q, attended, gated] = [(); 3].map(|()| UnifiedTensor::empty(ctx, &shape));
        let eps = self.input_norm.eps;
        match past {
            Past::Run(pos, KVCacheLayer { key, value }) => {
                let split = MuseHeads {
                    pos,
                    theta: self.rope_theta,
                    q_scale: self.q_scale,
                    eps,
                };
                engine
                    .muse_qkv_split(ctx, &row.data, (&layout, &split), &q, (key, value))
                    .map_err(|e| format!("the split of the joined projections: {e}"))?;
                let by_head =
                    |t: &UnifiedTensor, heads| t.reshaped(&[1, t.shape[1], heads, head_dim]);
                engine.flash_attention_inference(
                    ctx,
                    [
                        &by_head(&q, heads),
                        &by_head(key, kv_heads),
                        &by_head(value, kv_heads),
                        &by_head(&attended, heads),
                    ],
                    &AttentionOptions {
                        causal: true,
                        causal_offset: pos as u32,
                        window: window.unwrap_or(0),
                        ..AttentionOptions::default()
                    },
                );
            }
            Past::Pages(LayerStep { rows, cache, .. }) => {
                let split = PagedHeads {
                    width: layout.width(),
                    first: 0,
                    q_heads: heads,
                    kv_heads,
                    theta: self.rope_theta,
                    norms: &self.head_norms,
                    eps,
                };
                let (k, v) = (&cache.key, &cache.value);
                engine
                    .paged_split_heads(ctx, rows, &row.data, &split, Some(&q), (k, v))
                    .map_err(|e| format!("the split of the joined projections: {e}"))?;
                engine
                    .paged_attention(ctx, rows, &q, (k, v, kv_heads), &attended)
                    .map_err(|e| format!("the attention over pages: {e}"))?;
            }
        }
        engine
            .muse_gate(ctx, &attended, (&row.data, &layout), &gated)
            .map_err(|e| format!("the gate of the attention: {e}"))?;
        Ok(self
            .o_proj
            .forward(engine, &Tensor::frozen(ctx.clone(), gated)))
    }
}

/// Muse Glimmer's text model.
pub struct MuseModel {
    /// Token embeddings.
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

/// The passes run without a gradient graph, which would keep the buffers of
/// every layer alive until the pass ends.
impl MuseModel {
    /// The logits of a row, one for each token the output head knows.
    pub(crate) fn head_width(&self) -> usize {
        self.lm_head.iter().map(Linear::out_features).sum()
    }

    /// The most values a row takes in one buffer on its way through the layers.
    fn widest_values(&self) -> usize {
        let widest = |l: &MuseBlock| {
            let gate_up = l.gate_up.iter().map(Linear::out_features);
            gate_up.fold(l.qkvg.out_features(), usize::max)
        };
        self.layers.iter().map(widest).max().unwrap_or(0)
    }

    /// Refuses `rows` rows of logits that one storage binding cannot hold.
    fn check_logits_fit(&self, rows: usize) -> Result<(), String> {
        let limit = ComputeEngine::storage_binding_limit(self.device());
        let row = 4 * self.head_width() as u64;
        if (rows as u64).saturating_mul(row) > limit {
            return Err(format!(
                "the logits of {rows} tokens take {row} bytes each, and one storage binding of this device holds {limit}"
            ));
        }
        Ok(())
    }

    /// Logits `[1, ids.len(), vocab]` for `ids`, the first at position `pos`, times
    /// `output_multiplier` and before the softcap. The keys and values are written
    /// to `cache` from `pos` on, and attention reads the cache.
    ///
    /// # Errors
    /// A sentence when a token id is out of range, when the logits do not fit one
    /// storage binding, or when a kernel refuses the input.
    pub fn forward(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: &KVCache,
    ) -> Result<Tensor, String> {
        self.check_logits_fit(ids.len())?;
        no_grad(|| self.head(engine, &self.run_cached(engine, ids, pos, cache)?))
    }

    /// The logits of the last of `ids` (one row of `vocab` values), as
    /// [`forward`](Self::forward) gives them, with the head run on that
    /// position alone: a prompt is spared the vocabulary-sized product and the
    /// logits buffer of its other positions. The keys and values of all of `ids`
    /// still join `cache`. A long prompt is read in parts of up to 4,096 tokens.
    ///
    /// # Errors
    /// A sentence when `ids` is empty, a token id is out of range, or a kernel
    /// refuses the input.
    pub fn forward_last_row(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: &KVCache,
    ) -> Result<Tensor, String> {
        let limit = ComputeEngine::storage_binding_limit(self.device());
        let fits = limit / (4 * self.widest_values().max(1)) as u64;
        let pass = usize::try_from(fits).map_or(PROMPT_PASS, |fits| fits.min(PROMPT_PASS));
        self.forward_last_row_in_parts(engine, ids, pos, cache, pass)
    }

    /// [`forward_last_row`](Self::forward_last_row) with at most `pass` tokens
    /// in one pass.
    ///
    /// # Errors
    /// As [`forward_last_row`](Self::forward_last_row).
    #[doc(hidden)]
    pub fn forward_last_row_in_parts(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: &KVCache,
        pass: usize,
    ) -> Result<Tensor, String> {
        no_grad(|| {
            let mut pos = pos;
            let mut last = None;
            for part in ids.chunks(pass.max(1)) {
                last = Some((self.run_cached(engine, part, pos, cache)?, part.len()));
                pos += part.len();
            }
            let (normed, rows) = last.ok_or("a pass needs at least one token")?;
            self.step_logits(engine, normed, (rows, &[rows as u32 - 1]))
        })
    }

    /// The output of the final norm for `ids` against a cache in one piece.
    fn run_cached(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        pos: usize,
        cache: &KVCache,
    ) -> Result<Tensor, String> {
        let past = |i: usize| {
            let layer = cache.layers.get(i);
            layer
                .map(|layer| Past::Run(pos, layer))
                .ok_or_else(|| format!("the cache has no layer {i}"))
        };
        Ok(self.run_layers(engine, ids, past, &[])?.0)
    }

    /// The layers on the embeddings of `ids`, layer `i` with the cache `past(i)`: the
    /// output of the last through the final norm, and the outputs of the layers `keep`.
    fn run_layers<'a>(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        past: impl Fn(usize) -> Result<Past<'a>, String>,
        keep: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), String> {
        let mut x = self
            .embed_norm
            .forward(engine, &self.embed_tokens.forward(ids)?);
        // The norm that follows layer `i`: the next layer's first, or the final one.
        let after = |i: usize| self.layers.get(i).map_or(&self.norm, |l| &l.input_norm);
        let mut normed = after(0).forward(engine, &x);
        let mut kept = Vec::with_capacity(keep.len());
        for (i, layer) in self.layers.iter().enumerate() {
            [x, normed] = layer.forward(engine, [&x, &normed], after(i + 1), past(i)?)?;
            if keep.contains(&i) {
                kept.push(x.clone());
            }
            // The GPU starts on the first layer while the host records the rest.
            if i == 0 {
                x.ctx.flush();
            }
        }
        Ok((normed, kept))
    }

    /// The layers on the rows of a step over a cache in pages: the output of the final
    /// norm, and the outputs of the layers `keep`, which a draft head reads.
    pub(crate) fn step_states(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        keep: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), String> {
        self.run_layers(engine, ids, |i| step.layer(i).map(Past::Pages), keep)
    }

    /// The logits of the rows `outputs` of the `rows` rows `normed`, outputs of the
    /// final norm: a prompt is spared the vocabulary-sized product of its other rows.
    /// Without `outputs` nothing is projected.
    pub(crate) fn step_logits(
        &self,
        engine: &ComputeEngine,
        normed: Tensor,
        (rows, outputs): (usize, &[u32]),
    ) -> Result<Tensor, String> {
        if outputs.is_empty() {
            return Ok(normed);
        }
        if outputs.iter().copied().eq(0..rows as u32) {
            return self.head(engine, &normed);
        }
        let picked = Tensor::gather_rows(&normed, outputs, engine)
            .ok_or("the rows whose logits are wanted cannot be gathered")?;
        self.head(engine, &picked)
    }

    /// The projection of normed rows to the vocabulary, and its factor.
    fn head(&self, engine: &ComputeEngine, x: &Tensor) -> Result<Tensor, String> {
        let logits = self.unscaled_logits(engine, x)?;
        Ok(Tensor::scale(&logits, self.output_multiplier, engine))
    }

    /// The projection of normed rows to the vocabulary without the output multiplier.
    pub(crate) fn unscaled_logits(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
    ) -> Result<Tensor, String> {
        let width = x.data.shape.last().copied().unwrap_or(1).max(1);
        self.check_logits_fit(x.data.shape.iter().product::<usize>() / width)?;
        Ok(match &self.lm_head[..] {
            [whole] => whole.forward(engine, x),
            parts => {
                let parts: Vec<Tensor> = parts.iter().map(|p| p.forward(engine, x)).collect();
                join_columns(engine, x, &parts)
            }
        })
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
    #[must_use]
    pub fn new_kv_cache(&self, max_seq: usize) -> KVCache {
        let ctx = self.device();
        let layer = |l: &MuseBlock| {
            let shape = [1, max_seq, l.attention.kv_heads * l.attention.head_dim];
            KVCacheLayer {
                key: UnifiedTensor::zeros(ctx, &shape),
                value: UnifiedTensor::zeros(ctx, &shape),
            }
        };
        KVCache {
            layers: self.layers.iter().map(layer).collect(),
        }
    }
}

impl PagedModel for MuseModel {
    fn device(&self) -> &Arc<WgpuContext> {
        &self.norm.weight.ctx
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        Ok(self.layers.iter().map(|l| l.attention).collect())
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        let (normed, _) = self.step_states(engine, ids, step, &[])?;
        self.step_logits(engine, normed, (ids.len(), outputs))
    }

    fn logit_cap(&self) -> Option<f32> {
        self.logit_cap
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.embed_tokens.vocab)
    }

    fn logits_width(&self) -> Option<usize> {
        Some(self.head_width())
    }

    fn widest_row(&self) -> Option<usize> {
        Some(self.widest_values())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs a GPU"]
    fn the_logits_are_those_of_the_wanted_rows_in_their_order() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let tensor = |values: &[f32], shape: &[usize]| {
            Tensor::frozen(ctx.clone(), UnifiedTensor::new(&ctx, values, shape))
        };
        // A head that hands each row on as it is.
        let model = MuseModel {
            embed_tokens: MuseEmbedding {
                ctx: ctx.clone(),
                vocab: 2,
                hidden: 2,
                table: MuseTable::Float(vec![0.0; 4]),
            },
            embed_norm: RMSNorm::new(tensor(&[1.0; 2], &[2]), 1e-5),
            layers: Vec::new(),
            norm: RMSNorm::new(tensor(&[1.0; 2], &[2]), 1e-5),
            lm_head: vec![Linear::new(tensor(&[1.0, 0.0, 0.0, 1.0], &[2, 2]))],
            output_multiplier: 1.0,
            logit_cap: None,
        };
        let normed = tensor(&[1.0, 2.0, 10.0, 20.0], &[1, 2, 2]);
        for (outputs, want) in [
            (&[0u32, 1][..], &[1.0f32, 2.0, 10.0, 20.0][..]),
            (&[1, 0], &[10.0, 20.0, 1.0, 2.0]),
            (&[1], &[10.0, 20.0]),
        ] {
            let out = model
                .step_logits(&engine, normed.clone(), (2, outputs))
                .unwrap();
            assert_eq!(pollster::block_on(out.data.to_vec(&ctx)).unwrap(), want);
        }
        // Rows that cannot be gathered are an error, not the hidden states.
        let half = Tensor::frozen(ctx.clone(), UnifiedTensor::empty_fp16(&ctx, &[1, 2, 2]));
        assert!(model.step_logits(&engine, half, (2, &[1])).is_err());
    }
}
