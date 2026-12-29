//! The draft head of Muse Glimmer 1.5 (DFlash-2) and Muse with it
//! ([`DraftedMuse`]).
//!
//! The head proposes the next tokens of Muse in one pass over a block: the last
//! accepted token and a mask token for each token to draft. It reads the outputs
//! of five of Muse's layers at the tokens before the block ([`MuseDraft::context`]),
//! from which each of its own layers projects keys and values, and Muse's embedding
//! table and output head serve it too. Its attention sees that context and the whole
//! block, the later rows included. The keys and values of the context stand in the
//! same pages as Muse's own, at the same positions: a step of Muse writes them for
//! every token it runs, and those of a block, which a pass of the head puts at the
//! block's positions, are written over by the step that checks the block.
//! `scripts/muse_draft_reference.py` holds the pass in float64.

use crate::muse::{join_columns, MuseModel};
use crate::paged::{Drafter, LayerShape, LayerStep, PagedModel, Proposal, Step};
use crate::{Linear, RMSNorm};
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    ComputeEngine, DraftConvArgs, PagedHeads, TopAsk, TopRow, UnifiedTensor, WgpuContext,
};
use ferrotensor_loader::draft_config::DraftConfig;
use half::bf16;
use std::sync::Arc;

/// One of the two convolutions around a sublayer: row `r` of the block becomes
/// `c0 * x[r] + c1 * x[r - 1]`, channel by channel.
pub struct DraftConv {
    /// `[2, 2, hidden]`: the coefficients before and after the sublayer, for the
    /// row and the one before it.
    pub base: UnifiedTensor,
    /// `[hidden, 4 * groups]`: from a row's normed input, what each group of
    /// channels adds to its four coefficients, in the order of `base`.
    pub share: Linear,
}

/// One layer of the head.
pub struct DraftBlock {
    /// Norm before attention.
    pub input_norm: RMSNorm,
    /// Around the attention.
    pub attention_conv: DraftConv,
    /// `[hidden, q + k + v]`: the attention's input projections side by side.
    pub qkv: Linear,
    /// `[2, head_dim]`: the weights of the norm of each query head, and of that of each
    /// key head, those of the context included.
    pub head_norms: UnifiedTensor,
    /// The attention's output projection.
    pub o_proj: Linear,
    /// Norm before the feed-forward.
    pub post_norm: RMSNorm,
    /// Around the feed-forward.
    pub mlp_conv: DraftConv,
    /// The feed-forward's gate and then its up projection as one weight
    /// `[hidden, 2 * intermediate]`, or the two apart where one storage binding
    /// cannot hold both.
    pub gate_up: Vec<Linear>,
    /// The feed-forward's output projection.
    pub down_proj: Linear,
}

/// What picks a token among the best candidates of each row, given the token
/// drafted before it: `logit + sum(previous[token] * hidden(row) * next[candidate])`.
pub struct DraftSelector {
    /// `[hidden, rank]`.
    pub hidden: Linear,
    /// `[vocab, rank]`, on the host, where the choice is made.
    pub previous: Vec<bf16>,
    /// `[vocab, rank]`, on the host.
    pub next: Vec<bf16>,
}

impl DraftSelector {
    /// The proposals after `last`, given the best candidates and the
    /// [`hidden`](Self::hidden) values of each row. They end before a row whose
    /// candidates are not known.
    fn choose(
        &self,
        last: u32,
        candidates: usize,
        tops: &[Option<TopRow>],
        hidden: &[f32],
    ) -> Vec<Proposal> {
        let rank = hidden.len() / tops.len().max(1);
        let row = |table: &[bf16], token: u32| {
            let at = token as usize * rank;
            table.get(at..at + rank).map(<[bf16]>::to_vec)
        };
        let mut before = last;
        let mut out = Vec::with_capacity(tops.len());
        for (top, hidden) in tops.iter().zip(hidden.chunks(rank.max(1))) {
            let (Some(top), Some(previous)) = (top, row(&self.previous, before)) else {
                break;
            };
            let wanted: Vec<f32> = previous
                .iter()
                .zip(hidden)
                .map(|(p, h)| p.to_f32() * h)
                .collect();
            let scores: Vec<(u32, f32)> = top
                .entries
                .iter()
                .take(candidates)
                .map(|&(token, logit)| {
                    let next = row(&self.next, token).unwrap_or_default();
                    let pair = next.iter().zip(&wanted).map(|(n, w)| n.to_f32() * w);
                    (token, logit + pair.sum::<f32>())
                })
                .collect();
            // The first of equal scores, which has the larger logit.
            let best = scores
                .iter()
                .copied()
                .reduce(|a, b| if b.1 > a.1 { b } else { a });
            let Some((id, score)) = best else {
                break;
            };
            let shares: f32 = scores.iter().map(|(_, s)| (s - score).exp()).sum();
            out.push(Proposal {
                id,
                sure: 1.0 / shares,
            });
            before = id;
        }
        out
    }
}

/// The weights of the draft head.
pub struct MuseDraft {
    /// Sizes and options of the head.
    pub config: DraftConfig,
    /// The attention of its layers.
    pub attention: LayerShape,
    /// The epsilon of its norms.
    pub eps: f32,
    /// `[layers read * hidden, hidden]`.
    pub fc: Linear,
    /// Norm of what [`fc`](Self::fc) gives.
    pub context_norm: RMSNorm,
    /// `[hidden, layers * (k + v)]`: the key and value projections of every layer
    /// side by side, `k0 | v0 | k1 | v1 ..`, a second copy for the context, whose
    /// rows need no queries.
    pub context_kv: Linear,
    /// The layers.
    pub layers: Vec<DraftBlock>,
    /// Norm of the last layer's output, which Muse's output head reads.
    pub norm: RMSNorm,
    /// The choice among the candidates.
    pub selector: DraftSelector,
}

impl MuseDraft {
    /// Vocabulary size of the selector codebooks.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.selector.previous.len() / self.config.selector_rank.max(1)
    }

    /// What the head keeps of accepted tokens, `[1, seq, hidden]`: `states` are the
    /// outputs of Muse's layers `config.target_layer_ids` at those tokens, each
    /// `[1, seq, hidden]` (see [`MuseModel::hidden_states`]).
    ///
    /// [`MuseModel::hidden_states`]: crate::muse::MuseModel::hidden_states
    ///
    /// # Errors
    /// A sentence when `states` does not match `config.target_layer_ids`.
    pub fn context(&self, engine: &ComputeEngine, states: &[Tensor]) -> Result<Tensor, String> {
        if states.len() != self.config.target_layer_ids.len() {
            return Err(format!(
                "the draft head reads {} layers ({:?}), got {}",
                self.config.target_layer_ids.len(),
                self.config.target_layer_ids,
                states.len()
            ));
        }
        Ok(no_grad(|| {
            let joined = join_columns(engine, &states[0], states);
            self.context_norm
                .forward(engine, &self.fc.forward(engine, &joined))
        }))
    }

    /// The heads of a joined projection of layer `layer`, from column `first` of `width`.
    fn heads(
        &self,
        layer: usize,
        (first, width): (usize, usize),
        q_heads: usize,
    ) -> PagedHeads<'_> {
        PagedHeads {
            width,
            first,
            q_heads,
            kv_heads: self.attention.kv_heads,
            theta: Some(self.config.rope_theta as f32),
            norms: &self.layers[layer].head_norms,
            eps: self.eps,
        }
    }

    /// Writes the keys and values that every layer keeps of the rows of a step, given
    /// the outputs `states` of the layers of Muse that the head reads. `step` gives the
    /// rows and the cache of each layer of the head.
    fn keep_context<'a>(
        &self,
        engine: &ComputeEngine,
        states: &[Tensor],
        step: impl Fn(usize) -> Result<LayerStep<'a>, String>,
    ) -> Result<(), String> {
        let kv = self
            .context_kv
            .forward(engine, &self.context(engine, states)?);
        let one = 2 * self.attention.kv_heads * self.attention.head_dim;
        let width = one * self.layers.len();
        for l in 0..self.layers.len() {
            let LayerStep { rows, cache, .. } = step(l)?;
            let heads = self.heads(l, (l * one, width), 0);
            let places = (&cache.key, &cache.value);
            engine
                .paged_split_heads(&kv.ctx, rows, &kv.data, &heads, None, places)
                .map_err(|e| format!("the context of the draft head: {e}"))?;
        }
        Ok(())
    }

    /// The convolution `conv` of the rows `x` (see [`ComputeEngine::draft_conv`]).
    fn convolve(
        &self,
        engine: &ComputeEngine,
        (conv, share, side): (&DraftConv, &Tensor, usize),
        x: &Tensor,
        residual: Option<&Tensor>,
    ) -> Result<Tensor, String> {
        let out = UnifiedTensor::empty(&x.ctx, &x.data.shape);
        let args = DraftConvArgs {
            hidden: x.data.shape.last().copied().unwrap_or(0),
            block: self.config.block_size,
            group: self.config.conv_group_size,
            side,
        };
        let weights = (&conv.base, &*share.data);
        engine
            .draft_conv(
                &x.ctx,
                &args,
                &x.data,
                weights,
                residual.map(|r| &*r.data),
                &out,
            )
            .map_err(|e| format!("a convolution of the draft head: {e}"))?;
        Ok(Tensor::frozen(x.ctx.clone(), out))
    }

    /// The feed-forward of `layer` on `m`.
    fn feed_forward(
        &self,
        engine: &ComputeEngine,
        layer: &DraftBlock,
        m: &Tensor,
    ) -> Result<Tensor, String> {
        let gated = match &layer.gate_up[..] {
            [both] => {
                let (rows, inter) = (m.data.shape[1], both.out_features() / 2);
                let both = both.forward(engine, m);
                let hidden = UnifiedTensor::empty(&m.ctx, &[1, rows, inter]);
                engine
                    .silu_gate_split(&m.ctx, &both.data, &hidden, (rows, inter))
                    .map_err(|e| format!("the split of the feed-forward's gate: {e}"))?;
                Tensor::frozen(m.ctx.clone(), hidden)
            }
            parts => {
                let parts: Vec<Tensor> = parts.iter().map(|p| p.forward(engine, m)).collect();
                let gate = Tensor::silu(&parts[0], engine);
                Tensor::mul(&gate, &parts[1], engine)
            }
        };
        Ok(layer.down_proj.forward(engine, &gated))
    }

    /// The layers and the final norm on the rows `x` (`[1, rows, hidden]`) of whole
    /// blocks.
    fn run_blocks<'a>(
        &self,
        engine: &ComputeEngine,
        mut x: Tensor,
        step: impl Fn(usize) -> Result<LayerStep<'a>, String>,
    ) -> Result<Tensor, String> {
        let LayerShape {
            heads: q_heads,
            kv_heads,
            head_dim,
            ..
        } = self.attention;
        let ctx = x.ctx.clone();
        for (l, layer) in self.layers.iter().enumerate() {
            let LayerStep { rows, cache, .. } = step(l)?;
            let places = (&cache.key, &cache.value);
            let normed = layer.input_norm.forward(engine, &x);
            let conv = &layer.attention_conv;
            let share = conv.share.forward(engine, &normed);
            let mixed = self.convolve(engine, (conv, &share, 0), &normed, None)?;
            let joined = layer.qkv.forward(engine, &mixed);
            let shape = [1, rows.len(), q_heads * head_dim];
            let (q, attended) = (
                UnifiedTensor::empty(&ctx, &shape),
                UnifiedTensor::empty(&ctx, &shape),
            );
            let width = (q_heads + 2 * kv_heads) * head_dim;
            let heads = self.heads(l, (0, width), q_heads);
            engine
                .paged_split_heads(&ctx, rows, &joined.data, &heads, Some(&q), places)
                .and_then(|()| {
                    let kv = (places.0, places.1, kv_heads);
                    engine.paged_attention(&ctx, rows, &q, kv, &attended)
                })
                .map_err(|e| format!("the attention of the draft head: {e}"))?;
            let a = layer
                .o_proj
                .forward(engine, &Tensor::frozen(ctx.clone(), attended));
            x = self.convolve(engine, (conv, &share, 1), &a, Some(&x))?;
            let normed = layer.post_norm.forward(engine, &x);
            let conv = &layer.mlp_conv;
            let share = conv.share.forward(engine, &normed);
            let mixed = self.convolve(engine, (conv, &share, 0), &normed, None)?;
            let m = self.feed_forward(engine, layer, &mixed)?;
            x = self.convolve(engine, (conv, &share, 1), &m, Some(&x))?;
        }
        Ok(self.norm.forward(engine, &x))
    }
}

/// Muse Glimmer 1.5 with its draft head: one model whose cache holds the layers of
/// both.
pub struct DraftedMuse {
    /// Muse.
    pub muse: MuseModel,
    /// The head.
    pub draft: MuseDraft,
}

impl DraftedMuse {
    /// Muse and a head made for it.
    ///
    /// # Errors
    /// A sentence when the head reads a layer that Muse does not have, has rows of
    /// another size, or has a vocabulary larger than Muse's.
    pub fn new(muse: MuseModel, draft: MuseDraft) -> Result<Self, String> {
        let layers = muse.layers.len();
        if let Some(l) = draft.config.target_layer_ids.iter().find(|&&l| l >= layers) {
            return Err(format!(
                "the draft head reads layer {l} of a model with {layers} layers"
            ));
        }
        let hidden = muse.norm.weight.data.shape.last().copied().unwrap_or(0);
        if draft.fc.out_features() != hidden {
            return Err(format!(
                "the draft head has rows of {} values and the model of {hidden}",
                draft.fc.out_features()
            ));
        }
        let target_vocab = muse.vocab_size();
        let draft_vocab = draft.vocab_size();
        if draft_vocab > target_vocab {
            return Err(format!(
                "the draft head has vocabulary {draft_vocab} larger than the model's {target_vocab}"
            ));
        }
        Ok(Self { muse, draft })
    }
}

impl PagedModel for DraftedMuse {
    fn device(&self) -> &Arc<WgpuContext> {
        self.muse.device()
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        let mut shapes = self.muse.layer_shapes()?;
        shapes.extend(vec![self.draft.attention; self.draft.layers.len()]);
        Ok(shapes)
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        let reads = &self.draft.config.target_layer_ids;
        let (normed, states) = self.muse.step_states(engine, ids, step, reads)?;
        let first = self.muse.layers.len();
        self.draft.keep_context(engine, &states, |l| {
            step.try_layer(first + l)
                .ok_or_else(|| format!("the step has no rows for draft layer {l}"))
        })?;
        self.muse.step_logits(engine, normed, (ids.len(), outputs))
    }

    fn logit_cap(&self) -> Option<f32> {
        self.muse.logit_cap()
    }

    fn drafter(&self) -> Option<&dyn Drafter> {
        Some(self)
    }
}

impl Drafter for DraftedMuse {
    fn block(&self) -> usize {
        self.draft.config.block_size
    }

    fn layers(&self) -> std::ops::Range<usize> {
        let first = self.muse.layers.len();
        first..first + self.draft.layers.len()
    }

    fn draft_step(
        &self,
        engine: &ComputeEngine,
        last: &[u32],
        step: Step<'_>,
    ) -> Result<Vec<UnifiedTensor>, String> {
        let config = &self.draft.config;
        let (block, ctx) = (config.block_size, self.device());
        let mut ids = vec![config.mask_token_id; last.len() * block];
        for (block, last) in ids.chunks_mut(block).zip(last) {
            block[0] = *last;
        }
        // The rows of the table as they are: only Muse puts them through a norm.
        let x = self.muse.embed_tokens.forward(ctx, engine, &ids)?;
        let first = self.muse.layers.len();
        let x = self.draft.run_blocks(engine, x, |l| {
            step.try_layer(first + l)
                .ok_or_else(|| format!("the step has no rows for draft layer {l}"))
        })?;
        let drafted: Vec<u32> = (0..ids.len() as u32)
            .filter(|row| row % block as u32 != 0)
            .collect();
        let rows = Tensor::gather_rows(&x, &drafted, engine)
            .ok_or("the rows of a block cannot be gathered")?;
        let logits = self.muse.unscaled_logits(engine, &rows)?;
        let ask = TopAsk {
            values: config.selector_top_k,
            temperature: 1.0,
        };
        let asks = vec![ask; drafted.len()];
        let top = engine.top_logits(ctx, &logits.data, &asks, None)?;
        let hidden = self.draft.selector.hidden.forward(engine, &rows);
        Ok(vec![top, (*hidden.data).clone()])
    }

    fn choose(&self, last: &[u32], read: &[Vec<f32>]) -> Vec<Vec<Proposal>> {
        let [top, hidden] = read else {
            return vec![Vec::new(); last.len()];
        };
        let (rows, rank) = (
            self.draft.config.block_size - 1,
            self.draft.config.selector_rank,
        );
        let tops = TopRow::parse(top);
        last.iter()
            .zip(tops.chunks(rows))
            .zip(hidden.chunks(rows * rank))
            .map(|((last, tops), hidden)| {
                let candidates = self.draft.config.selector_top_k;
                self.draft.selector.choose(*last, candidates, tops, hidden)
            })
            .collect()
    }
}
