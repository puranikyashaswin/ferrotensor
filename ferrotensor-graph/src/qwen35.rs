//! Qwen3.5's text models, for inference over a cache in pages ([`crate::paged`]). Qwen3
//! with experts runs here too: it has the same parts but the recurrence and the gate.
//!
//! Each layer is `h = x + mixer(input_norm(x))` and then `h + mlp(mlp_norm(h))`. Three
//! mixers of four are Gated DeltaNets ([`DeltaNet`]), which keep a state of the whole
//! sequence. The others are grouped-query attention with an RMSNorm on each query and key
//! head, RoPE on a quarter of a head and a gate on the output ([`Mixer::Attention`]).
//! The norms are "centered", `x / rms(x) * (1 + w)`, and the builder stores `1 + w` as the
//! weight of an ordinary RMSNorm. The larger models have experts ([`Experts`]) for the
//! feed-forward, all of them on the GPU.
//!
//! The builder reorders the values of a query or key head so that the two of each pair
//! that RoPE turns stand half a head apart, as in a head that is turned whole; the pairs
//! that are not turned have the frequency 0. A product of a query with a key does not
//! depend on that order.

use crate::muse::{join_columns, MuseEmbedding};
use crate::paged::{LayerShape, PagedModel, StateShape, StateStep, Step};
use crate::{Attention, Linear, RMSNorm, MLP};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{
    ComputeEngine, DType, DeltaDims, ExpertEncoding, ExpertSlots, GateAct, RowPicks, UnifiedTensor,
    WgpuContext,
};
use std::sync::Arc;

/// A Gated DeltaNet: `out(norm(rule(silu(conv(qkv(x))), b(x), a(x))) * act(z(x)))`, where
/// the rule moves a matrix per value head towards the value that its key should give, and
/// reads it with the query.
pub struct DeltaNet {
    /// The queries and keys of the key heads and the values of the value heads.
    pub in_qkv: Linear,
    /// The gate of the output, as wide as the values.
    pub in_z: Linear,
    /// How much of a new value a head takes, then how fast its matrix fades, one each.
    pub in_ba: Linear,
    /// Back to the hidden size.
    pub out_proj: Linear,
    /// The heads.
    pub dims: DeltaDims,
    /// The convolution's weight, `[taps, channels]`.
    pub conv: UnifiedTensor,
    /// `exp(A_log)` of every value head, then `dt_bias`.
    pub heads: UnifiedTensor,
    /// The weight of the norm of a head.
    pub norm: UnifiedTensor,
    /// The epsilon of that norm.
    pub eps: f32,
    /// What makes the gate out of `in_z`.
    pub act: GateAct,
}

impl DeltaNet {
    fn taps(&self) -> usize {
        self.conv.shape[0]
    }

    /// The inputs of the convolution before the next token, and the matrices of the heads.
    pub(crate) fn state(&self) -> StateShape {
        let d = &self.dims;
        StateShape {
            values: [
                (self.taps() - 1) * d.channels(),
                d.value_heads * d.value_dim * d.key_dim,
            ],
        }
    }

    pub(crate) fn forward(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        StateStep { rows, state }: StateStep<'_>,
    ) -> Result<Tensor, String> {
        let ctx = &x.ctx;
        let shape = (self.dims, self.taps());
        let [qkv, z, ba] =
            [&self.in_qkv, &self.in_z, &self.in_ba].map(|proj| proj.forward(engine, x));
        let mixed = UnifiedTensor::empty(ctx, &qkv.data.shape);
        engine.delta_conv(ctx, rows, shape, (&qkv.data, &self.conv), &state[0], &mixed)?;
        let read = UnifiedTensor::empty(ctx, &z.data.shape);
        let gates = (&mixed, &*ba.data, &self.heads);
        engine.delta_rule(ctx, rows, shape, gates, &state[1], &read)?;
        let out = UnifiedTensor::empty(ctx, &z.data.shape);
        let norm = (&self.norm, self.eps, self.act);
        engine.delta_norm(ctx, rows, shape, (&read, &z.data), norm, &out)?;
        let out = Tensor::frozen(ctx.clone(), out);
        Ok(self.out_proj.forward(engine, &out))
    }
}

/// `heads * sigmoid(gate)`.
pub(crate) fn gated(engine: &ComputeEngine, heads: &Tensor, gate: &Tensor) -> Tensor {
    let open = UnifiedTensor::empty(&gate.ctx, &gate.data.shape);
    engine.sigmoid(&gate.ctx, &gate.data, &open);
    Tensor::mul(heads, &Tensor::frozen(gate.ctx.clone(), open), engine)
}

/// What moves information from one token to the next in a layer.
#[expect(
    clippy::large_enum_variant,
    reason = "models hold at most a few dozen layers; boxing adds indirection on every forward step"
)]
pub enum Mixer {
    /// Attention over the keys and values in the cache.
    Attention {
        /// The attention.
        attention: Attention,
        /// In Qwen3.5 the projection whose sigmoid gates what the heads give, value by
        /// value, before the output projection.
        gate: Option<Linear>,
    },
    /// A recurrence with a state of its own.
    Delta(DeltaNet),
}

/// A mixture of experts: every token takes the few that the router likes best, and the
/// shared one where there is one. All of them stay on the GPU.
pub struct Experts {
    /// A logit for each expert, and then the gate of the shared one.
    pub router: Linear,
    /// The experts by their number, and then the shared one.
    pub slots: ExpertSlots,
    /// How the logits choose.
    pub picks: RowPicks,
}

impl Experts {
    fn forward(&self, engine: &ComputeEngine, x: &Tensor) -> Result<Tensor, String> {
        let logits = self.router.forward(engine, x);
        let out = UnifiedTensor::empty(&x.ctx, &x.data.shape);
        let rows = (&*logits.data, &*x.data);
        engine.moe_routed_rows(&x.ctx, &self.slots, self.picks, rows, &out)?;
        Ok(Tensor::frozen(x.ctx.clone(), out))
    }
}

/// The feed-forward of a layer.
#[expect(
    clippy::large_enum_variant,
    reason = "models hold at most a few dozen layers; boxing adds indirection on every forward step"
)]
pub enum FeedForward {
    /// One for every token.
    Dense(MLP),
    /// Experts that the token chooses.
    Experts(Experts),
}

/// A layer.
pub struct Qwen35Layer {
    /// Norm before the mixer.
    pub input_norm: RMSNorm,
    /// Attention or recurrence.
    pub mixer: Mixer,
    /// Norm before the feed-forward.
    pub mlp_norm: RMSNorm,
    /// Feed-forward.
    pub mlp: FeedForward,
}

/// The model, as [`Lfm2ModelBuilder::build_qwen35`] makes it. It runs over a cache in pages
/// only ([`Conversations`](crate::paged::Conversations)).
///
/// [`Lfm2ModelBuilder::build_qwen35`]: crate::model_builder::Lfm2ModelBuilder::build_qwen35
pub struct Qwen35Model {
    /// The token embeddings, which stay on the host as Muse's do.
    pub embed_tokens: MuseEmbedding,
    /// The layers.
    pub layers: Vec<Qwen35Layer>,
    /// Norm after the last layer.
    pub norm: RMSNorm,
    /// The projection to the vocabulary, in parts of whole columns.
    pub lm_head: Vec<Linear>,
    /// The longest sequence that the checkpoint was made for, if it says.
    pub max_positions: Option<usize>,
}

impl Qwen35Model {
    /// Whether some weight is stored in 4 bits.
    pub(crate) fn has_q4_weights(&self) -> bool {
        let q4 = |linear: &Linear| linear.weight.data.dtype == DType::Q4;
        let in_layer = |layer: &Qwen35Layer| {
            let mixer = match &layer.mixer {
                Mixer::Attention { attention: a, gate } => {
                    let heads = [&a.q_proj, &a.k_proj, &a.v_proj, &a.o_proj];
                    heads.into_iter().chain(gate).any(q4)
                }
                Mixer::Delta(d) => [&d.in_qkv, &d.in_z, &d.out_proj].into_iter().any(q4),
            };
            let mlp = match &layer.mlp {
                FeedForward::Dense(mlp) => {
                    let both = [&mlp.up_proj, &mlp.down_proj];
                    both.into_iter().chain(&mlp.gate_proj).any(q4)
                }
                FeedForward::Experts(experts) => {
                    matches!(experts.slots.encoding(), ExpertEncoding::Q4 { .. })
                }
            };
            mixer || mlp
        };
        self.layers.iter().any(in_layer) || self.lm_head.iter().any(q4)
    }

    /// The logits of the rows `outputs`, in that order, of the `rows` rows `x` that the last
    /// layer gives: a prompt is spared the vocabulary-sized product of its other rows.
    /// Without `outputs` nothing is projected.
    fn step_logits(
        &self,
        engine: &ComputeEngine,
        mut x: Tensor,
        (rows, outputs): (usize, &[u32]),
    ) -> Result<Tensor, String> {
        if outputs.is_empty() {
            return Ok(x);
        }
        if !outputs.iter().copied().eq(0..rows as u32) {
            x = Tensor::gather_rows(&x, outputs, engine)
                .ok_or("the rows whose logits are wanted cannot be gathered")?;
        }
        let normed = self.norm.forward(engine, &x);
        Ok(head_logits(engine, &self.lm_head, &normed))
    }
}

/// The logits of the rows `x` with a head in parts of whole columns.
pub(crate) fn head_logits(engine: &ComputeEngine, head: &[Linear], x: &Tensor) -> Tensor {
    let parts: Vec<Tensor> = head.iter().map(|p| p.forward(engine, x)).collect();
    match &parts[..] {
        [whole] => whole.clone(),
        parts => join_columns(engine, x, parts),
    }
}

/// Refuses `rows` rows of logits that one buffer cannot hold.
pub(crate) fn check_logits_fit(
    ctx: &WgpuContext,
    head: &[Linear],
    rows: usize,
) -> Result<(), String> {
    let limit = ctx.device.limits().max_buffer_size;
    let row = 4 * head.iter().map(Linear::out_features).sum::<usize>() as u64;
    if (rows as u64).saturating_mul(row) > limit {
        return Err(format!(
            "the logits of {rows} tokens take {row} bytes each, and one buffer of this device holds {limit}"
        ));
    }
    Ok(())
}

impl PagedModel for Qwen35Model {
    fn device(&self) -> &Arc<WgpuContext> {
        &self.norm.weight.ctx
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        let shape = |layer: &Qwen35Layer| match &layer.mixer {
            Mixer::Attention { attention, .. } => Some(attention.shape()),
            Mixer::Delta(_) => None,
        };
        Ok(self.layers.iter().filter_map(shape).collect())
    }

    fn state_shapes(&self) -> Vec<StateShape> {
        let shape = |layer: &Qwen35Layer| match &layer.mixer {
            Mixer::Attention { .. } => None,
            Mixer::Delta(delta) => Some(delta.state()),
        };
        self.layers.iter().filter_map(shape).collect()
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        check_logits_fit(self.device(), &self.lm_head, outputs.len())?;
        let mut x = self.embed_tokens.forward(ids)?;
        // Layers with keys and values, and layers with a state, are counted apart.
        let (mut attentions, mut states) = (0, 0);
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = layer.input_norm.forward(engine, &x);
            let mixed = match &layer.mixer {
                Mixer::Attention { attention, gate } => {
                    attentions += 1;
                    let step = step.layer(attentions - 1)?;
                    let mut heads = attention.attend_paged(engine, &normed, step)?;
                    if let Some(gate) = gate {
                        heads = gated(engine, &heads, &gate.forward(engine, &normed));
                    }
                    attention.o_proj.forward(engine, &heads)
                }
                Mixer::Delta(delta) => {
                    states += 1;
                    delta.forward(engine, &normed, step.state(states - 1)?)?
                }
            };
            let h = Tensor::add(&x, &mixed, engine);
            let normed = layer.mlp_norm.forward(engine, &h);
            x = match &layer.mlp {
                FeedForward::Dense(mlp) => mlp.forward_residual(engine, (&normed, &h), false),
                FeedForward::Experts(experts) => {
                    Tensor::add(&h, &experts.forward(engine, &normed)?, engine)
                }
            };
            // The GPU starts on the first layer while the host records the rest: 2.4 percent
            // more tokens a second for Qwen3.5-9B on an H100.
            if i == 0 {
                x.ctx.flush();
            }
        }
        self.step_logits(engine, x, (ids.len(), outputs))
    }

    fn max_positions(&self) -> Option<usize> {
        self.max_positions
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.embed_tokens.vocab)
    }

    fn logits_width(&self) -> Option<usize> {
        // The parts of a head are joined by copies, so only the widest has to fit a binding.
        self.lm_head.iter().map(Linear::out_features).max()
    }

    fn widest_row(&self) -> Option<usize> {
        // The step checks the width of the heads itself.
        let widest = |layer: &Qwen35Layer| {
            let mixer = match &layer.mixer {
                Mixer::Attention { .. } => 0,
                Mixer::Delta(delta) => delta.in_qkv.out_features(),
            };
            let mlp = match &layer.mlp {
                FeedForward::Dense(mlp) => mlp.widest_row(),
                FeedForward::Experts(experts) => experts.router.out_features(),
            };
            mixer.max(mlp)
        };
        let widest = self.layers.iter().map(widest);
        widest.chain([self.embed_tokens.hidden]).max()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::muse::MuseTable;

    #[test]
    #[ignore = "needs a GPU"]
    fn the_logits_are_those_of_the_wanted_rows_in_their_order() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let tensor = |values: &[f32], shape: &[usize]| {
            Tensor::frozen(ctx.clone(), UnifiedTensor::new(&ctx, values, shape))
        };
        // A head that hands each normed row on as it is.
        let model = Qwen35Model {
            embed_tokens: MuseEmbedding {
                ctx: ctx.clone(),
                vocab: 2,
                hidden: 2,
                table: MuseTable::Float(vec![0.0; 4]),
            },
            layers: Vec::new(),
            norm: RMSNorm::new(tensor(&[1.0; 2], &[2]), 1e-6),
            lm_head: vec![Linear::new(tensor(&[1.0, 0.0, 0.0, 1.0], &[2, 2]))],
            max_positions: None,
        };
        // The norm leaves both rows as they are.
        let x = tensor(&[1.0, -1.0, -1.0, 1.0], &[1, 2, 2]);
        for (outputs, want) in [
            (&[0u32, 1][..], &[1.0f32, -1.0, -1.0, 1.0][..]),
            (&[1, 0], &[-1.0, 1.0, 1.0, -1.0]),
            (&[1, 1], &[-1.0, 1.0, -1.0, 1.0]),
            (&[1], &[-1.0, 1.0]),
        ] {
            let out = model.step_logits(&engine, x.clone(), (2, outputs)).unwrap();
            let got = pollster::block_on(out.data.to_vec(&ctx)).unwrap();
            assert_eq!(got.len(), want.len());
            let near = got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5);
            assert!(near, "rows {outputs:?}: {got:?}, expected {want:?}");
        }
    }
}
