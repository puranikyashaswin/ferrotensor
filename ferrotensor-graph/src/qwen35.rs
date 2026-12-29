//! Qwen3.5's text models, for inference over a cache in pages ([`crate::paged`]). Qwen3
//! with experts runs here too: it has the same parts but the recurrence and the gate.
//!
//! Each layer is `h = x + mixer(input_norm(x))` and then `h + mlp(mlp_norm(h))`. Three
//! mixers of four are Gated DeltaNets ([`DeltaNet`]), which keep a state of the whole
//! sequence. The others are grouped-query attention with an RMSNorm on each query and key
//! head, RoPE on a quarter of a head and a gate on the output ([`Attention::out_gate`]).
//! The norms are "centered", `x / rms(x) * (1 + w)`, and the builder stores `1 + w` as the
//! weight of an ordinary RMSNorm. The larger models have experts ([`Experts`]) for the
//! feed-forward, all of them on the GPU.
//!
//! The builder reorders the values of a query or key head so that the two of each pair
//! that RoPE turns stand half a head apart, as in a head that is turned whole; the pairs
//! that are not turned have the frequency 0. A product of a query with a key does not
//! depend on that order.

use crate::muse::join_columns;
use crate::paged::{LayerShape, PagedModel, StateShape, StateStep, Step};
use crate::{Attention, Linear, RMSNorm, MLP};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{
    ComputeEngine, DType, DeltaDims, ExpertEncoding, ExpertSlots, GateAct, RowPicks, UnifiedTensor,
    WgpuContext,
};
use safetensors::Dtype;
use std::sync::Arc;

/// Token embeddings on the host, in the type that the checkpoint stores. A step takes the
/// rows of its tokens from it.
pub struct HostTable {
    pub(crate) ctx: Arc<WgpuContext>,
    pub(crate) bytes: Vec<u8>,
    pub(crate) dtype: Dtype,
    pub(crate) width: usize,
}

/// Appends the values of `bytes`, stored as `dtype`, to `out`.
pub(crate) fn widen(dtype: Dtype, bytes: &[u8], out: &mut Vec<f32>) {
    let pairs = bytes.as_chunks::<2>().0.iter();
    let fours = bytes.as_chunks::<4>().0.iter();
    match dtype {
        Dtype::BF16 => out.extend(pairs.map(|b| {
            let bits = u32::from(u16::from_le_bytes(*b));
            f32::from_bits(bits << 16)
        })),
        Dtype::F16 => out.extend(pairs.map(|b| half::f16::from_le_bytes(*b).to_f32())),
        _ => out.extend(fours.map(|b| f32::from_le_bytes(*b))),
    }
}

impl HostTable {
    /// The rows it has.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len() / (self.width * self.dtype.size()).max(1)
    }

    /// Whether it has none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The values of the rows `first..first + rows`, one row after the other.
    pub(crate) fn values(&self, first: usize, rows: usize, out: &mut Vec<f32>) {
        let row = self.width * self.dtype.size();
        let bytes = &self.bytes[first * row..(first + rows) * row];
        widen(self.dtype, bytes, out);
    }

    /// The rows of `ids` as `[1, ids.len(), width]`.
    fn rows(&self, ids: &[u32]) -> Tensor {
        let mut out = Vec::with_capacity(ids.len() * self.width);
        for &id in ids {
            self.values(id as usize, 1, &mut out);
        }
        let shape = [1, ids.len(), self.width];
        Tensor::frozen(
            self.ctx.clone(),
            UnifiedTensor::new(&self.ctx, &out, &shape),
        )
    }
}

/// A Gated DeltaNet: `out(norm(rule(silu(conv(qkv(x))), b(x), a(x))) * silu(z(x)))`, where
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
}

impl DeltaNet {
    fn taps(&self) -> usize {
        self.conv.shape[0]
    }

    /// The inputs of the convolution before the next token, and the matrices of the heads.
    fn state(&self) -> StateShape {
        let d = &self.dims;
        StateShape {
            values: [
                (self.taps() - 1) * d.channels(),
                d.value_heads * d.value_dim * d.key_dim,
            ],
        }
    }

    fn forward(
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
        let norm = (&self.norm, self.eps, GateAct::Silu);
        engine.delta_norm(ctx, rows, shape, (&read, &z.data), norm, &out)?;
        let out = Tensor::frozen(ctx.clone(), out);
        Ok(self.out_proj.forward(engine, &out))
    }
}

/// What moves information from one token to the next in a layer.
#[expect(
    clippy::large_enum_variant,
    reason = "models hold at most a few dozen layers; boxing adds indirection on every forward step"
)]
pub enum Mixer {
    /// Attention over the keys and values in the cache.
    Attention(Attention),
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
    /// The token embeddings.
    pub embed_tokens: HostTable,
    /// The layers.
    pub layers: Vec<Qwen35Layer>,
    /// Norm after the last layer.
    pub norm: RMSNorm,
    /// The projection to the vocabulary, in parts of whole columns.
    pub lm_head: Vec<Linear>,
}

impl Qwen35Model {
    /// Whether its feed-forwards are mixtures of experts.
    #[must_use]
    pub fn has_experts(&self) -> bool {
        let experts = |layer: &Qwen35Layer| matches!(layer.mlp, FeedForward::Experts(_));
        self.layers.iter().any(experts)
    }

    fn has_linear_dtype(&self, dtype: DType) -> bool {
        let is = |linear: &Linear| linear.weight.data.dtype == dtype;
        let in_layer = |layer: &Qwen35Layer| {
            let mixer_hit = match &layer.mixer {
                Mixer::Attention(attn) => {
                    is(&attn.q_proj)
                        || is(&attn.k_proj)
                        || is(&attn.v_proj)
                        || is(&attn.o_proj)
                        || attn.out_gate.as_ref().is_some_and(is)
                }
                Mixer::Delta(delta) => {
                    is(&delta.in_qkv) || is(&delta.in_z) || is(&delta.in_ba) || is(&delta.out_proj)
                }
            };
            let mlp_hit = match &layer.mlp {
                FeedForward::Dense(mlp) => {
                    mlp.gate_proj.as_ref().is_some_and(is) || is(&mlp.up_proj) || is(&mlp.down_proj)
                }
                FeedForward::Experts(experts) => is(&experts.router),
            };
            mixer_hit || mlp_hit
        };
        self.layers.iter().any(in_layer) || self.lm_head.iter().any(is)
    }

    pub(crate) fn has_q4_weights(&self) -> bool {
        let q4_experts = self.layers.iter().any(|layer| {
            matches!(
                &layer.mlp,
                FeedForward::Experts(experts)
                    if matches!(experts.slots.encoding(), ExpertEncoding::Q4 { .. })
            )
        });
        q4_experts || self.has_linear_dtype(DType::Q4)
    }

    pub(crate) fn has_q8_weights(&self) -> bool {
        self.has_linear_dtype(DType::Q8)
    }

    /// Checks whether the logits projections for `rows` output rows fit the device limits:
    /// only the widest split `lm_head` part is held to `max_binding` (each part's matmul
    /// binds only its own output), while the joined `[rows, vocab]` buffer is held to
    /// `max_buffer` (parts are joined by buffer copies).
    ///
    /// # Errors
    /// Returns an error if the byte count overflows or exceeds either limit.
    pub fn check_logits_fit_with(
        &self,
        rows: usize,
        max_binding: u64,
        max_buffer: u64,
    ) -> Result<(), String> {
        let mut total_vocab: usize = 0;
        let mut widest_part: usize = 0;
        for part in &self.lm_head {
            let cols = part.out_features();
            widest_part = widest_part.max(cols);
            total_vocab = total_vocab
                .checked_add(cols)
                .ok_or_else(|| "vocabulary size overflows".to_string())?;
        }
        let part_bytes = (rows as u64)
            .checked_mul(widest_part as u64)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or_else(|| {
                format!("logits part byte size overflows for {rows} rows x {widest_part} cols")
            })?;
        if part_bytes > max_binding {
            return Err(format!(
                "logits part for {rows} rows x {widest_part} cols requires {part_bytes} bytes, \
                 exceeding storage binding limit {max_binding}"
            ));
        }
        let total_bytes = (rows as u64)
            .checked_mul(total_vocab as u64)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or_else(|| {
                format!("logits byte size overflows for {rows} rows x {total_vocab} vocab")
            })?;
        if total_bytes > max_buffer {
            return Err(format!(
                "logits for {rows} rows x {total_vocab} vocab require {total_bytes} bytes, \
                 exceeding buffer limit {max_buffer}"
            ));
        }
        Ok(())
    }

    fn check_logits_fit(&self, ctx: &WgpuContext, rows: usize) -> Result<(), String> {
        let limits = ctx.device.limits();
        let max_buffer = limits.max_buffer_size;
        let max_binding = limits.max_storage_buffer_binding_size.min(max_buffer);
        self.check_logits_fit_with(rows, max_binding, max_buffer)
    }
}

impl PagedModel for Qwen35Model {
    fn device(&self) -> &Arc<WgpuContext> {
        &self.norm.weight.ctx
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        let shape = |layer: &Qwen35Layer| match &layer.mixer {
            Mixer::Attention(attn) => Some(attn.shape()),
            Mixer::Delta(_) => None,
        };
        Ok(self.layers.iter().filter_map(shape).collect())
    }

    fn state_shapes(&self) -> Vec<StateShape> {
        let shape = |layer: &Qwen35Layer| match &layer.mixer {
            Mixer::Attention(_) => None,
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
        if let Some(id) = ids
            .iter()
            .find(|id| **id as usize >= self.embed_tokens.len())
        {
            return Err(format!("token {id} is not in the vocabulary"));
        }
        let mut x = self.embed_tokens.rows(ids);
        // Layers with keys and values, and layers with a state, are counted apart.
        let (mut attentions, mut states) = (0, 0);
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = layer.input_norm.forward(engine, &x);
            let mixed = match &layer.mixer {
                Mixer::Attention(attn) => {
                    attentions += 1;
                    attn.forward_paged(engine, &normed, step.layer(attentions - 1)?)?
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
            // The GPU starts on the first layer while the host records the rest.
            if i == 0 {
                x.ctx.flush();
            }
        }
        // A prompt is spared the vocabulary-sized product of its other rows.
        if outputs.is_empty() {
            return Ok(x);
        }
        if outputs.len() < ids.len() {
            x = Tensor::gather_rows(&x, outputs, engine).ok_or_else(|| {
                format!(
                    "cannot gather {} output rows from hidden shape {:?}",
                    outputs.len(),
                    x.data.shape
                )
            })?;
        }
        self.check_logits_fit(&x.ctx, outputs.len())?;
        let normed = self.norm.forward(engine, &x);
        let parts = self
            .lm_head
            .iter()
            .map(|part| part.forward(engine, &normed));
        let mut parts: Vec<Tensor> = parts.collect();
        Ok(match parts.pop() {
            Some(whole) if parts.is_empty() => whole,
            Some(last) => {
                parts.push(last);
                join_columns(engine, &normed, &parts)
            }
            None => normed,
        })
    }
}
