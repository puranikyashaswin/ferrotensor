//! Builds the text models of Qwen3.5, and Qwen3 with experts, from a checkpoint (see
//! [`crate::qwen35`]).

use super::{BuildError, Lfm2ModelBuilder, Result};
use crate::family::Act;
use crate::fused::FusedSlot;
use crate::qwen35::{
    widen, DeltaNet, Experts, FeedForward, HostTable, Mixer, Qwen35Layer, Qwen35Model,
};
use crate::{Attention, Linear, RMSNorm, MLP};
use ferrotensor_backend::q4::{quantize_rows, Q4Group};
use ferrotensor_backend::{
    DeltaDims, ExpertEncoding, ExpertSlots, RopeFreqs, RowPicks, UnifiedTensor,
};
use ferrotensor_loader::qwen35_config::{ExpertsConfig, Qwen35TextConfig};
use safetensors::Dtype;
use std::ops::Range;

/// The most bytes of one part of the head, so that the host never holds the f32 values of
/// a whole large table.
const HEAD_PART: usize = 1 << 30;

/// Reads the f32 values of a range of a tensor.
type Values<'a> = &'a dyn Fn(Range<usize>) -> Vec<f32>;

/// The order of the values of a head of `head_dim` whose first `rotary` ones RoPE turns,
/// value `i` with value `rotary / 2 + i`: those pairs first and then the others, with the
/// two of a pair half a head apart.
pub(crate) fn paired(head_dim: usize, rotary: usize) -> Vec<usize> {
    let (turned, still) = (rotary / 2, (head_dim - rotary) / 2);
    let half = |first: usize, rest: usize| (first..first + turned).chain(rest..rest + still);
    half(0, rotary)
        .chain(half(turned, rotary + still))
        .collect()
}

/// The rows `order` of `data`, whose rows have `cols` values.
fn pick_rows(data: &[f32], cols: usize, order: impl Iterator<Item = usize>) -> Vec<f32> {
    let row = |r: usize| data[r * cols..(r + 1) * cols].iter().copied();
    order.flat_map(row).collect()
}

impl Lfm2ModelBuilder<'_> {
    /// The text model of Qwen3.5, with or without experts, or Qwen3 with experts, for
    /// inference over a cache in pages (see [`crate::qwen35`]). The tensors are those of
    /// the released checkpoint, or of one of the text model alone. `text` holds the fields only this family has, from
    /// [`load_qwen35_config`](ferrotensor_loader::qwen35_config::load_qwen35_config).
    ///
    /// The storage of the weights follows [`with_f16_weights`](Self::with_f16_weights),
    /// [`with_q4_weights`](Self::with_q4_weights) and
    /// [`with_q8_weights`](Self::with_q8_weights), except for the two projections of a
    /// Gated DeltaNet that steer its heads and for a router: these are small, and stay as
    /// they are. Experts are in 4 bits where the selection takes them, and in f16 otherwise.
    ///
    /// # Errors
    /// When a tensor is missing or has the wrong shape, when this device cannot run the
    /// layers, and when the builder is to train the model.
    pub fn build_qwen35(self, text: &Qwen35TextConfig) -> Result<Qwen35Model> {
        if self.trainable_base || self.lora_config.is_some() {
            return Err(BuildError::Other(
                "Qwen3.5 and Qwen3 with experts run for inference only".to_string(),
            ));
        }
        if self.q8 && self.q4.is_some() {
            return Err(BuildError::Other(
                "8-bit and 4-bit base weights cannot be combined: choose one of \
                 with_q8_weights and with_q4_weights"
                    .into(),
            ));
        }
        if self.q8 && !self.engine.q8_available(&self.ctx) {
            return Err(BuildError::Other(
                "8-bit base weights are not available on this device: its shader \
                 compiler refused the 8-bit kernel"
                    .into(),
            ));
        }
        if self.q8 && text.experts.is_some() {
            return Err(BuildError::Other(
                "experts are stored as f16 or in 4 bits, not in 8".to_string(),
            ));
        }
        self.check_not_pre_quantized()?;
        let c = &self.config;
        if c.hidden_act.as_deref().is_some_and(|act| act != "silu") {
            return Err(BuildError::Other(format!(
                "hidden_act {:?} is not supported",
                c.hidden_act
            )));
        }
        if text.recurrent.len() != c.num_hidden_layers {
            return Err(BuildError::Other(format!(
                "recurrent layer list has {} entries for {} layers",
                text.recurrent.len(),
                c.num_hidden_layers
            )));
        }
        let prefix = ["model.language_model", "model"]
            .into_iter()
            .find_map(|p| match self.has(&format!("{p}.embed_tokens.weight")) {
                Ok(true) => Some(Ok(p)),
                Ok(false) => None,
                Err(e) => Some(Err(e)),
            })
            .ok_or_else(|| {
                BuildError::Other("the checkpoint has no token embeddings".to_string())
            })??;
        let delta = text.delta.map(|d| {
            let dims = DeltaDims {
                key_heads: d.key_heads,
                value_heads: d.value_heads,
                key_dim: d.key_dim,
                value_dim: d.value_dim,
            };
            (dims, d.taps)
        });
        if text.recurrent.contains(&true) && delta.is_none() {
            return Err(BuildError::Other(
                "recurrent layers requested without DeltaNet configuration".to_string(),
            ));
        }
        if let Some((dims, taps)) = delta {
            let ready = self.engine.delta_rows_ready(&self.ctx, dims, taps);
            ready.map_err(BuildError::Other)?;
        }
        let gated = text.gated;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (l, &recurrent) in text.recurrent.iter().enumerate() {
            let lp = format!("{prefix}.layers.{l}");
            let mixer = match delta.filter(|_| recurrent) {
                Some((dims, taps)) => {
                    Mixer::Delta(self.delta_net(&format!("{lp}.linear_attn"), dims, taps)?)
                }
                None => Mixer::Attention(self.headed(&format!("{lp}.self_attn"), text)?),
            };
            let mlp = match &text.experts {
                Some(experts) => FeedForward::Experts(self.experts(&format!("{lp}.mlp"), experts)?),
                None => {
                    let proj = |name: &str| self.build_linear(&format!("{lp}.mlp.{name}"), name, 0);
                    FeedForward::Dense(MLP {
                        gate_proj: Some(proj("gate_proj")?),
                        up_proj: proj("up_proj")?,
                        down_proj: proj("down_proj")?,
                        act: Act::Silu,
                        fused: FusedSlot::default(),
                    })
                }
            };
            layers.push(Qwen35Layer {
                input_norm: self.norm_of(&format!("{lp}.input_layernorm"), gated, None)?,
                mixer,
                mlp_norm: self.norm_of(&format!("{lp}.post_attention_layernorm"), gated, None)?,
                mlp,
            });
        }
        let embed_tokens = self.host_table(&format!("{prefix}.embed_tokens.weight"))?;
        let lm_head = if self.has("lm_head.weight")? {
            self.head_of(&self.host_table("lm_head.weight")?)?
        } else if c.tie_word_embeddings == Some(true) {
            self.head_of(&embed_tokens)?
        } else {
            return Err(BuildError::Other(
                "lm_head.weight is missing (tie_word_embeddings is not true)".to_string(),
            ));
        };
        let model = Qwen35Model {
            embed_tokens,
            layers,
            norm: self.norm_of(&format!("{prefix}.norm"), gated, None)?,
            lm_head,
        };
        if let Some(q4) = &self.q4 {
            if !model.has_q4_weights() {
                return Err(BuildError::Other(format!(
                    "the 4-bit selection (modules {:?}, skip {:?}) matches no linear weight",
                    q4.modules, q4.skip
                )));
            }
        }
        if self.q8 && !model.has_q8_weights() {
            return Err(BuildError::Other(
                "8-bit weights were requested but no linear weight was quantized to Q8".to_string(),
            ));
        }
        Ok(model)
    }

    /// The values of `name`, which must have the shape `want`.
    fn shaped(&self, name: &str, want: &[usize]) -> Result<Vec<f32>> {
        let (data, shape) = self.read(name)?;
        if shape != want {
            return Err(BuildError::Other(format!(
                "{name} has shape {shape:?}, expected {want:?}"
            )));
        }
        Ok(data)
    }

    /// The norm `prefix` of the hidden size, or of a head whose values stand in `order`:
    /// `x / rms(x) * w`, or with `1 + w` where the weights are stored less 1.
    fn norm_of(&self, prefix: &str, less_one: bool, order: Option<&[usize]>) -> Result<RMSNorm> {
        let n = order.map_or(self.config.hidden_size, <[usize]>::len);
        let w = self.shaped(&format!("{prefix}.weight"), &[n])?;
        let more = if less_one { 1.0 } else { 0.0 };
        let weight: Vec<f32> = match order {
            Some(order) => order.iter().map(|&i| more + w[i]).collect(),
            None => w.iter().map(|w| more + w).collect(),
        };
        let weight = UnifiedTensor::new(&self.ctx, &weight, &[n]);
        Ok(RMSNorm::new(self.wrap(weight), self.config.norm_eps))
    }

    /// Grouped-query attention with a norm on each query and key head. The query projection
    /// of Qwen3.5 also gives the gate of the output, head by head.
    fn headed(&self, prefix: &str, text: &Qwen35TextConfig) -> Result<Attention> {
        let c = &self.config;
        let (hidden, n_heads) = (c.hidden_size, c.num_attention_heads);
        let num_kv_heads = c.num_key_value_heads.unwrap_or(n_heads);
        let head_dim = c.head_dim.unwrap_or(hidden / n_heads.max(1));
        let order = paired(head_dim, text.rotary_dim);
        let q_name = format!("{prefix}.q_proj.weight");
        let k_name = format!("{prefix}.k_proj.weight");
        // A head of the query projection has its queries and then its gate.
        let q_dim = head_dim * (1 + usize::from(text.gated));
        let both = self.shaped(&q_name, &[n_heads * q_dim, hidden])?;
        let keys = self.shaped(&k_name, &[num_kv_heads * head_dim, hidden])?;
        let q_bias = self.read_optional_bias(&format!("{prefix}.q_proj"), n_heads * q_dim)?;
        let k_bias =
            self.read_optional_bias(&format!("{prefix}.k_proj"), num_kv_heads * head_dim)?;
        if text.attention_bias && (q_bias.is_none() || k_bias.is_none()) {
            return Err(BuildError::Other(format!(
                "{prefix}: attention_bias is true but q_proj.bias or k_proj.bias is missing"
            )));
        }
        // Head `h` of `heads`, its values in `order`.
        let heads = |n: usize, each: usize, order: &[usize]| -> Vec<usize> {
            let head = |h: usize| order.iter().map(move |i| h * each + i);
            (0..n).flat_map(head).collect()
        };
        let gate: Vec<usize> = (head_dim..2 * head_dim).collect();
        let part =
            |name: &str, data: &[f32], bias: Option<&[f32]>, rows: Vec<usize>, module: &str| {
                let n = rows.len();
                let part_bias: Option<Vec<f32>> =
                    bias.map(|b| rows.iter().map(|&r| b[r]).collect());
                let data = pick_rows(data, hidden, rows.into_iter());
                self.build_linear_from_rows(name, &data, n, hidden, part_bias.as_deref(), module, 0)
            };
        let q_rows = heads(n_heads, q_dim, &order);
        let gate_rows = text.gated.then(|| heads(n_heads, q_dim, &gate));
        let k_rows = heads(num_kv_heads, head_dim, &order);
        let turned = text.rotary_dim / 2;
        let freqs: Vec<f32> = (0..head_dim / 2)
            .map(|i| {
                if i >= turned {
                    return 0.0;
                }
                let exponent = 2.0 * i as f64 / text.rotary_dim as f64;
                (1.0 / text.rope_theta.powf(exponent)) as f32
            })
            .collect();
        let freqs = RopeFreqs::new(&self.ctx, &freqs, head_dim)
            .map_err(|e| BuildError::Other(format!("{prefix}: {e}")))?;
        let v_proj = self.build_linear(&format!("{prefix}.v_proj"), "v_proj", 0)?;
        let o_proj = self.build_linear(&format!("{prefix}.o_proj"), "o_proj", 0)?;
        if text.attention_bias && (v_proj.bias.is_none() || o_proj.bias.is_none()) {
            return Err(BuildError::Other(format!(
                "{prefix}: attention_bias is true but v_proj.bias or o_proj.bias is missing"
            )));
        }
        Ok(Attention {
            q_proj: part(&q_name, &both, q_bias.as_deref(), q_rows, "q_proj")?,
            k_proj: part(&k_name, &keys, k_bias.as_deref(), k_rows, "k_proj")?,
            v_proj,
            o_proj,
            n_heads,
            head_dim,
            num_kv_heads,
            dropout_prob: 0.0,
            rope_theta: text.rope_theta as f32,
            rope_inv_freq: Some(freqs),
            q_norm: Some(self.norm_of(&format!("{prefix}.q_norm"), text.gated, Some(&order))?),
            k_norm: Some(self.norm_of(&format!("{prefix}.k_norm"), text.gated, Some(&order))?),
            window: None,
            rope: true,
            fused: FusedSlot::default(),
            out_gate: gate_rows
                .map(|rows| part(&q_name, &both, q_bias.as_deref(), rows, "q_proj"))
                .transpose()?,
        })
    }

    /// The experts of the layer `prefix`, with their router. The released files of Qwen3.5
    /// have those of a layer in two tensors, and those of Qwen3 each on its own.
    fn experts(&self, prefix: &str, e: &ExpertsConfig) -> Result<Experts> {
        let hidden = self.config.hidden_size;
        let name = |part: &str| format!("{prefix}.{part}");
        let q4 = self.q4_for(&name("experts.weight"), &[hidden, e.inter]);
        let q4 = q4.map(|q4| q4.group);
        let encoding = q4.map_or(ExpertEncoding::F16, |group| ExpertEncoding::Q4 {
            group: group.size() as u32,
        });
        let picks = RowPicks {
            experts: e.count,
            top_k: e.top_k,
            shared: e.shared,
        };
        let all = e.count + usize::from(e.shared);
        let slots = ExpertSlots::with_encoding(&self.ctx, all, hidden, e.inter, encoding);
        let slots = slots.map_err(|e| BuildError::Other(format!("{prefix}: {e}")))?;
        let ready = self.engine.moe_routed_rows_ready(&self.ctx, &slots, picks);
        ready.map_err(|e| BuildError::Other(format!("{prefix}: {e}")))?;
        let (gate_up, down) = (name("experts.gate_up_proj"), name("experts.down_proj"));
        // An expert on its own, or the shared one.
        let one = |slot: usize, which: String| {
            let part = |part: &str, shape: [usize; 2]| {
                self.shaped(&name(&format!("{which}.{part}.weight")), &shape)
            };
            let mut gate_up = part("gate_proj", [e.inter, hidden])?;
            gate_up.extend(part("up_proj", [e.inter, hidden])?);
            let down = part("down_proj", [hidden, e.inter])?;
            self.write_expert(&slots, (slot, q4), &gate_up, &down)
        };
        if self.has(&gate_up)? {
            let of = |i: usize, n: usize| i * n * hidden * e.inter..(i + 1) * n * hidden * e.inter;
            let gate_up_shape = [e.count, 2 * e.inter, hidden];
            self.with_values(&gate_up, &gate_up_shape, &mut |gate_up| {
                self.with_values(&down, &[e.count, hidden, e.inter], &mut |down| {
                    (0..e.count).try_for_each(|i| {
                        self.write_expert(&slots, (i, q4), &gate_up(of(i, 2)), &down(of(i, 1)))
                    })
                })
            })?;
        } else {
            (0..e.count).try_for_each(|i| one(i, format!("experts.{i}")))?;
        }
        let mut router = self.shaped(&name("gate.weight"), &[e.count, hidden])?;
        if e.shared {
            one(e.count, "shared_expert".to_string())?;
            router.extend(self.shaped(&name("shared_expert_gate.weight"), &[1, hidden])?);
        }
        let dtype = self.linear_dtype();
        let router = UnifiedTensor::from_f32_transposed(&self.ctx, &router, all, hidden, dtype);
        Ok(Experts {
            router: Linear::new(self.wrap(router)),
            slots,
            picks,
        })
    }

    /// Calls `with` with a way to read the f32 values of a range of the tensor `name`, which
    /// must have the shape `want`: the experts of a layer take gigabytes at once.
    fn with_values(
        &self,
        name: &str,
        want: &[usize],
        with: &mut dyn FnMut(Values<'_>) -> Result<()>,
    ) -> Result<()> {
        let failed = |e: String| BuildError::Other(format!("{name}: {e}"));
        let stored = self.weights.get_tensor_metadata(name);
        let stored = stored.map_err(|e| failed(e.to_string()))?;
        if stored.shape != want {
            let shape = stored.shape;
            return Err(failed(format!("shape {shape:?}, expected {want:?}")));
        }
        let size = match stored.dtype {
            Dtype::BF16 | Dtype::F16 => 2,
            Dtype::F32 => 4,
            other => return Err(failed(format!("stored as {other:?}"))),
        };
        let mut done = Ok(());
        let read = self.weights.read_bytes(name, |bytes, _| {
            done = with(&|range| {
                let mut out = Vec::with_capacity(range.len());
                widen(
                    stored.dtype,
                    &bytes[range.start * size..range.end * size],
                    &mut out,
                );
                out
            });
        });
        read.map_err(|e| failed(e.to_string()))?;
        done
    }

    /// Writes an expert into its slot, in f16 or in 4 bits with so many weights to a scale.
    fn write_expert(
        &self,
        slots: &ExpertSlots,
        (slot, q4): (usize, Option<Q4Group>),
        gate_up: &[f32],
        down: &[f32],
    ) -> Result<()> {
        let failed = |e: String| BuildError::Other(format!("expert {slot}: {e}"));
        let Some(group) = q4 else {
            let written = slots.write_expert_f32(&self.ctx, slot, gate_up, down);
            return written.map_err(failed);
        };
        let (hidden, inter) = (slots.hidden(), slots.inter());
        let section = ExpertEncoding::q4_section_bytes(hidden, inter, group.size());
        let mut entry = Vec::with_capacity(slots.slot_bytes());
        let (gate, up) = gate_up.split_at(inter * hidden);
        for (i, (part, cols)) in [(gate, hidden), (up, hidden), (down, inter)]
            .iter()
            .enumerate()
        {
            let words = quantize_rows(part, part.len() / cols, *cols, group);
            let words = words.map_err(|e| failed(e.to_string()))?;
            entry.extend_from_slice(bytemuck::cast_slice(&words));
            entry.resize((i + 1) * section, 0);
        }
        slots
            .write_slot_bytes(&self.ctx, slot, &entry)
            .map_err(failed)
    }

    /// The Gated DeltaNet `prefix`.
    fn delta_net(&self, prefix: &str, dims: DeltaDims, taps: usize) -> Result<DeltaNet> {
        let hidden = self.config.hidden_size;
        let (channels, heads) = (dims.channels(), dims.value_heads);
        let name = |part: &str| format!("{prefix}.{part}");
        let conv = self.shaped(&name("conv1d.weight"), &[channels, 1, taps])?;
        // The kernel reads one tap of all channels after the other.
        let by_tap = (0..taps * channels).map(|i| conv[(i % channels) * taps + i / channels]);
        let by_tap: Vec<f32> = by_tap.collect();
        let mut constants = self.shaped(&name("A_log"), &[heads])?;
        constants.iter_mut().for_each(|a| *a = a.exp());
        constants.extend(self.shaped(&name("dt_bias"), &[heads])?);
        let mut gates = self.shaped(&name("in_proj_b.weight"), &[heads, hidden])?;
        gates.extend(self.shaped(&name("in_proj_a.weight"), &[heads, hidden])?);
        let gates = UnifiedTensor::from_f32_transposed(
            &self.ctx,
            &gates,
            2 * heads,
            hidden,
            self.linear_dtype(),
        );
        let norm = self.shaped(&name("norm.weight"), &[dims.value_dim])?;
        let upload = |data: &[f32], shape: &[usize]| UnifiedTensor::new(&self.ctx, data, shape);
        let proj = |part: &str| self.build_linear(&name(part), part, 0);
        Ok(DeltaNet {
            in_qkv: proj("in_proj_qkv")?,
            in_z: proj("in_proj_z")?,
            in_ba: Linear::new(self.wrap(gates)),
            out_proj: proj("out_proj")?,
            dims,
            conv: upload(&by_tap, &[taps, channels]),
            heads: upload(&constants, &[2, heads]),
            norm: upload(&norm, &[dims.value_dim]),
            eps: self.config.norm_eps,
        })
    }

    /// The table `name` as the checkpoint stores it, on the host.
    fn host_table(&self, name: &str) -> Result<HostTable> {
        let failed = |e: String| BuildError::Other(format!("{name}: {e}"));
        let stored = self.weights.get_tensor_metadata(name);
        let stored = stored.map_err(|e| failed(e.to_string()))?;
        let want = [self.config.vocab_size, self.config.hidden_size];
        if stored.shape != want {
            return Err(failed(format!(
                "shape {:?}, expected {want:?}",
                stored.shape
            )));
        }
        let mut bytes = Vec::new();
        let dtype = match stored.dtype {
            Dtype::BF16 | Dtype::F16 | Dtype::F32 => {
                self.weights
                    .read_bytes(name, |b, _| bytes = b.to_vec())
                    .map_err(|e| failed(e.to_string()))?;
                stored.dtype
            }
            _ => {
                let (values, _) = self.read(name)?;
                bytes = bytemuck::cast_slice(&values).to_vec();
                Dtype::F32
            }
        };
        Ok(HostTable {
            ctx: self.ctx.clone(),
            bytes,
            dtype,
            width: want[1],
        })
    }

    /// The projection to the vocabulary whose rows are those of `table`, in parts that
    /// this device can bind.
    fn head_of(&self, table: &HostTable) -> Result<Vec<Linear>> {
        let limit = self.ctx.profile().max_storage_binding_size;
        let part = usize::try_from(limit).unwrap_or(usize::MAX).min(HEAD_PART);
        let row = table.width * self.linear_dtype().size_bytes();
        let rows = (part / row.max(1)).max(1);
        let mut values = Vec::new();
        (0..table.len())
            .step_by(rows)
            .map(|first| {
                let n = rows.min(table.len() - first);
                values.clear();
                table.values(first, n, &mut values);
                let width = table.width;
                let weight = self.upload_linear_transposed("lm_head.weight", &values, n, width)?;
                Ok(Linear::new(self.wrap(weight)))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{paired, pick_rows};

    #[test]
    fn turned_values_stand_half_a_head_from_their_partners() {
        // Values 0 to 3 are turned, 0 with 2 and 1 with 3; 4 to 11 are not.
        let order = paired(12, 4);
        assert_eq!(order, [0, 1, 4, 5, 6, 7, 2, 3, 8, 9, 10, 11]);
        assert_eq!((order[6], order[7]), (order[0] + 2, order[1] + 2));
        // A head that is turned whole keeps its order.
        assert_eq!(paired(6, 6), [0, 1, 2, 3, 4, 5]);
        let rows = pick_rows(&[0.0, 1.0, 10.0, 11.0, 20.0, 21.0], 2, [2, 0].into_iter());
        assert_eq!(rows, [20.0, 21.0, 0.0, 1.0]);
    }
}
