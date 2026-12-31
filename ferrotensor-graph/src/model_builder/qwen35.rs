//! Builds the text models of Qwen3.5, and Qwen3 with experts, from a checkpoint (see
//! [`crate::qwen35`]).

use super::muse::wrong_shape;
use super::{BuildError, Lfm2ModelBuilder, Result};
use crate::family::Act;
use crate::fused::FusedSlot;
use crate::qwen35::{DeltaNet, Experts, FeedForward, Mixer, Qwen35Layer, Qwen35Model};
use crate::{Attention, Linear, RMSNorm, MLP};
use ferrotensor_backend::q4::{quantize_rows, Q4Group};
use ferrotensor_backend::{
    ComputeEngine, DType, DeltaDims, ExpertEncoding, ExpertSlots, GateAct, RopeFreqs, RowPicks,
    UnifiedTensor, WgpuContext,
};
use ferrotensor_loader::qwen35_config::{ExpertsConfig, Qwen35TextConfig};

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

/// The weight of a convolution of every channel by itself as its kernel reads it, one tap of
/// all channels after the other. The files have `[channels, 1, taps]`.
pub(crate) fn by_tap(conv: &[f32], channels: usize, taps: usize) -> Vec<f32> {
    let from = (0..taps * channels).map(|i| (i % channels) * taps + i / channels);
    from.map(|i| conv[i]).collect()
}

/// The rows `order` of `data`, whose rows have `cols` values.
pub(crate) fn pick_rows(data: &[f32], cols: usize, order: &[usize]) -> Vec<f32> {
    let row = |&r: &usize| data[r * cols..(r + 1) * cols].iter().copied();
    order.iter().flat_map(row).collect()
}

/// Attention that RoPE of the base `rope_theta` turns in the first `rotary` values of a
/// head. The values of a query or key head, and of its norm, stand in the order of
/// [`paired`].
pub(crate) fn partly_turned_attention(
    ctx: &WgpuContext,
    (n_heads, num_kv_heads, head_dim): (usize, usize, usize),
    (rope_theta, rotary): (f64, usize),
    [q_proj, k_proj, v_proj, o_proj]: [Linear; 4],
    [q_norm, k_norm]: [RMSNorm; 2],
) -> std::result::Result<Attention, String> {
    let freqs: Vec<f32> = (0..head_dim / 2)
        .map(|i| {
            if i >= rotary / 2 {
                return 0.0;
            }
            let exponent = 2.0 * i as f64 / rotary as f64;
            (1.0 / rope_theta.powf(exponent)) as f32
        })
        .collect();
    let freqs = RopeFreqs::new(ctx, &freqs, head_dim).map_err(|e| e.to_string())?;
    Ok(Attention {
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        n_heads,
        head_dim,
        rotary_dim: head_dim,
        num_kv_heads,
        dropout_prob: 0.0,
        rope_theta: rope_theta as f32,
        rope_inv_freq: Some(freqs),
        q_norm: Some(q_norm),
        k_norm: Some(k_norm),
        window: None,
        attention_scale: None,
        rope: true,
        alibi: None,
        fused: FusedSlot::default(),
    })
}

impl Lfm2ModelBuilder<'_> {
    /// The text model of Qwen3.5, with or without experts, or Qwen3 with experts, for
    /// inference over a cache in pages (see [`crate::qwen35`]). The tensors are those of
    /// the released checkpoint, or of one of the text model alone. `text` holds the fields
    /// only this family has, from
    /// [`load_qwen35_config`](ferrotensor_loader::qwen35_config::load_qwen35_config).
    ///
    /// The storage of the weights follows [`with_f16_weights`](Self::with_f16_weights),
    /// [`with_q4_weights`](Self::with_q4_weights) and
    /// [`with_q8_weights`](Self::with_q8_weights), except for the two projections of a
    /// Gated DeltaNet that steer its heads and for a router: these are small and stay in
    /// f32, so that no product rounds their inputs. A rounded router picks other experts
    /// where two are nearly tied. Experts are in 4 bits where the selection takes them, and
    /// in f16 otherwise.
    ///
    /// # Errors
    /// When a tensor is missing or has the wrong shape, when this device cannot run the
    /// layers, and when the builder is set to train, to add adapters, to share the head
    /// with the embedding or to store experts in 8 bits.
    pub fn build_qwen35(self, text: &Qwen35TextConfig) -> Result<Qwen35Model> {
        let limit = ComputeEngine::storage_binding_limit(&self.ctx);
        self.build_qwen35_with(text, usize::try_from(limit).unwrap_or(usize::MAX))
    }

    /// [`build_qwen35`](Self::build_qwen35) as on a device whose storage bindings hold
    /// `max_binding` bytes of the output head.
    ///
    /// # Errors
    ///
    /// As [`build_qwen35`](Self::build_qwen35).
    #[doc(hidden)]
    pub fn build_qwen35_with(
        self,
        text: &Qwen35TextConfig,
        max_binding: usize,
    ) -> Result<Qwen35Model> {
        self.check_qwen35_settings(text)?;
        let c = &self.config;
        let delta = text.delta.map(|d| {
            let dims = DeltaDims {
                key_heads: d.key_heads,
                value_heads: d.value_heads,
                key_dim: d.key_dim,
                value_dim: d.value_dim,
            };
            (dims, d.taps)
        });
        if let Some((dims, taps)) = delta {
            let ready = self.engine.delta_rows_ready(&self.ctx, dims, taps);
            ready.map_err(BuildError::Other)?;
        }
        let heads = self.heads();
        if text.recurrent.contains(&false)
            && !self.engine.paged_attention_ready(&self.ctx, heads, false)
        {
            let (heads, kv_heads, head_dim) = heads;
            return Err(BuildError::Other(format!(
                "this device cannot run attention over pages for {heads} heads and {kv_heads} key-value heads of {head_dim} values"
            )));
        }
        let nested = self.has("model.language_model.embed_tokens.weight")?;
        let prefix = if nested {
            "model.language_model"
        } else {
            "model"
        };
        self.check_stored_layers(prefix)?;
        if let Some(experts) = &text.experts {
            // Room for the experts of one layer, given back at once: experts that this
            // device does not take are refused before a weight is read.
            self.expert_slots(&format!("{prefix}.layers.0.mlp"), experts)?;
        }
        // The tables of tokens first: a vocabulary that does not fit them is refused before
        // the layers are loaded.
        let table = format!("{prefix}.embed_tokens");
        let embed_tokens = self.muse_embedding(&table)?;
        let lm_head = if self.has("lm_head.weight")? {
            self.head_in_parts("lm_head", max_binding)?
        } else if c.tie_word_embeddings == Some(true) {
            self.head_in_parts(&table, max_binding)?
        } else {
            return Err(BuildError::Other(
                "lm_head.weight is missing, and tie_word_embeddings is not true".to_string(),
            ));
        };
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (l, &recurrent) in text.recurrent.iter().enumerate() {
            let at = |name: &str| format!("{prefix}.layers.{l}.{name}");
            let mixer = match delta.filter(|_| recurrent) {
                Some((dims, taps)) => {
                    Mixer::Delta(self.delta_net(&at("linear_attn"), dims, taps)?)
                }
                None => self.headed(&at("self_attn"), text)?,
            };
            let mlp = match &text.experts {
                Some(experts) => FeedForward::Experts(self.experts(&at("mlp"), experts)?),
                None => {
                    let (hidden, inter) = (c.hidden_size, c.intermediate_size);
                    FeedForward::Dense(MLP {
                        gate_proj: Some(self.plain_linear(&at("mlp.gate_proj"), [inter, hidden])?),
                        up_proj: self.plain_linear(&at("mlp.up_proj"), [inter, hidden])?,
                        down_proj: self.plain_linear(&at("mlp.down_proj"), [hidden, inter])?,
                        act: Act::Silu,
                        fused: FusedSlot::default(),
                    })
                }
            };
            layers.push(Qwen35Layer {
                input_norm: self.norm_of(&at("input_layernorm"), text.gated, None)?,
                mixer,
                mlp_norm: self.norm_of(&at("post_attention_layernorm"), text.gated, None)?,
                mlp,
            });
        }
        let model = Qwen35Model {
            embed_tokens,
            layers,
            norm: self.norm_of(&format!("{prefix}.norm"), text.gated, None)?,
            lm_head,
            max_positions: c.max_position_embeddings,
        };
        self.check_all_read("The text model", &[prefix, "lm_head"])?;
        self.check_q4_selection(model.has_q4_weights())?;
        Ok(model)
    }

    /// Refuses the settings of the builder that this family does not follow, and a
    /// checkpoint that somebody else quantized.
    fn check_qwen35_settings(&self, text: &Qwen35TextConfig) -> Result<()> {
        for (set, what) in [
            (self.lora_config.is_some(), "LoRA adapters"),
            (self.trainable_base, "trainable base weights"),
            (self.shared_head, "a head shared with the embedding"),
            (self.q8 && text.experts.is_some(), "experts in 8 bits"),
        ] {
            if set {
                return Err(BuildError::Other(format!(
                    "Qwen3.5 and Qwen3 with experts run for inference: {what} is not supported"
                )));
            }
        }
        let (_, _, head_dim) = self.heads();
        if text.rotary_dim > head_dim || !text.rotary_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "RoPE cannot turn {} of the {head_dim} values of a head",
                text.rotary_dim
            )));
        }
        self.check_quantized_storage()?;
        // The token table and the head are read as Muse's are, which can be packed.
        if let Some(packed) = self
            .weights
            .tensor_names()
            .find(|name| name.ends_with(".weight_packed"))
        {
            return Err(BuildError::Other(format!(
                "{packed}: a checkpoint of this family with packed weights is not supported"
            )));
        }
        self.check_not_pre_quantized()
    }

    /// The query heads, the key-value heads and the values of a head.
    fn heads(&self) -> (usize, usize, usize) {
        let c = &self.config;
        let heads = c.num_attention_heads;
        (
            heads,
            c.num_key_value_heads.unwrap_or(heads),
            c.head_dim.unwrap_or(c.hidden_size / heads.max(1)),
        )
    }

    /// The projection of the hidden size to `outputs` values with the rows `data`, in f32
    /// whatever the builder stores the others in.
    fn in_f32(&self, data: &[f32], outputs: usize) -> Linear {
        let hidden = self.config.hidden_size;
        let weight =
            UnifiedTensor::from_f32_transposed(&self.ctx, data, outputs, hidden, DType::FP32);
        Linear::new(self.wrap(weight))
    }

    /// The projection `prefix`, `[outputs, inputs]` in the file and without a bias.
    fn plain_linear(&self, prefix: &str, want: [usize; 2]) -> Result<Linear> {
        self.refuse_bias(prefix)?;
        let linear = self.build_linear(prefix, prefix, 0)?;
        let got = [linear.out_features(), linear.in_features()];
        if got != want {
            return Err(wrong_shape(&format!("{prefix}.weight"), &got, &want));
        }
        Ok(linear)
    }

    /// The norm `prefix` of the hidden size, or of a head whose values stand in `order`:
    /// `x / rms(x) * w`, or with `1 + w` where the weights are stored less 1.
    fn norm_of(&self, prefix: &str, less_one: bool, order: Option<&[usize]>) -> Result<RMSNorm> {
        let n = order.map_or(self.config.hidden_size, <[usize]>::len);
        let mut weight = self.exact_values(&format!("{prefix}.weight"), &[n])?;
        if let Some(order) = order {
            weight = pick_rows(&weight, 1, order);
        }
        if less_one {
            weight.iter_mut().for_each(|w| *w += 1.0);
        }
        let weight = UnifiedTensor::new(&self.ctx, &weight, &[n]);
        Ok(RMSNorm::new(self.wrap(weight), self.config.norm_eps))
    }

    /// Grouped-query attention with a norm on each query and key head. The query projection
    /// of Qwen3.5 also gives the gate of the output, head by head.
    fn headed(&self, prefix: &str, text: &Qwen35TextConfig) -> Result<Mixer> {
        let hidden = self.config.hidden_size;
        let (n_heads, num_kv_heads, head_dim) = self.heads();
        let order = paired(head_dim, text.rotary_dim);
        let at = |name: &str| format!("{prefix}.{name}");
        let read = |name: &str, rows: usize| {
            self.refuse_bias(&at(name))?;
            self.exact_values(&at(&format!("{name}.weight")), &[rows, hidden])
        };
        // Of each of the `heads` heads in `all`, which have `each` rows, those of `order`.
        let part = |name: &str, all: &[f32], (heads, each): (usize, usize), order: &[usize]| {
            let head = |h: usize| order.iter().map(move |i| h * each + i);
            let rows: Vec<usize> = (0..heads).flat_map(head).collect();
            let data = pick_rows(all, hidden, &rows);
            let name = at(&format!("{name}.weight"));
            let weight = self.upload_linear_transposed(&name, &data, rows.len(), hidden)?;
            Ok::<_, BuildError>(Linear::new(self.wrap(weight)))
        };
        // A head of the query projection has its queries and then its gate.
        let q_rows = head_dim * (1 + usize::from(text.gated));
        let queries = read("q_proj", n_heads * q_rows)?;
        let keys = read("k_proj", num_kv_heads * head_dim)?;
        let gate = text.gated.then(|| {
            let last: Vec<usize> = (head_dim..2 * head_dim).collect();
            part("q_proj", &queries, (n_heads, q_rows), &last)
        });
        let (heads, kv) = (n_heads * head_dim, num_kv_heads * head_dim);
        let norm = |name: &str| self.norm_of(&at(name), text.gated, Some(&order));
        let attention = partly_turned_attention(
            &self.ctx,
            self.heads(),
            (text.rope_theta, text.rotary_dim),
            [
                part("q_proj", &queries, (n_heads, q_rows), &order)?,
                part("k_proj", &keys, (num_kv_heads, head_dim), &order)?,
                self.plain_linear(&at("v_proj"), [kv, hidden])?,
                self.plain_linear(&at("o_proj"), [hidden, heads])?,
            ],
            [norm("q_norm")?, norm("k_norm")?],
        )
        .map_err(|e| BuildError::Other(format!("{prefix}: {e}")))?;
        Ok(Mixer::Attention {
            attention,
            gate: gate.transpose()?,
        })
    }

    /// Empty room for the experts of the layer `prefix` on the device, how the router picks
    /// among them, and the weights to a scale where they are in 4 bits.
    fn expert_slots(
        &self,
        prefix: &str,
        e: &ExpertsConfig,
    ) -> Result<(ExpertSlots, RowPicks, Option<Q4Group>)> {
        let hidden = self.config.hidden_size;
        let q4 = self.q4_for(&format!("{prefix}.experts.weight"), &[hidden, e.inter]);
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
        Ok((slots, picks, q4))
    }

    /// The experts of the layer `prefix`, with their router. The released files of Qwen3.5
    /// have those of a layer in two tensors, and those of Qwen3 each on its own.
    fn experts(&self, prefix: &str, e: &ExpertsConfig) -> Result<Experts> {
        let hidden = self.config.hidden_size;
        let name = |part: &str| format!("{prefix}.{part}");
        let (slots, picks, q4) = self.expert_slots(prefix, e)?;
        let (gate_up, down) = (name("experts.gate_up_proj"), name("experts.down_proj"));
        // An expert on its own, or the shared one.
        let one = |slot: usize, which: String| {
            let part = |part: &str, shape: [usize; 2]| {
                self.exact_values(&name(&format!("{which}.{part}.weight")), &shape)
            };
            let mut gate_up = part("gate_proj", [e.inter, hidden])?;
            gate_up.extend(part("up_proj", [e.inter, hidden])?);
            let down = part("down_proj", [hidden, e.inter])?;
            self.write_expert(&slots, (slot, q4), &gate_up, &down)
        };
        if self.has(&gate_up)? {
            let numel = hidden * e.inter;
            self.check_shape(&gate_up, &[e.count, 2 * e.inter, hidden])?;
            self.check_shape(&down, &[e.count, hidden, e.inter])?;
            // The experts of a layer take gigabytes at once.
            let expert = |name: &str, i: usize, n: usize| {
                let values = self.weights.read_f32_range(name, i * n, n);
                values.map_err(|e| BuildError::Other(format!("{name}: {e}")))
            };
            for i in 0..e.count {
                let gate_up = expert(&gate_up, i, 2 * numel)?;
                self.write_expert(&slots, (i, q4), &gate_up, &expert(&down, i, numel)?)?;
            }
        } else {
            (0..e.count).try_for_each(|i| one(i, format!("experts.{i}")))?;
        }
        let mut router = self.exact_values(&name("gate.weight"), &[e.count, hidden])?;
        if e.shared {
            one(e.count, "shared_expert".to_string())?;
            router.extend(self.exact_values(&name("shared_expert_gate.weight"), &[1, hidden])?);
        }
        let all = e.count + usize::from(e.shared);
        let router = self.in_f32(&router, all);
        Ok(Experts {
            router,
            slots,
            picks,
        })
    }

    /// Fails unless `name` has the shape `want`, without reading it.
    fn check_shape(&self, name: &str, want: &[usize]) -> Result<()> {
        let stored = self.weights.get_tensor_metadata(name);
        let stored = stored.map_err(|e| BuildError::Other(format!("{name}: {e}")))?;
        if stored.shape != want {
            return Err(wrong_shape(name, &stored.shape, want));
        }
        Ok(())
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
        let conv = self.exact_values(&name("conv1d.weight"), &[channels, 1, taps])?;
        let mut constants = self.exact_values(&name("A_log"), &[heads])?;
        constants.iter_mut().for_each(|a| *a = a.exp());
        constants.extend(self.exact_values(&name("dt_bias"), &[heads])?);
        let mut gates = self.exact_values(&name("in_proj_b.weight"), &[heads, hidden])?;
        gates.extend(self.exact_values(&name("in_proj_a.weight"), &[heads, hidden])?);
        let norm = self.exact_values(&name("norm.weight"), &[dims.value_dim])?;
        let upload = |data: &[f32], shape: &[usize]| UnifiedTensor::new(&self.ctx, data, shape);
        let values = heads * dims.value_dim;
        Ok(DeltaNet {
            in_qkv: self.plain_linear(&name("in_proj_qkv"), [channels, hidden])?,
            in_z: self.plain_linear(&name("in_proj_z"), [values, hidden])?,
            in_ba: self.in_f32(&gates, 2 * heads),
            out_proj: self.plain_linear(&name("out_proj"), [hidden, values])?,
            dims,
            conv: upload(&by_tap(&conv, channels, taps), &[taps, channels]),
            heads: upload(&constants, &[2, heads]),
            norm: upload(&norm, &[dims.value_dim]),
            eps: self.config.norm_eps,
            act: GateAct::Silu,
        })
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
        let rows = pick_rows(&[0.0, 1.0, 10.0, 11.0, 20.0, 21.0], 2, &[2, 0]);
        assert_eq!(rows, [20.0, 21.0, 0.0, 1.0]);
    }
}
