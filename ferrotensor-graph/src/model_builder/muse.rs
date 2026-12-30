//! Builds Muse Glimmer 1.5's text model and its draft head from their checkpoints.

use super::{stored_layers, BuildError, Lfm2ModelBuilder, Result};
use crate::muse::{MuseBlock, MuseEmbedding, MuseModel, MuseTable, INT4_GROUP};
use crate::muse_draft::{DraftBlock, DraftConv, DraftSelector, MuseDraft};
use crate::paged::LayerShape;
use crate::{Linear, RMSNorm};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::q4::{pack_fractional_bytes, packed_words, Q4Group};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor};
use ferrotensor_loader::draft_config::DraftConfig;
use ferrotensor_loader::muse_config::{check_packing, MuseTextConfig};
use safetensors::Dtype;
use std::collections::HashSet;
use std::ops::Range;

/// A projection of a checkpoint: `[outputs, inputs]` in the file.
struct Projection {
    /// Its name without `.weight`.
    prefix: String,
    /// Values of a row that it reads.
    inputs: usize,
    /// Values of a row that it gives.
    outputs: usize,
}

/// The INT4 tensors of a projection in Meta's build, as bytes, a row for each output:
/// 4-bit codes, and an f16 scale and a fractional f16 zero point for every
/// [`INT4_GROUP`] inputs.
struct Int4Rows {
    codes: Vec<u8>,
    scales: Vec<u8>,
    offsets: Vec<u8>,
}

impl Int4Rows {
    /// The rows `range` of `outputs`.
    fn part(&self, range: &Range<usize>, outputs: usize) -> Self {
        let part = |all: &[u8]| {
            let row = all.len() / outputs;
            all[range.start * row..range.end * row].to_vec()
        };
        Self {
            codes: part(&self.codes),
            scales: part(&self.scales),
            offsets: part(&self.offsets),
        }
    }
}

pub(super) fn wrong_shape(name: &str, got: &[usize], want: &[usize]) -> BuildError {
    BuildError::Other(format!("{name} has shape {got:?}, expected {want:?}"))
}

fn int4_group() -> Result<Q4Group> {
    Q4Group::new(INT4_GROUP).map_err(|e| BuildError::Other(e.to_string()))
}

impl Lfm2ModelBuilder<'_> {
    /// Refuses the settings of the builder that Muse and its draft head do not follow,
    /// and a checkpoint that somebody else quantized. `probe` is a projection that Meta's
    /// INT4 build stores packed.
    fn check_muse_settings(&self, probe: &str) -> Result<()> {
        for (set, what) in [
            (self.lora_config.is_some(), "LoRA adapters"),
            (self.trainable_base, "trainable base weights"),
            (self.shared_head, "a head shared with the embedding"),
            (self.q4.is_some(), "4-bit conversion"),
            (self.q8, "8-bit conversion"),
        ] {
            if set {
                return Err(BuildError::Other(format!(
                    "Muse Glimmer runs for inference with the weights of its checkpoint: {what} is not supported"
                )));
            }
        }
        if !self.has(&format!("{probe}.weight_packed"))? {
            return self.check_not_pre_quantized();
        }
        check_packing(self.config.quantization_config.as_ref()).map_err(BuildError::Other)
    }

    /// Refuses weights under `prefix` of more or fewer layers than the settings give.
    pub(super) fn check_stored_layers(&self, prefix: &str) -> Result<()> {
        let names = self.weights.tensor_names();
        let stored = stored_layers(names.filter(|name| name.starts_with(prefix)));
        let layers = self.config.num_hidden_layers;
        if stored != layers {
            return Err(BuildError::Other(format!(
                "the weights hold {stored} layers, but config.json gives num_hidden_layers {layers}"
            )));
        }
        Ok(())
    }

    /// Refuses a checkpoint with weights that begin with one of `prefixes` and that the
    /// model did not read: `what` would compute something else than the checkpoint says.
    pub(super) fn check_all_read(&self, what: &str, prefixes: &[&str]) -> Result<()> {
        let read: HashSet<String> = self.weights.tensors_read().into_iter().collect();
        let mut unread: Vec<&str> = self
            .weights
            .tensor_names()
            .filter(|name| prefixes.iter().any(|p| name.starts_with(p)) && !read.contains(*name))
            .collect();
        unread.sort_unstable();
        if !unread.is_empty() {
            return Err(BuildError::Other(format!(
                "{what} does not read {}",
                unread.join(", ")
            )));
        }
        Ok(())
    }

    /// A sliding window as the kernels take it.
    fn window(&self, positions: usize) -> Result<u32> {
        u32::try_from(positions).map_err(|_| {
            BuildError::Other(format!(
                "sliding_window {positions} does not fit in 32 bits"
            ))
        })
    }

    /// The bytes of `name`, which must be `[rows, columns]` values of `dtype`.
    fn exact_bytes(&self, name: &str, dtype: Dtype, want: [usize; 2]) -> Result<Vec<u8>> {
        let failed = |e| BuildError::Other(format!("{name}: {e}"));
        let info = self.weights.get_tensor_metadata(name).map_err(failed)?;
        if info.dtype != dtype {
            return Err(BuildError::Other(format!(
                "{name} is {:?}, expected {dtype:?}",
                info.dtype
            )));
        }
        if info.shape != want {
            return Err(wrong_shape(name, &info.shape, &want));
        }
        let mut out = Vec::new();
        self.weights
            .read_bytes(name, |bytes, _| out = bytes.to_vec())
            .map_err(failed)?;
        Ok(out)
    }

    /// The values of `name`, which must have the shape `want`.
    pub(super) fn exact_values(&self, name: &str, want: &[usize]) -> Result<Vec<f32>> {
        let (values, shape) = self.read(name)?;
        if shape != want {
            return Err(wrong_shape(name, &shape, want));
        }
        Ok(values)
    }

    fn int4_rows(&self, p: &Projection) -> Result<Int4Rows> {
        if !p.inputs.is_multiple_of(INT4_GROUP) {
            return Err(BuildError::Other(format!(
                "{}: rows of {} values are not whole groups of {INT4_GROUP}",
                p.prefix, p.inputs
            )));
        }
        let read = |part: &str, dtype, columns| {
            self.exact_bytes(&format!("{}.{part}", p.prefix), dtype, [p.outputs, columns])
        };
        Ok(Int4Rows {
            codes: read("weight_packed", Dtype::U8, p.inputs / 2)?,
            scales: read("weight_scale", Dtype::F16, p.inputs / INT4_GROUP)?,
            offsets: read("weight_offset", Dtype::F16, p.inputs / INT4_GROUP)?,
        })
    }

    /// `[inputs, outputs]` on the device, with the codes as they are.
    fn upload_int4(
        &self,
        name: &str,
        rows: &Int4Rows,
        inputs: usize,
        outputs: usize,
    ) -> Result<Linear> {
        let failed = |e: String| BuildError::Other(format!("{name}: {e}"));
        let group = int4_group()?;
        let Int4Rows {
            codes,
            scales,
            offsets,
        } = rows;
        let words = pack_fractional_bytes(codes, scales, offsets, inputs, outputs, group)
            .map_err(|e| failed(e.to_string()))?;
        let weight = UnifiedTensor::from_q4_words(&self.ctx, &words, [inputs, outputs], group)
            .map_err(|e| failed(e.to_string()))?;
        Ok(Linear::new(self.wrap(weight)))
    }

    /// Bytes that `outputs` columns of `inputs` values take on the device, `int4` or not.
    fn stored_bytes(&self, int4: bool, inputs: usize, outputs: usize) -> Result<usize> {
        Ok(if int4 {
            4 * packed_words(inputs, outputs, int4_group()?)
        } else {
            inputs * outputs * self.linear_dtype().size_bytes()
        })
    }

    pub(super) fn refuse_bias(&self, prefix: &str) -> Result<()> {
        let bias = format!("{prefix}.bias");
        if self.has(&bias)? {
            return Err(BuildError::Other(format!(
                "{bias}: the projections of this model have no bias, and this one would be left out"
            )));
        }
        Ok(())
    }

    /// The projections `parts`, which read the same rows, as one weight with their outputs
    /// side by side in that order; `None` when it takes more than `max_binding` bytes. All
    /// of them are INT4 or all are floats, as the first is.
    fn side_by_side(&self, parts: &[Projection], max_binding: usize) -> Result<Option<Linear>> {
        let Some(first) = parts.first() else {
            return Err(BuildError::Other("no projection to load".into()));
        };
        let (inputs, name) = (first.inputs, &first.prefix);
        let outputs = parts.iter().map(|p| p.outputs).sum();
        let int4 = self.has(&format!("{name}.weight_packed"))?;
        if self.stored_bytes(int4, inputs, outputs)? > max_binding {
            return Ok(None);
        }
        for p in parts {
            self.refuse_bias(&p.prefix)?;
        }
        if int4 {
            let mut all = Int4Rows {
                codes: Vec::new(),
                scales: Vec::new(),
                offsets: Vec::new(),
            };
            for p in parts {
                let rows = self.int4_rows(p)?;
                all.codes.extend(rows.codes);
                all.scales.extend(rows.scales);
                all.offsets.extend(rows.offsets);
            }
            return self.upload_int4(name, &all, inputs, outputs).map(Some);
        }
        let mut values = Vec::with_capacity(inputs * outputs);
        for p in parts {
            let want = [p.outputs, inputs];
            values.extend(self.exact_values(&format!("{}.weight", p.prefix), &want)?);
        }
        let weight = self.upload_linear_transposed(name, &values, outputs, inputs)?;
        Ok(Some(Linear::new(self.wrap(weight))))
    }

    /// [`side_by_side`](Self::side_by_side) for what has to be one weight.
    fn one_weight(&self, parts: &[Projection], max_binding: usize) -> Result<Linear> {
        self.side_by_side(parts, max_binding)?.ok_or_else(|| {
            let names: Vec<&str> = parts.iter().map(|p| p.prefix.as_str()).collect();
            BuildError::Other(format!(
                "{} take more than the {max_binding} bytes that one storage binding of this device holds",
                names.join(", ")
            ))
        })
    }

    /// The gate and the up projection of a feed-forward as one weight, or the two apart
    /// where one binding cannot hold both or the kernel that splits them does not build.
    fn gate_and_up(&self, gate_up: [Projection; 2], max_binding: usize) -> Result<Vec<Linear>> {
        if self.engine.fused_decode_ready(&self.ctx) {
            if let Some(both) = self.side_by_side(&gate_up, max_binding)? {
                return Ok(vec![both]);
            }
        }
        gate_up
            .into_iter()
            .map(|p| self.one_weight(&[p], max_binding))
            .collect()
    }

    /// Whether the table of tokens `prefix`, `[vocab, hidden]`, is INT4, after a check of
    /// its shape.
    fn check_token_table(&self, prefix: &str) -> Result<bool> {
        let hidden = self.config.hidden_size;
        let packed = format!("{prefix}.weight_packed");
        let int4 = self.has(&packed)?;
        let (name, columns) = if int4 {
            (packed, hidden / 2)
        } else {
            (format!("{prefix}.weight"), hidden)
        };
        let info = self
            .weights
            .get_tensor_metadata(&name)
            .map_err(|e| BuildError::Other(format!("{name}: {e}")))?;
        self.check_vocab_rows(&name, info.shape.first().copied().unwrap_or(0))?;
        let want = [self.config.vocab_size, columns];
        if info.shape != want {
            return Err(wrong_shape(&name, &info.shape, &want));
        }
        Ok(int4)
    }

    /// The output head with the rows of the table `prefix`, in parts of whole output rows
    /// of at most `max_binding` bytes each, one part when it fits.
    pub(super) fn head_in_parts(&self, prefix: &str, max_binding: usize) -> Result<Vec<Linear>> {
        let (name, stored) = ("lm_head.weight", format!("{prefix}.weight"));
        let (inputs, vocab) = (self.config.hidden_size, self.config.vocab_size);
        let int4 = self.check_token_table(prefix)?;
        self.refuse_bias("lm_head")?;
        let packed = int4
            .then(|| {
                self.int4_rows(&Projection {
                    prefix: prefix.into(),
                    inputs,
                    outputs: vocab,
                })
            })
            .transpose()?;
        let rows = (max_binding / self.stored_bytes(int4, inputs, 1)?.max(1)).max(1);
        (0..vocab)
            .step_by(rows)
            .map(|first| {
                let part = first..(first + rows).min(vocab);
                if let Some(packed) = &packed {
                    return self.upload_int4(name, &packed.part(&part, vocab), inputs, part.len());
                }
                let values = self
                    .weights
                    .read_f32_range(&stored, first * inputs, part.len() * inputs)
                    .map_err(|e| BuildError::Other(format!("{stored}: {e}")))?;
                let weight = self.upload_linear_transposed(name, &values, part.len(), inputs)?;
                Ok(Linear::new(self.wrap(weight)))
            })
            .collect()
    }

    pub(super) fn muse_embedding(&self, prefix: &str) -> Result<MuseEmbedding> {
        let (vocab, hidden) = (self.config.vocab_size, self.config.hidden_size);
        let table = if self.check_token_table(prefix)? {
            // The host decodes the rows, so their scales and zero points are read as f32.
            let groups = [vocab, hidden.div_ceil(INT4_GROUP)];
            let codes = format!("{prefix}.weight_packed");
            MuseTable::Int4 {
                codes: self.exact_bytes(&codes, Dtype::U8, [vocab, hidden / 2])?,
                scales: self.exact_values(&format!("{prefix}.weight_scale"), &groups)?,
                offsets: self.exact_values(&format!("{prefix}.weight_offset"), &groups)?,
            }
        } else {
            MuseTable::Float(self.exact_values(&format!("{prefix}.weight"), &[vocab, hidden])?)
        };
        Ok(MuseEmbedding {
            ctx: self.ctx.clone(),
            vocab,
            hidden,
            table,
        })
    }

    /// The heads of the attention of `config`, or why the kernels do not take them.
    fn muse_attention(&self) -> Result<LayerShape> {
        let c = &self.config;
        let heads = c.num_attention_heads;
        let kv_heads = c.num_key_value_heads.unwrap_or(heads);
        let head_dim = c.head_dim.unwrap_or(c.hidden_size / heads.max(1));
        // The kernels that split the joined rows take heads of whole pairs of vec4s.
        let taken = heads > 0
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && (8..=128).contains(&head_dim)
            && head_dim.is_multiple_of(8);
        if !taken {
            return Err(BuildError::Other(format!(
                "attention of {heads} heads and {kv_heads} key-value heads of {head_dim} values is not supported: \
                 a head has a multiple of 8 values, at most 128"
            )));
        }
        Ok(LayerShape {
            heads,
            kv_heads,
            head_dim,
            window: None,
            device: 0,
            draft: false,
            page_aux_f32: 0,
            aux_group_tokens: 0,
        })
    }

    /// Muse Glimmer 1.5's text model from a released checkpoint, tensors
    /// under `model.language_model.` and `lm_head`, for inference (see
    /// [`crate::muse`]). `muse` holds the fields only Muse has, from
    /// [`load_muse_config`](ferrotensor_loader::muse_config::load_muse_config).
    ///
    /// # Errors
    ///
    /// When a tensor is missing or has the wrong shape, when this device cannot build
    /// the kernels of the layers or bind a projection at once, and when the builder is
    /// set to train, to add adapters or to convert the weights.
    pub fn build_muse(self, muse: &MuseTextConfig) -> Result<MuseModel> {
        let limit = ComputeEngine::storage_binding_limit(&self.ctx);
        self.build_muse_with(muse, usize::try_from(limit).unwrap_or(usize::MAX))
    }

    /// [`build_muse`](Self::build_muse) as on a device whose storage bindings hold
    /// `max_binding` bytes.
    ///
    /// # Errors
    ///
    /// As [`build_muse`](Self::build_muse).
    #[doc(hidden)]
    pub fn build_muse_with(self, muse: &MuseTextConfig, max_binding: usize) -> Result<MuseModel> {
        let p = "model.language_model";
        self.check_muse_settings(&format!("{p}.embed_tokens"))?;
        let c = &self.config;
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        self.check_stored_layers(p)?;
        let attention = self.muse_attention()?;
        self.engine
            .muse_layer_ready(&self.ctx, hidden)
            .map_err(BuildError::Other)?;
        let q = attention.heads * attention.head_dim;
        let kv = attention.kv_heads * attention.head_dim;
        let upload = |values: &[f32]| UnifiedTensor::new(&self.ctx, values, &[values.len()]);
        let centered = |name: String, eps: f32| -> Result<RMSNorm> {
            let mut weight = self.exact_values(&name, &[hidden])?;
            weight.iter_mut().for_each(|w| *w += 1.0);
            Ok(RMSNorm::new(self.wrap(upload(&weight)), eps))
        };
        let head_norms = UnifiedTensor::new(
            &self.ctx,
            &[
                vec![muse.qk_scale_factor; attention.head_dim],
                vec![1.0; attention.head_dim],
            ]
            .concat(),
            &[2, attention.head_dim],
        );
        // The tables of tokens first: a vocabulary that does not fit them is refused before
        // the layers are loaded.
        let embed_tokens = self.muse_embedding(&format!("{p}.embed_tokens"))?;
        let lm_head = self.head_in_parts("lm_head", max_binding)?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for (l, (kind, &theta)) in muse
            .layer_types
            .iter()
            .zip(&muse.layer_rope_theta)
            .enumerate()
        {
            let at = |name: &str| format!("{p}.layers.{l}.{name}");
            let projection = |name: &str, inputs, outputs| Projection {
                prefix: at(name),
                inputs,
                outputs,
            };
            let window = muse
                .sliding_window
                .filter(|_| kind == "sliding_attention")
                .map(|positions| self.window(positions))
                .transpose()?;
            layers.push(MuseBlock {
                input_norm: centered(at("input_layernorm.weight"), muse.rms_norm_eps)?,
                attention: LayerShape {
                    window,
                    ..attention
                },
                rope_theta: (theta > 0.0).then_some(theta as f32),
                qkvg: self.one_weight(
                    &[
                        projection("self_attn.q_proj", hidden, q),
                        projection("self_attn.k_proj", hidden, kv),
                        projection("self_attn.v_proj", hidden, kv),
                        projection("self_attn.gate_proj", hidden, q),
                    ],
                    max_binding,
                )?,
                head_norms: head_norms.clone(),
                o_proj: self
                    .one_weight(&[projection("self_attn.o_proj", q, hidden)], max_binding)?,
                post_attn_norm: centered(
                    at("post_attention_layernorm.weight"),
                    muse.post_norm_eps,
                )?,
                pre_ff_norm: centered(at("pre_feedforward_layernorm.weight"), muse.rms_norm_eps)?,
                gate_up: self.gate_and_up(
                    [
                        projection("mlp.gate_proj", hidden, inter),
                        projection("mlp.up_proj", hidden, inter),
                    ],
                    max_binding,
                )?,
                down_proj: self
                    .one_weight(&[projection("mlp.down_proj", inter, hidden)], max_binding)?,
                post_ff_norm: centered(
                    at("post_feedforward_layernorm.weight"),
                    muse.post_norm_eps,
                )?,
            });
        }
        let final_norm = self.exact_values(&format!("{p}.norm.weight"), &[hidden])?;
        self.check_all_read("Muse Glimmer's text model", &[p, "lm_head"])?;
        Ok(MuseModel {
            embed_tokens,
            embed_norm: RMSNorm::new(self.wrap(upload(&vec![1.0; hidden])), muse.rms_norm_eps),
            layers,
            norm: RMSNorm::new(self.wrap(upload(&final_norm)), muse.rms_norm_eps),
            lm_head,
            output_multiplier: muse.output_multiplier,
            logit_cap: muse.final_logit_softcapping,
        })
    }

    /// The draft head of Muse Glimmer 1.5 from its checkpoint, for inference (see
    /// [`crate::muse_draft`]). `draft` holds the fields only a draft head has, from
    /// [`load_draft_config`](ferrotensor_loader::draft_config::load_draft_config).
    ///
    /// # Errors
    ///
    /// When a tensor is missing or has the wrong shape, when this device cannot build
    /// the convolution, when the checkpoint holds a tensor the head does not read, such
    /// as an embedding or an output head of its own, and for the settings that
    /// [`build_muse`](Self::build_muse) refuses.
    pub fn build_muse_draft(self, draft: &DraftConfig) -> Result<MuseDraft> {
        self.check_muse_settings("fc")?;
        self.engine
            .draft_conv_ready(&self.ctx)
            .map_err(BuildError::Other)?;
        let c = &self.config;
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let attention = LayerShape {
            window: Some(self.window(draft.sliding_window)?),
            ..self.muse_attention()?
        };
        let q = attention.heads * attention.head_dim;
        let kv = attention.kv_heads * attention.head_dim;
        let limit = ComputeEngine::storage_binding_limit(&self.ctx);
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        let projection = |prefix: String, inputs, outputs| Projection {
            prefix,
            inputs,
            outputs,
        };
        let single = |prefix: String, inputs, outputs| -> Result<Linear> {
            self.one_weight(&[projection(prefix, inputs, outputs)], limit)
        };
        let values = |name: String, shape: &[usize]| -> Result<UnifiedTensor> {
            let values = self.exact_values(&name, shape)?;
            Ok(UnifiedTensor::new(&self.ctx, &values, shape))
        };
        let norm = |name: String| -> Result<RMSNorm> {
            let weight: Tensor = self.wrap(values(name, &[hidden])?);
            Ok(RMSNorm::new(weight, c.norm_eps))
        };
        let conv = |prefix: String| -> Result<DraftConv> {
            Ok(DraftConv {
                base: values(format!("{prefix}.base_kernel"), &[2, 2, hidden])?,
                share: single(
                    format!("{prefix}.kernel_projection"),
                    hidden,
                    4 * (hidden / draft.conv_group_size),
                )?,
            })
        };
        let table = |name: &str| -> Result<Vec<u16>> {
            let name = format!("candidate_selector.{name}");
            let shape = [c.vocab_size, draft.selector_rank];
            let bytes = self.exact_bytes(&name, Dtype::BF16, shape)?;
            let (values, _) = bytes.as_chunks::<2>();
            Ok(values.iter().map(|b| u16::from_le_bytes(*b)).collect())
        };
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        let mut context_kv = Vec::with_capacity(2 * c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let at = |name: &str| format!("layers.{l}.{name}");
            let [k_proj, v_proj] = ["self_attn.k_proj", "self_attn.v_proj"].map(at);
            context_kv.push(projection(k_proj.clone(), hidden, kv));
            context_kv.push(projection(v_proj.clone(), hidden, kv));
            let mut head_norms = Vec::with_capacity(2 * attention.head_dim);
            for name in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                head_norms.extend(self.exact_values(&at(name), &[attention.head_dim])?);
            }
            layers.push(DraftBlock {
                input_norm: norm(at("input_layernorm.weight"))?,
                attention_conv: conv(at("attention_conv"))?,
                qkv: self.one_weight(
                    &[
                        projection(at("self_attn.q_proj"), hidden, q),
                        projection(k_proj, hidden, kv),
                        projection(v_proj, hidden, kv),
                    ],
                    limit,
                )?,
                head_norms: UnifiedTensor::new(&self.ctx, &head_norms, &[2, attention.head_dim]),
                o_proj: single(at("self_attn.o_proj"), q, hidden)?,
                post_norm: norm(at("post_attention_layernorm.weight"))?,
                mlp_conv: conv(at("mlp_conv"))?,
                gate_up: self.gate_and_up(
                    [
                        projection(at("mlp.gate_proj"), hidden, inter),
                        projection(at("mlp.up_proj"), hidden, inter),
                    ],
                    limit,
                )?,
                down_proj: single(at("mlp.down_proj"), inter, hidden)?,
            });
        }
        let head = MuseDraft {
            config: draft.clone(),
            attention,
            eps: c.norm_eps,
            fc: single("fc".into(), draft.target_layer_ids.len() * hidden, hidden)?,
            context_norm: norm("hidden_norm.weight".into())?,
            context_kv: self.one_weight(&context_kv, limit)?,
            layers,
            norm: norm("norm.weight".into())?,
            selector: DraftSelector {
                hidden: single(
                    "candidate_selector.hidden_projection".into(),
                    hidden,
                    draft.selector_rank,
                )?,
                previous: table("predecessor_codebook")?,
                next: table("successor_codebook")?,
            },
        };
        self.check_all_read("the draft head", &[""])?;
        Ok(head)
    }
}
