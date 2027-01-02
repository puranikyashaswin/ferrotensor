//! Qwen4 over a cache in pages ([`crate::paged`]), for steps with the tokens of many
//! conversations. All experts stay on the GPU.
//!
//! Three things of a conversation do not lie in pages, and are kept as states of the whole
//! sequence: the recurrences of the Gated DeltaNets, the convolution of the n-gram layer,
//! and in a full-attention layer the keys of the indexer whose group is not complete yet.
//! The keys of complete groups lie beside the keys and values of their page.
//!
//! What chooses is kept in f32, whatever the other weights have: the routers, the indexer's
//! projection, the hyper-connections and the two steering values of a recurrence. Two
//! experts, or two groups of keys, can be almost tied, and rounding picks the other one.

use super::embedding::EmbeddingRows;
use super::model::{index_shape, load_expert, load_hc, Qwen4Model};
use super::ngram::{NgramGate, NgramRows};
use super::required::{indexer_tensors, required_tensors, TensorSpec};
use super::source::{Qwen4Source, SourceRows};
use super::{expect_len, vector, HyperConnection, NgramConfig, NgramHasher, Proj, Qwen4Error};
use crate::model_builder::qwen35::{by_tap, paired, partly_turned_attention, pick_rows};
use crate::paged::{LayerShape, LayerStep, PagedModel, StateShape, StateStep, Step};
use crate::qwen35::{check_logits_fit, gated, head_logits, DeltaNet};
use crate::{Attention, Linear, RMSNorm};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::q4::{self, Q4Group};
use ferrotensor_backend::{
    q8, qwen4_index_rope, ComputeEngine, DType, DeltaDims, ExpertEncoding, ExpertSlots, GateAct,
    MoeBlock, PagedRows, PagedSpan, Qwen4IndexArgs, Qwen4IndexShape, Qwen4PageTable, UnifiedTensor,
    WgpuContext, PAGE,
};
use ferrotensor_loader::qwen4_config::{Qwen4Config, Qwen4LayerKind};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// The matrices that choose, by a part of their names: they are in f32 on the device.
const IN_F32: [&str; 6] = [
    "hyper_connection",
    ".in_proj_a.",
    ".in_proj_b.",
    ".mlp.gate.",
    ".shared_expert_gate.",
    ".index_qk_proj.",
];

/// How [`Qwen4PagedModel::load`] keeps a checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4PagedOptions {
    /// Keep the projections that the checkpoint has in neither 4 nor 8 bits in f16, not f32.
    pub f16_weights: bool,
    /// The longest sequence. Above [`Qwen4Config::dense_tokens`] the full-attention layers
    /// get the indexer that chooses the keys which a token sees.
    pub positions: usize,
}

impl Default for Qwen4PagedOptions {
    fn default() -> Self {
        Self {
            f16_weights: true,
            positions: Qwen4Config::QSA_BUDGET_TOKENS,
        }
    }
}

/// Puts weights of a checkpoint on the device.
struct Loader<'a> {
    ctx: &'a Arc<WgpuContext>,
    config: &'a Qwen4Config,
    source: &'a Arc<dyn Qwen4Source>,
    f16: bool,
}

impl Loader<'_> {
    fn values(&self, name: &str, len: usize) -> Result<Vec<f32>, Qwen4Error> {
        let values = self.source.tensor(name)?;
        expect_len(name, &values, len)?;
        Ok(values)
    }

    fn wrap(&self, weight: UnifiedTensor) -> Linear {
        Linear::new(Tensor::frozen(self.ctx.clone(), weight))
    }

    /// The projection of the hidden size to `outputs` values with the rows `data`, in f32.
    fn in_f32(&self, data: &[f32], outputs: usize) -> Linear {
        let (ctx, inputs) = (self.ctx, self.config.hidden);
        self.wrap(UnifiedTensor::from_f32_transposed(
            ctx,
            data,
            outputs,
            inputs,
            DType::FP32,
        ))
    }

    /// The projection `name`, `[outputs, inputs]` in the checkpoint. With `order` it has
    /// those of the outputs, in that order.
    fn linear(
        &self,
        name: &str,
        [outputs, inputs]: [usize; 2],
        order: Option<&[usize]>,
    ) -> Result<Linear, Qwen4Error> {
        self.linear_part(name, 0..outputs, inputs, order)
    }

    /// [`linear`](Self::linear) with the outputs `part` alone, which `order` counts from 0.
    fn linear_part(
        &self,
        name: &str,
        part: Range<usize>,
        inputs: usize,
        order: Option<&[usize]>,
    ) -> Result<Linear, Qwen4Error> {
        let (ctx, source) = (self.ctx, self.source);
        let (first, count) = (part.start, part.len());
        let shape = [inputs, order.map_or(count, <[usize]>::len)];
        let failed = |e: String| Qwen4Error(format!("{name}: {e}"));
        if let Some(q) = source.q8_rows(name, first, count)? {
            let words = match order {
                Some(order) => q8::pick_outputs(&q.words, (inputs, count), order)
                    .map_err(|e| failed(e.to_string()))?,
                None => q.words,
            };
            let weight = UnifiedTensor::from_q8_words(ctx, &words, shape);
            return weight
                .map(|w| self.wrap(w))
                .map_err(|e| failed(e.to_string()));
        }
        if let Some(q) = source.q4_rows(name, first, count)? {
            let group = Q4Group::new(q.group).map_err(|e| failed(e.to_string()))?;
            let words = match order {
                Some(order) => q4::pick_outputs(&q.words, (inputs, count), group, order)
                    .map_err(|e| failed(e.to_string()))?,
                None => q.words,
            };
            let weight = UnifiedTensor::from_q4_words(ctx, &words, shape, group);
            return weight
                .map(|w| self.wrap(w))
                .map_err(|e| failed(e.to_string()));
        }
        let mut data = source.rows(name, first, count)?;
        expect_len(name, &data, count * inputs)?;
        if let Some(order) = order {
            data = pick_rows(&data, inputs, order);
        }
        let dtype = if self.f16 { DType::FP16 } else { DType::FP32 };
        let [_, outputs] = shape;
        let weight = UnifiedTensor::from_f32_transposed(ctx, &data, outputs, inputs, dtype);
        Ok(self.wrap(weight))
    }

    /// The Gated DeltaNet `prefix`.
    fn delta_net(&self, prefix: &str) -> Result<DeltaNet, Qwen4Error> {
        let (config, hidden) = (self.config, self.config.hidden);
        let (dims, taps) = delta_dims(config);
        let (channels, heads) = (dims.channels(), dims.value_heads);
        let values = heads * dims.value_dim;
        let name = |part: &str| format!("{prefix}.{part}");
        let conv = self.values(&name("conv1d.weight"), channels * taps)?;
        let mut constants = self.values(&name("A_log"), heads)?;
        constants.iter_mut().for_each(|a| *a = a.exp());
        constants.extend(self.values(&name("dt_bias"), heads)?);
        let mut steers = self.values(&name("in_proj_b.weight"), heads * hidden)?;
        steers.extend(self.values(&name("in_proj_a.weight"), heads * hidden)?);
        let norm = self.values(&name("norm.weight"), dims.value_dim)?;
        let upload = |data: &[f32], shape: &[usize]| UnifiedTensor::new(self.ctx, data, shape);
        Ok(DeltaNet {
            in_qkv: self.linear(&name("in_proj_qkv.weight"), [channels, hidden], None)?,
            in_z: self.linear(&name("in_proj_z.weight"), [values, hidden], None)?,
            in_ba: self.in_f32(&steers, 2 * heads),
            out_proj: self.linear(&name("out_proj.weight"), [hidden, values], None)?,
            dims,
            conv: upload(&by_tap(&conv, channels, taps), &[taps, channels]),
            heads: upload(&constants, &[2, heads]),
            norm: upload(&norm, &[dims.value_dim]),
            eps: config.eps,
            act: GateAct::Sigmoid,
        })
    }

    /// The attention `prefix`, with the indexer when a sequence can be long enough for it.
    fn attention(&self, prefix: &str, indexed: bool) -> Result<GatedAttention, Qwen4Error> {
        let (config, hidden) = (self.config, self.config.hidden);
        let (heads, kv_heads, dim) = attention_heads(config);
        let order = paired(dim, config.rot_dim);
        let name = |part: &str| format!("{prefix}.{part}.weight");
        // A head of the query projection has its queries and then its gate.
        let of_heads = |heads: usize, each: usize, order: &[usize]| -> Vec<usize> {
            let head = |h: usize| order.iter().map(move |i| h * each + i);
            (0..heads).flat_map(head).collect()
        };
        let gates: Vec<usize> = (dim..2 * dim).collect();
        let queries = |order: &[usize]| {
            let rows = of_heads(heads, 2 * dim, order);
            self.linear(&name("q_proj"), [2 * heads * dim, hidden], Some(&rows))
        };
        let keys = of_heads(kv_heads, dim, &order);
        let kv = [kv_heads * dim, hidden];
        let norm = |part: &str| {
            let stored = self.values(&name(part), dim)?;
            let weight: Vec<f32> = order.iter().map(|&i| 1.0 + stored[i]).collect();
            let weight = UnifiedTensor::new(self.ctx, &weight, &[dim]);
            let weight = Tensor::frozen(self.ctx.clone(), weight);
            Ok::<_, Qwen4Error>(RMSNorm::new(weight, config.eps))
        };
        let attention = partly_turned_attention(
            self.ctx,
            (heads, kv_heads, dim),
            (config.rope_theta, config.rot_dim),
            [
                queries(&order)?,
                self.linear(&name("k_proj"), kv, Some(&keys))?,
                self.linear(&name("v_proj"), kv, None)?,
                self.linear(&name("o_proj"), [hidden, heads * dim], None)?,
            ],
            [norm("q_norm")?, norm("k_norm")?],
        );
        let indexer = || {
            let shape = index_shape(config);
            let outputs = (shape.heads + 1) * shape.head_dim;
            let proj = self.values(&name("indexer.index_qk_proj"), outputs * hidden)?;
            let norm = |part: &str| {
                let weight = self.values(&name(part), shape.head_dim)?;
                Ok::<_, Qwen4Error>(UnifiedTensor::new(self.ctx, &weight, &[shape.head_dim]))
            };
            Ok::<_, Qwen4Error>(Indexer {
                proj: self.in_f32(&proj, outputs),
                q_norm: norm("indexer.q_layernorm")?,
                k_norm: norm("indexer.k_layernorm")?,
                shape,
                rope_theta: config.rope_theta,
                eps: config.eps,
            })
        };
        Ok(GatedAttention {
            attention: attention.map_err(|e| Qwen4Error(format!("{prefix}: {e}")))?,
            gate: queries(&gates)?,
            indexer: indexed.then(indexer).transpose()?,
        })
    }

    /// The n-gram layer that runs before layer `layer`.
    fn ngram(&self, layer: usize) -> Result<Ngram, Qwen4Error> {
        let config = NgramConfig::from_model(self.config, layer);
        let total = config.hidden * config.streams;
        let name = |part: &str| format!("model.layers.{layer}.ple.{part}");
        let proj = |part: &str, outputs: usize| {
            let shape = (outputs, config.embed_dim);
            Proj::load(self.ctx, self.source.as_ref(), &name(part), shape, self.f16)
        };
        let norm = |part: &str| {
            let weight = self.values(&name(part), total)?;
            Ok::<_, Qwen4Error>(vector(self.ctx, &weight))
        };
        let conv = self.values(&name("conv1d.weight"), total * config.conv_taps)?;
        let conv = by_tap(&conv, total, config.conv_taps);
        Ok(Ngram {
            hasher: NgramHasher::new(&config)?,
            table: SourceRows::new(
                self.source.clone(),
                &name("ple_embedding.ngram_embedding"),
                self.config.ngram_shards,
            )?,
            gate: NgramGate {
                key_proj: proj("key_proj.weight", total)?,
                value_proj: proj("value_proj.weight", config.hidden)?,
                norm_key: norm("norm_key.weight")?,
                norm_query: norm("norm_query.weight")?,
                norm_conv: norm("norm_conv.weight")?,
            },
            conv: UnifiedTensor::new(self.ctx, &conv, &[config.conv_taps, total]),
            config,
        })
    }

    /// Empty room for the routed experts of a layer, in 4 bits when the checkpoint has them
    /// so and else in f16.
    fn expert_slots(&self) -> Result<ExpertSlots, Qwen4Error> {
        let (hidden, inter) = (self.config.hidden, self.config.moe_inter);
        let encoding = match self.source.raw_experts() {
            Some(raw) => {
                let group = u32::try_from(raw.group)
                    .map_err(|_| Qwen4Error(format!("q4 group {} is too large", raw.group)))?;
                let encoding = ExpertEncoding::Q4 { group };
                let want = encoding.slot_bytes(hidden, inter);
                if want != raw.entry_bytes {
                    return Err(Qwen4Error(format!(
                        "an expert of the pack takes {} bytes, one of {hidden} x {inter} takes {want}",
                        raw.entry_bytes
                    )));
                }
                encoding
            }
            None => ExpertEncoding::F16,
        };
        ExpertSlots::with_encoding(self.ctx, self.config.experts, hidden, inter, encoding)
            .map_err(Qwen4Error)
    }

    /// Empty room for the shared expert of a layer, in 4 bits when a pack has it so.
    fn shared_slots(&self) -> Result<ExpertSlots, Qwen4Error> {
        let (hidden, inter) = (self.config.hidden, self.config.shared_inter);
        let group = self.source.raw_experts().map(|raw| raw.group);
        let encoding = group
            .filter(|&g| hidden.is_multiple_of(g) && inter.is_multiple_of(g))
            .and_then(|g| u32::try_from(g).ok())
            .map_or(ExpertEncoding::F16, |group| ExpertEncoding::Q4 { group });
        ExpertSlots::with_encoding(self.ctx, 1, hidden, inter, encoding).map_err(Qwen4Error)
    }

    /// The experts of layer `layer`.
    fn experts(&self, engine: &ComputeEngine, layer: usize) -> Result<Experts, Qwen4Error> {
        let (config, source) = (self.config, self.source.as_ref());
        let prefix = format!("model.layers.{layer}");
        let slots = self.expert_slots()?;
        for expert in 0..config.experts {
            load_expert(self.ctx, source, &slots, layer, expert, expert)?;
        }
        let shape = [config.experts, config.hidden];
        let router = self.values(
            &format!("{prefix}.mlp.gate.weight"),
            shape[0] * config.hidden,
        )?;
        let gate = format!("{prefix}.mlp.shared_expert_gate.weight");
        let experts = Experts {
            router: UnifiedTensor::new(self.ctx, &router, &shape),
            slots,
            shared: Qwen4Model::build_shared(self.ctx, config, source, &prefix)?,
            shared_gate: vector(self.ctx, &self.values(&gate, config.hidden)?),
            top_k: config.top_k,
            norm_topk_prob: config.norm_topk_prob,
        };
        engine
            .moe_block_routed_rows_ready(self.ctx, &experts.block())
            .map_err(Qwen4Error)?;
        Ok(experts)
    }

    fn hyper_connection(&self, name: &str, inject: bool) -> Result<HyperConnection, Qwen4Error> {
        let source = self.source.as_ref();
        load_hc(self.ctx, source, self.config, name, inject, (false, false))
    }

    /// The projection to the vocabulary, in parts of whole tokens of at most `most` bytes.
    fn head(&self, most: u64) -> Result<Vec<Linear>, Qwen4Error> {
        let (vocab, hidden) = (self.config.vocab, self.config.hidden);
        let name = if self.config.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        // The most bytes that a token can take.
        let each = if self.source.q4_rows(name, 0, 1)?.is_some() {
            hidden
        } else {
            4 * hidden
        };
        let tokens = (usize::try_from(most).unwrap_or(usize::MAX) / each).max(1);
        (0..vocab)
            .step_by(tokens)
            .map(|first| {
                let part = first..vocab.min(first.saturating_add(tokens));
                self.linear_part(name, part, hidden, None)
            })
            .collect()
    }
}

fn delta_dims(config: &Qwen4Config) -> (DeltaDims, usize) {
    let dims = DeltaDims {
        key_heads: config.linear_key_heads,
        value_heads: config.linear_value_heads,
        key_dim: config.linear_key_dim,
        value_dim: config.linear_value_dim,
    };
    (dims, config.linear_conv_taps)
}

fn attention_heads(config: &Qwen4Config) -> (usize, usize, usize) {
    (config.heads, config.kv_heads, config.head_dim)
}

/// Chooses the keys that a token of a long sequence sees.
struct Indexer {
    /// The queries of its heads, and then the key that they share.
    proj: Linear,
    q_norm: UnifiedTensor,
    k_norm: UnifiedTensor,
    shape: Qwen4IndexShape,
    rope_theta: f64,
    eps: f32,
}

impl Indexer {
    /// The values of the keys whose group is not complete.
    fn open_values(&self) -> usize {
        self.shape.group * self.shape.head_dim
    }

    /// What the heads of `attention` give for the rows `x`, each over the keys that the
    /// indexer leaves it. The keys of the rows join those of their sequences.
    fn attend(
        &self,
        engine: &ComputeEngine,
        attention: &Attention,
        x: &Tensor,
        (step, state): (LayerStep<'_>, StateStep<'_>),
    ) -> Result<Tensor, String> {
        let ctx = &x.ctx;
        let closed = step.aux.ok_or("the pages have no room for the indexer")?;
        let queries = attention.store_paged(engine, x, step)?;
        let index = self.proj.forward(engine, x);
        // Before this position a token sees every key.
        let dense = self.shape.dense_tokens();
        let spans = step.rows.spans();
        let all_dense = spans.iter().all(|s| s.position + s.rows <= dense);
        let out = UnifiedTensor::empty(ctx, &queries.data.shape);
        let heads = (
            attention.n_heads,
            attention.num_kv_heads,
            attention.head_dim,
        );
        let width = heads.0 * heads.2;
        let (keys, values) = (&step.cache.key, &step.cache.value);
        if all_dense {
            let cache = (keys, values, heads.1);
            engine.paged_attention(ctx, step.rows, &queries.data, cache, &out)?;
        }
        let row = |from: &UnifiedTensor, first: usize, rows: usize, width: usize| {
            let some = UnifiedTensor::empty(ctx, &[rows, width]);
            engine.copy_from_flat(ctx, from, first * width, &some);
            some
        };
        let places = state.rows.spans().iter().filter(|s| s.rows > 0);
        let mut first = 0;
        for (span, place) in spans.iter().zip(places) {
            let pages = Qwen4PageTable::new(ctx, &span.pages)?;
            let still_dense = dense.saturating_sub(span.position).min(span.rows);
            if !all_dense && still_dense > 0 {
                let last = (span.position + still_dense).div_ceil(PAGE);
                let part = PagedSpan {
                    position: span.position,
                    rows: still_dense,
                    first_page: span.first_page,
                    pages: &span.pages[..last - span.first_page],
                    block: false,
                };
                let rows = PagedRows::new(ctx, &[part], None, (heads.0, heads.2))?;
                let q = row(&queries.data, first, still_dense, width);
                let part = UnifiedTensor::empty(ctx, &q.shape);
                engine.paged_attention(ctx, &rows, &q, (keys, values, heads.1), &part)?;
                engine.copy_into_flat(ctx, &part, &out, first * width);
            }
            let open = self.open_keys(engine, ctx, &state.state[0], place.from);
            let (made, each) = (span.position + span.rows, self.shape.group);
            let scores = UnifiedTensor::empty(ctx, &[(made / each).max(1)]);
            let selected = UnifiedTensor::empty(ctx, &[self.shape.selected_tokens()]);
            for r in first..first + span.rows {
                let position = span.position + r - first;
                let rope = qwen4_index_rope(self.rope_theta, self.shape.rot_dim, position, each);
                let args = Qwen4IndexArgs {
                    qk: &row(&index.data, r, 1, self.proj.out_features()),
                    q_norm: &self.q_norm,
                    k_norm: &self.k_norm,
                    rope: &UnifiedTensor::new(ctx, &rope, &[2, self.shape.rot_dim]),
                    q: &UnifiedTensor::empty(ctx, &[self.shape.heads * self.shape.head_dim]),
                    krows: &open,
                    keys: closed,
                    pages: Some(&pages),
                    scores: &scores,
                    selected: &selected,
                    pos: position,
                    eps: self.eps,
                };
                if let Some(count) = engine.qwen4_index(ctx, self.shape, &args)? {
                    let q = row(&queries.data, r, 1, width);
                    let one = UnifiedTensor::empty(ctx, &q.shape);
                    engine.paged_attention_selected(
                        ctx,
                        heads,
                        (&q, &one),
                        (keys, values),
                        (&selected, count),
                        pages.device(),
                    )?;
                    engine.copy_into_flat(ctx, &one, &out, r * width);
                }
            }
            let to = place.to as usize * self.open_values();
            engine.copy_into_flat(ctx, &open, &state.state[0], to);
            first += span.rows;
        }
        Ok(Tensor::frozen(ctx.clone(), out))
    }

    /// The keys of the incomplete group at `place`, or room for those of a new sequence.
    fn open_keys(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        state: &UnifiedTensor,
        place: Option<u32>,
    ) -> UnifiedTensor {
        let open = UnifiedTensor::zeros(ctx, &[self.shape.group, self.shape.head_dim]);
        if let Some(place) = place {
            engine.copy_from_flat(ctx, state, place as usize * self.open_values(), &open);
        }
        open
    }
}

/// Full attention with a gate on what its heads give.
struct GatedAttention {
    attention: Attention,
    gate: Linear,
    indexer: Option<Indexer>,
}

impl GatedAttention {
    fn shape(&self) -> LayerShape {
        let mut shape = self.attention.shape();
        if let Some(Indexer { shape: ix, .. }) = &self.indexer {
            shape.page_aux_f32 = PAGE / ix.group * ix.head_dim;
        }
        shape
    }
}

/// Adds to the residual streams what a table has for the last tokens of every row.
struct Ngram {
    config: NgramConfig,
    hasher: NgramHasher,
    table: SourceRows,
    gate: NgramGate,
    /// `[taps, streams * hidden]`.
    conv: UnifiedTensor,
}

impl Ngram {
    /// The rows that the convolution still needs of a sequence.
    fn state(&self) -> StateShape {
        let c = &self.config;
        let rows = (c.conv_taps - 1) * c.ngram_size;
        StateShape {
            values: [rows * c.hidden * c.streams, 1],
        }
    }

    fn forward(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        (x, ids): (&UnifiedTensor, &[u32]),
        StateStep { rows, state }: StateStep<'_>,
    ) -> Result<UnifiedTensor, String> {
        let c = &self.config;
        let failed = |e: Qwen4Error| e.0;
        let mut places = Vec::with_capacity(ids.len() * c.heads());
        let (mut of_token, mut ids_left) = (Vec::new(), ids);
        for span in rows.spans() {
            let (ids, rest) = ids_left
                .split_at_checked(span.rows)
                .ok_or("the states have more rows than the step has tokens")?;
            ids_left = rest;
            let mut hasher = self.hasher.clone();
            // The end-of-text token stands for those before the first of a sequence.
            let before = span.prev_tokens.map(|token| token.unwrap_or(c.eos));
            let first = before.len() + 1 - c.ngram_size;
            hasher.set_history(&before[first..]).map_err(failed)?;
            for &id in ids {
                hasher.next_ids_into(id, &mut of_token);
                places.extend_from_slice(&of_token);
            }
        }
        let mut found = vec![0.0; ids.len() * c.embed_dim];
        self.table.read_rows(&places, &mut found).map_err(failed)?;
        let found = UnifiedTensor::new(ctx, &found, &[ids.len(), c.embed_dim]);
        let (gated, normed) = self
            .gate
            .apply((ctx, engine), c, (&found, x), ids.len())
            .map_err(failed)?;
        let mixed = UnifiedTensor::empty(ctx, &x.shape);
        let shape = (c.conv_taps, c.ngram_size, c.hidden * c.streams);
        engine.ple_conv_rows(ctx, rows, shape, (&normed, &self.conv), &state[0], &mixed)?;
        let (added, out) = (
            UnifiedTensor::empty(ctx, &x.shape),
            UnifiedTensor::empty(ctx, &x.shape),
        );
        engine.add(ctx, &gated, &mixed, &added);
        engine.add(ctx, x, &added, &out);
        Ok(out)
    }
}

/// The experts of a layer: every token takes the few that the router likes best, and the
/// shared one.
struct Experts {
    router: UnifiedTensor,
    slots: ExpertSlots,
    shared: ExpertSlots,
    shared_gate: UnifiedTensor,
    top_k: usize,
    norm_topk_prob: bool,
}

impl Experts {
    fn block(&self) -> MoeBlock<'_> {
        MoeBlock {
            router: &self.router,
            experts: &self.slots,
            shared: &self.shared,
            shared_gate: &self.shared_gate,
            top_k: self.top_k,
            norm_topk_prob: self.norm_topk_prob,
            skip_beta: 0.0,
        }
    }
}

enum Mixer {
    Delta(Box<DeltaNet>),
    Attention(Box<GatedAttention>),
}

struct Layer {
    ngram: Option<Ngram>,
    mixer_streams: HyperConnection,
    mixer: Mixer,
    experts_streams: HyperConnection,
    experts: Experts,
}

impl Layer {
    /// The states of the layer, in the order in which a step takes them.
    fn states(&self) -> impl Iterator<Item = StateShape> + '_ {
        let mixer = match &self.mixer {
            Mixer::Delta(delta) => Some(delta.state()),
            Mixer::Attention(attention) => attention.indexer.as_ref().map(|ix| StateShape {
                values: [ix.open_values(), 1],
            }),
        };
        self.ngram
            .as_ref()
            .map(Ngram::state)
            .into_iter()
            .chain(mixer)
    }
}

/// Qwen4 for inference over a cache in pages ([`Conversations`](crate::paged::Conversations)).
pub struct Qwen4PagedModel {
    ctx: Arc<WgpuContext>,
    config: Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    positions: usize,
    embedding: Mutex<EmbeddingRows>,
    layers: Vec<Layer>,
    last_streams: HyperConnection,
    head: Vec<Linear>,
}

impl Qwen4PagedModel {
    /// Loads the model of `config` from `source`, with all its experts. The draft layers of
    /// a checkpoint are not loaded.
    ///
    /// # Errors
    /// Before a weight is read: when the model or `options` ask for what a step over pages
    /// does not do on this device, and when a tensor is missing or has another shape. Later:
    /// when a tensor cannot be read, and when the device has no room for it.
    pub fn load(
        ctx: Arc<WgpuContext>,
        engine: &ComputeEngine,
        config: Qwen4Config,
        source: Arc<dyn Qwen4Source>,
        options: Qwen4PagedOptions,
    ) -> Result<Self, Qwen4Error> {
        let load = Loader {
            ctx: &ctx,
            config: &config,
            source: &source,
            f16: options.f16_weights,
        };
        load.check(engine, options.positions)?;
        let indexed = options.positions > config.dense_tokens();
        let mut layers = Vec::with_capacity(config.layers);
        for (l, kind) in config.layer_kinds.iter().enumerate() {
            let at = |name: &str| format!("model.layers.{l}.{name}");
            layers.push(Layer {
                ngram: config.has_ple(l).then(|| load.ngram(l)).transpose()?,
                mixer_streams: load.hyper_connection(&at("attn_hyper_connection"), true)?,
                mixer: match kind {
                    Qwen4LayerKind::Linear => {
                        Mixer::Delta(Box::new(load.delta_net(&at("linear_attn"))?))
                    }
                    Qwen4LayerKind::Attention => {
                        Mixer::Attention(Box::new(load.attention(&at("self_attn"), indexed)?))
                    }
                },
                experts_streams: load.hyper_connection(&at("mlp_hyper_connection"), true)?,
                experts: load.experts(engine, l)?,
            });
        }
        let last_streams = load.hyper_connection("model.hyper_connection_mixer", false)?;
        let head = load.head(ComputeEngine::storage_binding_limit(&ctx))?;
        Ok(Self {
            positions: options.positions,
            embedding: Mutex::default(),
            layers,
            last_streams,
            head,
            ctx,
            config,
            source,
        })
    }

    /// The bytes of the weights that [`load`](Self::load) puts on the device, which the
    /// checkpoint says before one is read.
    ///
    /// # Errors
    /// When the settings of the n-gram layer do not fit or a matrix is not in the checkpoint.
    pub fn weight_bytes(
        config: &Qwen4Config,
        source: &dyn Qwen4Source,
        options: Qwen4PagedOptions,
    ) -> Result<u64, Qwen4Error> {
        // The embedding, which is the first, and the n-gram table are read by rows.
        let mut tensors = required_tensors(config)?.split_off(1);
        tensors.retain(|t| !t.name.contains("ngram_embedding"));
        if options.positions > config.dense_tokens() {
            tensors.extend(indexer_tensors(config));
        }
        let mut bytes = 0;
        for TensorSpec { name, shape, .. } in &tensors {
            let (values, rows) = (shape.iter().product::<usize>(), shape[0]);
            let in_f32 = shape.len() != 2 || IN_F32.iter().any(|part| name.contains(part));
            // The kernel of the experts reads 4 bits and f16 only.
            let shared = name.contains(".shared_expert.");
            bytes += if in_f32 {
                4 * values
            } else if !shared && source.q8_rows(name, 0, 0)?.is_some() {
                4 * q8::packed_words(values / rows, rows)
            } else if let Some(row) = source.q4_rows(name, 0, 1)? {
                4 * row.words.len() * rows
            } else if shared || options.f16_weights {
                2 * values
            } else {
                4 * values
            };
        }
        let in_f16 = ExpertEncoding::F16.slot_bytes(config.hidden, config.moe_inter);
        let expert = source.raw_experts().map_or(in_f16, |raw| raw.entry_bytes);
        Ok((bytes + config.layers * config.experts * expert) as u64)
    }

    /// The embeddings of `ids`, the same in every residual stream.
    fn embed(&self, ids: &[u32]) -> Result<UnifiedTensor, Qwen4Error> {
        let (hidden, streams) = (self.config.hidden, self.config.hc_streams);
        let mut kept = self
            .embedding
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut data = Vec::with_capacity(ids.len() * hidden * streams);
        for &id in ids {
            let row = kept.row(self.source.as_ref(), id)?;
            (0..streams).for_each(|_| data.extend_from_slice(row));
        }
        let shape = [ids.len(), hidden * streams];
        expect_len("the embeddings", &data, shape[0] * shape[1])?;
        Ok(UnifiedTensor::new(&self.ctx, &data, &shape))
    }

    /// The residual streams `[rows, streams * hidden]` after the last layer.
    fn streams(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
    ) -> Result<UnifiedTensor, String> {
        let ctx = &self.ctx;
        let failed = |e: Qwen4Error| e.0;
        let mut x = self.embed(ids).map_err(failed)?;
        // Layers with keys and values, and states, are counted apart.
        let (mut attentions, mut states) = (0, 0);
        for (l, layer) in self.layers.iter().enumerate() {
            let mut state = || {
                states += 1;
                step.state(states - 1)
            };
            if let Some(ngram) = &layer.ngram {
                x = ngram.forward(engine, ctx, (&x, ids), state()?)?;
            }
            let mixed = layer.mixer_streams.mix(ctx, engine, &x).map_err(failed)?;
            let rows = [1, ids.len(), self.config.hidden];
            let input = Tensor::frozen(ctx.clone(), mixed.block_input.reshaped(&rows));
            let out = match &layer.mixer {
                Mixer::Delta(delta) => delta.forward(engine, &input, state()?)?,
                Mixer::Attention(layer) => {
                    attentions += 1;
                    let step = step.layer(attentions - 1)?;
                    let attention = &layer.attention;
                    let heads = match &layer.indexer {
                        Some(ix) => ix.attend(engine, attention, &input, (step, state()?))?,
                        None => attention.attend_paged(engine, &input, step)?,
                    };
                    let open = gated(engine, &heads, &layer.gate.forward(engine, &input));
                    attention.o_proj.forward(engine, &open)
                }
            };
            x = layer
                .mixer_streams
                .combine(ctx, engine, &x, &out.data, &mixed)
                .map_err(failed)?;
            let mixed = layer.experts_streams.mix(ctx, engine, &x).map_err(failed)?;
            let out = UnifiedTensor::empty(ctx, &mixed.block_input.shape);
            engine.moe_block_routed_rows(ctx, &layer.experts.block(), &mixed.block_input, &out)?;
            x = layer
                .experts_streams
                .combine(ctx, engine, &x, &out, &mixed)
                .map_err(failed)?;
            // The GPU starts on the first layer while the host records the rest.
            if l == 0 {
                ctx.flush();
            }
        }
        Ok(x)
    }
}

impl PagedModel for Qwen4PagedModel {
    fn device(&self) -> &Arc<WgpuContext> {
        &self.ctx
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        let shape = |layer: &Layer| match &layer.mixer {
            Mixer::Attention(attention) => Some(attention.shape()),
            Mixer::Delta(_) => None,
        };
        Ok(self.layers.iter().filter_map(shape).collect())
    }

    fn state_shapes(&self) -> Vec<StateShape> {
        self.layers.iter().flat_map(Layer::states).collect()
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        // Past them the model may lack the indexer, and would see every key of a long text.
        let last = step.positions.iter().max().map_or(0, |&p| p as usize);
        if last >= self.positions {
            return Err(format!(
                "a token at position {last}: the model was loaded for {} positions",
                self.positions
            ));
        }
        check_logits_fit(&self.ctx, &self.head, outputs.len())?;
        let x = self.streams(engine, ids, step)?;
        let mut x = Tensor::frozen(self.ctx.clone(), x);
        if outputs.is_empty() {
            return Ok(x);
        }
        // A prompt is spared the vocabulary-sized product of its other rows.
        if !outputs.iter().copied().eq(0..ids.len() as u32) {
            x = Tensor::gather_rows(&x, outputs, engine)
                .ok_or("the rows whose logits are wanted cannot be gathered")?;
        }
        let mixed = self.last_streams.mix(&self.ctx, engine, &x.data);
        let mixed = mixed.map_err(|e| e.0)?.block_input;
        let mixed = Tensor::frozen(self.ctx.clone(), mixed);
        Ok(head_logits(engine, &self.head, &mixed))
    }

    fn max_positions(&self) -> Option<usize> {
        Some(self.positions)
    }

    fn vocab_size(&self) -> Option<usize> {
        Some(self.config.vocab)
    }

    fn logits_width(&self) -> Option<usize> {
        // The parts of a head are joined by copies, so only the widest has to fit a binding.
        self.head.iter().map(Linear::out_features).max()
    }

    fn widest_row(&self) -> Option<usize> {
        let c = &self.config;
        let recurrent = c.layer_kinds.contains(&Qwen4LayerKind::Linear);
        let channels = if recurrent {
            delta_dims(c).0.channels()
        } else {
            0
        };
        let index = (c.indexer.heads + 1) * c.indexer.head_dim;
        let (streams, heads) = (c.hidden * c.hc_streams, c.heads * c.head_dim);
        let widths = [streams, heads, channels, c.experts, index, c.ple_embed_dim];
        widths.into_iter().max()
    }
}

impl Loader<'_> {
    /// Refuses what a step over pages does not do, before a weight is read.
    fn check(&self, engine: &ComputeEngine, positions: usize) -> Result<(), Qwen4Error> {
        let (ctx, config) = (self.ctx, self.config);
        let refuse = |what: String| Err(Qwen4Error(what));
        let most = config.max_positions;
        if positions == 0 || (most > 0 && positions > most) {
            return refuse(format!(
                "sequences of {positions} positions: the model was made for 1 to {most}"
            ));
        }
        if config.layer_kinds.contains(&Qwen4LayerKind::Linear) {
            let (dims, taps) = delta_dims(config);
            engine
                .delta_rows_ready(ctx, dims, taps)
                .map_err(Qwen4Error)?;
        }
        let attends = config.layer_kinds.contains(&Qwen4LayerKind::Attention);
        let heads = attention_heads(config);
        if attends && !engine.paged_attention_ready(ctx, heads, false) {
            let (heads, kv_heads, head_dim) = heads;
            return refuse(format!(
                "this device cannot run attention over pages for {heads} heads and {kv_heads} key-value heads of {head_dim} values"
            ));
        }
        if !config.ple_layer_ids.is_empty() {
            if !(2..=3).contains(&config.ngram_size) {
                return refuse(format!(
                    "ngram_size {}: a step over pages knows the last 2 tokens, for 2 or 3",
                    config.ngram_size
                ));
            }
            engine
                .ple_conv_rows_ready(ctx, config.ple_conv_taps, config.ngram_size)
                .map_err(Qwen4Error)?;
        }
        let mut needed = required_tensors(config)?;
        if attends && positions > config.dense_tokens() {
            let ix = index_shape(config);
            if !PAGE.is_multiple_of(ix.group) {
                return refuse(format!(
                    "indexer_compress_ratio {}: pages of {PAGE} tokens do not hold whole groups",
                    ix.group
                ));
            }
            needed.extend(indexer_tensors(config));
            engine
                .qwen4_index_ready(ctx, ix)
                .and_then(|()| engine.paged_attention_selected_ready(ctx))
                .map_err(Qwen4Error)?;
        }
        for tensor in &needed {
            let name = &tensor.name;
            match self.source.shape(name) {
                Some(shape) if tensor.accepts(&shape) => {}
                Some(shape) => {
                    return refuse(format!("{name} is {shape:?}, not {:?}", tensor.shape))
                }
                None => return refuse(format!("{name} is missing")),
            }
            if self.source.q8_rows(name, 0, 0)?.is_some() && !engine.q8_available(ctx) {
                return refuse(format!(
                    "{name} is in 8 bits, and this device refuses the kernel for them"
                ));
            }
        }
        // Room for the experts of one layer, given back at once.
        let experts = Experts {
            router: UnifiedTensor::zeros(ctx, &[config.experts, config.hidden]),
            slots: self.expert_slots()?,
            shared: self.shared_slots()?,
            shared_gate: UnifiedTensor::zeros(ctx, &[config.hidden]),
            top_k: config.top_k,
            norm_topk_prob: config.norm_topk_prob,
        };
        engine
            .moe_block_routed_rows_ready(ctx, &experts.block())
            .map_err(Qwen4Error)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::paged::{CacheLimits, Conversations, Part, Wanted};

    /// A model with one layer of each kind.
    const SMALL: &str = r#"{"model_type": "qwen4_moe_text", "vocab_size": 300, "hidden_size": 64,
        "num_hidden_layers": 2, "layer_types": ["linear_attention", "indexed_attention"],
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "eos_token_id": 2,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "linear_num_key_heads": 2, "linear_num_value_heads": 2, "num_experts": 4,
        "num_experts_per_tok": 2, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
        "hc_count": 4, "hc_lowrank": 16, "indexer_n_heads": 2, "indexer_head_dim": 32,
        "indexer_budget": 64, "max_position_embeddings": 4096,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25}}"#;

    /// The tensors of [`SMALL`]; value `i` of each is `i % 97`.
    struct Counted(Vec<super::super::TensorSpec>);

    impl Qwen4Source for Counted {
        fn shape(&self, name: &str) -> Option<Vec<usize>> {
            let tensor = self.0.iter().find(|t| t.name == name)?;
            Some(tensor.shape.clone())
        }

        fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
            let shape = self.shape(name).ok_or(Qwen4Error(name.to_string()))?;
            let len = shape.iter().product::<usize>();
            Ok((0..len).map(|i| (i % 97) as f32).collect())
        }

        fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
            let cols = self.shape(name).unwrap()[1];
            Ok(self.tensor(name)?[first * cols..(first + count) * cols].to_vec())
        }

        fn expert(&self, _: usize, _: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
            Ok((vec![0.5; 2 * 64 * 64], vec![0.5; 64 * 64]))
        }
    }

    fn small() -> (
        Arc<WgpuContext>,
        ComputeEngine,
        Qwen4Config,
        Arc<dyn Qwen4Source>,
    ) {
        small_with(|_| ())
    }

    /// [`SMALL`] with what `set` changes.
    fn small_with(
        set: fn(&mut Qwen4Config),
    ) -> (
        Arc<WgpuContext>,
        ComputeEngine,
        Qwen4Config,
        Arc<dyn Qwen4Source>,
    ) {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let mut config = Qwen4Config::from_json(SMALL).unwrap();
        set(&mut config);
        let mut tensors = required_tensors(&config).unwrap();
        tensors.extend(indexer_tensors(&config));
        (ctx, engine, config, Arc::new(Counted(tensors)))
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn what_chooses_stays_in_f32() {
        let (ctx, engine, config, source) = small();
        let options = Qwen4PagedOptions {
            f16_weights: true,
            positions: 100,
        };
        let model = Qwen4PagedModel::load(ctx, &engine, config, source, options).unwrap();
        let [Layer {
            mixer: Mixer::Delta(delta),
            experts,
            ..
        }, Layer {
            mixer: Mixer::Attention(attention),
            ..
        }] = &model.layers[..]
        else {
            unreachable!("one layer of each kind");
        };
        let index = attention.indexer.as_ref().unwrap();
        for steers in [&delta.in_ba, &index.proj] {
            assert_eq!(steers.weight.data.dtype, DType::FP32);
        }
        assert_eq!(experts.router.dtype, DType::FP32);
        // The others are in f16, as asked.
        for wide in [&delta.in_qkv, &attention.gate, &model.head[0]] {
            assert_eq!(wide.weight.data.dtype, DType::FP16);
        }
        assert_eq!(model.widest_row(), Some(4 * 64));
    }

    /// What a row is checked against before a step: the heads of an attention layer
    /// together, and what the n-gram layer reads for a token, can be the widest.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_widest_row_is_that_of_any_layer() {
        let heads = |c: &mut Qwen4Config| (c.heads, c.kv_heads) = (16, 4);
        let words = |c: &mut Qwen4Config| {
            (c.ple_layer_ids, c.ple_embed_dim) = (vec![2], 768);
            (c.ple_conv_taps, c.ngram_size, c.heads_per_ngram) = (4, 3, 8);
            c.ngram_vocab_base = 64;
        };
        for (set, widest) in [(heads as fn(&mut Qwen4Config), 16 * 32), (words, 768)] {
            let (ctx, engine, config, source) = small_with(set);
            let options = Qwen4PagedOptions {
                f16_weights: false,
                positions: 100,
            };
            let model = Qwen4PagedModel::load(ctx, &engine, config, source, options).unwrap();
            assert_eq!(model.widest_row(), Some(widest));
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_head_in_parts_has_the_tokens_in_their_order() {
        let (ctx, engine, config, source) = small();
        let load = Loader {
            ctx: &ctx,
            config: &config,
            source: &source,
            f16: false,
        };
        let x = UnifiedTensor::new(&ctx, &[0.01; 64], &[1, 1, 64]);
        let x = Tensor::frozen(ctx.clone(), x);
        let logits = |most: u64, parts: usize| {
            let head = load.head(most).unwrap();
            assert_eq!(head.len(), parts);
            let out = head_logits(&engine, &head, &x);
            pollster::block_on(out.data.to_vec(&ctx)).unwrap()
        };
        // Room for 128 of the 300 rows of 64 values.
        assert_eq!(logits(128 * 64 * 4, 3), logits(u64::MAX, 1));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn logits_that_no_buffer_holds_are_refused() {
        let (ctx, engine, config, source) = small();
        let options = Qwen4PagedOptions::default();
        let mut model = Qwen4PagedModel::load(ctx, &engine, config, source, options).unwrap();
        // As many parts as one buffer holds for the rows of a step, and one more.
        let rows = 256;
        let most = model.ctx.device.limits().max_buffer_size as usize / (rows * 300 * 4);
        if most > 1 << 20 {
            eprintln!("skipped: a buffer of this device holds {most} times the logits of a step");
            return;
        }
        let part = model.head.remove(0);
        let copy = |_| Linear::new(part.weight.clone());
        model.head = (0..=most).map(copy).collect();
        // Each part is one binding, not the whole.
        assert_eq!(model.logits_width(), Some(300));
        let limits = CacheLimits {
            bytes: 64 << 20,
            context: rows,
            chunk: rows,
            dtype: DType::FP32,
            max_states: None,
        };
        let mut cache = Conversations::new(&model, &engine, limits).unwrap();
        let ids = vec![1; rows];
        let mut sequence = cache.begin(&engine, &ids, rows).unwrap().sequence;
        let mut parts = [Part {
            sequence: &mut sequence,
            ids: &ids,
            logits: Wanted::All,
        }];
        let refused = cache.run(&model, &engine, &mut parts);
        let err = refused.err().unwrap();
        assert!(err.contains("one buffer of this device"), "{err}");
    }
}
