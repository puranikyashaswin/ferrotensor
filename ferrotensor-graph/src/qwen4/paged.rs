//! Multi-conversation paged execution and autoregressive MTP drafting for Qwen4.
//!
//! All routed experts sit resident in identity slot order so every step runs through
//! `ComputeEngine::moe_block_routed_rows` without host readbacks. Gated DeltaNet
//! states, dilated n-gram PLE convolution history, MTP `last_streams`, and QSA
//! open-group `krows` live in [`StateShape`] tensors; full-attention KV pages and
//! QSA completed-group keys live in [`LayerShape`] pools, with the optional MTP layer
//! isolated in its own `draft: true` group so exact page boundaries never mutate a
//! shared full page in place.

use super::embedding::EmbeddingRows;
use super::model::{load_expert, load_hc, reject_nan_logits, Qwen4Model};
use super::source::{Qwen4Source, SourceRows};
use super::{expect_len, vector, HyperConnection, NgramConfig, NgramHasher, Proj, Qwen4Error};
use crate::paged::{
    Drafter, LayerShape, LayerStep, PagedModel, PartialStateCommit, Proposal, StateShape, Step,
};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{
    qwen4_index_rope, ComputeEngine, DType, DeltaDims, ExpertEncoding, ExpertSlots, GateAct,
    MoeBlock, PagedRows, PagedSpan, Qwen4IndexShape, Qwen4PagedIndexArgs, RopeFreqs, StateRows,
    StateSpan, TopAsk, TopRow, UnifiedTensor, WgpuContext, PAGE,
};
use ferrotensor_loader::qwen4_config::{Qwen4Config, Qwen4LayerKind};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Default bytes covered by one `lm_head` matrix chunk.
const HEAD_CHUNK_BYTES: usize = 256 << 20;

/// Default number of autoregressive MTP proposals per draft round.
const DEFAULT_DRAFT_DEPTH: usize = 4;

/// Maximum supported autoregressive MTP draft depth (`block = 1 + draft_depth`).
const MAX_DRAFT_DEPTH: usize = 64;

/// Maximum `vocab * hidden` elements kept in full float/f16 when quantizing a
/// safetensors embedding table onto the GPU for MTP drafting.
const MAX_FLOAT_GPU_EMBED: usize = 16 << 20;

/// Options for loading [`Qwen4PagedModel`].
#[derive(Clone, Copy, Debug)]
pub struct Qwen4PagedOptions {
    /// Store dense projections in f16 (false keeps f32 for tight parity checks).
    pub f16_weights: bool,
    /// Maximum logical positions a sequence may reach; enables QSA companion page
    /// storage and indexers when greater than [`Qwen4Config::dense_tokens`].
    pub positions: usize,
    /// Store low-rank hyper-connection matrices in 4 bits.
    pub q4_hyper: bool,
    /// Load the `mtp.layers.0` draft head when present in the checkpoint.
    pub draft: bool,
    /// Number of autoregressive draft tokens proposed per round (`block = 1 + draft_depth`).
    pub draft_depth: usize,
    /// Maximum bytes of f16 weights per `lm_head` projection chunk.
    pub head_chunk_bytes: usize,
}

impl Default for Qwen4PagedOptions {
    fn default() -> Self {
        Self {
            f16_weights: true,
            positions: Qwen4Config::QSA_BUDGET_TOKENS,
            q4_hyper: false,
            draft: true,
            draft_depth: DEFAULT_DRAFT_DEPTH,
            head_chunk_bytes: HEAD_CHUNK_BYTES,
        }
    }
}

/// Permutation of a head of `head_dim` whose first `rotary` entries are rotated by
/// RoPE (pairing `i` with `rotary / 2 + i`): rotated pairs stand half a head apart,
/// followed by unrotated entries with zero inverse frequency.
pub(crate) fn paired(head_dim: usize, rotary: usize) -> Vec<usize> {
    let (turned, still) = (rotary / 2, (head_dim - rotary) / 2);
    let half = |first: usize, rest: usize| (first..first + turned).chain(rest..rest + still);
    half(0, rotary)
        .chain(half(turned, rotary + still))
        .collect()
}

/// Loads rows `row_indices` of matrix `name` (`[total_rows, cols]`). When `source`
/// stores `name` at 4 bits with `cols` divisible by the group size, rows are sliced
/// and permuted directly on raw `q4` code and scale words without dequantizing.
fn load_permuted_proj(
    ctx: &WgpuContext,
    source: &dyn Qwen4Source,
    name: &str,
    (total_rows, cols): (usize, usize),
    row_indices: &[usize],
    f16: bool,
) -> Result<Proj, Qwen4Error> {
    if let Some(q) = source.q4_rows(name, 0, total_rows)? {
        if q.rows != total_rows || q.cols != cols {
            return Err(Qwen4Error(format!(
                "{name}: expected {total_rows} x {cols}, pack holds {} x {}",
                q.rows, q.cols
            )));
        }
        if cols.is_multiple_of(q.group) && cols.is_multiple_of(8) {
            let code_w = cols / 8;
            let scale_w = cols / q.group;
            let nib_words = total_rows * code_w;
            if q.words.len() != nib_words + total_rows * scale_w {
                return Err(Qwen4Error(format!(
                    "{name}: unexpected q4 word count {}",
                    q.words.len()
                )));
            }
            let (codes, scales) = q.words.split_at(nib_words);
            let mut words = Vec::with_capacity(row_indices.len() * (code_w + scale_w));
            for &r in row_indices {
                let start = r
                    .checked_mul(code_w)
                    .filter(|&s| s + code_w <= codes.len())
                    .ok_or_else(|| Qwen4Error(format!("{name}: row {r} out of bounds")))?;
                words.extend_from_slice(&codes[start..start + code_w]);
            }
            for &r in row_indices {
                let start = r
                    .checked_mul(scale_w)
                    .filter(|&s| s + scale_w <= scales.len())
                    .ok_or_else(|| Qwen4Error(format!("{name}: row {r} out of bounds")))?;
                words.extend_from_slice(&scales[start..start + scale_w]);
            }
            let group = Q4Group::new(q.group).map_err(|e| Qwen4Error(format!("{name}: {e}")))?;
            let weight =
                UnifiedTensor::from_q4_words(ctx, &words, [cols, row_indices.len()], group)
                    .map_err(|e| Qwen4Error(format!("{name}: {e}")))?;
            return Ok(Proj {
                weight,
                out_dim: row_indices.len(),
                in_dim: cols,
            });
        }
    }
    let data = source.rows(name, 0, total_rows)?;
    let mut picked = Vec::with_capacity(row_indices.len() * cols);
    for &r in row_indices {
        let start = r
            .checked_mul(cols)
            .filter(|&s| s + cols <= data.len())
            .ok_or_else(|| Qwen4Error(format!("{name}: row {r} out of bounds")))?;
        picked.extend_from_slice(&data[start..start + cols]);
    }
    Proj::new(ctx, name, &picked, (row_indices.len(), cols), 1.0, f16)
}

/// Transposes `[channels, taps]` convolution weights to `[taps, channels]`.
fn transpose_conv(conv: &[f32], channels: usize, taps: usize) -> Result<Vec<f32>, Qwen4Error> {
    expect_len("conv1d", conv, channels * taps)?;
    Ok((0..taps * channels)
        .map(|i| conv[(i % channels) * taps + i / channels])
        .collect())
}

/// Dense multi-sequence Gated DeltaNet weights in the layout of `delta_rows.wgsl`.
struct PagedDeltaNet {
    in_qkv: Proj,
    in_z: Proj,
    in_ba: Proj,
    out_proj: Proj,
    dims: DeltaDims,
    taps: usize,
    conv_weight: UnifiedTensor,
    /// `[2, value_heads]`: `exp(A_log)` followed by `dt_bias`.
    heads: UnifiedTensor,
    norm: UnifiedTensor,
    eps: f32,
}

impl PagedDeltaNet {
    fn load(
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        config: &Qwen4Config,
        source: &dyn Qwen4Source,
        prefix: &str,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let dims = DeltaDims {
            key_heads: config.linear_key_heads,
            value_heads: config.linear_value_heads,
            key_dim: config.linear_key_dim,
            value_dim: config.linear_value_dim,
        };
        let taps = config.linear_conv_taps;
        engine
            .delta_rows_ready(ctx, dims, taps)
            .map_err(Qwen4Error)?;
        let hidden = config.hidden;
        let channels = dims.channels();
        let value_total = dims.value_heads * dims.value_dim;
        let name = |n: &str| format!("{prefix}.{n}");

        let in_qkv = Proj::load(
            ctx,
            source,
            &name("in_proj_qkv.weight"),
            (channels, hidden),
            f16,
        )?;
        let in_z = Proj::load(
            ctx,
            source,
            &name("in_proj_z.weight"),
            (value_total, hidden),
            f16,
        )?;
        let mut ba = source.tensor(&name("in_proj_b.weight"))?;
        expect_len("in_proj_b", &ba, dims.value_heads * hidden)?;
        let in_a = source.tensor(&name("in_proj_a.weight"))?;
        expect_len("in_proj_a", &in_a, dims.value_heads * hidden)?;
        ba.extend_from_slice(&in_a);
        let in_ba = Proj::new(
            ctx,
            &name("in_proj_ba"),
            &ba,
            (2 * dims.value_heads, hidden),
            1.0,
            f16,
        )?;
        let out_proj = Proj::load(
            ctx,
            source,
            &name("out_proj.weight"),
            (hidden, value_total),
            f16,
        )?;

        let conv_raw = source.tensor(&name("conv1d.weight"))?;
        let conv_t = transpose_conv(&conv_raw, channels, taps)?;
        let conv_weight = UnifiedTensor::new(ctx, &conv_t, &[taps, channels]);

        let mut heads = source.tensor(&name("A_log"))?;
        expect_len("A_log", &heads, dims.value_heads)?;
        for a in &mut heads {
            *a = a.exp();
        }
        let dt_bias = source.tensor(&name("dt_bias"))?;
        expect_len("dt_bias", &dt_bias, dims.value_heads)?;
        heads.extend_from_slice(&dt_bias);
        let heads = UnifiedTensor::new(ctx, &heads, &[2, dims.value_heads]);

        let norm_raw = source.tensor(&name("norm.weight"))?;
        expect_len("norm", &norm_raw, dims.value_dim)?;
        let norm = UnifiedTensor::new(ctx, &norm_raw, &[dims.value_dim]);

        Ok(Self {
            in_qkv,
            in_z,
            in_ba,
            out_proj,
            dims,
            taps,
            conv_weight,
            heads,
            norm,
            eps: config.eps,
        })
    }

    fn state_shape(&self) -> StateShape {
        let d = self.dims;
        StateShape {
            values: [
                (self.taps - 1) * d.channels(),
                d.value_heads * d.value_dim * d.key_dim,
            ],
        }
    }

    fn weight_bytes(&self) -> u64 {
        self.in_qkv.weight().size_in_bytes()
            + self.in_z.weight().size_in_bytes()
            + self.in_ba.weight().size_in_bytes()
            + self.out_proj.weight().size_in_bytes()
            + self.conv_weight.size_in_bytes()
            + self.heads.size_in_bytes()
            + self.norm.size_in_bytes()
    }
}

/// Stateless weights of a QSA sparse indexer for one full-attention layer.
struct PagedIndexer {
    proj: Proj,
    q_norm: UnifiedTensor,
    k_norm: UnifiedTensor,
    shape: Qwen4IndexShape,
    rope_theta: f64,
    eps: f32,
}

impl PagedIndexer {
    fn load(
        ctx: &WgpuContext,
        source: &dyn Qwen4Source,
        config: &Qwen4Config,
        prefix: &str,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let ix = config.indexer;
        if !PAGE.is_multiple_of(ix.group) {
            return Err(Qwen4Error(format!(
                "indexer group {} does not divide page size {PAGE}",
                ix.group
            )));
        }
        let name = |n: &str| format!("{prefix}.self_attn.indexer.{n}.weight");
        let proj = Proj::load(
            ctx,
            source,
            &name("index_qk_proj"),
            ((ix.heads + 1) * ix.head_dim, config.hidden),
            f16,
        )?;
        let norm = |n: &str| -> Result<UnifiedTensor, Qwen4Error> {
            let w = source.tensor(&name(n))?;
            expect_len(n, &w, ix.head_dim)?;
            Ok(UnifiedTensor::new(ctx, &w, &[ix.head_dim]))
        };
        let shape = Qwen4IndexShape {
            heads: ix.heads,
            head_dim: ix.head_dim,
            rot_dim: config.rot_dim,
            group: ix.group,
            budget_groups: ix.budget / ix.group,
        };
        Ok(Self {
            proj,
            q_norm: norm("q_layernorm")?,
            k_norm: norm("k_layernorm")?,
            shape,
            rope_theta: config.rope_theta,
            eps: config.eps,
        })
    }

    fn selects(&self, pos: usize) -> bool {
        (pos + 1) / self.shape.group > self.shape.budget_groups
    }

    fn page_aux_f32(&self) -> usize {
        (PAGE / self.shape.group) * self.shape.head_dim
    }

    fn krows_f32(&self) -> usize {
        self.shape.group * self.shape.head_dim
    }

    fn run_one(
        &self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        qk_row: &UnifiedTensor,
        krows: &UnifiedTensor,
        aux: &UnifiedTensor,
        (pages_dev, pages_host): (&UnifiedTensor, &[u32]),
        pos: usize,
    ) -> Result<Option<(usize, UnifiedTensor)>, Qwen4Error> {
        let groups = (pos + 1) / self.shape.group;
        let rope = UnifiedTensor::new(
            ctx,
            &qwen4_index_rope(self.rope_theta, self.shape.rot_dim, pos, self.shape.group),
            &[2, self.shape.rot_dim],
        );
        let q = UnifiedTensor::empty(ctx, &[self.shape.heads * self.shape.head_dim]);
        let scores = UnifiedTensor::empty(ctx, &[groups.max(1)]);
        let selected = UnifiedTensor::empty(ctx, &[self.shape.selected_tokens()]);
        let kept = engine
            .qwen4_paged_index(
                ctx,
                self.shape,
                &Qwen4PagedIndexArgs {
                    qk: qk_row,
                    q_norm: &self.q_norm,
                    k_norm: &self.k_norm,
                    rope: &rope,
                    q: &q,
                    krows,
                    aux,
                    pages_device: pages_dev,
                    pages_host,
                    scores: &scores,
                    selected: &selected,
                    pos,
                    eps: self.eps,
                },
            )
            .map_err(Qwen4Error)?;
        Ok(kept.map(|count| (count, selected)))
    }
}

/// Full-attention layer prepared for `paged_attention` with `paired(head_dim, rot_dim)`
/// permutation applied directly to `q_proj`, `k_proj`, `q_norm`, and `k_norm`.
struct PagedAttn {
    q: Proj,
    gate: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: UnifiedTensor,
    k_norm: UnifiedTensor,
    rope_freqs: RopeFreqs,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    indexer: Option<PagedIndexer>,
}

impl PagedAttn {
    fn load(
        ctx: &WgpuContext,
        source: &dyn Qwen4Source,
        config: &Qwen4Config,
        prefix: &str,
        positions: usize,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let (heads, kv_heads, head_dim, hidden) = (
            config.heads,
            config.kv_heads,
            config.head_dim,
            config.hidden,
        );
        let order = paired(head_dim, config.rot_dim);
        let q_dim = head_dim * 2;
        let q_rows: Vec<usize> = (0..heads)
            .flat_map(|h| order.iter().map(move |&i| h * q_dim + i))
            .collect();
        let gate_rows: Vec<usize> = (0..heads)
            .flat_map(|h| (head_dim..q_dim).map(move |i| h * q_dim + i))
            .collect();
        let k_rows: Vec<usize> = (0..kv_heads)
            .flat_map(|h| order.iter().map(move |&i| h * head_dim + i))
            .collect();

        let q_name = format!("{prefix}.self_attn.q_proj.weight");
        let k_name = format!("{prefix}.self_attn.k_proj.weight");
        let q = load_permuted_proj(ctx, source, &q_name, (heads * q_dim, hidden), &q_rows, f16)?;
        let gate = load_permuted_proj(
            ctx,
            source,
            &q_name,
            (heads * q_dim, hidden),
            &gate_rows,
            f16,
        )?;
        let k = load_permuted_proj(
            ctx,
            source,
            &k_name,
            (kv_heads * head_dim, hidden),
            &k_rows,
            f16,
        )?;
        let v = Proj::load(
            ctx,
            source,
            &format!("{prefix}.self_attn.v_proj.weight"),
            (kv_heads * head_dim, hidden),
            f16,
        )?;
        let o = Proj::load(
            ctx,
            source,
            &format!("{prefix}.self_attn.o_proj.weight"),
            (hidden, heads * head_dim),
            f16,
        )?;

        let centered_norm = |n: &str| -> Result<UnifiedTensor, Qwen4Error> {
            let w = source.tensor(&format!("{prefix}.self_attn.{n}.weight"))?;
            expect_len(n, &w, head_dim)?;
            let permuted: Vec<f32> = order.iter().map(|&i| 1.0 + w[i]).collect();
            Ok(UnifiedTensor::new(ctx, &permuted, &[head_dim]))
        };
        let q_norm = centered_norm("q_norm")?;
        let k_norm = centered_norm("k_norm")?;

        let turned = config.rot_dim / 2;
        let freqs: Vec<f32> = (0..head_dim / 2)
            .map(|i| {
                if i >= turned {
                    0.0
                } else {
                    let exponent = 2.0 * i as f64 / config.rot_dim as f64;
                    (1.0 / config.rope_theta.powf(exponent)) as f32
                }
            })
            .collect();
        let rope_freqs = RopeFreqs::new(ctx, &freqs, head_dim)
            .map_err(|e| Qwen4Error(format!("{prefix}: {e}")))?;
        let indexer = if positions > config.dense_tokens() {
            Some(PagedIndexer::load(ctx, source, config, prefix, f16)?)
        } else {
            None
        };
        Ok(Self {
            q,
            gate,
            k,
            v,
            o,
            q_norm,
            k_norm,
            rope_freqs,
            heads,
            kv_heads,
            head_dim,
            eps: config.eps,
            indexer,
        })
    }

    fn layer_shape(&self, draft: bool) -> LayerShape {
        LayerShape {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            window: None,
            device: 0,
            draft,
            page_aux_f32: self.indexer.as_ref().map_or(0, PagedIndexer::page_aux_f32),
        }
    }

    fn weight_bytes(&self) -> u64 {
        let mut total = self.q.weight().size_in_bytes()
            + self.gate.weight().size_in_bytes()
            + self.k.weight().size_in_bytes()
            + self.v.weight().size_in_bytes()
            + self.o.weight().size_in_bytes()
            + self.q_norm.size_in_bytes()
            + self.k_norm.size_in_bytes();
        if let Some(ix) = &self.indexer {
            total += ix.proj.weight().size_in_bytes()
                + ix.q_norm.size_in_bytes()
                + ix.k_norm.size_in_bytes();
        }
        total
    }

    /// Runs Q/K/V projections, per-head centered RMSNorm, partial RoPE, and paged KV
    /// store; returns `(q_rot, gate_raw)` for attention.
    fn prep_and_store(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        block_input: &UnifiedTensor,
        layer_step: LayerStep<'_>,
        rows: usize,
    ) -> Result<(UnifiedTensor, UnifiedTensor), Qwen4Error> {
        let q_raw = self.q.forward_rows(ctx, engine, block_input, rows);
        let gate_raw = self.gate.forward_rows(ctx, engine, block_input, rows);
        let k_raw = self.k.forward_rows(ctx, engine, block_input, rows);
        let v = self.v.forward_rows(ctx, engine, block_input, rows);

        let q_normed = UnifiedTensor::empty(ctx, &[rows * self.heads, self.head_dim]);
        let k_normed = UnifiedTensor::empty(ctx, &[rows * self.kv_heads, self.head_dim]);
        engine.rms_norm_eps(
            ctx,
            &q_raw.reshaped(&[rows * self.heads, self.head_dim]),
            &self.q_norm,
            &q_normed,
            self.eps,
        );
        engine.rms_norm_eps(
            ctx,
            &k_raw.reshaped(&[rows * self.kv_heads, self.head_dim]),
            &self.k_norm,
            &k_normed,
            self.eps,
        );
        let q_rot = UnifiedTensor::empty(ctx, &[rows, self.heads * self.head_dim]);
        let k_rot = UnifiedTensor::empty(ctx, &[rows, self.kv_heads * self.head_dim]);
        engine
            .paged_rope(
                ctx,
                layer_step.rows,
                (&q_normed, &q_rot),
                (1.0, Some(&self.rope_freqs)),
            )
            .map_err(Qwen4Error)?;
        engine
            .paged_rope(
                ctx,
                layer_step.rows,
                (&k_normed, &k_rot),
                (1.0, Some(&self.rope_freqs)),
            )
            .map_err(Qwen4Error)?;
        engine
            .paged_store(
                ctx,
                layer_step.rows,
                (&k_rot, &v),
                (
                    &layer_step.cache.key,
                    &layer_step.cache.value,
                    self.kv_heads,
                ),
            )
            .map_err(Qwen4Error)?;
        Ok((q_rot, gate_raw))
    }

    /// Runs paged attention (dense up to `dense_tokens`, QSA selected past it), gates
    /// Runs paged attention (dense up to `dense_tokens`, QSA selected past it), gates
    /// with `sigmoid(gate_raw)`, and applies `o_proj`.
    fn forward(
        &self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        block_input: &UnifiedTensor,
        layer_step: LayerStep<'_>,
        rows: usize,
        krows_ctx: Option<KrowsCtx<'_>>,
        mut save_qsa_keys: Option<&mut Vec<(u32, UnifiedTensor)>>,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let (q_rot, gate_raw) = self.prep_and_store(ctx, engine, block_input, layer_step, rows)?;
        let width = self.heads * self.head_dim;
        let attn_out = UnifiedTensor::empty(ctx, &[rows, width]);
        let any_select = match (&self.indexer, layer_step.aux) {
            (Some(ix), Some(_)) => layer_step
                .rows
                .spans()
                .iter()
                .any(|s| s.rows > 0 && ix.selects(s.position + s.rows - 1)),
            _ => false,
        };
        if let (Some(ix), Some(aux), Some(kctx)) = (&self.indexer, layer_step.aux, krows_ctx) {
            let qk = ix.proj.forward_rows(ctx, engine, block_input, rows);
            let qk_width = (ix.shape.heads + 1) * ix.shape.head_dim;
            let ix_dim = ix.shape.head_dim;
            let slot = KrowsSlot {
                tensor: kctx.aux_tensor,
                row_elems: kctx.aux_tensor.shape[1],
                offset: kctx.offset,
                elems: ix.krows_f32(),
            };
            let mut row_cursor = 0usize;
            if !any_select {
                for (s, span) in layer_step.rows.spans().iter().enumerate() {
                    let (from, to) = kctx.places[s];
                    let krows = load_krows(ctx, engine, slot, from);
                    let pages_dev =
                        UnifiedTensor::from_u32(ctx, &span.pages, &[span.pages.len().max(1)]);
                    if let Some(save) = save_qsa_keys.as_deref_mut() {
                        save.push((
                            to,
                            extract_key_rows(
                                ctx, engine, &qk, row_cursor, span.rows, qk_width, ix_dim,
                            ),
                        ));
                    }
                    for r in 0..span.rows {
                        let qk_row = UnifiedTensor::empty(ctx, &[qk_width]);
                        engine.copy_from_flat(ctx, &qk, (row_cursor + r) * qk_width, &qk_row);
                        let _selected = ix.run_one(
                            (ctx, engine),
                            &qk_row,
                            &krows,
                            aux,
                            (&pages_dev, &span.pages),
                            span.position + r,
                        )?;
                    }
                    store_krows(ctx, engine, &krows, slot, to);
                    row_cursor += span.rows;
                }
                engine
                    .paged_attention(
                        ctx,
                        layer_step.rows,
                        &q_rot,
                        (
                            &layer_step.cache.key,
                            &layer_step.cache.value,
                            self.kv_heads,
                        ),
                        &attn_out,
                    )
                    .map_err(Qwen4Error)?;
            } else {
                for (s, span) in layer_step.rows.spans().iter().enumerate() {
                    let (from, to) = kctx.places[s];
                    let krows = load_krows(ctx, engine, slot, from);
                    let pages_dev =
                        UnifiedTensor::from_u32(ctx, &span.pages, &[span.pages.len().max(1)]);
                    if let Some(save) = save_qsa_keys.as_deref_mut() {
                        save.push((
                            to,
                            extract_key_rows(
                                ctx, engine, &qk, row_cursor, span.rows, qk_width, ix_dim,
                            ),
                        ));
                    }
                    for r in 0..span.rows {
                        let pos = span.position + r;
                        let qk_row = UnifiedTensor::empty(ctx, &[qk_width]);
                        engine.copy_from_flat(ctx, &qk, (row_cursor + r) * qk_width, &qk_row);
                        let selected = ix.run_one(
                            (ctx, engine),
                            &qk_row,
                            &krows,
                            aux,
                            (&pages_dev, &span.pages),
                            pos,
                        )?;
                        let q_row = UnifiedTensor::empty(ctx, &[1, width]);
                        engine.copy_from_flat(ctx, &q_rot, (row_cursor + r) * width, &q_row);
                        let out_row = UnifiedTensor::empty(ctx, &[1, width]);
                        match selected {
                            Some((count, sel)) => {
                                engine
                                    .paged_attention_selected(
                                        ctx,
                                        (self.heads, self.kv_heads, self.head_dim),
                                        (&q_row, &out_row),
                                        (&layer_step.cache.key, &layer_step.cache.value),
                                        (&sel, count),
                                        (&pages_dev, span.pages.len()),
                                    )
                                    .map_err(Qwen4Error)?;
                            }
                            None => {
                                let one = PagedRows::new(
                                    ctx,
                                    &[PagedSpan {
                                        position: pos,
                                        rows: 1,
                                        first_page: span.first_page,
                                        pages: &span.pages,
                                        block: false,
                                    }],
                                    None,
                                    (self.heads, self.head_dim),
                                )
                                .map_err(Qwen4Error)?;
                                engine
                                    .paged_attention(
                                        ctx,
                                        &one,
                                        &q_row,
                                        (
                                            &layer_step.cache.key,
                                            &layer_step.cache.value,
                                            self.kv_heads,
                                        ),
                                        &out_row,
                                    )
                                    .map_err(Qwen4Error)?;
                            }
                        }
                        engine.copy_into_flat(ctx, &out_row, &attn_out, (row_cursor + r) * width);
                    }
                    store_krows(ctx, engine, &krows, slot, to);
                    row_cursor += span.rows;
                }
            }
        } else {
            engine
                .paged_attention(
                    ctx,
                    layer_step.rows,
                    &q_rot,
                    (
                        &layer_step.cache.key,
                        &layer_step.cache.value,
                        self.kv_heads,
                    ),
                    &attn_out,
                )
                .map_err(Qwen4Error)?;
        }
        let gate_sig = UnifiedTensor::empty(ctx, &[rows, width]);
        engine.sigmoid(ctx, &gate_raw, &gate_sig);
        let gated = UnifiedTensor::empty(ctx, &[rows, width]);
        engine.mul(ctx, &attn_out, &gate_sig, &gated);
        Ok(self.o.forward_rows(ctx, engine, &gated, rows))
    }

    /// Runs only the QSA indexer update on `block_input` during MTP KV fill.
    fn fill_indexer_only(
        &self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        block_input: &UnifiedTensor,
        layer_step: LayerStep<'_>,
        rows: usize,
        kctx: KrowsCtx<'_>,
        mut save_qsa_keys: Option<&mut Vec<(u32, UnifiedTensor)>>,
    ) -> Result<(), Qwen4Error> {
        let (Some(ix), Some(aux)) = (&self.indexer, layer_step.aux) else {
            return Ok(());
        };
        let qk = ix.proj.forward_rows(ctx, engine, block_input, rows);
        let qk_width = (ix.shape.heads + 1) * ix.shape.head_dim;
        let ix_dim = ix.shape.head_dim;
        let slot = KrowsSlot {
            tensor: kctx.aux_tensor,
            row_elems: kctx.aux_tensor.shape[1],
            offset: kctx.offset,
            elems: ix.krows_f32(),
        };
        let mut row_cursor = 0usize;
        for (s, span) in layer_step.rows.spans().iter().enumerate() {
            let (from, to) = kctx.places[s];
            let krows = load_krows(ctx, engine, slot, from);
            let pages_dev = UnifiedTensor::from_u32(ctx, &span.pages, &[span.pages.len().max(1)]);
            if let Some(save) = save_qsa_keys.as_deref_mut() {
                save.push((
                    to,
                    extract_key_rows(ctx, engine, &qk, row_cursor, span.rows, qk_width, ix_dim),
                ));
            }
            for r in 0..span.rows {
                let qk_row = UnifiedTensor::empty(ctx, &[qk_width]);
                engine.copy_from_flat(ctx, &qk, (row_cursor + r) * qk_width, &qk_row);
                let _selected = ix.run_one(
                    (ctx, engine),
                    &qk_row,
                    &krows,
                    aux,
                    (&pages_dev, &span.pages),
                    span.position + r,
                )?;
            }
            store_krows(ctx, engine, &krows, slot, to);
            row_cursor += span.rows;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct KrowsSlot<'a> {
    tensor: &'a UnifiedTensor,
    row_elems: usize,
    offset: usize,
    elems: usize,
}

#[derive(Clone, Copy)]
struct KrowsCtx<'a> {
    aux_tensor: &'a UnifiedTensor,
    offset: usize,
    places: &'a [(Option<u32>, u32)],
}

fn load_krows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    slot: KrowsSlot<'_>,
    from: Option<u32>,
) -> UnifiedTensor {
    match from {
        Some(place) => {
            let out = UnifiedTensor::empty(ctx, &[slot.elems]);
            let src_byte = (place as usize * slot.row_elems + slot.offset) * 4;
            engine.copy_tensor_slice(ctx, slot.tensor, src_byte, &out, 0, slot.elems * 4);
            out
        }
        None => UnifiedTensor::zeros(ctx, &[slot.elems]),
    }
}

fn store_krows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    krows: &UnifiedTensor,
    slot: KrowsSlot<'_>,
    to: u32,
) {
    let dst_byte = (to as usize * slot.row_elems + slot.offset) * 4;
    engine.copy_tensor_slice(ctx, krows, 0, slot.tensor, dst_byte, slot.elems * 4);
}

fn extract_key_rows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    qk: &UnifiedTensor,
    first_row: usize,
    rows: usize,
    qk_width: usize,
    ix_dim: usize,
) -> UnifiedTensor {
    let out = UnifiedTensor::empty(ctx, &[rows, ix_dim]);
    let key_off = qk_width - ix_dim;
    for r in 0..rows {
        let src_byte = ((first_row + r) * qk_width + key_off) * 4;
        engine.copy_tensor_slice(ctx, qk, src_byte, &out, r * ix_dim * 4, ix_dim * 4);
    }
    out
}

/// Multi-sequence n-gram PLE layer with `key_proj` / `value_proj` loaded via `Proj::load`
/// and transposed `[taps, streams * hidden]` weights for `ple_conv_rows`.
struct PagedPle {
    config: NgramConfig,
    hasher: NgramHasher,
    rows: SourceRows,
    key_proj: Proj,
    value_proj: Proj,
    norm_key: UnifiedTensor,
    norm_query: UnifiedTensor,
    norm_conv: UnifiedTensor,
    conv_weight: UnifiedTensor,
}

impl PagedPle {
    fn load(
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        config: &Qwen4Config,
        source: &Arc<dyn Qwen4Source>,
        layer: usize,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let ngram = NgramConfig::from_model(config, layer);
        if ngram.ngram_size > 3 {
            return Err(Qwen4Error(format!(
                "paged PLE supports ngram_size 2 or 3, got {}",
                ngram.ngram_size
            )));
        }
        let hasher = NgramHasher::new(&ngram)?;
        engine
            .ple_conv_rows_ready(ctx, ngram.conv_taps, ngram.ngram_size)
            .map_err(Qwen4Error)?;
        let total = ngram.hidden * ngram.streams;
        let p = format!("model.layers.{layer}.ple");
        let name = |n: &str| format!("{p}.{n}");
        let key_proj = Proj::load(
            ctx,
            source.as_ref(),
            &name("key_proj.weight"),
            (total, ngram.embed_dim),
            f16,
        )?;
        let value_proj = Proj::load(
            ctx,
            source.as_ref(),
            &name("value_proj.weight"),
            (ngram.hidden, ngram.embed_dim),
            f16,
        )?;
        let norm = |n: &str| -> Result<UnifiedTensor, Qwen4Error> {
            let w = source.tensor(&name(n))?;
            expect_len(n, &w, total)?;
            Ok(vector(ctx, &w))
        };
        let norm_key = norm("norm_key.weight")?;
        let norm_query = norm("norm_query.weight")?;
        let norm_conv = norm("norm_conv.weight")?;
        let conv_raw = source.tensor(&name("conv1d.weight"))?;
        let conv_t = transpose_conv(&conv_raw, total, ngram.conv_taps)?;
        let conv_weight = UnifiedTensor::new(ctx, &conv_t, &[ngram.conv_taps, total]);
        let table = SourceRows::new(
            source.clone(),
            &format!("{p}.ple_embedding.ngram_embedding"),
            config.ngram_shards,
        )?;
        Ok(Self {
            config: ngram,
            hasher,
            rows: table,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
        })
    }

    fn conv_state_elems(&self) -> usize {
        (self.config.conv_taps - 1)
            * self.config.ngram_size
            * self.config.hidden
            * self.config.streams
    }

    fn weight_bytes(&self) -> u64 {
        self.key_proj.weight().size_in_bytes()
            + self.value_proj.weight().size_in_bytes()
            + self.norm_key.size_in_bytes()
            + self.norm_query.size_in_bytes()
            + self.norm_conv.size_in_bytes()
            + self.conv_weight.size_in_bytes()
    }

    fn apply(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        hidden_streams: &UnifiedTensor,
        ids: &[u32],
        state_rows: &StateRows,
        conv_state: &UnifiedTensor,
    ) -> Result<(UnifiedTensor, UnifiedTensor), Qwen4Error> {
        use super::ngram::NgramRows as _;
        let NgramConfig {
            hidden,
            streams,
            conv_taps,
            eps,
            ngram_size,
            embed_dim,
            ..
        } = self.config;
        let total = hidden * streams;
        let total_rows = ids.len();
        let heads = self.config.heads();
        let mut all_ids = Vec::with_capacity(total_rows * heads);
        let mut row_ids = Vec::with_capacity(heads);
        let mut cursor = 0usize;
        for span in state_rows.spans() {
            let mut hasher = self.hasher.clone();
            let start = span.prev_tokens.len().saturating_sub(ngram_size - 1);
            hasher.set_history(&span.prev_tokens[start..])?;
            for &token in &ids[cursor..cursor + span.rows] {
                hasher.next_ids_into(token, &mut row_ids);
                all_ids.extend_from_slice(&row_ids);
            }
            cursor += span.rows;
        }
        let mut embedding = vec![0.0f32; total_rows * embed_dim];
        self.rows.read_rows(&all_ids, &mut embedding)?;
        let embedding = UnifiedTensor::new(ctx, &embedding, &[total_rows, embed_dim]);

        let key = self
            .key_proj
            .forward_rows(ctx, engine, &embedding, total_rows);
        let key_normed = UnifiedTensor::empty(ctx, &[total_rows, total]);
        engine.group_rms_norm(
            ctx,
            &key,
            &self.norm_key,
            &key_normed,
            (hidden, streams),
            eps,
        )?;
        let value = self
            .value_proj
            .forward_rows(ctx, engine, &embedding, total_rows);
        let query_normed = UnifiedTensor::empty(ctx, &[total_rows, total]);
        engine.group_rms_norm(
            ctx,
            hidden_streams,
            &self.norm_query,
            &query_normed,
            (hidden, streams),
            eps,
        )?;
        let gate = UnifiedTensor::empty(ctx, &[total_rows, streams]);
        engine.ple_gate(
            ctx,
            (&key_normed, &query_normed),
            &gate,
            (hidden, streams),
            (hidden as f32).sqrt(),
        )?;
        let gate_sig = UnifiedTensor::empty(ctx, &[total_rows, streams]);
        engine.sigmoid(ctx, &gate, &gate_sig);
        let gated = UnifiedTensor::empty(ctx, &[total_rows, total]);
        engine.group_scale(ctx, (&value, &gate_sig), &gated, (hidden, streams), 1.0)?;
        let gated_normed = UnifiedTensor::empty(ctx, &[total_rows, total]);
        engine.group_rms_norm(
            ctx,
            &gated,
            &self.norm_conv,
            &gated_normed,
            (hidden, streams),
            eps,
        )?;
        let conv = UnifiedTensor::empty(ctx, &[total_rows, total]);
        engine
            .ple_conv_rows(
                ctx,
                state_rows,
                (conv_taps, ngram_size, total),
                (&gated_normed, &self.conv_weight),
                conv_state,
                &conv,
            )
            .map_err(Qwen4Error)?;
        let layer_out = UnifiedTensor::empty(ctx, &[total_rows, total]);
        engine.add(ctx, &gated, &conv, &layer_out);
        let out = UnifiedTensor::empty(ctx, &[total_rows, total]);
        engine.add(ctx, hidden_streams, &layer_out, &out);
        Ok((out, gated_normed))
    }
}

/// All-resident MoE weights running through `ComputeEngine::moe_block_routed_rows`.
struct PagedMoe {
    router: UnifiedTensor,
    experts: ExpertSlots,
    shared: ExpertSlots,
    shared_gate: UnifiedTensor,
    top_k: usize,
    norm_topk_prob: bool,
}

impl PagedMoe {
    fn block(&self) -> MoeBlock<'_> {
        MoeBlock {
            router: &self.router,
            experts: &self.experts,
            shared: &self.shared,
            shared_gate: &self.shared_gate,
            top_k: self.top_k,
            norm_topk_prob: self.norm_topk_prob,
            skip_beta: 0.0,
        }
    }

    fn weight_bytes(&self) -> u64 {
        (self.experts.slots() * self.experts.slot_bytes()) as u64
            + (self.shared.slots() * self.shared.slot_bytes()) as u64
            + self.router.size_in_bytes()
            + self.shared_gate.size_in_bytes()
    }

    fn forward(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        rows: usize,
        hidden: usize,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let out = UnifiedTensor::empty(ctx, &[rows, hidden]);
        engine
            .moe_block_routed_rows(ctx, &self.block(), x, &out)
            .map_err(Qwen4Error)?;
        Ok(out)
    }
}

enum PagedMixer {
    Linear(Box<PagedDeltaNet>),
    Attention(Box<PagedAttn>),
}

struct PagedLayer {
    ple: Option<PagedPle>,
    attn_hc: HyperConnection,
    mlp_hc: HyperConnection,
    mixer: PagedMixer,
    moe: PagedMoe,
}

/// MTP draft head with all routed experts resident in identity slots.
struct PagedMtp {
    embed_norm: UnifiedTensor,
    hidden_norm: UnifiedTensor,
    fc_embedding: Proj,
    fc_hidden: Proj,
    attn_hc: HyperConnection,
    mlp_hc: HyperConnection,
    attn: PagedAttn,
    moe: PagedMoe,
    mixer_hc: HyperConnection,
    depth: usize,
    hidden: usize,
    streams: usize,
    eps: f32,
}

impl PagedMtp {
    fn load(
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        config: &Qwen4Config,
        source: &dyn Qwen4Source,
        options: &Qwen4PagedOptions,
    ) -> Result<Self, Qwen4Error> {
        const LAYER: &str = "mtp.layers.0";
        const GATE_UP: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
        const DOWN: &str = "mtp.layers.0.mlp.experts.down_proj";
        let (hidden, streams, inter) = (config.hidden, config.hc_streams, config.moe_inter);
        let f16 = options.f16_weights;
        let vec = |name: &str, len: usize| -> Result<UnifiedTensor, Qwen4Error> {
            let w = source.tensor(name)?;
            expect_len(name, &w, len)?;
            Ok(vector(ctx, &w))
        };
        let experts = load_fused_experts(ctx, source, config, (GATE_UP, DOWN), inter)?;
        let shared = Qwen4Model::build_shared(ctx, config, source, LAYER)?;
        let router = source.tensor(&format!("{LAYER}.mlp.gate.weight"))?;
        expect_len("mtp router", &router, config.experts * hidden)?;
        let shared_gate = source.tensor(&format!("{LAYER}.mlp.shared_expert_gate.weight"))?;
        expect_len("mtp shared_expert_gate", &shared_gate, hidden)?;
        let moe = PagedMoe {
            router: UnifiedTensor::from_f32_as_f16(ctx, &router, &[config.experts, hidden]),
            experts,
            shared,
            shared_gate: UnifiedTensor::new(ctx, &shared_gate, &[hidden]),
            top_k: config.top_k,
            norm_topk_prob: config.norm_topk_prob,
        };
        engine
            .moe_block_routed_rows_ready(ctx, &moe.block())
            .map_err(Qwen4Error)?;
        let hc = |name: &str, inject: bool| {
            load_hc(
                ctx,
                source,
                config,
                &format!("mtp.{name}"),
                inject,
                (f16, options.q4_hyper),
            )
        };
        Ok(Self {
            embed_norm: vec("mtp.pre_fc_norm_embedding.weight", hidden)?,
            hidden_norm: vec("mtp.pre_fc_norm_hidden.weight", streams * hidden)?,
            fc_embedding: Proj::load(
                ctx,
                source,
                "mtp.fc_embedding.weight",
                (hidden, hidden),
                f16,
            )?,
            fc_hidden: Proj::load(ctx, source, "mtp.fc_hidden.weight", (hidden, hidden), f16)?,
            attn_hc: hc("layers.0.attn_hyper_connection", true)?,
            mlp_hc: hc("layers.0.mlp_hyper_connection", true)?,
            attn: PagedAttn::load(ctx, source, config, LAYER, options.positions, f16)?,
            moe,
            mixer_hc: hc("hyper_connection_mixer", false)?,
            depth: validate_draft_depth(options.draft_depth)?,
            hidden,
            streams,
            eps: config.eps,
        })
    }

    fn fuse_inputs(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        streams_in: &UnifiedTensor,
        embed: &UnifiedTensor,
        rows: usize,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let total = self.hidden * self.streams;
        let e_norm = UnifiedTensor::empty(ctx, &[rows, self.hidden]);
        engine.group_rms_norm(
            ctx,
            embed,
            &self.embed_norm,
            &e_norm,
            (self.hidden, 1),
            self.eps,
        )?;
        let e = self.fc_embedding.forward_rows(ctx, engine, &e_norm, rows);
        let n = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.group_rms_norm(ctx, streams_in, &self.hidden_norm, &n, (total, 1), self.eps)?;
        let f = self
            .fc_hidden
            .forward_rows(ctx, engine, &n, rows * self.streams);
        let ones = UnifiedTensor::new(ctx, &vec![1.0; rows * self.streams], &[rows, self.streams]);
        let x = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.hc_combine(
            ctx,
            (&f.reshaped(&[rows, total]), &e, &ones),
            &x,
            (self.hidden, self.streams),
            1.0,
        )?;
        Ok(x)
    }
}

/// Loads all `config.experts` routed experts from fused `gate_up` and `down` matrices,
/// preserving raw `q4` entries when available and decoding to `f16` slots otherwise.
fn load_fused_experts(
    ctx: &WgpuContext,
    source: &dyn Qwen4Source,
    config: &Qwen4Config,
    (gate_up_name, down_name): (&str, &str),
    inter: usize,
) -> Result<ExpertSlots, Qwen4Error> {
    let hidden = config.hidden;
    if let Some(probe) = source.q4_rows(gate_up_name, 0, inter)? {
        let group = u32::try_from(probe.group)
            .map_err(|_| Qwen4Error(format!("q4 group {} is too large", probe.group)))?;
        let encoding = ExpertEncoding::Q4 { group };
        let section = ExpertEncoding::q4_section_bytes(hidden, inter, probe.group);
        let slots = ExpertSlots::with_encoding(ctx, config.experts, hidden, inter, encoding)
            .map_err(Qwen4Error)?;
        let mut entry = vec![0u8; 3 * section];
        let names = [gate_up_name, gate_up_name, down_name];
        for e in 0..config.experts {
            let parts = super::model::mtp_expert_rows(e, hidden, inter);
            for ((name, (first, count)), out) in
                names.iter().zip(parts).zip(entry.chunks_exact_mut(section))
            {
                let got = source.q4_rows_into(name, first, count, out)?;
                if got != Some(probe.group) {
                    return Err(Qwen4Error(format!(
                        "{name} does not share q4 group {}",
                        probe.group
                    )));
                }
            }
            slots.write_slot_bytes(ctx, e, &entry).map_err(Qwen4Error)?;
        }
        return Ok(slots);
    }
    let slots = ExpertSlots::new(ctx, config.experts, hidden, inter).map_err(Qwen4Error)?;
    let gate_up_all = source.tensor(gate_up_name)?;
    let down_all = source.tensor(down_name)?;
    let gu_each = 2 * inter * hidden;
    let d_each = hidden * inter;
    expect_len(gate_up_name, &gate_up_all, config.experts * gu_each)?;
    expect_len(down_name, &down_all, config.experts * d_each)?;
    for e in 0..config.experts {
        let gu = &gate_up_all[e * gu_each..(e + 1) * gu_each];
        let d = &down_all[e * d_each..(e + 1) * d_each];
        slots.write_expert_f32(ctx, e, gu, d).map_err(Qwen4Error)?;
    }
    Ok(slots)
}

/// Per-sequence saved pre-recurrence inputs for partial state replay when a
/// verification step accepts `1 <= accepted < rows` tokens.
struct SequenceVerifyScratch {
    gdn_qkv: Vec<UnifiedTensor>,
    gdn_ba: Vec<UnifiedTensor>,
    ple_gated_normed: Option<UnifiedTensor>,
    final_streams: UnifiedTensor,
    /// Raw indexer keys per full-attention layer (main layers, then optional MTP layer).
    qsa_keys: Vec<UnifiedTensor>,
}

/// Transient verification scratch across all `Wanted::All` sequences of the most
/// recent `forward_step` for one [`Conversations`] instance, keyed by `to_place`.
struct VerificationScratch {
    gen: u64,
    sequences: HashMap<u32, SequenceVerifyScratch>,
}

/// Host or device storage for target token embeddings.
enum EmbedStore {
    /// Device-resident table (only shared raw `q4` from packs, preserving target encoding).
    Device(UnifiedTensor),
    /// Host LRU table for safetensors checkpoints so enabling MTP never alters target
    /// embeddings.
    Host(Mutex<EmbeddingRows>),
}

/// Multi-conversation paged Qwen4 executor with optional MTP drafting.
pub struct Qwen4PagedModel {
    ctx: Arc<WgpuContext>,
    config: Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    layers: Vec<PagedLayer>,
    mixer_hc: HyperConnection,
    head: Vec<Proj>,
    embed: EmbedStore,
    /// Device-resident embedding table for zero-sync autoregressive MTP chaining.
    /// Shared with `embed` only when raw `q4` embeddings are loaded from a pack.
    gpu_embed: Option<UnifiedTensor>,
    mtp: Option<PagedMtp>,
    gdn_count: usize,
    main_attn_count: usize,
    /// Index of each full-attention layer in `self.layers`.
    attn_layer_indices: Vec<usize>,
    /// Byte/element offset inside `aux_state[1]` where each attention layer's `krows` live.
    krows_offsets: Vec<usize>,
    /// Index in `self.layers` carrying the optional PLE layer.
    ple_layer_index: Option<usize>,
    qsa: bool,
    verify_scratch: Mutex<HashMap<u64, VerificationScratch>>,
}

impl Qwen4PagedModel {
    /// Loads a Qwen4 checkpoint directory or FerroPack with all routed experts resident
    /// in identity slots for zero-readback paged execution.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a weight is missing or malformed, or when the
    /// device lacks a required kernel.
    pub fn load(
        ctx: Arc<WgpuContext>,
        engine: &ComputeEngine,
        config: Qwen4Config,
        source: Arc<dyn Qwen4Source>,
        options: Qwen4PagedOptions,
    ) -> Result<Self, Qwen4Error> {
        if options.positions == 0 {
            return Err(Qwen4Error(
                "the paged executor needs at least one position".to_string(),
            ));
        }
        if options.draft {
            validate_draft_depth(options.draft_depth)?;
        }
        let hidden = config.hidden;
        let f16 = options.f16_weights;
        let qsa = options.positions > config.dense_tokens();

        let expert_encoding = match source.raw_experts() {
            Some(raw) => {
                let group = u32::try_from(raw.group)
                    .map_err(|_| Qwen4Error(format!("q4 group {} is too large", raw.group)))?;
                let enc = ExpertEncoding::Q4 { group };
                let want = enc.slot_bytes(hidden, config.moe_inter);
                if want != raw.entry_bytes {
                    return Err(Qwen4Error(format!(
                        "expert entry is {} bytes, q4 slot needs {want}",
                        raw.entry_bytes
                    )));
                }
                enc
            }
            None => ExpertEncoding::F16,
        };

        let mut layers = Vec::with_capacity(config.layers);
        let mut gdn_count = 0usize;
        let mut attn_layer_indices = Vec::new();
        let mut ple_layer_index = None;

        for l in 0..config.layers {
            let p = format!("model.layers.{l}");
            let mixer = match config.layer_kinds[l] {
                Qwen4LayerKind::Linear => {
                    gdn_count += 1;
                    PagedMixer::Linear(Box::new(PagedDeltaNet::load(
                        &ctx,
                        engine,
                        &config,
                        source.as_ref(),
                        &format!("{p}.linear_attn"),
                        f16,
                    )?))
                }
                Qwen4LayerKind::Attention => {
                    attn_layer_indices.push(l);
                    PagedMixer::Attention(Box::new(PagedAttn::load(
                        &ctx,
                        source.as_ref(),
                        &config,
                        &p,
                        options.positions,
                        f16,
                    )?))
                }
            };
            let ple = if config.has_ple(l) {
                ple_layer_index = Some(l);
                Some(PagedPle::load(&ctx, engine, &config, &source, l, f16)?)
            } else {
                None
            };
            let experts = ExpertSlots::with_encoding(
                &ctx,
                config.experts,
                hidden,
                config.moe_inter,
                expert_encoding,
            )
            .map_err(Qwen4Error)?;
            for e in 0..config.experts {
                load_expert(&ctx, source.as_ref(), &experts, l, e, e)?;
            }
            let shared = Qwen4Model::build_shared(&ctx, &config, source.as_ref(), &p)?;
            let router = source.tensor(&format!("{p}.mlp.gate.weight"))?;
            expect_len("router", &router, config.experts * hidden)?;
            let shared_gate = source.tensor(&format!("{p}.mlp.shared_expert_gate.weight"))?;
            expect_len("shared_expert_gate", &shared_gate, hidden)?;
            let moe = PagedMoe {
                router: UnifiedTensor::from_f32_as_f16(&ctx, &router, &[config.experts, hidden]),
                experts,
                shared,
                shared_gate: UnifiedTensor::new(&ctx, &shared_gate, &[hidden]),
                top_k: config.top_k,
                norm_topk_prob: config.norm_topk_prob,
            };
            engine
                .moe_block_routed_rows_ready(&ctx, &moe.block())
                .map_err(Qwen4Error)?;
            layers.push(PagedLayer {
                ple,
                attn_hc: load_hc(
                    &ctx,
                    source.as_ref(),
                    &config,
                    &format!("{p}.attn_hyper_connection"),
                    true,
                    (f16, options.q4_hyper),
                )?,
                mlp_hc: load_hc(
                    &ctx,
                    source.as_ref(),
                    &config,
                    &format!("{p}.mlp_hyper_connection"),
                    true,
                    (f16, options.q4_hyper),
                )?,
                mixer,
                moe,
            });
        }
        let main_attn_count = attn_layer_indices.len();
        let mixer_hc = load_hc(
            &ctx,
            source.as_ref(),
            &config,
            "model.hyper_connection_mixer",
            false,
            (f16, options.q4_hyper),
        )?;
        let head_name = if source.shape("lm_head.weight").is_some() {
            "lm_head.weight"
        } else if config.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            return Err(Qwen4Error("lm_head.weight is missing".to_string()));
        };
        let row_bytes = head_row_bytes(source.as_ref(), head_name, hidden, f16)?;
        let device_limits = ctx.device.limits();
        let binding_limit = device_limits
            .max_storage_buffer_binding_size
            .min(device_limits.max_buffer_size);
        let chunk = head_chunk_rows(options.head_chunk_bytes, binding_limit, row_bytes)?;
        let mut head = Vec::new();
        let mut first = 0usize;
        while first < config.vocab {
            let count = chunk.min(config.vocab - first);
            head.push(Proj::load_rows(
                &ctx,
                source.as_ref(),
                head_name,
                (first, count),
                hidden,
                f16,
            )?);
            first += count;
        }
        let mtp = if options.draft
            && config.mtp_layers == 1
            && source.shape("mtp.fc_embedding.weight").is_some()
        {
            Some(PagedMtp::load(
                &ctx,
                engine,
                &config,
                source.as_ref(),
                &options,
            )?)
        } else {
            None
        };

        let (target_gpu_embed, gpu_embed) = load_embed_stores(
            &ctx,
            engine,
            &config,
            source.as_ref(),
            f16,
            mtp.is_some(),
            MAX_FLOAT_GPU_EMBED,
        )?;
        let embed = match target_gpu_embed {
            Some(table) => EmbedStore::Device(table),
            None => EmbedStore::Host(Mutex::new(EmbeddingRows::default())),
        };

        let mut krows_offsets = Vec::new();
        let mut offset = config.hc_streams * hidden;
        if qsa {
            let each = config.indexer.group * config.indexer.head_dim;
            for _ in 0..main_attn_count + usize::from(mtp.is_some()) {
                krows_offsets.push(offset);
                offset += each;
            }
        }

        Ok(Self {
            ctx,
            config,
            source,
            layers,
            mixer_hc,
            head,
            embed,
            gpu_embed,
            mtp,
            gdn_count,
            main_attn_count,
            attn_layer_indices,
            krows_offsets,
            ple_layer_index,
            qsa,
            verify_scratch: Mutex::new(HashMap::new()),
        })
    }

    /// The configuration loaded into this executor.
    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Whether the MTP draft head is loaded.
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Reads logits back to the host and rejects any `NaN` value.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] on device readback failure or when any logit is `NaN`.
    pub fn read_logits(&self, logits: &Tensor) -> Result<Vec<f32>, Qwen4Error> {
        let values = pollster::block_on(logits.data.to_vec(&self.ctx))
            .map_err(|e| Qwen4Error(e.to_string()))?;
        reject_nan_logits(&values)?;
        Ok(values)
    }

    /// Total resident GPU weight bytes across experts, dense mixers, norms,
    /// hyper-connections, head, and optional device embeddings.
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        let mut total = 0u64;
        for layer in &self.layers {
            total += layer.moe.weight_bytes();
            total += layer.attn_hc.weight_bytes();
            total += layer.mlp_hc.weight_bytes();
            if let Some(ple) = &layer.ple {
                total += ple.weight_bytes();
            }
            total += match &layer.mixer {
                PagedMixer::Linear(gdn) => gdn.weight_bytes(),
                PagedMixer::Attention(attn) => attn.weight_bytes(),
            };
        }
        if let Some(mtp) = &self.mtp {
            total += mtp.moe.weight_bytes();
            total += mtp.attn_hc.weight_bytes();
            total += mtp.mlp_hc.weight_bytes();
            total += mtp.mixer_hc.weight_bytes();
            total += mtp.attn.weight_bytes();
            total += mtp.embed_norm.size_in_bytes();
            total += mtp.hidden_norm.size_in_bytes();
            total += mtp.fc_embedding.weight().size_in_bytes();
            total += mtp.fc_hidden.weight().size_in_bytes();
        }
        total += self.mixer_hc.weight_bytes();
        for proj in &self.head {
            total += proj.weight().size_in_bytes();
        }
        if let Some(embed) = &self.gpu_embed {
            total += embed.size_in_bytes();
        }
        total
    }

    fn embed_streams(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let (hidden, streams) = (self.config.hidden, self.config.hc_streams);
        let rows = ids.len();
        match &self.embed {
            EmbedStore::Device(table) => {
                let ids_dev = UnifiedTensor::from_u32(&self.ctx, ids, &[rows]);
                let emb = UnifiedTensor::empty(&self.ctx, &[rows, hidden]);
                engine
                    .embedding_gather_table(&self.ctx, table, &ids_dev, &emb)
                    .map_err(Qwen4Error)?;
                let ones =
                    UnifiedTensor::new(&self.ctx, &vec![1.0; rows * streams], &[rows, streams]);
                let out = UnifiedTensor::empty(&self.ctx, &[rows, rows_width(hidden, streams)]);
                engine.group_scale(&self.ctx, (&emb, &ones), &out, (hidden, streams), 1.0)?;
                Ok(out)
            }
            EmbedStore::Host(cache) => {
                let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
                let mut data = Vec::with_capacity(rows * hidden * streams);
                for &tok in ids {
                    let row = cache.row(self.source.as_ref(), tok)?;
                    for _ in 0..streams {
                        data.extend_from_slice(row);
                    }
                }
                Ok(UnifiedTensor::new(
                    &self.ctx,
                    &data,
                    &[rows, hidden * streams],
                ))
            }
        }
    }

    fn project_head(
        &self,
        engine: &ComputeEngine,
        streams: &UnifiedTensor,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let mixed = self.mixer_hc.mix(&self.ctx, engine, streams)?;
        let rows = mixed.block_input.shape[0];
        let mut parts: Vec<UnifiedTensor> = self
            .head
            .iter()
            .map(|p| p.forward_rows(&self.ctx, engine, &mixed.block_input, rows))
            .collect();
        if parts.len() == 1 {
            return parts
                .pop()
                .ok_or_else(|| Qwen4Error("output head has no chunks".to_string()));
        }
        let width: usize = parts.iter().map(|p| p.shape[1]).sum();
        let out = UnifiedTensor::empty(&self.ctx, &[rows, width]);
        let mut col = 0usize;
        for part in &parts {
            let pw = part.shape[1];
            for r in 0..rows {
                engine.copy_tensor_slice(
                    &self.ctx,
                    part,
                    r * pw * 4,
                    &out,
                    (r * width + col) * 4,
                    pw * 4,
                );
            }
            col += pw;
        }
        Ok(out)
    }

    /// Fills `mtp.layers.0` KV pages (and QSA `aux`/`krows` when enabled) for all spans
    /// in `step` that have at least one MTP row.
    #[expect(
        clippy::too_many_arguments,
        reason = "layer inputs, span places, state buffer, and optional verify scratch"
    )]
    fn fill_mtp(
        &self,
        engine: &ComputeEngine,
        mtp: &PagedMtp,
        ids: &[u32],
        final_streams: &UnifiedTensor,
        step: Step<'_>,
        aux_tensor: &UnifiedTensor,
        spans: &[StateSpan],
        verify_mask: &[bool],
        scratch: Option<&mut VerificationScratch>,
    ) -> Result<(), Qwen4Error> {
        let width = mtp.hidden * mtp.streams;
        let row_elems = aux_tensor.shape[1];
        let mtp_layer_idx = self.main_attn_count;
        let mtp_krows_off = self.krows_offsets.get(mtp_layer_idx).copied().unwrap_or(0);
        let mtp_krows_elems = mtp.attn.indexer.as_ref().map_or(0, PagedIndexer::krows_f32);
        let Some(mtp_step) = step.try_layer(mtp_layer_idx) else {
            // Only 1-token fresh spans exist: zero their reused krows slots.
            if self.qsa && mtp_krows_elems > 0 {
                let zeros = UnifiedTensor::zeros(&self.ctx, &[mtp_krows_elems]);
                let slot = KrowsSlot {
                    tensor: aux_tensor,
                    row_elems,
                    offset: mtp_krows_off,
                    elems: mtp_krows_elems,
                };
                for span in spans {
                    store_krows(&self.ctx, engine, &zeros, slot, span.to);
                }
            }
            return Ok(());
        };

        let mut mtp_tokens = Vec::new();
        let mut active_places = Vec::new();
        let mut active_is_verify = Vec::new();
        let mut cursor = 0usize;
        let mut stream_chunks: Vec<(bool, usize, usize, u32)> = Vec::new();
        for (s, span) in spans.iter().enumerate() {
            let start_pos = step.positions[cursor] as usize;
            let is_verify = verify_mask.get(s).copied().unwrap_or(false);
            if start_pos == 0 {
                if span.rows > 1 {
                    let count = span.rows - 1;
                    stream_chunks.push((false, cursor, count, span.to));
                    mtp_tokens.extend_from_slice(&ids[cursor + 1..cursor + span.rows]);
                    active_places.push((None, span.to));
                    active_is_verify.push((is_verify, span.to));
                } else if self.qsa && mtp_krows_elems > 0 {
                    let zeros = UnifiedTensor::zeros(&self.ctx, &[mtp_krows_elems]);
                    let slot = KrowsSlot {
                        tensor: aux_tensor,
                        row_elems,
                        offset: mtp_krows_off,
                        elems: mtp_krows_elems,
                    };
                    store_krows(&self.ctx, engine, &zeros, slot, span.to);
                }
            } else {
                let from = span.from.ok_or_else(|| {
                    Qwen4Error("non-empty span lacks from_place for MTP state".to_string())
                })?;
                stream_chunks.push((true, cursor, span.rows, from));
                mtp_tokens.extend_from_slice(&ids[cursor..cursor + span.rows]);
                active_places.push((Some(from), span.to));
                active_is_verify.push((is_verify, span.to));
            }
            cursor += span.rows;
        }
        let mtp_rows = mtp_tokens.len();
        if mtp_rows == 0 {
            return Ok(());
        }
        let streams_in = UnifiedTensor::empty(&self.ctx, &[mtp_rows, width]);
        let mut dst_row = 0usize;
        for (has_from, r0, count, from_or_to) in stream_chunks {
            if has_from {
                let src_byte = from_or_to as usize * row_elems * 4;
                engine.copy_tensor_slice(
                    &self.ctx,
                    aux_tensor,
                    src_byte,
                    &streams_in,
                    dst_row * width * 4,
                    width * 4,
                );
                if count > 1 {
                    let bytes = (count - 1) * width * 4;
                    engine.copy_tensor_slice(
                        &self.ctx,
                        final_streams,
                        r0 * width * 4,
                        &streams_in,
                        (dst_row + 1) * width * 4,
                        bytes,
                    );
                }
            } else {
                let bytes = count * width * 4;
                engine.copy_tensor_slice(
                    &self.ctx,
                    final_streams,
                    r0 * width * 4,
                    &streams_in,
                    dst_row * width * 4,
                    bytes,
                );
            }
            dst_row += count;
        }
        let emb = match &self.gpu_embed {
            Some(table) => {
                let ids_dev = UnifiedTensor::from_u32(&self.ctx, &mtp_tokens, &[mtp_rows]);
                let out = UnifiedTensor::empty(&self.ctx, &[mtp_rows, mtp.hidden]);
                engine
                    .embedding_gather_table(&self.ctx, table, &ids_dev, &out)
                    .map_err(Qwen4Error)?;
                out
            }
            None => {
                let mut buf = Vec::with_capacity(mtp_rows * mtp.hidden);
                for &tok in &mtp_tokens {
                    buf.extend_from_slice(&self.source.rows(
                        "model.embed_tokens.weight",
                        tok as usize,
                        1,
                    )?);
                }
                UnifiedTensor::new(&self.ctx, &buf, &[mtp_rows, mtp.hidden])
            }
        };
        let x0 = mtp.fuse_inputs(&self.ctx, engine, &streams_in, &emb, mtp_rows)?;
        let mixed = mtp.attn_hc.mix(&self.ctx, engine, &x0)?;
        mtp.attn
            .prep_and_store(&self.ctx, engine, &mixed.block_input, mtp_step, mtp_rows)?;
        if self.qsa {
            let mut saved = scratch.is_some().then(Vec::new);
            let kctx = KrowsCtx {
                aux_tensor,
                offset: mtp_krows_off,
                places: &active_places,
            };
            mtp.attn.fill_indexer_only(
                (&self.ctx, engine),
                &mixed.block_input,
                mtp_step,
                mtp_rows,
                kctx,
                saved.as_mut(),
            )?;
            if let (Some(sc), Some(keys)) = (scratch, saved) {
                for ((is_verify, _), (to, tensor)) in active_is_verify.into_iter().zip(keys) {
                    if is_verify {
                        if let Some(entry) = sc.sequences.get_mut(&to) {
                            entry.qsa_keys.push(tensor);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn clear_cache_verification_scratch(&self, cache_id: u64) {
        let mut guard = self
            .verify_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.remove(&cache_id);
    }
}

fn rows_width(hidden: usize, streams: usize) -> usize {
    hidden * streams
}

fn validate_draft_depth(depth: usize) -> Result<usize, Qwen4Error> {
    if depth == 0 || depth > MAX_DRAFT_DEPTH {
        return Err(Qwen4Error(format!(
            "draft_depth must be in 1..={MAX_DRAFT_DEPTH}, got {depth}"
        )));
    }
    Ok(depth)
}

fn head_row_bytes(
    source: &dyn Qwen4Source,
    head_name: &str,
    hidden: usize,
    f16: bool,
) -> Result<u64, Qwen4Error> {
    if let Some(q) = source.q8_rows(head_name, 0, 1)? {
        if q.words.is_empty() {
            return Err(Qwen4Error(format!("{head_name}: empty q8 row")));
        }
        return (q.words.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| Qwen4Error(format!("{head_name}: q8 row bytes overflow")));
    }
    if let Some(q) = source.q4_rows(head_name, 0, 1)? {
        if q.words.is_empty() {
            return Err(Qwen4Error(format!("{head_name}: empty q4 row")));
        }
        let group = Q4Group::new(q.group).map_err(|e| Qwen4Error(e.to_string()))?;
        let words = ferrotensor_backend::q4::packed_words(hidden, 1, group);
        return (words as u64)
            .checked_mul(4)
            .ok_or_else(|| Qwen4Error(format!("{head_name}: q4 row bytes overflow")));
    }
    let elem_bytes = if f16 { 2u64 } else { 4u64 };
    (hidden as u64)
        .checked_mul(elem_bytes)
        .ok_or_else(|| Qwen4Error(format!("{head_name}: row bytes overflow")))
}

fn head_chunk_rows(
    head_chunk_bytes: usize,
    binding_limit: u64,
    row_bytes: u64,
) -> Result<usize, Qwen4Error> {
    if row_bytes == 0 {
        return Err(Qwen4Error(
            "output head row size must be nonzero".to_string(),
        ));
    }
    let budget = (head_chunk_bytes as u64).min(binding_limit);
    let rows = usize::try_from(budget / row_bytes).unwrap_or(usize::MAX);
    if rows == 0 {
        return Err(Qwen4Error(format!(
            "output head row ({row_bytes} bytes) exceeds chunk budget ({budget} bytes)"
        )));
    }
    Ok(rows)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmbedChoice {
    Host,
    SharedQ4,
    DraftFloat { f16: bool },
    DraftQ4 { group: usize },
}

fn plan_embed_stores(
    has_raw_q4: bool,
    (vocab, hidden): (usize, usize),
    max_float_elems: usize,
    need_for_mtp: bool,
    f16: bool,
    fp16_ready: bool,
    q4_ready: bool,
) -> (EmbedChoice, EmbedChoice) {
    if has_raw_q4 && q4_ready {
        return (EmbedChoice::SharedQ4, EmbedChoice::SharedQ4);
    }
    if !need_for_mtp {
        return (EmbedChoice::Host, EmbedChoice::Host);
    }
    let fits_float = vocab
        .checked_mul(hidden)
        .is_some_and(|n| n <= max_float_elems);
    if fits_float {
        return (
            EmbedChoice::Host,
            EmbedChoice::DraftFloat {
                f16: f16 && fp16_ready,
            },
        );
    }
    if q4_ready && [64, 32, 16].into_iter().any(|g| hidden.is_multiple_of(g)) {
        let group = [64, 32, 16]
            .into_iter()
            .find(|g| hidden.is_multiple_of(*g))
            .unwrap_or(64);
        return (EmbedChoice::Host, EmbedChoice::DraftQ4 { group });
    }
    (
        EmbedChoice::Host,
        EmbedChoice::DraftFloat { f16: fp16_ready },
    )
}

/// Loads target and draft embedding stores. Target uses a device table only when raw `q4`
/// embeddings are already stored in the source, so enabling MTP never silently quantizes
/// the target model's embeddings.
fn load_embed_stores(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    config: &Qwen4Config,
    source: &dyn Qwen4Source,
    f16: bool,
    need_for_mtp: bool,
    max_float_elems: usize,
) -> Result<(Option<UnifiedTensor>, Option<UnifiedTensor>), Qwen4Error> {
    let (vocab, hidden) = (config.vocab, config.hidden);
    let q4_ready = engine.embedding_gather_ready(ctx, DType::Q4);
    let fp16_ready = engine.embedding_gather_ready(ctx, DType::FP16);
    if let Some(q) = source.q4_rows("model.embed_tokens.weight", 0, vocab)? {
        if q.rows == vocab && q.cols == hidden && q4_ready {
            let group = Q4Group::new(q.group).map_err(|e| Qwen4Error(e.to_string()))?;
            let table = UnifiedTensor::from_q4_words(ctx, &q.words, [hidden, vocab], group)
                .map_err(|e| Qwen4Error(e.to_string()))?;
            return Ok((Some(table.clone()), Some(table)));
        }
    }
    let (_, draft_choice) = plan_embed_stores(
        false,
        (vocab, hidden),
        max_float_elems,
        need_for_mtp,
        f16,
        fp16_ready,
        q4_ready,
    );
    match draft_choice {
        EmbedChoice::Host => Ok((None, None)),
        EmbedChoice::DraftFloat { f16: use_f16 } => {
            let data = source.rows("model.embed_tokens.weight", 0, vocab)?;
            let table = if use_f16 {
                UnifiedTensor::from_f32_as_f16(ctx, &data, &[vocab, hidden])
            } else {
                UnifiedTensor::new(ctx, &data, &[vocab, hidden])
            };
            Ok((None, Some(table)))
        }
        EmbedChoice::DraftQ4 { group } => {
            let data = source.rows("model.embed_tokens.weight", 0, vocab)?;
            let group = Q4Group::new(group).map_err(|e| Qwen4Error(e.to_string()))?;
            let table = UnifiedTensor::from_f32_transposed_as_q4(ctx, &data, vocab, hidden, group)
                .map_err(|e| Qwen4Error(e.to_string()))?;
            Ok((None, Some(table)))
        }
        EmbedChoice::SharedQ4 => Ok((None, None)),
    }
}

fn copy_rows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    src: &UnifiedTensor,
    first_row: usize,
    rows: usize,
    width: usize,
) -> UnifiedTensor {
    let out = UnifiedTensor::empty(ctx, &[rows, width]);
    engine.copy_tensor_slice(ctx, src, first_row * width * 4, &out, 0, rows * width * 4);
    out
}

impl PagedModel for Qwen4PagedModel {
    fn device(&self) -> &Arc<WgpuContext> {
        &self.ctx
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        let mut shapes = Vec::with_capacity(self.main_attn_count + usize::from(self.mtp.is_some()));
        for &l in &self.attn_layer_indices {
            match &self.layers[l].mixer {
                PagedMixer::Attention(attn) => shapes.push(attn.layer_shape(false)),
                PagedMixer::Linear(_) => {
                    return Err(format!("layer {l} expected full attention mixer"))
                }
            }
        }
        if let Some(mtp) = &self.mtp {
            shapes.push(mtp.attn.layer_shape(true));
        }
        Ok(shapes)
    }

    fn state_shapes(&self) -> Vec<StateShape> {
        let mut shapes = Vec::with_capacity(self.gdn_count + 1);
        for layer in &self.layers {
            if let PagedMixer::Linear(gdn) = &layer.mixer {
                shapes.push(gdn.state_shape());
            }
        }
        let ple_elems = self
            .ple_layer_index
            .and_then(|l| self.layers[l].ple.as_ref().map(PagedPle::conv_state_elems))
            .unwrap_or(1);
        let krows_elems = if self.qsa {
            (self.main_attn_count + usize::from(self.mtp.is_some()))
                * self.config.indexer.group
                * self.config.indexer.head_dim
        } else {
            0
        };
        shapes.push(StateShape {
            values: [
                ple_elems,
                self.config.hc_streams * self.config.hidden + krows_elems,
            ],
        });
        shapes
    }

    fn state_pad_token(&self) -> u32 {
        self.config.eos
    }

    fn drafter(&self) -> Option<&dyn Drafter> {
        self.mtp.as_ref().map(|_| self as &dyn Drafter)
    }

    fn clear_verification_scratch(&self) {
        let mut guard = self
            .verify_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.clear();
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        // Replace prior scratch for this cache only so retries start clean without
        // disturbing independent Conversations instances sharing this model.
        self.clear_cache_verification_scratch(step.cache_id());
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= self.config.vocab) {
            return Err(format!(
                "token {bad} is outside vocabulary of {}",
                self.config.vocab
            ));
        }
        let total_rows = ids.len();
        let hidden = self.config.hidden;
        let width = self.config.hc_streams * hidden;
        let aux_step = step.state(self.gdn_count)?;
        let spans = aux_step.rows.spans();
        let verify_mask = step.verify_mask();
        let has_verify = verify_mask.iter().any(|&v| v);

        let mut span_ranges = Vec::with_capacity(spans.len());
        let mut places = Vec::with_capacity(spans.len());
        let mut cursor = 0usize;
        for (s, span) in spans.iter().enumerate() {
            span_ranges.push((
                cursor,
                span.rows,
                verify_mask.get(s).copied().unwrap_or(false),
                span.to,
            ));
            places.push((span.from, span.to));
            cursor += span.rows;
        }
        if cursor != total_rows {
            return Err(format!(
                "state spans cover {cursor} rows, step has {total_rows}"
            ));
        }

        let mut scratch = has_verify.then(|| {
            let mut sequences = HashMap::new();
            for &(_, rows, is_verify, to) in &span_ranges {
                if is_verify {
                    sequences.insert(
                        to,
                        SequenceVerifyScratch {
                            gdn_qkv: Vec::with_capacity(self.gdn_count),
                            gdn_ba: Vec::with_capacity(self.gdn_count),
                            ple_gated_normed: None,
                            final_streams: UnifiedTensor::empty(&self.ctx, &[rows, width]),
                            qsa_keys: Vec::new(),
                        },
                    );
                }
            }
            VerificationScratch {
                gen: step.verify_gen(),
                sequences,
            }
        });

        let mut x = self.embed_streams(engine, ids).map_err(|e| e.0)?;
        let mut gdn_idx = 0usize;
        let mut attn_idx = 0usize;

        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let (next_x, gated_normed) = ple
                    .apply(
                        &self.ctx,
                        engine,
                        &x,
                        ids,
                        aux_step.rows,
                        &aux_step.state[0],
                    )
                    .map_err(|e| e.0)?;
                if let Some(sc) = scratch.as_mut() {
                    for &(r0, rows, is_verify, to) in &span_ranges {
                        if is_verify {
                            if let Some(entry) = sc.sequences.get_mut(&to) {
                                entry.ple_gated_normed = Some(copy_rows(
                                    &self.ctx,
                                    engine,
                                    &gated_normed,
                                    r0,
                                    rows,
                                    width,
                                ));
                            }
                        }
                    }
                }
                x = next_x;
            }
            let mixed = layer.attn_hc.mix(&self.ctx, engine, &x).map_err(|e| e.0)?;
            let block_out = match &layer.mixer {
                PagedMixer::Linear(gdn) => {
                    let gdn_step = step.state(gdn_idx)?;
                    gdn_idx += 1;
                    let qkv_in =
                        gdn.in_qkv
                            .forward_rows(&self.ctx, engine, &mixed.block_input, total_rows);
                    let z =
                        gdn.in_z
                            .forward_rows(&self.ctx, engine, &mixed.block_input, total_rows);
                    let ba =
                        gdn.in_ba
                            .forward_rows(&self.ctx, engine, &mixed.block_input, total_rows);
                    if let Some(sc) = scratch.as_mut() {
                        let channels = gdn.dims.channels();
                        let ba_w = 2 * gdn.dims.value_heads;
                        for &(r0, rows, is_verify, to) in &span_ranges {
                            if is_verify {
                                if let Some(entry) = sc.sequences.get_mut(&to) {
                                    entry.gdn_qkv.push(copy_rows(
                                        &self.ctx, engine, &qkv_in, r0, rows, channels,
                                    ));
                                    entry
                                        .gdn_ba
                                        .push(copy_rows(&self.ctx, engine, &ba, r0, rows, ba_w));
                                }
                            }
                        }
                    }
                    let shape = (gdn.dims, gdn.taps);
                    let conv_out =
                        UnifiedTensor::empty(&self.ctx, &[total_rows, gdn.dims.channels()]);
                    engine.delta_conv(
                        &self.ctx,
                        gdn_step.rows,
                        shape,
                        (&qkv_in, &gdn.conv_weight),
                        &gdn_step.state[0],
                        &conv_out,
                    )?;
                    let core = UnifiedTensor::empty(
                        &self.ctx,
                        &[total_rows, gdn.dims.value_heads * gdn.dims.value_dim],
                    );
                    engine.delta_rule(
                        &self.ctx,
                        gdn_step.rows,
                        shape,
                        (&conv_out, &ba, &gdn.heads),
                        &gdn_step.state[1],
                        &core,
                    )?;
                    let gated = UnifiedTensor::empty(
                        &self.ctx,
                        &[total_rows, gdn.dims.value_heads * gdn.dims.value_dim],
                    );
                    engine.delta_norm_with(
                        &self.ctx,
                        gdn_step.rows,
                        shape,
                        (&core, &z),
                        (&gdn.norm, gdn.eps, GateAct::Sigmoid),
                        &gated,
                    )?;
                    gdn.out_proj
                        .forward_rows(&self.ctx, engine, &gated, total_rows)
                }
                PagedMixer::Attention(attn) => {
                    let layer_step = step.layer(attn_idx);
                    let krows_off = self.krows_offsets.get(attn_idx).copied().unwrap_or(0);
                    attn_idx += 1;
                    let mut saved_keys = (self.qsa && scratch.is_some()).then(Vec::new);
                    let kctx = self.qsa.then_some(KrowsCtx {
                        aux_tensor: &aux_step.state[1],
                        offset: krows_off,
                        places: places.as_slice(),
                    });
                    let out = attn
                        .forward(
                            (&self.ctx, engine),
                            &mixed.block_input,
                            layer_step,
                            total_rows,
                            kctx,
                            saved_keys.as_mut(),
                        )
                        .map_err(|e| e.0)?;
                    if let (Some(sc), Some(keys)) = (scratch.as_mut(), saved_keys) {
                        for (&(_, _, is_verify, _), (to, tensor)) in span_ranges.iter().zip(keys) {
                            if is_verify {
                                if let Some(entry) = sc.sequences.get_mut(&to) {
                                    entry.qsa_keys.push(tensor);
                                }
                            }
                        }
                    }
                    out
                }
            };
            x = layer
                .attn_hc
                .combine(&self.ctx, engine, &x, &block_out, &mixed)
                .map_err(|e| e.0)?;
            let mixed = layer.mlp_hc.mix(&self.ctx, engine, &x).map_err(|e| e.0)?;
            let moe_out = layer
                .moe
                .forward(&self.ctx, engine, &mixed.block_input, total_rows, hidden)
                .map_err(|e| e.0)?;
            x = layer
                .mlp_hc
                .combine(&self.ctx, engine, &x, &moe_out, &mixed)
                .map_err(|e| e.0)?;
            if l == 0 {
                self.ctx.flush();
            }
        }

        // Persist each sequence's final pre-mixer streams into aux_state[1] at offset 0.
        let aux_tensor = &aux_step.state[1];
        let row_elems = aux_tensor.shape[1];
        for &(r0, rows, is_verify, to) in &span_ranges {
            let last_row = r0 + rows - 1;
            engine.copy_tensor_slice(
                &self.ctx,
                &x,
                last_row * width * 4,
                aux_tensor,
                to as usize * row_elems * 4,
                width * 4,
            );
            if is_verify {
                if let Some(sc) = scratch.as_mut() {
                    if let Some(entry) = sc.sequences.get_mut(&to) {
                        engine.copy_tensor_slice(
                            &self.ctx,
                            &x,
                            r0 * width * 4,
                            &entry.final_streams,
                            0,
                            rows * width * 4,
                        );
                    }
                }
            }
        }

        if let Some(mtp) = &self.mtp {
            self.fill_mtp(
                engine,
                mtp,
                ids,
                &x,
                step,
                aux_tensor,
                spans,
                verify_mask,
                scratch.as_mut(),
            )
            .map_err(|e| e.0)?;
        }

        if let Some(sc) = scratch {
            let mut guard = self
                .verify_scratch
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.insert(step.cache_id(), sc);
        }

        if outputs.is_empty() {
            return Ok(Tensor::frozen(self.ctx.clone(), x));
        }
        let picked = if outputs.len() == total_rows
            && outputs.iter().enumerate().all(|(i, &o)| o as usize == i)
        {
            x
        } else {
            let gathered = UnifiedTensor::empty(&self.ctx, &[outputs.len(), width]);
            for (dst_r, &src_r) in outputs.iter().enumerate() {
                engine.copy_tensor_slice(
                    &self.ctx,
                    &x,
                    src_r as usize * width * 4,
                    &gathered,
                    dst_r * width * 4,
                    width * 4,
                );
            }
            gathered
        };
        let logits = self.project_head(engine, &picked).map_err(|e| e.0)?;
        Ok(Tensor::frozen(self.ctx.clone(), logits))
    }

    fn commit_partial_states(
        &self,
        engine: &ComputeEngine,
        commit: PartialStateCommit<'_>,
    ) -> Result<(), String> {
        if commit.accepted == 0 {
            return Ok(());
        }
        let guard = self
            .verify_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let sc = guard.get(&commit.cache_id).ok_or_else(|| {
            format!(
                "missing verification scratch for cache {} place {}",
                commit.cache_id, commit.to_place
            )
        })?;
        if sc.gen != commit.verify_gen {
            return Err(format!(
                "stale verification scratch generation for cache {}: expected {}, found {}",
                commit.cache_id, commit.verify_gen, sc.gen
            ));
        }
        let saved = sc.sequences.get(&commit.to_place).ok_or_else(|| {
            format!(
                "missing verification scratch for cache {} state place {}",
                commit.cache_id, commit.to_place
            )
        })?;
        let accepted = commit.accepted;
        let sub_rows = StateRows::new(
            &self.ctx,
            &[StateSpan {
                rows: accepted,
                from: commit.from_place,
                to: commit.to_place,
                prev_tokens: commit.prev_tokens,
            }],
        )?;

        let mut gdn_idx = 0usize;
        for layer in &self.layers {
            if let PagedMixer::Linear(gdn) = &layer.mixer {
                let qkv_sub = copy_rows(
                    &self.ctx,
                    engine,
                    &saved.gdn_qkv[gdn_idx],
                    0,
                    accepted,
                    gdn.dims.channels(),
                );
                let ba_sub = copy_rows(
                    &self.ctx,
                    engine,
                    &saved.gdn_ba[gdn_idx],
                    0,
                    accepted,
                    2 * gdn.dims.value_heads,
                );
                let shape = (gdn.dims, gdn.taps);
                let conv_out = UnifiedTensor::empty(&self.ctx, &[accepted, gdn.dims.channels()]);
                engine.delta_conv(
                    &self.ctx,
                    &sub_rows,
                    shape,
                    (&qkv_sub, &gdn.conv_weight),
                    &commit.states[gdn_idx][0],
                    &conv_out,
                )?;
                let core = UnifiedTensor::empty(
                    &self.ctx,
                    &[accepted, gdn.dims.value_heads * gdn.dims.value_dim],
                );
                engine.delta_rule(
                    &self.ctx,
                    &sub_rows,
                    shape,
                    (&conv_out, &ba_sub, &gdn.heads),
                    &commit.states[gdn_idx][1],
                    &core,
                )?;
                gdn_idx += 1;
            }
        }

        let width = self.config.hc_streams * self.config.hidden;
        if let (Some(ple_idx), Some(gn_full)) = (self.ple_layer_index, &saved.ple_gated_normed) {
            if let Some(ple) = &self.layers[ple_idx].ple {
                let gn_sub = copy_rows(&self.ctx, engine, gn_full, 0, accepted, width);
                let conv_out = UnifiedTensor::empty(&self.ctx, &[accepted, width]);
                engine.ple_conv_rows(
                    &self.ctx,
                    &sub_rows,
                    (ple.config.conv_taps, ple.config.ngram_size, width),
                    (&gn_sub, &ple.conv_weight),
                    &commit.states[self.gdn_count][0],
                    &conv_out,
                )?;
            }
        }

        let aux_tensor = &commit.states[self.gdn_count][1];
        let row_elems = aux_tensor.shape[1];
        engine.copy_tensor_slice(
            &self.ctx,
            &saved.final_streams,
            (accepted - 1) * width * 4,
            aux_tensor,
            commit.to_place as usize * row_elems * 4,
            width * 4,
        );

        if self.qsa {
            for (a, &l) in self.attn_layer_indices.iter().enumerate() {
                if let PagedMixer::Attention(attn) = &self.layers[l].mixer {
                    if let (Some(ix), Some((Some(aux), pages)), Some(keys)) = (
                        &attn.indexer,
                        commit.layer_aux.get(a),
                        saved.qsa_keys.get(a),
                    ) {
                        replay_qsa_keys(
                            &self.ctx,
                            engine,
                            ix,
                            keys,
                            aux,
                            pages,
                            aux_tensor,
                            self.krows_offsets[a],
                            commit.from_place,
                            commit.to_place,
                            commit.start_pos,
                            accepted,
                        )?;
                    }
                }
            }
            if let Some(mtp) = &self.mtp {
                let a = self.main_attn_count;
                let mtp_accepted = if commit.start_pos == 0 {
                    accepted - 1
                } else {
                    accepted
                };
                if let (Some(ix), Some((Some(aux), pages)), Some(keys)) = (
                    &mtp.attn.indexer,
                    commit.layer_aux.get(a),
                    saved.qsa_keys.get(a),
                ) {
                    replay_qsa_keys(
                        &self.ctx,
                        engine,
                        ix,
                        keys,
                        aux,
                        pages,
                        aux_tensor,
                        self.krows_offsets[a],
                        commit.from_place,
                        commit.to_place,
                        commit.start_pos.saturating_sub(1),
                        mtp_accepted,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "replays open-group krows and completed QSA group keys from saved raw keys"
)]
fn replay_qsa_keys(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    ix: &PagedIndexer,
    saved_keys: &UnifiedTensor,
    aux: &UnifiedTensor,
    pages_host: &[u32],
    aux_tensor: &UnifiedTensor,
    krows_off: usize,
    from: Option<u32>,
    to: u32,
    start_pos: usize,
    count: usize,
) -> Result<(), String> {
    let slot = KrowsSlot {
        tensor: aux_tensor,
        row_elems: aux_tensor.shape[1],
        offset: krows_off,
        elems: ix.krows_f32(),
    };
    let krows = load_krows(ctx, engine, slot, from);
    if count > 0 {
        let ix_dim = ix.shape.head_dim;
        let qk_width = (ix.shape.heads + 1) * ix_dim;
        let pages_dev = UnifiedTensor::from_u32(ctx, pages_host, &[pages_host.len().max(1)]);
        let mut qk_host = vec![0.0f32; qk_width];
        for r in 0..count {
            qk_host.fill(0.0);
            let qk_row = UnifiedTensor::new(ctx, &qk_host, &[qk_width]);
            engine.copy_tensor_slice(
                ctx,
                saved_keys,
                r * ix_dim * 4,
                &qk_row,
                ix.shape.heads * ix_dim * 4,
                ix_dim * 4,
            );
            let _selected = ix
                .run_one(
                    (ctx, engine),
                    &qk_row,
                    &krows,
                    aux,
                    (&pages_dev, pages_host),
                    start_pos + r,
                )
                .map_err(|e| e.0)?;
        }
    }
    store_krows(ctx, engine, &krows, slot, to);
    Ok(())
}

impl Drafter for Qwen4PagedModel {
    fn block(&self) -> usize {
        self.mtp
            .as_ref()
            .map_or(0, |mtp| mtp.depth.checked_add(1).unwrap_or(0))
    }

    fn layers(&self) -> std::ops::Range<usize> {
        self.main_attn_count..self.main_attn_count + usize::from(self.mtp.is_some())
    }

    fn supports_states(&self) -> bool {
        true
    }

    fn autoregressive(&self) -> bool {
        true
    }

    fn draft_step(
        &self,
        engine: &ComputeEngine,
        last: &[u32],
        step: Step<'_>,
    ) -> Result<Vec<UnifiedTensor>, String> {
        let Some(mtp) = &self.mtp else {
            return Ok(Vec::new());
        };
        let depths = step.draft_depths();
        let batch = last.len();
        if batch == 0 || depths == 0 {
            return Ok(Vec::new());
        }
        let aux_step = step.state(self.gdn_count)?;
        let spans = aux_step.rows.spans();
        if spans.len() != batch || spans.iter().any(|s| s.from.is_none()) {
            return Ok(Vec::new());
        }
        let gpu_embed = self
            .gpu_embed
            .as_ref()
            .ok_or_else(|| "MTP drafter requires a device-resident embedding table".to_string())?;
        let width = mtp.hidden * mtp.streams;
        let aux_tensor = &aux_step.state[1];
        let row_elems = aux_tensor.shape[1];
        let mut cur_streams = UnifiedTensor::empty(&self.ctx, &[batch, width]);
        for (i, span) in spans.iter().enumerate() {
            let from = span
                .from
                .ok_or_else(|| "draft sequence lacks initial state".to_string())?;
            engine.copy_tensor_slice(
                &self.ctx,
                aux_tensor,
                from as usize * row_elems * 4,
                &cur_streams,
                i * width * 4,
                width * 4,
            );
        }

        // Scratch krows per sequence so draft passes never mutate `from_place`.
        let mtp_layer_idx = self.main_attn_count;
        let mtp_krows_off = self.krows_offsets.get(mtp_layer_idx).copied().unwrap_or(0);
        let scratch_krows: Vec<UnifiedTensor> = match &mtp.attn.indexer {
            Some(ix) => {
                let slot = KrowsSlot {
                    tensor: aux_tensor,
                    row_elems,
                    offset: mtp_krows_off,
                    elems: ix.krows_f32(),
                };
                spans
                    .iter()
                    .map(|span| load_krows(&self.ctx, engine, slot, span.from))
                    .collect()
            }
            None => Vec::new(),
        };

        let mut ids_dev = UnifiedTensor::from_u32(&self.ctx, last, &[batch]);
        let mut tops = Vec::with_capacity(depths);
        let asks = vec![
            TopAsk {
                values: 1,
                temperature: 1.0,
            };
            batch
        ];
        for d in 0..depths {
            let layer_step = step.draft_layer(mtp_layer_idx, d)?;
            let emb = UnifiedTensor::empty(&self.ctx, &[batch, mtp.hidden]);
            engine.embedding_gather_table(&self.ctx, gpu_embed, &ids_dev, &emb)?;
            let x0 = mtp
                .fuse_inputs(&self.ctx, engine, &cur_streams, &emb, batch)
                .map_err(|e| e.0)?;
            let mixed = mtp.attn_hc.mix(&self.ctx, engine, &x0).map_err(|e| e.0)?;
            let (q_rot, gate_raw) = mtp
                .attn
                .prep_and_store(&self.ctx, engine, &mixed.block_input, layer_step, batch)
                .map_err(|e| e.0)?;
            let attn_w = mtp.attn.heads * mtp.attn.head_dim;
            let attn_out = UnifiedTensor::empty(&self.ctx, &[batch, attn_w]);
            let any_select = match (&mtp.attn.indexer, layer_step.aux) {
                (Some(ix), Some(_)) => layer_step
                    .rows
                    .spans()
                    .iter()
                    .any(|s| s.rows > 0 && ix.selects(s.position + s.rows - 1)),
                _ => false,
            };
            if let (Some(ix), Some(aux)) = (&mtp.attn.indexer, layer_step.aux) {
                let qk = ix
                    .proj
                    .forward_rows(&self.ctx, engine, &mixed.block_input, batch);
                let qk_width = (ix.shape.heads + 1) * ix.shape.head_dim;
                if !any_select {
                    for (i, span) in layer_step.rows.spans().iter().enumerate() {
                        let qk_row = UnifiedTensor::empty(&self.ctx, &[qk_width]);
                        engine.copy_from_flat(&self.ctx, &qk, i * qk_width, &qk_row);
                        let pages_dev = UnifiedTensor::from_u32(
                            &self.ctx,
                            &span.pages,
                            &[span.pages.len().max(1)],
                        );
                        let _selected = ix
                            .run_one(
                                (&self.ctx, engine),
                                &qk_row,
                                &scratch_krows[i],
                                aux,
                                (&pages_dev, &span.pages),
                                span.position,
                            )
                            .map_err(|e| e.0)?;
                    }
                    engine.paged_attention(
                        &self.ctx,
                        layer_step.rows,
                        &q_rot,
                        (
                            &layer_step.cache.key,
                            &layer_step.cache.value,
                            mtp.attn.kv_heads,
                        ),
                        &attn_out,
                    )?;
                } else {
                    for (i, span) in layer_step.rows.spans().iter().enumerate() {
                        let qk_row = UnifiedTensor::empty(&self.ctx, &[qk_width]);
                        engine.copy_from_flat(&self.ctx, &qk, i * qk_width, &qk_row);
                        let pages_dev = UnifiedTensor::from_u32(
                            &self.ctx,
                            &span.pages,
                            &[span.pages.len().max(1)],
                        );
                        let selected = ix
                            .run_one(
                                (&self.ctx, engine),
                                &qk_row,
                                &scratch_krows[i],
                                aux,
                                (&pages_dev, &span.pages),
                                span.position,
                            )
                            .map_err(|e| e.0)?;
                        let q_row = UnifiedTensor::empty(&self.ctx, &[1, attn_w]);
                        engine.copy_from_flat(&self.ctx, &q_rot, i * attn_w, &q_row);
                        let out_row = UnifiedTensor::empty(&self.ctx, &[1, attn_w]);
                        match selected {
                            Some((count, sel)) => {
                                engine.paged_attention_selected(
                                    &self.ctx,
                                    (mtp.attn.heads, mtp.attn.kv_heads, mtp.attn.head_dim),
                                    (&q_row, &out_row),
                                    (&layer_step.cache.key, &layer_step.cache.value),
                                    (&sel, count),
                                    (&pages_dev, span.pages.len()),
                                )?;
                            }
                            None => {
                                let one = PagedRows::new(
                                    &self.ctx,
                                    &[PagedSpan {
                                        position: span.position,
                                        rows: 1,
                                        first_page: span.first_page,
                                        pages: &span.pages,
                                        block: false,
                                    }],
                                    None,
                                    (mtp.attn.heads, mtp.attn.head_dim),
                                )?;
                                engine.paged_attention(
                                    &self.ctx,
                                    &one,
                                    &q_row,
                                    (
                                        &layer_step.cache.key,
                                        &layer_step.cache.value,
                                        mtp.attn.kv_heads,
                                    ),
                                    &out_row,
                                )?;
                            }
                        }
                        engine.copy_into_flat(&self.ctx, &out_row, &attn_out, i * attn_w);
                    }
                }
            } else {
                engine.paged_attention(
                    &self.ctx,
                    layer_step.rows,
                    &q_rot,
                    (
                        &layer_step.cache.key,
                        &layer_step.cache.value,
                        mtp.attn.kv_heads,
                    ),
                    &attn_out,
                )?;
            }
            let gate_sig = UnifiedTensor::empty(&self.ctx, &[batch, attn_w]);
            engine.sigmoid(&self.ctx, &gate_raw, &gate_sig);
            let gated = UnifiedTensor::empty(&self.ctx, &[batch, attn_w]);
            engine.mul(&self.ctx, &attn_out, &gate_sig, &gated);
            let block_out = mtp.attn.o.forward_rows(&self.ctx, engine, &gated, batch);
            let x1 = mtp
                .attn_hc
                .combine(&self.ctx, engine, &x0, &block_out, &mixed)
                .map_err(|e| e.0)?;
            let mixed = mtp.mlp_hc.mix(&self.ctx, engine, &x1).map_err(|e| e.0)?;
            let moe_out = mtp
                .moe
                .forward(&self.ctx, engine, &mixed.block_input, batch, mtp.hidden)
                .map_err(|e| e.0)?;
            let next_streams = mtp
                .mlp_hc
                .combine(&self.ctx, engine, &x1, &moe_out, &mixed)
                .map_err(|e| e.0)?;

            let draft_mixed = mtp
                .mixer_hc
                .mix(&self.ctx, engine, &next_streams)
                .map_err(|e| e.0)?;
            let mut parts: Vec<UnifiedTensor> = self
                .head
                .iter()
                .map(|p| p.forward_rows(&self.ctx, engine, &draft_mixed.block_input, batch))
                .collect();
            let logits = if parts.len() == 1 {
                parts
                    .pop()
                    .ok_or_else(|| "output head has no chunks".to_string())?
            } else {
                let vocab: usize = parts.iter().map(|p| p.shape[1]).sum();
                let out = UnifiedTensor::empty(&self.ctx, &[batch, vocab]);
                let mut col = 0usize;
                for part in &parts {
                    let pw = part.shape[1];
                    for r in 0..batch {
                        engine.copy_tensor_slice(
                            &self.ctx,
                            part,
                            r * pw * 4,
                            &out,
                            (r * vocab + col) * 4,
                            pw * 4,
                        );
                    }
                    col += pw;
                }
                out
            };
            let top = engine.top_logits(&self.ctx, &logits, &asks, None)?;
            if d + 1 < depths {
                let next_ids = UnifiedTensor::from_u32(&self.ctx, &vec![0u32; batch], &[batch]);
                engine.top_logits_pick(&self.ctx, &top, batch, &next_ids)?;
                ids_dev = next_ids;
                cur_streams = next_streams;
            }
            tops.push(top);
        }
        Ok(tops)
    }

    fn choose(&self, last: &[u32], read: &[Vec<f32>]) -> Vec<Vec<Proposal>> {
        let batch = last.len();
        let mut out = vec![Vec::with_capacity(read.len()); batch];
        let parsed: Vec<Vec<Option<(u32, f32, f32)>>> =
            read.iter().map(|words| TopRow::parse_best(words)).collect();
        for (i, proposals) in out.iter_mut().enumerate() {
            for depth_rows in &parsed {
                let Some(Some((id, _, total))) = depth_rows.get(i).copied() else {
                    break;
                };
                let sure = if total > 0.0 && total.is_finite() {
                    (1.0 / total).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                proposals.push(Proposal { id, sure });
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{paired, transpose_conv};

    #[test]
    fn paired_places_rotated_halves_half_a_head_apart() {
        let order = paired(12, 4);
        assert_eq!(order, [0, 1, 4, 5, 6, 7, 2, 3, 8, 9, 10, 11]);
        assert_eq!((order[6], order[7]), (order[0] + 2, order[1] + 2));
        let full = paired(256, 64);
        assert_eq!(full.len(), 256);
        for i in 0..32 {
            assert_eq!(full[i + 128], full[i] + 32);
        }
        let mut sorted = full.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..256).collect::<Vec<_>>());
    }

    #[test]
    fn transpose_conv_reorders_channels_and_taps() {
        // [channels=2, taps=3]: [[1,2,3],[4,5,6]] -> [taps=3, channels=2]: [[1,4],[2,5],[3,6]]
        let got = transpose_conv(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
        assert_eq!(got, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert!(transpose_conv(&[1.0, 2.0], 2, 3).is_err());
    }

    #[test]
    fn embed_store_plan_keeps_target_on_host_when_mtp_quantizes_draft() {
        use super::{plan_embed_stores, EmbedChoice};
        assert_eq!(
            plan_embed_stores(false, (131_072, 2048), 16 << 20, true, false, true, true),
            (EmbedChoice::Host, EmbedChoice::DraftQ4 { group: 64 })
        );
        assert_eq!(
            plan_embed_stores(false, (1024, 64), 16 << 20, true, false, true, true),
            (EmbedChoice::Host, EmbedChoice::DraftFloat { f16: false })
        );
        assert_eq!(
            plan_embed_stores(false, (131_072, 2048), 16 << 20, false, false, true, true),
            (EmbedChoice::Host, EmbedChoice::Host)
        );
        assert_eq!(
            plan_embed_stores(true, (131_072, 2048), 16 << 20, true, true, true, true),
            (EmbedChoice::SharedQ4, EmbedChoice::SharedQ4)
        );
    }

    #[test]
    fn head_chunk_rows_uses_actual_row_bytes_and_binding_limit() {
        use super::head_chunk_rows;
        let mib = 1usize << 20;
        // FP16 vs FP32 for hidden=2048 under a 128 MiB budget.
        assert_eq!(
            head_chunk_rows(128 * mib, 128 * mib as u64, 2 * 2048).unwrap(),
            32_768
        );
        assert_eq!(
            head_chunk_rows(128 * mib, 128 * mib as u64, 4 * 2048).unwrap(),
            16_384
        );
        // Device binding limit overrides larger requested chunk budget.
        assert_eq!(
            head_chunk_rows(256 * mib, 128 * mib as u64, 4 * 2048).unwrap(),
            16_384
        );
        // Q4 packed row with group=64: 2048/8 + 2048/64 = 256 + 32 = 288 u32 = 1152 bytes.
        assert_eq!(
            head_chunk_rows(128 * mib, 128 * mib as u64, 1152).unwrap(),
            (128 * mib) / 1152
        );
        // Reject zero rows and zero row bytes.
        assert!(head_chunk_rows(1024, 1024, 4096).is_err());
        assert!(head_chunk_rows(1024, 1024, 0).is_err());
    }

    #[test]
    fn draft_depth_validation_rejects_zero_and_huge_values() {
        use super::{validate_draft_depth, MAX_DRAFT_DEPTH};
        assert!(validate_draft_depth(0).is_err());
        assert!(validate_draft_depth(usize::MAX).is_err());
        assert!(validate_draft_depth(MAX_DRAFT_DEPTH + 1).is_err());
        assert_eq!(validate_draft_depth(4).unwrap(), 4);
        assert_eq!(
            validate_draft_depth(MAX_DRAFT_DEPTH).unwrap(),
            MAX_DRAFT_DEPTH
        );
    }
}
