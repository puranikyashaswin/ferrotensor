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
use super::model::{
    load_expert, load_hc, load_indexer_weights, reject_nan_logits, score_chunked_logits_nll,
    MtpBase, MtpExpertEntry, Qwen4Model,
};
use super::ngram::ple_gate_norm;
use super::source::{Qwen4Source, SourceRows};
use super::{expect_len, vector, HyperConnection, NgramConfig, NgramHasher, Proj, Qwen4Error};
use crate::model_builder::qwen35::paired;
use crate::paged::{
    Conversations, Drafter, LayerShape, LayerStep, PagedModel, Part, PartialStateCommit, Proposal,
    StateShape, Step, Wanted,
};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{
    q8, qwen4_index_rope, ComputeEngine, DType, DeltaDims, ExpertEncoding, ExpertSlots, GateAct,
    MoeBlock, PagedRowSpan, PagedRows, PagedSpan, Qwen4IndexArgs, Qwen4IndexShape, Qwen4PageTable,
    RopeFreqs, StateRows, StateSpan, TopAsk, TopRow, UnifiedTensor, WgpuContext, PAGE,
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

/// Loads rows `row_indices` of matrix `name` (`[total_rows, cols]`). When `source`
/// stores `name` at 8 bits (sidecar) or 4 bits (`cols` divisible by group size), rows
/// are sliced and permuted directly on raw code and scale words without dequantizing.
fn load_permuted_proj(
    ctx: &WgpuContext,
    source: &dyn Qwen4Source,
    name: &str,
    (total_rows, cols): (usize, usize),
    row_indices: &[usize],
    f16: bool,
) -> Result<Proj, Qwen4Error> {
    if let Some(&r) = row_indices.iter().find(|&&r| r >= total_rows) {
        return Err(Qwen4Error(format!("{name}: row {r} out of bounds")));
    }
    if let Some(q) = source.q8_rows(name, 0, total_rows)? {
        if q.rows != total_rows || q.cols != cols {
            return Err(Qwen4Error(format!(
                "{name}: expected {total_rows} x {cols}, sidecar holds {} x {}",
                q.rows, q.cols
            )));
        }
        let want = q8::packed_words(cols, total_rows);
        if q.words.len() != want {
            return Err(Qwen4Error(format!(
                "{name}: unexpected q8 word count {} (expected {want})",
                q.words.len()
            )));
        }
        let kp = q8::padded_k(cols);
        let (code_w, blocks) = (kp / 4, kp / q8::BLOCK);
        let (codes, scale_words) = q.words.split_at(q8::code_words(cols, total_rows));
        let mut words = Vec::with_capacity(q8::packed_words(cols, row_indices.len()));
        for &r in row_indices {
            words.extend_from_slice(&codes[r * code_w..(r + 1) * code_w]);
        }
        let scales: Vec<u32> = row_indices
            .iter()
            .flat_map(|&r| {
                (0..blocks).map(move |b| {
                    let idx = r * blocks + b;
                    (scale_words[idx / 2] >> ((idx & 1) * 16)) & 0xffff
                })
            })
            .collect();
        for pair in scales.chunks(2) {
            words.push(pair[0] | (pair.get(1).copied().unwrap_or(0) << 16));
        }
        words.resize(q8::packed_words(cols, row_indices.len()), 0);
        let weight = UnifiedTensor::from_q8_words(ctx, &words, [cols, row_indices.len()])
            .map_err(|e| Qwen4Error(format!("{name}: {e}")))?;
        return Ok(Proj {
            weight,
            out_dim: row_indices.len(),
            in_dim: cols,
        });
    }
    if let Some(q) = source.q4_rows(name, 0, total_rows)? {
        if q.rows != total_rows || q.cols != cols {
            return Err(Qwen4Error(format!(
                "{name}: expected {total_rows} x {cols}, pack holds {} x {}",
                q.rows, q.cols
            )));
        }
        if cols.is_multiple_of(q.group) && cols.is_multiple_of(8) {
            let (code_w, scale_w) = (cols / 8, cols / q.group);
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
                words.extend_from_slice(&codes[r * code_w..(r + 1) * code_w]);
            }
            for &r in row_indices {
                words.extend_from_slice(&scales[r * scale_w..(r + 1) * scale_w]);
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
    if let Some(shape) = source.shape(name) {
        if shape != [total_rows, cols] {
            return Err(Qwen4Error(format!(
                "{name}: expected shape [{total_rows}, {cols}], got {shape:?}"
            )));
        }
    }
    let data = source.rows(name, 0, total_rows)?;
    let expected = total_rows
        .checked_mul(cols)
        .ok_or_else(|| Qwen4Error(format!("{name}: shape {total_rows} x {cols} overflows")))?;
    if data.len() != expected {
        return Err(Qwen4Error(format!(
            "{name}: expected {total_rows} x {cols} ({expected} values), got {}",
            data.len()
        )));
    }
    let mut picked = Vec::with_capacity(row_indices.len() * cols);
    for &r in row_indices {
        picked.extend_from_slice(&data[r * cols..(r + 1) * cols]);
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

    fn run_rule(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        state_rows: &StateRows,
        state: &[UnifiedTensor; 2],
        (qkv_in, ba): (&UnifiedTensor, &UnifiedTensor),
    ) -> Result<UnifiedTensor, String> {
        let rows = state_rows.len();
        let shape = (self.dims, self.taps);
        let conv_out = UnifiedTensor::empty(ctx, &[rows, self.dims.channels()]);
        engine.delta_conv(
            ctx,
            state_rows,
            shape,
            (qkv_in, &self.conv_weight),
            &state[0],
            &conv_out,
        )?;
        let core = UnifiedTensor::empty(ctx, &[rows, self.dims.value_heads * self.dims.value_dim]);
        engine.delta_rule(
            ctx,
            state_rows,
            shape,
            (&conv_out, ba, &self.heads),
            &state[1],
            &core,
        )?;
        Ok(core)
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
        if !PAGE.is_multiple_of(config.indexer.group) {
            return Err(Qwen4Error(format!(
                "indexer group {} does not divide page size {PAGE}",
                config.indexer.group
            )));
        }
        let (proj, q_norm, k_norm, shape) = load_indexer_weights(ctx, source, config, prefix, f16)?;
        Ok(Self {
            proj,
            q_norm,
            k_norm,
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
        pages: &Qwen4PageTable,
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
            .qwen4_index(
                ctx,
                self.shape,
                &Qwen4IndexArgs {
                    qk: qk_row,
                    q_norm: &self.q_norm,
                    k_norm: &self.k_norm,
                    rope: &rope,
                    q: &q,
                    krows,
                    keys: aux,
                    pages: Some(pages),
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
            aux_group_tokens: self.indexer.as_ref().map_or(0, |ix| ix.shape.group),
        }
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

    /// Runs the QSA indexer over all spans of `layer_step`, invoking `on_row` for each
    /// row's selection result.
    #[expect(
        clippy::too_many_arguments,
        reason = "indexer step inputs, krows source, optional key capture, and row callback"
    )]
    fn run_indexer_spans(
        &self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        block_input: &UnifiedTensor,
        layer_step: LayerStep<'_>,
        rows: usize,
        krows_mode: KrowsMode<'_>,
        mut save_qsa_keys: Option<&mut Vec<(u32, UnifiedTensor)>>,
        mut on_row: impl FnMut(
            usize,
            usize,
            &PagedRowSpan,
            &UnifiedTensor,
            Option<(usize, UnifiedTensor)>,
        ) -> Result<(), Qwen4Error>,
    ) -> Result<(), Qwen4Error> {
        let (Some(ix), Some(aux)) = (&self.indexer, layer_step.aux) else {
            return Ok(());
        };
        let qk = ix.proj.forward_rows(ctx, engine, block_input, rows);
        let qk_width = (ix.shape.heads + 1) * ix.shape.head_dim;
        let ix_dim = ix.shape.head_dim;
        let mut row_cursor = 0usize;
        for (s, span) in layer_step.rows.spans().iter().enumerate() {
            let page_table = Qwen4PageTable::new(ctx, &span.pages);
            let state_slot = match krows_mode {
                KrowsMode::State(kctx) => {
                    let (from, to) = kctx.places[s];
                    let slot = KrowsSlot {
                        tensor: kctx.aux_tensor,
                        row_elems: kctx.aux_tensor.shape[1],
                        offset: kctx.offset,
                        elems: ix.krows_f32(),
                    };
                    if let Some(save) = save_qsa_keys.as_deref_mut() {
                        save.push((
                            to,
                            extract_key_rows(
                                ctx, engine, &qk, row_cursor, span.rows, qk_width, ix_dim,
                            ),
                        ));
                    }
                    Some((slot, to, load_krows(ctx, engine, slot, from)))
                }
                KrowsMode::Scratch(_) => None,
            };
            let krows = match (&state_slot, krows_mode) {
                (Some((_, _, k)), _) => k,
                (None, KrowsMode::Scratch(bufs)) => &bufs[s],
                (None, KrowsMode::State(_)) => unreachable!(),
            };
            for r in 0..span.rows {
                let row_idx = row_cursor + r;
                let pos = span.position + r;
                let qk_row = UnifiedTensor::empty(ctx, &[qk_width]);
                engine.copy_from_flat(ctx, &qk, row_idx * qk_width, &qk_row);
                let selected = ix.run_one((ctx, engine), &qk_row, krows, aux, &page_table, pos)?;
                on_row(row_idx, pos, span, page_table.device(), selected)?;
            }
            if let Some((slot, to, ref k)) = state_slot {
                store_krows(ctx, engine, k, slot, to);
            }
            row_cursor += span.rows;
        }
        Ok(())
    }

    /// Runs paged attention (dense up to `dense_tokens`, QSA selected past it), gates
    /// with `sigmoid(gate_raw)`, and applies `o_proj`.
    fn forward(
        &self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        block_input: &UnifiedTensor,
        layer_step: LayerStep<'_>,
        rows: usize,
        krows_mode: Option<KrowsMode<'_>>,
        save_qsa_keys: Option<&mut Vec<(u32, UnifiedTensor)>>,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let (q_rot, gate_raw) = self.prep_and_store(ctx, engine, block_input, layer_step, rows)?;
        let width = self.heads * self.head_dim;
        let attn_out = UnifiedTensor::empty(ctx, &[rows, width]);
        let kv = (
            &layer_step.cache.key,
            &layer_step.cache.value,
            self.kv_heads,
        );
        let any_select = match (&self.indexer, layer_step.aux, krows_mode) {
            (Some(ix), Some(_), Some(_)) => layer_step
                .rows
                .spans()
                .iter()
                .any(|s| s.rows > 0 && ix.selects(s.position + s.rows - 1)),
            _ => false,
        };
        if any_select {
            let Some(mode) = krows_mode else {
                unreachable!()
            };
            self.run_indexer_spans(
                (ctx, engine),
                block_input,
                layer_step,
                rows,
                mode,
                save_qsa_keys,
                |row_idx, pos, span, pages_dev, selected| {
                    let q_row = UnifiedTensor::empty(ctx, &[1, width]);
                    engine.copy_from_flat(ctx, &q_rot, row_idx * width, &q_row);
                    let out_row = UnifiedTensor::empty(ctx, &[1, width]);
                    match selected {
                        Some((count, sel)) => engine
                            .paged_attention_selected(
                                ctx,
                                (self.heads, self.kv_heads, self.head_dim),
                                (&q_row, &out_row),
                                (kv.0, kv.1),
                                (&sel, count),
                                (pages_dev, span.pages.len()),
                            )
                            .map_err(Qwen4Error)?,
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
                                .paged_attention(ctx, &one, &q_row, kv, &out_row)
                                .map_err(Qwen4Error)?;
                        }
                    }
                    engine.copy_into_flat(ctx, &out_row, &attn_out, row_idx * width);
                    Ok(())
                },
            )?;
        } else {
            if let Some(mode) = krows_mode {
                self.run_indexer_spans(
                    (ctx, engine),
                    block_input,
                    layer_step,
                    rows,
                    mode,
                    save_qsa_keys,
                    |_, _, _, _, _| Ok(()),
                )?;
            }
            engine
                .paged_attention(ctx, layer_step.rows, &q_rot, kv, &attn_out)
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
        save_qsa_keys: Option<&mut Vec<(u32, UnifiedTensor)>>,
    ) -> Result<(), Qwen4Error> {
        self.run_indexer_spans(
            (ctx, engine),
            block_input,
            layer_step,
            rows,
            KrowsMode::State(kctx),
            save_qsa_keys,
            |_, _, _, _, _| Ok(()),
        )
    }
}

#[derive(Clone, Copy)]
enum KrowsMode<'a> {
    State(KrowsCtx<'a>),
    Scratch(&'a [UnifiedTensor]),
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
        let (gated, gated_normed) = ple_gate_norm(
            ctx,
            engine,
            &self.config,
            (&self.key_proj, &self.value_proj),
            (&self.norm_key, &self.norm_query, &self.norm_conv),
            (&embedding, hidden_streams),
            total_rows,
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
    fn load(
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        config: &Qwen4Config,
        source: &dyn Qwen4Source,
        prefix: &str,
        experts: ExpertSlots,
    ) -> Result<Self, Qwen4Error> {
        let shared = Qwen4Model::build_shared(ctx, config, source, prefix)?;
        let router = source.tensor(&format!("{prefix}.mlp.gate.weight"))?;
        expect_len("router", &router, config.experts * config.hidden)?;
        let shared_gate = source.tensor(&format!("{prefix}.mlp.shared_expert_gate.weight"))?;
        expect_len("shared_expert_gate", &shared_gate, config.hidden)?;
        let moe = Self {
            router: UnifiedTensor::from_f32_as_f16(ctx, &router, &[config.experts, config.hidden]),
            experts,
            shared,
            shared_gate: UnifiedTensor::new(ctx, &shared_gate, &[config.hidden]),
            top_k: config.top_k,
            norm_topk_prob: config.norm_topk_prob,
        };
        engine
            .moe_block_routed_rows_ready(ctx, &moe.block())
            .map_err(Qwen4Error)?;
        Ok(moe)
    }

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
    base: MtpBase,
    attn: PagedAttn,
    moe: PagedMoe,
    depth: usize,
    hidden: usize,
    streams: usize,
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
        let f16 = options.f16_weights;
        let experts = load_fused_experts(ctx, source, config, (GATE_UP, DOWN), config.moe_inter)?;
        Ok(Self {
            base: MtpBase::load(ctx, source, config, (f16, options.q4_hyper))?,
            attn: PagedAttn::load(ctx, source, config, LAYER, options.positions, f16)?,
            moe: PagedMoe::load(ctx, engine, config, source, LAYER, experts)?,
            depth: validate_draft_depth(options.draft_depth)?,
            hidden: config.hidden,
            streams: config.hc_streams,
        })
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
        let slots = ExpertSlots::with_encoding(
            ctx,
            config.experts,
            hidden,
            inter,
            ExpertEncoding::Q4 { group },
        )
        .map_err(Qwen4Error)?;
        let entry = MtpExpertEntry {
            hidden,
            inter,
            group: probe.group,
        };
        for e in 0..config.experts {
            let bytes = entry.read(source, e)?;
            slots.write_slot_bytes(ctx, e, &bytes).map_err(Qwen4Error)?;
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

struct NllTap {
    tokens: Vec<u32>,
    pos: usize,
    out: Vec<(f64, u32)>,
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
    positions: usize,
    qsa: bool,
    weight_bytes: u64,
    verify_scratch: Arc<Mutex<HashMap<u64, VerificationScratch>>>,
    nll_tap: Mutex<HashMap<u64, NllTap>>,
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
        let bytes_before = ctx.memory().live_bytes();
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
            let moe = PagedMoe::load(&ctx, engine, &config, source.as_ref(), &p, experts)?;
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
            binding_limit,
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
        let weight_bytes = ctx.memory().live_bytes().saturating_sub(bytes_before);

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
            positions: options.positions,
            qsa,
            weight_bytes,
            verify_scratch: Arc::new(Mutex::new(HashMap::new())),
            nll_tap: Mutex::new(HashMap::new()),
        })
    }

    /// Runs `tokens` through `cache` in chunks of `chunk` and returns `(nll, top1_id)`
    /// in `f64` for every position `0..tokens.len() - 1` predicting `tokens[pos + 1]`.
    ///
    /// # Errors
    /// Returns an error if reserving cache pages, running a step, or reading logits fails.
    pub fn prefill_nll(
        &self,
        engine: &ComputeEngine,
        cache: &mut Conversations,
        tokens: &[u32],
        chunk: usize,
    ) -> Result<Vec<(f64, u32)>, String> {
        if tokens.len() < 2 {
            return Ok(Vec::new());
        }
        let step = chunk.max(1);
        let cache_id = cache.id();
        {
            let mut guard = self.nll_tap.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.contains_key(&cache_id) {
                return Err(format!("prefill_nll is already active on cache {cache_id}"));
            }
            guard.insert(
                cache_id,
                NllTap {
                    tokens: tokens.to_vec(),
                    pos: 0,
                    out: Vec::with_capacity(tokens.len() - 1),
                },
            );
        }
        let run_res = (|| -> Result<(), String> {
            let begin = cache
                .begin(engine, tokens, tokens.len() + 2)
                .map_err(|e| format!("begin: {e:?}"))?;
            let mut seq = begin.sequence;
            if !seq.is_empty() {
                cache.finish(seq);
                return Err(
                    "prefill_nll requires a fresh sequence without cached prefix tokens"
                        .to_string(),
                );
            }
            let mut pos = 0usize;
            let mut step_err = None;
            while pos < tokens.len() {
                let take = (tokens.len() - pos).min(step);
                let slice = &tokens[pos..pos + take];
                let mut parts = [Part {
                    sequence: &mut seq,
                    ids: slice,
                    logits: Wanted::None,
                }];
                if let Err(e) = cache.run(self, engine, &mut parts) {
                    step_err = Some(e);
                    break;
                }
                if let Err(e) = cache.advance(&mut seq, slice) {
                    step_err = Some(e);
                    break;
                }
                pos += take;
            }
            cache.finish(seq);
            if let Some(e) = step_err {
                return Err(e);
            }
            Ok(())
        })();
        let tap = self
            .nll_tap
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&cache_id);
        run_res?;
        Ok(tap.map_or_else(Vec::new, |t| t.out))
    }

    fn score_nll_streams(
        &self,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        targets: &[u32],
        out: &mut Vec<(f64, u32)>,
    ) -> Result<(), Qwen4Error> {
        let width = self.config.hc_streams * self.config.hidden;
        for start in (0..targets.len()).step_by(16) {
            let sub = (targets.len() - start).min(16);
            let x_sub = copy_rows(&self.ctx, engine, x, start, sub, width);
            let mixed = self.mixer_hc.mix(&self.ctx, engine, &x_sub)?;
            let parts: Vec<UnifiedTensor> = self
                .head
                .iter()
                .map(|p| p.forward_rows(&self.ctx, engine, &mixed.block_input, sub))
                .collect();
            let refs: Vec<&UnifiedTensor> = parts.iter().collect();
            let raw = pollster::block_on(UnifiedTensor::read_many(&self.ctx, &refs))
                .map_err(|e| Qwen4Error(e.to_string()))?;
            let mut part_vecs = Vec::with_capacity(parts.len());
            for (t, v) in parts.iter().zip(raw) {
                reject_nan_logits(&v)?;
                part_vecs.push((v, t.shape[1]));
            }
            score_chunked_logits_nll(&part_vecs, &targets[start..start + sub], out)?;
        }
        Ok(())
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

    /// Maximum logical positions configured for this executor.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// Number of caches currently holding verification scratch tensors on this model.
    #[doc(hidden)]
    #[must_use]
    pub fn verification_scratch_count(&self) -> usize {
        let guard = self
            .verify_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.len()
    }

    /// Total resident GPU weight bytes held by this model on the device.
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    fn embed_host_rows(&self, ids: &[u32]) -> Result<UnifiedTensor, Qwen4Error> {
        let hidden = self.config.hidden;
        let rows = ids.len();
        let mut data = Vec::with_capacity(rows * hidden);
        let EmbedStore::Host(cache) = &self.embed else {
            return Err(Qwen4Error(
                "embed_host_rows called while target embeddings reside on the device".to_string(),
            ));
        };
        let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
        for &tok in ids {
            let row = cache.row(self.source.as_ref(), tok)?;
            data.extend_from_slice(row);
        }
        Ok(UnifiedTensor::new(&self.ctx, &data, &[rows, hidden]))
    }

    fn embed_mtp_rows(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
    ) -> Result<UnifiedTensor, Qwen4Error> {
        if let Some(table) = &self.gpu_embed {
            let rows = ids.len();
            let ids_dev = UnifiedTensor::from_u32(&self.ctx, ids, &[rows]);
            let emb = UnifiedTensor::empty(&self.ctx, &[rows, self.config.hidden]);
            engine
                .embedding_gather_table(&self.ctx, table, &ids_dev, &emb)
                .map_err(Qwen4Error)?;
            return Ok(emb);
        }
        self.embed_host_rows(ids)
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
                let out = UnifiedTensor::empty(&self.ctx, &[rows, hidden * streams]);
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
        hc: &HyperConnection,
        streams: &UnifiedTensor,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let mixed = hc.mix(&self.ctx, engine, streams)?;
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
        let Some(mtp_step) = step.try_layer(mtp_layer_idx) else {
            return Ok(());
        };

        let mut mtp_tokens = Vec::new();
        let mut active_places = Vec::new();
        let mut active_is_verify = Vec::new();
        let mut cursor = 0usize;
        let mut stream_chunks: Vec<(Option<u32>, usize, usize)> = Vec::new();
        for (s, span) in spans.iter().enumerate() {
            let start_pos = step.positions[cursor] as usize;
            let is_verify = verify_mask.get(s).copied().unwrap_or(false);
            if start_pos == 0 {
                if span.rows > 1 {
                    stream_chunks.push((None, cursor, span.rows - 1));
                    mtp_tokens.extend_from_slice(&ids[cursor + 1..cursor + span.rows]);
                    active_places.push((None, span.to));
                    active_is_verify.push((is_verify, span.to));
                }
            } else {
                let from = span.from.ok_or_else(|| {
                    Qwen4Error("non-empty span lacks from_place for MTP state".to_string())
                })?;
                stream_chunks.push((Some(from), cursor, span.rows));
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
        for (from, r0, count) in stream_chunks {
            let (first_dst, take) = if let Some(fp) = from {
                engine.copy_tensor_slice(
                    &self.ctx,
                    aux_tensor,
                    fp as usize * row_elems * 4,
                    &streams_in,
                    dst_row * width * 4,
                    width * 4,
                );
                (dst_row + 1, count - 1)
            } else {
                (dst_row, count)
            };
            if take > 0 {
                engine.copy_tensor_slice(
                    &self.ctx,
                    final_streams,
                    r0 * width * 4,
                    &streams_in,
                    first_dst * width * 4,
                    take * width * 4,
                );
            }
            dst_row += count;
        }
        let emb = self.embed_mtp_rows(engine, &mtp_tokens)?;
        let x0 = mtp.base.fuse_inputs(
            &self.ctx,
            engine,
            (mtp.hidden, mtp.streams, mtp.attn.eps),
            &streams_in,
            &emb,
            mtp_rows,
        )?;
        let mixed = mtp.base.attn_hc.mix(&self.ctx, engine, &x0)?;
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
    let words = if let Some(q) = source.q8_rows(head_name, 0, 1)? {
        Some(q.words.len())
    } else if let Some(q) = source.q4_rows(head_name, 0, 1)? {
        let group = Q4Group::new(q.group).map_err(|e| Qwen4Error(e.to_string()))?;
        Some(if q.words.is_empty() {
            0
        } else {
            ferrotensor_backend::q4::packed_words(hidden, 1, group)
        })
    } else {
        None
    };
    if let Some(w) = words {
        if w == 0 {
            return Err(Qwen4Error(format!("{head_name}: empty quantized row")));
        }
        return (w as u64)
            .checked_mul(4)
            .ok_or_else(|| Qwen4Error(format!("{head_name}: row bytes overflow")));
    }
    (hidden as u64)
        .checked_mul(if f16 { 2 } else { 4 })
        .ok_or_else(|| Qwen4Error(format!("{head_name}: row bytes overflow")))
}

fn head_chunk_rows(
    head_chunk_bytes: usize,
    binding_limit: u64,
    row_bytes: u64,
) -> Result<usize, Qwen4Error> {
    let budget = (head_chunk_bytes as u64).min(binding_limit);
    let rows = budget
        .checked_div(row_bytes)
        .map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX));
    if rows == 0 {
        return Err(Qwen4Error(format!(
            "output head row ({row_bytes} bytes) does not fit chunk budget ({budget} bytes)"
        )));
    }
    Ok(rows)
}

/// Loads target and draft embedding stores while respecting `binding_limit`. Target uses
/// a device table only when raw `q4` embeddings are already stored in the source and fit
/// within `binding_limit`, so enabling MTP never silently quantizes target embeddings and
/// large tables fall back to host rows instead of exceeding adapter binding limits.
#[expect(
    clippy::too_many_arguments,
    reason = "device context, config, source, precision, MTP need, float cap, and binding cap"
)]
fn load_embed_stores(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    config: &Qwen4Config,
    source: &dyn Qwen4Source,
    f16: bool,
    need_for_mtp: bool,
    max_float_elems: usize,
    binding_limit: u64,
) -> Result<(Option<UnifiedTensor>, Option<UnifiedTensor>), Qwen4Error> {
    let (vocab, hidden) = (config.vocab, config.hidden);
    let q4_ready = engine.embedding_gather_ready(ctx, DType::Q4);
    let fp16_ready = engine.embedding_gather_ready(ctx, DType::FP16);
    if let Some(q) = source.q4_rows("model.embed_tokens.weight", 0, vocab)? {
        let q4_bytes = (q.words.len() as u64).checked_mul(4);
        if q.rows == vocab
            && q.cols == hidden
            && q4_ready
            && q4_bytes.is_some_and(|b| b <= binding_limit)
        {
            let group = Q4Group::new(q.group).map_err(|e| Qwen4Error(e.to_string()))?;
            let table = UnifiedTensor::from_q4_words(ctx, &q.words, [hidden, vocab], group)
                .map_err(|e| Qwen4Error(e.to_string()))?;
            return Ok((Some(table.clone()), Some(table)));
        }
    }
    if !need_for_mtp {
        return Ok((None, None));
    }
    let elems = vocab.checked_mul(hidden);
    let fp16_bytes = elems.and_then(|n| (n as u64).checked_mul(2));
    let fp32_bytes = elems.and_then(|n| (n as u64).checked_mul(4));
    let fits_float = elems.is_some_and(|n| n <= max_float_elems);
    let q4_group = q4_ready
        .then(|| {
            [64usize, 32, 16].into_iter().find(|&g| {
                hidden.is_multiple_of(g)
                    && Q4Group::new(g).ok().is_some_and(|group| {
                        let words = ferrotensor_backend::q4::packed_words(hidden, vocab, group);
                        (words as u64)
                            .checked_mul(4)
                            .is_some_and(|b| b <= binding_limit)
                    })
            })
        })
        .flatten();
    let can_fp16 = fp16_ready && fp16_bytes.is_some_and(|b| b <= binding_limit);
    let can_fp32 = fp32_bytes.is_some_and(|b| b <= binding_limit);
    if !((fits_float && (can_fp16 || can_fp32)) || q4_group.is_some() || can_fp16 || can_fp32) {
        return Ok((None, None));
    }
    let data = source.rows("model.embed_tokens.weight", 0, vocab)?;
    let expected = elems.ok_or_else(|| Qwen4Error("embedding table size overflows".to_string()))?;
    if data.len() != expected {
        return Err(Qwen4Error(format!(
            "model.embed_tokens.weight: expected {vocab} x {hidden} ({expected} values), got {}",
            data.len()
        )));
    }
    let table = if fits_float && ((f16 && can_fp16) || (!f16 && can_fp32)) {
        if f16 && can_fp16 {
            UnifiedTensor::from_f32_as_f16(ctx, &data, &[vocab, hidden])
        } else {
            UnifiedTensor::new(ctx, &data, &[vocab, hidden])
        }
    } else if let Some(g) = q4_group {
        let group = Q4Group::new(g).map_err(|e| Qwen4Error(e.to_string()))?;
        UnifiedTensor::from_f32_transposed_as_q4(ctx, &data, vocab, hidden, group)
            .map_err(|e| Qwen4Error(e.to_string()))?
    } else if can_fp16 {
        UnifiedTensor::from_f32_as_f16(ctx, &data, &[vocab, hidden])
    } else {
        UnifiedTensor::new(ctx, &data, &[vocab, hidden])
    };
    Ok((None, Some(table)))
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

    fn max_positions(&self) -> Option<usize> {
        Some(if self.config.max_positions > 0 {
            self.positions.min(self.config.max_positions)
        } else {
            self.positions
        })
    }

    fn clear_verification_scratch(&self) {
        let mut guard = self
            .verify_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.clear();
    }

    fn verification_scratch_cleanup(&self, cache_id: u64) -> Option<Box<dyn FnOnce() + Send>> {
        let scratch = Arc::clone(&self.verify_scratch);
        Some(Box::new(move || {
            let mut guard = scratch.lock().unwrap_or_else(PoisonError::into_inner);
            guard.remove(&cache_id);
        }))
    }

    fn state_scratch_cleanup(&self, cache_id: u64) -> Option<Box<dyn Fn(u32) + Send>> {
        let scratch = Arc::clone(&self.verify_scratch);
        Some(Box::new(move |to_place| {
            let mut guard = scratch.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(entry) = guard.get_mut(&cache_id) {
                entry.sequences.remove(&to_place);
                if entry.sequences.is_empty() {
                    guard.remove(&cache_id);
                }
            }
        }))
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
        if let Some(&bad_pos) = step
            .positions
            .iter()
            .find(|&&pos| pos as usize >= self.positions)
        {
            return Err(format!(
                "position {bad_pos} reaches the model limit of {} positions; load Qwen4PagedModel with larger options.positions",
                self.positions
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
                for_verify(&mut scratch, &span_ranges, |r0, rows, entry| {
                    entry.ple_gated_normed =
                        Some(copy_rows(&self.ctx, engine, &gated_normed, r0, rows, width));
                });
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
                    for_verify(&mut scratch, &span_ranges, |r0, rows, entry| {
                        entry.gdn_qkv.push(copy_rows(
                            &self.ctx,
                            engine,
                            &qkv_in,
                            r0,
                            rows,
                            gdn.dims.channels(),
                        ));
                        entry.gdn_ba.push(copy_rows(
                            &self.ctx,
                            engine,
                            &ba,
                            r0,
                            rows,
                            2 * gdn.dims.value_heads,
                        ));
                    });
                    let core = gdn.run_rule(
                        &self.ctx,
                        engine,
                        gdn_step.rows,
                        gdn_step.state,
                        (&qkv_in, &ba),
                    )?;
                    let gated = UnifiedTensor::empty(
                        &self.ctx,
                        &[total_rows, gdn.dims.value_heads * gdn.dims.value_dim],
                    );
                    engine.delta_norm(
                        &self.ctx,
                        gdn_step.rows,
                        (gdn.dims, gdn.taps),
                        (&core, &z),
                        (&gdn.norm, gdn.eps, GateAct::Sigmoid),
                        &gated,
                    )?;
                    gdn.out_proj
                        .forward_rows(&self.ctx, engine, &gated, total_rows)
                }
                PagedMixer::Attention(attn) => {
                    let layer_step = step.layer(attn_idx)?;
                    let krows_off = self.krows_offsets.get(attn_idx).copied().unwrap_or(0);
                    attn_idx += 1;
                    let mut saved_keys = (self.qsa && scratch.is_some()).then(Vec::new);
                    let kmode = self.qsa.then_some(KrowsMode::State(KrowsCtx {
                        aux_tensor: &aux_step.state[1],
                        offset: krows_off,
                        places: places.as_slice(),
                    }));
                    let out = attn
                        .forward(
                            (&self.ctx, engine),
                            &mixed.block_input,
                            layer_step,
                            total_rows,
                            kmode,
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
        for &(r0, rows, _, to) in &span_ranges {
            engine.copy_tensor_slice(
                &self.ctx,
                &x,
                (r0 + rows - 1) * width * 4,
                aux_tensor,
                to as usize * row_elems * 4,
                width * 4,
            );
        }
        for_verify(&mut scratch, &span_ranges, |r0, rows, entry| {
            engine.copy_tensor_slice(
                &self.ctx,
                &x,
                r0 * width * 4,
                &entry.final_streams,
                0,
                rows * width * 4,
            );
        });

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

        let step_pos = step.positions.first().copied().unwrap_or(0) as usize;
        let tap_targets = {
            let guard = self.nll_tap.lock().unwrap_or_else(PoisonError::into_inner);
            guard.get(&step.cache_id()).map(|tap| {
                let avail = tap.tokens.len().saturating_sub(1).saturating_sub(step_pos);
                let take = avail.min(total_rows);
                if take > 0 {
                    tap.tokens[step_pos + 1..step_pos + 1 + take].to_vec()
                } else {
                    Vec::new()
                }
            })
        };
        if let Some(targets) = tap_targets.filter(|t| !t.is_empty()) {
            let mut scored = Vec::with_capacity(targets.len());
            self.score_nll_streams(engine, &x, &targets, &mut scored)
                .map_err(|e| e.0)?;
            let mut guard = self.nll_tap.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(tap) = guard.get_mut(&step.cache_id()) {
                tap.out.truncate(step_pos);
                tap.out.extend(scored);
                tap.pos = step_pos.saturating_add(total_rows);
            }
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
        let logits = self
            .project_head(engine, &self.mixer_hc, &picked)
            .map_err(|e| e.0)?;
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
                let _ = gdn.run_rule(
                    &self.ctx,
                    engine,
                    &sub_rows,
                    &commit.states[gdn_idx],
                    (&qkv_sub, &ba_sub),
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
            let (group, ix_dim) = (self.config.indexer.group, self.config.indexer.head_dim);
            let places = (commit.from_place, commit.to_place);
            for a in 0..self.main_attn_count + usize::from(self.mtp.is_some()) {
                if let Some(keys) = saved.qsa_keys.get(a) {
                    let span = if a == self.main_attn_count {
                        let mtp_acc = if commit.start_pos == 0 {
                            accepted - 1
                        } else {
                            accepted
                        };
                        (commit.start_pos.saturating_sub(1), mtp_acc)
                    } else {
                        (commit.start_pos, accepted)
                    };
                    replay_qsa_krows(
                        &self.ctx,
                        engine,
                        group,
                        ix_dim,
                        keys,
                        aux_tensor,
                        self.krows_offsets[a],
                        places,
                        span,
                    );
                }
            }
        }
        Ok(())
    }
}

fn for_verify(
    scratch: &mut Option<VerificationScratch>,
    span_ranges: &[(usize, usize, bool, u32)],
    mut f: impl FnMut(usize, usize, &mut SequenceVerifyScratch),
) {
    if let Some(sc) = scratch.as_mut() {
        for &(r0, rows, is_verify, to) in span_ranges {
            if is_verify {
                if let Some(entry) = sc.sequences.get_mut(&to) {
                    f(r0, rows, entry);
                }
            }
        }
    }
}

/// Restores open-group `krows` at `to` after accepting `count` tokens from `start_pos`.
/// Completed groups before `start_pos + count` were already finalized in page `aux`
/// during `forward_step`, and any group starting at or after it is overwritten before
/// it is ever scored.
#[expect(
    clippy::too_many_arguments,
    reason = "open-group krows tail slice copy from saved raw keys"
)]
fn replay_qsa_krows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    group: usize,
    ix_dim: usize,
    saved_keys: &UnifiedTensor,
    aux_tensor: &UnifiedTensor,
    krows_off: usize,
    (from, to): (Option<u32>, u32),
    (start_pos, count): (usize, usize),
) {
    let end = start_pos + count;
    let tail = end % group;
    if tail == 0 {
        return;
    }
    let open_start = end - tail;
    let prefix_len = start_pos.saturating_sub(open_start);
    let saved_from = open_start.saturating_sub(start_pos);
    let saved_count = tail - prefix_len;
    let slot = KrowsSlot {
        tensor: aux_tensor,
        row_elems: aux_tensor.shape[1],
        offset: krows_off,
        elems: group * ix_dim,
    };
    let krows = if prefix_len > 0 {
        load_krows(ctx, engine, slot, from)
    } else {
        UnifiedTensor::empty(ctx, &[slot.elems])
    };
    if saved_count > 0 {
        engine.copy_tensor_slice(
            ctx,
            saved_keys,
            saved_from * ix_dim * 4,
            &krows,
            prefix_len * ix_dim * 4,
            saved_count * ix_dim * 4,
        );
    }
    store_krows(ctx, engine, &krows, slot, to);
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

    fn min_active_replies(&self) -> usize {
        // Single-reply Qwen4 decode uses the fused 1-row MoE kernel; multi-row
        // MTP verification switches to tiled multi-row MoE plus state replay,
        // so MTP drafting stays off until at least two replies decode together.
        2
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
        if step
            .positions
            .iter()
            .any(|&pos| pos as usize >= self.positions)
        {
            return Ok(Vec::new());
        }
        let aux_step = step.state(self.gdn_count)?;
        let spans = aux_step.rows.spans();
        if spans.len() != batch || spans.iter().any(|s| s.from.is_none()) {
            return Ok(Vec::new());
        }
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

        let mut ids_dev = self
            .gpu_embed
            .is_some()
            .then(|| UnifiedTensor::from_u32(&self.ctx, last, &[batch]));
        let mut host_ids = self.gpu_embed.is_none().then(|| last.to_vec());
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
            let emb = if let (Some(gpu_embed), Some(dev_ids)) = (&self.gpu_embed, &ids_dev) {
                let emb = UnifiedTensor::empty(&self.ctx, &[batch, mtp.hidden]);
                engine.embedding_gather_table(&self.ctx, gpu_embed, dev_ids, &emb)?;
                emb
            } else {
                let cur = host_ids
                    .as_deref()
                    .ok_or_else(|| "missing host draft ids".to_string())?;
                self.embed_host_rows(cur).map_err(|e| e.0)?
            };
            let x0 = mtp
                .base
                .fuse_inputs(
                    &self.ctx,
                    engine,
                    (mtp.hidden, mtp.streams, mtp.attn.eps),
                    &cur_streams,
                    &emb,
                    batch,
                )
                .map_err(|e| e.0)?;
            let mixed = mtp
                .base
                .attn_hc
                .mix(&self.ctx, engine, &x0)
                .map_err(|e| e.0)?;
            let kmode = self.qsa.then_some(KrowsMode::Scratch(&scratch_krows));
            let block_out = mtp
                .attn
                .forward(
                    (&self.ctx, engine),
                    &mixed.block_input,
                    layer_step,
                    batch,
                    kmode,
                    None,
                )
                .map_err(|e| e.0)?;
            let x1 = mtp
                .base
                .attn_hc
                .combine(&self.ctx, engine, &x0, &block_out, &mixed)
                .map_err(|e| e.0)?;
            let mixed = mtp
                .base
                .mlp_hc
                .mix(&self.ctx, engine, &x1)
                .map_err(|e| e.0)?;
            let moe_out = mtp
                .moe
                .forward(&self.ctx, engine, &mixed.block_input, batch, mtp.hidden)
                .map_err(|e| e.0)?;
            let next_streams = mtp
                .base
                .mlp_hc
                .combine(&self.ctx, engine, &x1, &moe_out, &mixed)
                .map_err(|e| e.0)?;

            let logits = self
                .project_head(engine, &mtp.base.mixer_hc, &next_streams)
                .map_err(|e| e.0)?;
            let top = engine.top_logits(&self.ctx, &logits, &asks, None)?;
            if d + 1 < depths {
                let next_ids = UnifiedTensor::empty(&self.ctx, &[batch]);
                engine.argmax_rows(&self.ctx, &logits, &next_ids);
                if self.gpu_embed.is_some() {
                    ids_dev = Some(next_ids);
                } else {
                    let words = pollster::block_on(next_ids.to_vec(&self.ctx))
                        .map_err(|e| e.to_string())?;
                    host_ids = Some(words.into_iter().map(f32::to_bits).collect());
                }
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
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::transpose_conv;

    #[test]
    fn transpose_conv_reorders_channels_and_taps() {
        // [channels=2, taps=3]: [[1,2,3],[4,5,6]] -> [taps=3, channels=2]: [[1,4],[2,5],[3,6]]
        let got = transpose_conv(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3).unwrap();
        assert_eq!(got, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert!(transpose_conv(&[1.0, 2.0], 2, 3).is_err());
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

    #[test]
    #[ignore = "needs GPU"]
    fn load_permuted_proj_keeps_q8_sidecar_rows_at_q8() {
        use super::{load_permuted_proj, Qwen4Error, Qwen4Source};
        use ferrotensor_backend::{q8, ComputeEngine, DType, UnifiedTensor, WgpuContext};
        use ferrotensor_loader::q8side::Q8Rows;

        struct Q8Mock {
            rows: usize,
            cols: usize,
            data: Vec<f32>,
            words: Vec<u32>,
        }
        impl Qwen4Source for Q8Mock {
            fn shape(&self, _: &str) -> Option<Vec<usize>> {
                Some(vec![self.rows, self.cols])
            }
            fn tensor(&self, _: &str) -> Result<Vec<f32>, Qwen4Error> {
                Ok(self.data.clone())
            }
            fn rows(&self, _: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
                Ok(self.data[first * self.cols..(first + count) * self.cols].to_vec())
            }
            fn q8_rows(
                &self,
                _: &str,
                first: usize,
                count: usize,
            ) -> Result<Option<Q8Rows>, Qwen4Error> {
                assert_eq!((first, count), (0, self.rows));
                Ok(Some(Q8Rows {
                    words: self.words.clone(),
                    rows: self.rows,
                    cols: self.cols,
                }))
            }
            fn expert(&self, _: usize, _: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
                Err(Qwen4Error("unused".into()))
            }
        }

        let ctx = pollster::block_on(WgpuContext::try_new()).expect("gpu");
        let engine = ComputeEngine::new(&ctx);
        for (rows, cols, order) in [
            (4usize, 64usize, &[2usize, 0, 3, 1][..]),
            (4, 32, &[2, 0, 1][..]),
        ] {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.031 - 1.5).sin())
                .collect();
            let words = q8::quantize_rows(&data, rows, cols).unwrap();
            let src = Q8Mock {
                rows,
                cols,
                data: data.clone(),
                words,
            };
            let proj = load_permuted_proj(&ctx, &src, "q", (rows, cols), order, true).unwrap();
            assert_eq!(proj.weight().dtype, DType::Q8);

            let x_data: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos()).collect();
            let x = UnifiedTensor::new(&ctx, &x_data, &[1, cols]);
            let y = proj.forward_rows(&ctx, &engine, &x, 1);
            let got = pollster::block_on(y.to_vec(&ctx)).unwrap();
            for (out_i, &src_r) in order.iter().enumerate() {
                let want: f32 = (0..cols).map(|c| data[src_r * cols + c] * x_data[c]).sum();
                assert!(
                    (got[out_i] - want).abs() < 0.05,
                    "({rows}x{cols}) row {out_i} (src {src_r}): got {}, want {want}",
                    got[out_i]
                );
            }
        }
    }

    #[test]
    #[ignore = "needs GPU"]
    fn load_permuted_proj_rejects_mismatched_float_column_shapes() {
        use super::{load_permuted_proj, Qwen4Error, Qwen4Source};
        use ferrotensor_backend::WgpuContext;

        struct BadFloatSource {
            shape: Option<Vec<usize>>,
            data: Vec<f32>,
        }
        impl Qwen4Source for BadFloatSource {
            fn shape(&self, _: &str) -> Option<Vec<usize>> {
                self.shape.clone()
            }
            fn tensor(&self, _: &str) -> Result<Vec<f32>, Qwen4Error> {
                Ok(self.data.clone())
            }
            fn rows(&self, _: &str, _: usize, _: usize) -> Result<Vec<f32>, Qwen4Error> {
                Ok(self.data.clone())
            }
            fn expert(&self, _: usize, _: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
                Err(Qwen4Error("unused".into()))
            }
        }

        let ctx = pollster::block_on(WgpuContext::try_new()).expect("gpu");
        // Fewer columns than configured (would panic on slice indexing without check).
        let short = BadFloatSource {
            shape: None,
            data: vec![1.0; 4 * 6],
        };
        assert!(load_permuted_proj(&ctx, &short, "q", (4, 8), &[0, 1, 2, 3], false).is_err());
        // More columns than configured (would silently read wrong strides without check).
        let wide = BadFloatSource {
            shape: None,
            data: vec![1.0; 4 * 12],
        };
        assert!(load_permuted_proj(&ctx, &wide, "q", (4, 8), &[0, 1, 2, 3], false).is_err());
        // Explicit shape header mismatch is rejected too.
        let wrong_shape = BadFloatSource {
            shape: Some(vec![4, 12]),
            data: vec![1.0; 4 * 8],
        };
        assert!(load_permuted_proj(&ctx, &wrong_shape, "q", (4, 8), &[0, 1, 2, 3], false).is_err());
    }

    #[test]
    #[ignore = "needs GPU"]
    fn load_embed_stores_falls_back_to_host_when_table_exceeds_binding_limit() {
        use super::{load_embed_stores, Qwen4Error, Qwen4Source};
        use ferrotensor_backend::{q4::Q4Group, ComputeEngine, WgpuContext};
        use ferrotensor_loader::q4pack::Q4Rows;
        use ferrotensor_loader::qwen4_config::Qwen4Config;

        let cfg = Qwen4Config::from_json(
            r#"{
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "tie_word_embeddings": false,
                "text_config": {
                    "bos_token_id": 1, "eos_token_id": 1, "full_attention_interval": 2,
                    "hc_count": 2, "hc_lowrank": 16, "head_dim": 64, "heads_per_ngram": 8,
                    "hidden_size": 128, "indexer_budget": 8, "indexer_compress_ratio": 4,
                    "indexer_head_dim": 64, "indexer_kv_heads": 1, "indexer_n_heads": 1,
                    "layer_types": ["linear_attention", "indexed_attention"],
                    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16,
                    "linear_num_key_heads": 2, "linear_num_value_heads": 2,
                    "linear_value_head_dim": 16, "make_ngram_vocab_size_divisible_by": 512,
                    "max_position_embeddings": 256, "moe_intermediate_size": 16,
                    "mtp_num_hidden_layers": 1, "ngram_size": 3, "ngram_vocab_size_base": 64,
                    "norm_topk_prob": true, "num_attention_heads": 1, "num_experts": 8,
                    "num_experts_per_tok": 2, "num_hidden_layers": 2, "num_key_value_heads": 1,
                    "partial_rotary_factor": 0.5, "ple_conv_kernel_size": 4, "ple_embed_dim": 32,
                    "ple_layer_ids": [1], "rms_norm_eps": 1e-5,
                    "rope_parameters": { "partial_rotary_factor": 0.5, "rope_theta": 10000.0 },
                    "shared_expert_intermediate_size": 16, "split_ngram_parts": 1,
                    "tie_word_embeddings": false, "vocab_size": 256
                }
            }"#,
        )
        .unwrap();

        struct Q4EmbedSource {
            vocab: usize,
            hidden: usize,
            data: Vec<f32>,
            q4_words: Vec<u32>,
        }
        impl Qwen4Source for Q4EmbedSource {
            fn shape(&self, _: &str) -> Option<Vec<usize>> {
                Some(vec![self.vocab, self.hidden])
            }
            fn tensor(&self, _: &str) -> Result<Vec<f32>, Qwen4Error> {
                Ok(self.data.clone())
            }
            fn rows(&self, _: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
                Ok(self.data[first * self.hidden..(first + count) * self.hidden].to_vec())
            }
            fn q4_rows(
                &self,
                _: &str,
                first: usize,
                count: usize,
            ) -> Result<Option<Q4Rows>, Qwen4Error> {
                assert_eq!((first, count), (0, self.vocab));
                Ok(Some(Q4Rows {
                    words: self.q4_words.clone(),
                    rows: self.vocab,
                    cols: self.hidden,
                    group: 64,
                }))
            }
            fn expert(&self, _: usize, _: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
                Err(Qwen4Error("unused".into()))
            }
        }

        let ctx = pollster::block_on(WgpuContext::try_new()).expect("gpu");
        let engine = ComputeEngine::new(&ctx);
        let data = vec![0.1f32; cfg.vocab * cfg.hidden];
        let group = Q4Group::new(64).unwrap();
        let q4_words =
            vec![0u32; ferrotensor_backend::q4::packed_words(cfg.hidden, cfg.vocab, group)];
        let q4_bytes = (q4_words.len() as u64) * 4;
        let src = Q4EmbedSource {
            vocab: cfg.vocab,
            hidden: cfg.hidden,
            data,
            q4_words,
        };

        // Binding cap strictly smaller than Q4 table forces host fallback without error.
        let (target, mtp) = load_embed_stores(
            &ctx,
            &engine,
            &cfg,
            &src,
            true,
            true,
            super::MAX_FLOAT_GPU_EMBED,
            q4_bytes - 4,
        )
        .unwrap();
        assert!(target.is_none());
        assert!(mtp.is_none());

        // Binding cap matching Q4 table uploads Q4 device table when Q4 gather is supported.
        let (target_ok, mtp_ok) = load_embed_stores(
            &ctx,
            &engine,
            &cfg,
            &src,
            true,
            true,
            super::MAX_FLOAT_GPU_EMBED,
            q4_bytes,
        )
        .unwrap();
        if engine.embedding_gather_ready(&ctx, ferrotensor_backend::DType::Q4) {
            assert!(target_ok.is_some());
            assert!(mtp_ok.is_some());
        }
    }

    #[test]
    #[ignore = "needs GPU"]
    fn draft_from_host_rows_matches_device_embed_table() {
        use super::{
            ComputeEngine, Conversations, DType, Part, Qwen4Config, Qwen4Error, Qwen4PagedModel,
            Qwen4PagedOptions, Qwen4Source, UnifiedTensor, Wanted, WgpuContext,
        };
        use crate::paged::CacheLimits;
        use std::collections::HashMap;
        use std::sync::Arc;

        const V: usize = 64;
        const H: usize = 32;
        const S: usize = 4;
        const T: usize = S * H;
        const LR: usize = 16;
        const HD: usize = 64;
        const MI: usize = 16;
        const E: usize = 4;

        fn det(n: usize, seed: u64, scale: f32) -> Vec<f32> {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        }

        struct MiniMtpSource {
            tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
            experts: HashMap<(usize, usize), (Vec<f32>, Vec<f32>)>,
        }
        impl Qwen4Source for MiniMtpSource {
            fn shape(&self, name: &str) -> Option<Vec<usize>> {
                self.tensors.get(name).map(|(s, _)| s.clone())
            }
            fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
                self.tensors
                    .get(name)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| Qwen4Error(format!("missing {name}")))
            }
            fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
                let (shape, data) = self
                    .tensors
                    .get(name)
                    .ok_or_else(|| Qwen4Error(format!("missing {name}")))?;
                let cols = shape[1];
                Ok(data[first * cols..(first + count) * cols].to_vec())
            }
            fn expert(&self, l: usize, e: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
                self.experts
                    .get(&(l, e))
                    .cloned()
                    .ok_or_else(|| Qwen4Error(format!("missing expert ({l},{e})")))
            }
        }

        let cfg = Qwen4Config::from_json(&format!(
            r#"{{
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "tie_word_embeddings": false,
                "text_config": {{
                    "bos_token_id": 1, "eos_token_id": 1, "full_attention_interval": 2,
                    "hc_count": {S}, "hc_lowrank": {LR}, "head_dim": {HD}, "heads_per_ngram": 8,
                    "hidden_size": {H}, "indexer_budget": 8, "indexer_compress_ratio": 4,
                    "indexer_head_dim": 64, "indexer_kv_heads": 1, "indexer_n_heads": 1,
                    "layer_types": ["linear_attention", "indexed_attention"],
                    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16,
                    "linear_num_key_heads": 2, "linear_num_value_heads": 2,
                    "linear_value_head_dim": 16, "make_ngram_vocab_size_divisible_by": 512,
                    "max_position_embeddings": 128, "moe_intermediate_size": {MI},
                    "mtp_num_hidden_layers": 1, "ngram_size": 3, "ngram_vocab_size_base": 64,
                    "norm_topk_prob": true, "num_attention_heads": 1, "num_experts": {E},
                    "num_experts_per_tok": 2, "num_hidden_layers": 2, "num_key_value_heads": 1,
                    "partial_rotary_factor": 0.5, "ple_conv_kernel_size": 4, "ple_embed_dim": 32,
                    "ple_layer_ids": [], "rms_norm_eps": 1e-5,
                    "rope_parameters": {{ "partial_rotary_factor": 0.5, "rope_theta": 10000.0 }},
                    "shared_expert_intermediate_size": {MI}, "split_ngram_parts": 1,
                    "tie_word_embeddings": false, "vocab_size": {V}
                }}
            }}"#
        ))
        .unwrap();

        struct MiniBuilder {
            tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
            seed: u64,
        }
        impl MiniBuilder {
            fn add(&mut self, name: String, shape: Vec<usize>, scale: f32) {
                let n: usize = shape.iter().product();
                self.seed += 1;
                self.tensors.insert(name, (shape, det(n, self.seed, scale)));
            }
            fn add_c(&mut self, name: String, shape: Vec<usize>, val: f32) {
                let n: usize = shape.iter().product();
                self.tensors.insert(name, (shape, vec![val; n]));
            }
        }
        let mut b = MiniBuilder {
            tensors: HashMap::new(),
            seed: 300,
        };
        let mut experts: HashMap<(usize, usize), (Vec<f32>, Vec<f32>)> = HashMap::new();
        b.add("model.embed_tokens.weight".into(), vec![V, H], 0.2);
        b.add("lm_head.weight".into(), vec![V, H], 0.05);
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
                b.add_c(format!("{p}.{hc}.hc_norm.weight"), vec![T], 0.5);
                b.add(
                    format!("{p}.{hc}.input_mix_weight_down.weight"),
                    vec![LR, T],
                    0.05,
                );
                b.add(
                    format!("{p}.{hc}.input_mix_weight_up.weight"),
                    vec![T, LR],
                    0.05,
                );
                b.add(
                    format!("{p}.{hc}.block_inject_weight.weight"),
                    vec![S, T],
                    0.05,
                );
            }
            if l == 0 {
                let conv_ch = 2 * 32 + 32;
                b.add(
                    format!("{p}.linear_attn.in_proj_qkv.weight"),
                    vec![conv_ch, H],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.in_proj_z.weight"),
                    vec![32, H],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.in_proj_b.weight"),
                    vec![2, H],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.in_proj_a.weight"),
                    vec![2, H],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.out_proj.weight"),
                    vec![H, 32],
                    0.05,
                );
                b.add(
                    format!("{p}.linear_attn.conv1d.weight"),
                    vec![conv_ch, 1, 4],
                    0.05,
                );
                b.add_c(format!("{p}.linear_attn.A_log"), vec![2], -1.0);
                b.add_c(format!("{p}.linear_attn.dt_bias"), vec![2], 0.1);
                b.add_c(format!("{p}.linear_attn.norm.weight"), vec![16], 1.0);
            } else {
                b.add(
                    format!("{p}.self_attn.q_proj.weight"),
                    vec![2 * HD, H],
                    0.05,
                );
                b.add(format!("{p}.self_attn.k_proj.weight"), vec![HD, H], 0.05);
                b.add(format!("{p}.self_attn.v_proj.weight"), vec![HD, H], 0.05);
                b.add(format!("{p}.self_attn.o_proj.weight"), vec![H, HD], 0.05);
                b.add_c(format!("{p}.self_attn.q_norm.weight"), vec![HD], 0.5);
                b.add_c(format!("{p}.self_attn.k_norm.weight"), vec![HD], 0.5);
            }
            b.add(format!("{p}.mlp.gate.weight"), vec![E, H], 0.05);
            b.add(
                format!("{p}.mlp.shared_expert_gate.weight"),
                vec![1, H],
                0.05,
            );
            b.add(
                format!("{p}.mlp.shared_expert.gate_proj.weight"),
                vec![MI, H],
                0.05,
            );
            b.add(
                format!("{p}.mlp.shared_expert.up_proj.weight"),
                vec![MI, H],
                0.05,
            );
            b.add(
                format!("{p}.mlp.shared_expert.down_proj.weight"),
                vec![H, MI],
                0.05,
            );
            for e in 0..E {
                b.seed += 3;
                experts.insert(
                    (l, e),
                    (det(2 * MI * H, b.seed, 0.05), det(H * MI, b.seed + 1, 0.05)),
                );
            }
        }
        b.add_c(
            "model.hyper_connection_mixer.hc_norm.weight".into(),
            vec![T],
            0.5,
        );
        b.add(
            "model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            vec![LR, T],
            0.05,
        );
        b.add(
            "model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            vec![T, LR],
            0.05,
        );
        // MTP draft layer weights.
        b.add_c("mtp.pre_fc_norm_embedding.weight".into(), vec![H], 0.5);
        b.add_c("mtp.pre_fc_norm_hidden.weight".into(), vec![T], 0.5);
        b.add("mtp.fc_embedding.weight".into(), vec![H, H], 0.05);
        b.add("mtp.fc_hidden.weight".into(), vec![H, H], 0.05);
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            b.add_c(format!("mtp.layers.0.{hc}.hc_norm.weight"), vec![T], 0.5);
            b.add(
                format!("mtp.layers.0.{hc}.input_mix_weight_down.weight"),
                vec![LR, T],
                0.05,
            );
            b.add(
                format!("mtp.layers.0.{hc}.input_mix_weight_up.weight"),
                vec![T, LR],
                0.05,
            );
            b.add(
                format!("mtp.layers.0.{hc}.block_inject_weight.weight"),
                vec![S, T],
                0.05,
            );
        }
        b.add_c(
            "mtp.hyper_connection_mixer.hc_norm.weight".into(),
            vec![T],
            0.5,
        );
        b.add(
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            vec![LR, T],
            0.05,
        );
        b.add(
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            vec![T, LR],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.q_proj.weight".into(),
            vec![2 * HD, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.k_proj.weight".into(),
            vec![HD, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.v_proj.weight".into(),
            vec![HD, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.self_attn.o_proj.weight".into(),
            vec![H, HD],
            0.05,
        );
        b.add_c("mtp.layers.0.self_attn.q_norm.weight".into(), vec![HD], 0.5);
        b.add_c("mtp.layers.0.self_attn.k_norm.weight".into(), vec![HD], 0.5);
        b.add("mtp.layers.0.mlp.gate.weight".into(), vec![E, H], 0.05);
        b.add(
            "mtp.layers.0.mlp.shared_expert_gate.weight".into(),
            vec![1, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight".into(),
            vec![MI, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.shared_expert.up_proj.weight".into(),
            vec![MI, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.shared_expert.down_proj.weight".into(),
            vec![H, MI],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.experts.gate_up_proj".into(),
            vec![E, 2 * MI, H],
            0.05,
        );
        b.add(
            "mtp.layers.0.mlp.experts.down_proj".into(),
            vec![E, H, MI],
            0.05,
        );

        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let src: Arc<dyn Qwen4Source> = Arc::new(MiniMtpSource {
            tensors: b.tensors,
            experts,
        });
        let opts = Qwen4PagedOptions {
            f16_weights: false,
            positions: 11,
            draft: true,
            draft_depth: 3,
            ..Qwen4PagedOptions::default()
        };
        let dev_model =
            Qwen4PagedModel::load(ctx.clone(), &engine, cfg.clone(), src.clone(), opts).unwrap();
        assert!(dev_model.gpu_embed.is_some());
        let mut host_model = Qwen4PagedModel::load(ctx.clone(), &engine, cfg, src, opts).unwrap();
        host_model.embed =
            super::EmbedStore::Host(std::sync::Mutex::new(super::EmbeddingRows::default()));
        host_model.gpu_embed = None;

        let limits = CacheLimits {
            bytes: 32 << 20,
            context: 11,
            chunk: 11,
            dtype: DType::FP32,
            max_states: Some(8),
        };
        let draft_for = |model: &Qwen4PagedModel| {
            let mut cache = Conversations::new(model, &engine, limits).unwrap();
            let mut sa = cache.begin(&engine, &[2, 4, 6], 11).unwrap().sequence;
            let mut sb = cache.begin(&engine, &[3, 5, 7], 11).unwrap().sequence;
            let mut parts = [
                Part {
                    sequence: &mut sa,
                    ids: &[2, 4, 6],
                    logits: Wanted::Last,
                },
                Part {
                    sequence: &mut sb,
                    ids: &[3, 5, 7],
                    logits: Wanted::Last,
                },
            ];
            let _ = cache.run(model, &engine, &mut parts).unwrap();
            cache.advance(&mut sa, &[2, 4, 6]).unwrap();
            cache.advance(&mut sb, &[3, 5, 7]).unwrap();
            let pass = cache
                .draft(model, &engine, &mut [(&mut sa, 8), (&mut sb, 9)])
                .unwrap();
            assert_eq!(pass.included, vec![0, 1]);
            assert_eq!(pass.tensors.len(), 3);
            let refs: Vec<&UnifiedTensor> = pass.tensors.iter().collect();
            let read = pollster::block_on(UnifiedTensor::read_many(&ctx, &refs)).unwrap();
            let props = pass.choose(model, &[8, 9], &read);
            cache.finish(sa);
            cache.finish(sb);
            props
        };
        let want = draft_for(&dev_model);
        let got = draft_for(&host_model);
        assert_eq!(want.len(), 2);
        assert_eq!(want[0].len(), 3);
        assert_eq!(want[1].len(), 3);
        assert_eq!(
            got, want,
            "host-row MTP drafting must match GPU embed table"
        );
    }
}
