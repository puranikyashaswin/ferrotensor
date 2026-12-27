//! Rotary embeddings and fused (flash) attention.

use super::decode_split::DecodeShape;
use super::flash_coop::{Rope, Shape};
use super::{grid, groups64, uniform, Arg, ComputeEngine, Params, Scratch};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::Arc;

/// The inverse frequency of each rotation pair (`head_dim / 2` of them) of a
/// scaled RoPE such as Llama 3's, in place of `theta^(-2 i / head_dim)`.
///
/// Every kernel that rotates takes this table when the model has one: the
/// scalar `rope` kernels read the device copy, and the flash attention
/// kernels that rotate as they load build their cosine and sine table from
/// the host copy. Cloning is cheap.
#[derive(Debug, Clone)]
pub struct RopeFreqs {
    host: Arc<[f32]>,
    pub(super) device: UnifiedTensor,
    head_dim: usize,
}

/// A table of inverse frequencies that does not fit the head size it was
/// made for: a head of `head_dim` has `head_dim / 2` rotation pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RopeTableError {
    /// Entries in the table.
    pub len: usize,
    /// The head size it was meant for.
    pub head_dim: usize,
}

impl std::fmt::Display for RopeTableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a RoPE table of {} inverse frequencies does not fit head_dim {}: a head needs {}",
            self.len,
            self.head_dim,
            self.head_dim / 2
        )
    }
}

impl std::error::Error for RopeTableError {}

impl RopeFreqs {
    /// The table `values` (one inverse frequency per rotation pair) on `ctx`,
    /// for heads of `head_dim` values.
    ///
    /// # Errors
    ///
    /// [`RopeTableError`] when `values` does not hold `head_dim / 2` entries,
    /// which would rotate by wrong angles without any other sign.
    pub fn new(ctx: &WgpuContext, values: &[f32], head_dim: usize) -> Result<Self, RopeTableError> {
        let table = Self {
            host: values.into(),
            device: UnifiedTensor::new(ctx, values, &[values.len()]),
            head_dim,
        };
        table.check(head_dim)?;
        Ok(table)
    }

    /// The inverse frequencies, one per rotation pair.
    pub fn values(&self) -> &[f32] {
        &self.host
    }

    /// Whether this table fits heads of `head_dim` values.
    ///
    /// # Errors
    ///
    /// [`RopeTableError`] when it does not.
    pub fn check(&self, head_dim: usize) -> Result<(), RopeTableError> {
        if head_dim == 0 || self.head_dim != head_dim || self.host.len() * 2 != head_dim {
            return Err(RopeTableError {
                len: self.host.len(),
                head_dim,
            });
        }
        Ok(())
    }
}

/// Query or key rows per workgroup of the attention kernels (`FA_TILE_Q` and `FAB_ROWS` in WGSL).
const ATTENTION_ROWS: u32 = 16;

impl ComputeEngine {
    /// Rotate-half RoPE (theta 10000) applied in place.
    ///
    /// `tensor` is `[batch, seq, ...]`, `[seq, hidden]` or a single token
    /// `[hidden]`; every head vector of token `s` gets position `pos + s`.
    pub fn rope(&self, ctx: &WgpuContext, tensor: &UnifiedTensor, head_dim: usize, pos: usize) {
        self.rope_theta(ctx, tensor, head_dim, pos, 10000.0);
    }

    /// [`rope`](Self::rope) with base frequency `theta` (the `rope_theta` of
    /// a Hugging Face config, e.g. 100000 for SmolLM2).
    pub fn rope_theta(
        &self,
        ctx: &WgpuContext,
        tensor: &UnifiedTensor,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        self.rotate(ctx, (tensor, None), head_dim, pos, (theta, None), false);
    }

    /// [`rope_theta`](Self::rope_theta) with the inverse frequency of each
    /// rotation pair taken from `inv_freq` instead of derived from `theta`;
    /// `None` is `rope_theta`. Scaled RoPE (Llama 3) supplies its table here.
    pub fn rope_freqs(
        &self,
        ctx: &WgpuContext,
        tensor: &UnifiedTensor,
        head_dim: usize,
        pos: usize,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
    ) {
        self.rotate(ctx, (tensor, None), head_dim, pos, (theta, inv_freq), false);
    }

    /// The inverse of [`rope_theta`](Self::rope_theta), in place: rotates by
    /// the negated angles. RoPE is a rotation, so this is also its backward
    /// pass (the gradient of a rotation is the transposed rotation).
    pub fn rope_theta_inverse(
        &self,
        ctx: &WgpuContext,
        tensor: &UnifiedTensor,
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        self.rotate(ctx, (tensor, None), head_dim, pos, (theta, None), true);
    }

    /// The inverse of [`rope_freqs`](Self::rope_freqs), in place.
    pub fn rope_freqs_inverse(
        &self,
        ctx: &WgpuContext,
        tensor: &UnifiedTensor,
        head_dim: usize,
        pos: usize,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
    ) {
        self.rotate(ctx, (tensor, None), head_dim, pos, (theta, inv_freq), true);
    }

    /// [`rope_theta`](Self::rope_theta) of `input` written to `out` (same
    /// shape), leaving `input` as it is.
    pub fn rope_theta_to(
        &self,
        ctx: &WgpuContext,
        (input, out): (&UnifiedTensor, &UnifiedTensor),
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        self.rotate(ctx, (input, Some(out)), head_dim, pos, (theta, None), false);
    }

    /// [`rope_freqs`](Self::rope_freqs) of `input` written to `out` (same
    /// shape), leaving `input` as it is.
    pub fn rope_freqs_to(
        &self,
        ctx: &WgpuContext,
        (input, out): (&UnifiedTensor, &UnifiedTensor),
        head_dim: usize,
        pos: usize,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
    ) {
        self.rotate(
            ctx,
            (input, Some(out)),
            head_dim,
            pos,
            (theta, inv_freq),
            false,
        );
    }

    /// [`rope_theta_inverse`](Self::rope_theta_inverse) of `input` written
    /// to `out` (same shape), leaving `input` as it is.
    pub fn rope_theta_inverse_to(
        &self,
        ctx: &WgpuContext,
        (input, out): (&UnifiedTensor, &UnifiedTensor),
        head_dim: usize,
        pos: usize,
        theta: f32,
    ) {
        self.rotate(ctx, (input, Some(out)), head_dim, pos, (theta, None), true);
    }

    /// [`rope_freqs_inverse`](Self::rope_freqs_inverse) of `input` written
    /// to `out` (same shape), leaving `input` as it is.
    pub fn rope_freqs_inverse_to(
        &self,
        ctx: &WgpuContext,
        (input, out): (&UnifiedTensor, &UnifiedTensor),
        head_dim: usize,
        pos: usize,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
    ) {
        self.rotate(
            ctx,
            (input, Some(out)),
            head_dim,
            pos,
            (theta, inv_freq),
            true,
        );
    }

    /// [`rope_freqs_to`](Self::rope_freqs_to) for rows that a segment table
    /// cuts into sequences (see [`segment_mask`]): each row is rotated by its
    /// place inside its own segment, so every sequence starts at position 0.
    /// `input` and `out` hold one row of `heads * head_dim` for each entry of
    /// the `[batch, positions, 2]` table, batch row after batch row, and `heads`
    /// comes from the last dimension of `input`. `inverse` rotates back, which
    /// is the backward pass.
    ///
    /// # Panics
    /// When the sizes do not fit the table, or `inv_freq` was made for another
    /// head size.
    pub fn rope_segments_to(
        &self,
        ctx: &WgpuContext,
        (input, out): (&UnifiedTensor, &UnifiedTensor),
        head_dim: usize,
        segments: &UnifiedTensor,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
        inverse: bool,
    ) {
        if let Some(table) = inv_freq {
            assert!(
                table.check(head_dim).is_ok(),
                "the RoPE table was made for head_dim {}, not {head_dim}",
                table.head_dim
            );
        }
        // Segment bounds count from the start of their batch row.
        let positions = segments.shape.get(1).copied().unwrap_or(0);
        let rows = segments.shape.first().copied().unwrap_or(0) * positions;
        let width = input.shape.last().copied().unwrap_or(0);
        let heads = width / head_dim.max(1);
        let total: usize = input.shape.iter().product();
        assert!(
            is_segment_table(segments)
                && heads * head_dim == width
                && rows * width == total
                && out.shape.iter().product::<usize>() == total,
            "a segment table {:?} does not fit rows {:?} and {:?} of head_dim {head_dim}",
            segments.shape,
            input.shape,
            out.shape
        );
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                head_dim as u32,
                heads as u32,
                rows as u32,
                inverse as u32,
                theta.to_bits(),
                u32::from(inv_freq.is_some()),
                positions as u32,
                0,
            ]),
        );
        let table = match inv_freq {
            Some(f) => f.device.buffer(),
            None => self.rope_stub(ctx),
        };
        self.run(
            ctx,
            &self.rope_segments,
            &[
                (0, input.buffer()),
                (1, out.buffer()),
                (2, table),
                (3, segments.buffer()),
                (4, &params),
            ],
            groups64(total / 2),
        );
    }

    /// Shared body of the rotations above: in place, or into `out` when it
    /// is given. A table in `inv_freq` replaces the angles derived from
    /// `theta`.
    fn rotate(
        &self,
        ctx: &WgpuContext,
        (tensor, out): (&UnifiedTensor, Option<&UnifiedTensor>),
        head_dim: usize,
        pos: usize,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
        inverse: bool,
    ) {
        if let Some(table) = inv_freq {
            assert!(
                table.check(head_dim).is_ok(),
                "the RoPE table was made for head_dim {}, not {head_dim}",
                table.head_dim
            );
        }
        let (seq_len, tokens) = match tensor.shape.len() {
            0 | 1 => (1, 1),
            2 => (tensor.shape[0], tensor.shape[0]),
            _ => (tensor.shape[1], tensor.shape[0] * tensor.shape[1]),
        };
        let total = tensor.shape.iter().product::<usize>();
        let heads = total / (tokens * head_dim).max(1);
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                head_dim as u32,
                seq_len as u32,
                pos as u32,
                heads as u32,
                theta.to_bits(),
                inverse as u32,
                // Nonzero: read the inverse frequencies from the table.
                u32::from(inv_freq.is_some()),
                0,
            ]),
        );
        let pairs = tensor.shape.iter().product::<usize>() / 2;
        // The kernels declare the table always; an unused binding gets the
        // engine's one stub, a plain buffer so the dispatch keeps its cached
        // bind group.
        let table = match inv_freq {
            Some(f) => f.device.buffer(),
            None => self.rope_stub(ctx),
        };
        match out {
            None => self.run(
                ctx,
                &self.rope,
                &[(0, tensor.buffer()), (1, table), (2, &params)],
                groups64(pairs),
            ),
            Some(out) => self.run(
                ctx,
                &self.rope_out,
                &[
                    (0, tensor.buffer()),
                    (1, out.buffer()),
                    (2, table),
                    (3, &params),
                ],
                groups64(pairs),
            ),
        }
    }

    /// Single-head attention: `q`, `k`, `v`, `out` are `[seq_len, head_dim]`.
    ///
    /// Runs the v2 kernel on `[1, seq_len, 1, head_dim]` views of the inputs.
    pub fn flash_attention(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        causal: bool,
    ) {
        let [q4, k4, v4, o4] = [q, k, v, out].map(single_head_view);
        self.flash_attention_v2(ctx, &q4, &k4, &v4, &o4, causal, 0.0, 0, None);
    }

    /// Fused attention forward pass with grouped-query attention, causal
    /// masking, an optional additive mask and attention dropout.
    ///
    /// * `q`, `out` - `[batch, seq_q, num_heads, head_dim]`
    /// * `k`, `v` - `[batch, seq_k, num_kv_heads, head_dim]`; `num_heads`
    ///   must be a multiple of `num_kv_heads`
    /// * `causal` - key `j` is visible to query `i` only when `j <= i`
    /// * `dropout_prob`, `seed` - attention dropout; pass `0.0` to disable
    /// * `mask` - additive mask `[batch, heads, seq_q, seq_k]`, where size-1
    ///   dimensions broadcast, or a segment table from [`segment_mask`]
    ///
    /// `head_dim` must be at most 128. See
    /// [`flash_attention_v2_with`](Self::flash_attention_v2_with) for
    /// KV-cache offsets and sliding windows.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_v2(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        causal: bool,
        dropout_prob: f32,
        seed: u64,
        mask: Option<&UnifiedTensor>,
    ) {
        let opts = AttentionOptions {
            causal,
            dropout_prob,
            seed,
            ..AttentionOptions::default()
        };
        self.flash_attention_v2_with(ctx, q, k, v, out, &opts, mask);
    }

    /// [`flash_attention_v2`](Self::flash_attention_v2) with every option.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_v2_with(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
    ) {
        self.attention_forward(ctx, q, k, v, out, None, opts, mask, None);
    }

    /// [`flash_attention_v2_with`](Self::flash_attention_v2_with) that also
    /// saves each query row's log-sum-exp for
    /// [`flash_attention_v2_backward_with_stats`](Self::flash_attention_v2_backward_with_stats).
    ///
    /// `stats` is an `f32` tensor of `batch * num_heads * seq_q * 2`
    /// elements (e.g. shaped `[batch, num_heads, seq_q, 2]`). Element
    /// `2 * row + 1`, with `row = (b * num_heads + h) * seq_q + i`, receives
    /// the log-sum-exp of that row's scores; the backward pass uses element
    /// `2 * row` as scratch.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flash_attention_v2_with plus the stats output"
    )]
    pub fn flash_attention_v2_with_stats(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        stats: &UnifiedTensor,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
    ) {
        self.attention_forward(ctx, q, k, v, out, Some(stats), opts, mask, None);
    }

    /// [`flash_attention_v2_with_stats`](Self::flash_attention_v2_with_stats)
    /// on RoPE-rotated queries and keys, rotating them inside the kernel.
    ///
    /// `q` and `k` are the tensors before RoPE; row `i` of either is
    /// rotated as position `pos + i` with base frequency `theta` (or the
    /// inverse frequencies of `inv_freq` when a table is given), the same
    /// rotate-half rotation as [`rope_freqs`](Self::rope_freqs), and the
    /// result is that of calling `rope_freqs` on both and then
    /// [`flash_attention_v2_with_stats`](Self::flash_attention_v2_with_stats).
    /// The caller keeps `q` and `k` un-rotated, and
    /// [`flash_attention_v2_rope_backward_with_stats`](Self::flash_attention_v2_rope_backward_with_stats)
    /// gives the gradients with respect to them. A call the cooperative
    /// kernels do not take rotates copies first. `stats` is as there; `None`
    /// saves no log-sum-exp.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flash_attention_v2_with_stats plus the rotation"
    )]
    pub fn flash_attention_v2_rope_with_stats(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        stats: Option<&UnifiedTensor>,
        opts: &AttentionOptions,
        (theta, pos, inv_freq): (f32, u32, Option<&RopeFreqs>),
    ) {
        let rope = Some(Rope {
            theta,
            pos,
            inv_freq,
        });
        self.attention_forward(ctx, q, k, v, out, stats, opts, None, rope);
    }

    /// [`flash_attention_v2_rope_with_stats`](Self::flash_attention_v2_rope_with_stats)
    /// for sequences packed end to end: `segments` is the `[batch, seq, 2]`
    /// table of [`segment_mask`] over the rows of `q` and `k`, a query sees
    /// only the keys of its own sequence, and each row is rotated by its place
    /// inside it, so every sequence starts at position 0. The result is that
    /// of [`rope_segments_to`](Self::rope_segments_to) on `q` and `k` and then
    /// [`flash_attention_v2_with_stats`](Self::flash_attention_v2_with_stats)
    /// with `segments` as its mask.
    /// [`flash_attention_v2_rope_segments_backward_with_stats`](Self::flash_attention_v2_rope_segments_backward_with_stats)
    /// gives the gradients with respect to the un-rotated `q` and `k`.
    ///
    /// # Panics
    /// When `opts.causal_offset` is not 0, `q` and `k` have other row counts,
    /// or `segments` is not a table over them.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flash_attention_v2_rope_with_stats plus the table"
    )]
    pub fn flash_attention_v2_rope_segments_with_stats(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        stats: Option<&UnifiedTensor>,
        opts: &AttentionOptions,
        segments: &UnifiedTensor,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
    ) {
        check_rope_segments(q, k, segments, opts);
        let rope = Some(Rope {
            theta,
            pos: 0,
            inv_freq,
        });
        let mask = Some(segments);
        self.attention_forward(ctx, q, k, v, out, stats, opts, mask, rope);
    }

    /// Attention over a key-value cache kept in f16 (see
    /// [`kv_store_f16`](Self::kv_store_f16)); `q` and `out` are f32.
    // The split decode kernel reads the f16 cache as it is. Every other call
    // (many queries, a mask, saved statistics, dropout, a device that cannot
    // build the kernel) widens the rows it can see to f32 and runs the f32
    // route, so a cache that is f16 never changes what a call computes beyond
    // the rounding already in the cache.
    fn attention_over_f16_cache(
        &self,
        ctx: &WgpuContext,
        [q, k, v, out]: [&UnifiedTensor; 4],
        stats: Option<&UnifiedTensor>,
        opts: &AttentionOptions,
        (mask, rope): (Option<&UnifiedTensor>, Option<Rope<'_>>),
    ) {
        assert!(
            k.dtype == DType::FP16 && v.dtype == DType::FP16 && k.shape == v.shape,
            "an f16 cache needs k and v both f16 and shaped alike, got {:?} {:?} and {:?} {:?}",
            k.dtype,
            k.shape,
            v.dtype,
            v.shape
        );
        let dims = AttentionDims::new(q, k);
        if dims.seq_q == 1
            && stats.is_none()
            && mask.is_none()
            && rope.is_none()
            && opts.dropout_prob <= 0.0
            && self.flash_decode_split(
                ctx,
                DecodeShape {
                    batch: dims.batch,
                    heads: dims.heads,
                    kv_heads: dims.kv_heads,
                    head_dim: dims.head_dim,
                    seq_k: dims.seq_k,
                },
                [q, k, v, out],
                opts,
                None,
            )
        {
            return;
        }
        // The last key any query can see is at `causal_offset + seq_q - 1`, so
        // later rows are not widened. A mask or a rotation indexes all rows.
        let seq_k = k.shape[1];
        let rows = if mask.is_none() && rope.is_none() && opts.causal {
            seq_k
                .min((opts.causal_offset as usize).saturating_add(dims.seq_q as usize))
                .max(1)
        } else {
            seq_k
        };
        let (k32, v32) = widen_or_panic(self.widen_pair(ctx, [k, v], rows));
        self.attention_forward(ctx, q, &k32, &v32, out, stats, opts, mask, rope);
    }

    /// The first `rows` rows of two f16 caches, as f32 tensors.
    fn widen_pair(
        &self,
        ctx: &WgpuContext,
        [k, v]: [&UnifiedTensor; 2],
        rows: usize,
    ) -> Result<(UnifiedTensor, UnifiedTensor), String> {
        let k32 = self.kv_widen_f16(ctx, k, rows)?;
        let v32 = self.kv_widen_f16(ctx, v, rows)?;
        Ok((k32, v32))
    }

    /// Shared body of the forward entry points; `stats`, when given,
    /// receives the per-row log-sum-exp, and `rope` rotates `q` and `k`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per kernel binding and option"
    )]
    fn attention_forward(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        stats: Option<&UnifiedTensor>,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
        rope: Option<Rope<'_>>,
    ) {
        if k.dtype == DType::FP16 || v.dtype == DType::FP16 {
            self.attention_over_f16_cache(ctx, [q, k, v, out], stats, opts, (mask, rope));
            return;
        }
        let dims = AttentionDims::new(q, k);
        if let Some(table) = rope.and_then(|r| r.inv_freq) {
            assert!(
                table.check(dims.head_dim as usize).is_ok(),
                "the RoPE table was made for head_dim {}, not {}",
                table.head_dim,
                dims.head_dim
            );
        }
        if let Some(s) = stats {
            dims.check_stats(s);
        }
        if let Some(r) = rope {
            if !self.flash_coop_routes(dims.shape(), opts, mask) {
                // Only the cooperative kernels rotate in place of the load:
                // the others get rotated copies.
                let segments = mask.filter(|m| is_segment_table(m));
                let (q_rot, k_rot) = self.rotated_copies(ctx, q, k, r, segments);
                self.attention_forward(ctx, &q_rot, &k_rot, v, out, stats, opts, mask, None);
                return;
            }
        }
        // One query against a cache, with no mask, dropout, stats or rotation,
        // runs split over the keys when the split kernels can take it; the
        // kernels below stay for everything else.
        if dims.seq_q == 1
            && stats.is_none()
            && mask.is_none()
            && rope.is_none()
            && opts.dropout_prob <= 0.0
            && self.flash_decode_split(
                ctx,
                DecodeShape {
                    batch: dims.batch,
                    heads: dims.heads,
                    kv_heads: dims.kv_heads,
                    head_dim: dims.head_dim,
                    seq_k: dims.seq_k,
                },
                [q, k, v, out],
                opts,
                None,
            )
        {
            return;
        }
        let params = dims.params(ctx, opts, mask, (stats.is_some(), rope.is_some()));
        let mask_buf = mask.map_or_else(|| self.stub_read(ctx), UnifiedTensor::buffer);
        // One query (decoding) gets a kernel whose threads split the keys;
        // the other gives each query 8 of its 128 threads and leaves 120 idle.
        // Only the many-query kernel writes stats, so a one-query training
        // call takes it and decoding is unchanged.
        // The one-query kernel reads no segment table.
        if dims.seq_q == 1 && stats.is_none() && !mask.is_some_and(is_segment_table) {
            self.run(
                ctx,
                &self.flash_attn_decode,
                &[
                    (0, q.buffer()),
                    (1, k.buffer()),
                    (2, v.buffer()),
                    (3, out.buffer()),
                    (4, &params),
                    (5, mask_buf),
                ],
                (1, 1, dims.batch * dims.heads),
            );
            return;
        }
        let stats_buf = stats.map_or_else(|| self.stub_rw_a(ctx), UnifiedTensor::buffer);
        let shape = dims.shape();
        if self.flash_coop_routes(shape, opts, mask) {
            // A mask the cooperative kernels take is a segment table.
            let params = (&params, rope, mask);
            self.flash_coop_forward(ctx, shape, [q, k, v, out], stats_buf, params);
            return;
        }
        self.run(
            ctx,
            &self.flash_attn_v2,
            &[
                (0, q.buffer()),
                (1, k.buffer()),
                (2, v.buffer()),
                (3, out.buffer()),
                (4, &params),
                (5, mask_buf),
                (6, stats_buf),
            ],
            (
                1,
                dims.seq_q.div_ceil(ATTENTION_ROWS),
                dims.batch * dims.heads,
            ),
        );
    }

    /// Single-head attention backward pass for `[seq_len, head_dim]` tensors.
    /// Writes (does not accumulate into) `grad_q`, `grad_k` and `grad_v`.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_backward(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        grad_q: &UnifiedTensor,
        grad_k: &UnifiedTensor,
        grad_v: &UnifiedTensor,
        causal: bool,
    ) {
        let views = [q, k, v, out, grad_out, grad_q, grad_k, grad_v].map(single_head_view);
        let [q4, k4, v4, o4, go4, gq4, gk4, gv4] = &views;
        self.flash_attention_v2_backward(ctx, q4, k4, v4, o4, go4, gq4, gk4, gv4, causal);
    }

    /// Backward pass of [`flash_attention_v2`](Self::flash_attention_v2)
    /// without mask or dropout. See
    /// [`flash_attention_v2_backward_with`](Self::flash_attention_v2_backward_with).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_v2_backward(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        grad_q: &UnifiedTensor,
        grad_k: &UnifiedTensor,
        grad_v: &UnifiedTensor,
        causal: bool,
    ) {
        let opts = AttentionOptions {
            causal,
            ..AttentionOptions::default()
        };
        self.flash_attention_v2_backward_with(
            ctx, q, k, v, out, grad_out, grad_q, grad_k, grad_v, &opts, None,
        );
    }

    /// Backward pass of [`flash_attention_v2`](Self::flash_attention_v2).
    ///
    /// `out` is the forward output for the same inputs; `opts` and `mask`
    /// must match the forward call (dropout decisions are regenerated from
    /// `opts.seed`). Writes `grad_q`, `grad_k` and
    /// `grad_v` (same shapes as `q`, `k`, `v`); no gradient is produced for
    /// the mask.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attention_v2_backward_with(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        grad_q: &UnifiedTensor,
        grad_k: &UnifiedTensor,
        grad_v: &UnifiedTensor,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
    ) {
        let grads = [grad_q, grad_k, grad_v];
        self.attention_backward(ctx, q, k, v, out, grad_out, grads, None, opts, mask, None);
    }

    /// [`flash_attention_v2_backward_with`](Self::flash_attention_v2_backward_with)
    /// that reads the log-sum-exp saved by
    /// [`flash_attention_v2_with_stats`](Self::flash_attention_v2_with_stats)
    /// instead of recomputing it from the scores.
    ///
    /// `stats` is the tensor that forward call filled; its scratch half is
    /// overwritten.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flash_attention_v2_backward_with plus the saved stats"
    )]
    pub fn flash_attention_v2_backward_with_stats(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        grad_q: &UnifiedTensor,
        grad_k: &UnifiedTensor,
        grad_v: &UnifiedTensor,
        stats: &UnifiedTensor,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
    ) {
        let grads = [grad_q, grad_k, grad_v];
        self.attention_backward(
            ctx,
            q,
            k,
            v,
            out,
            grad_out,
            grads,
            Some(stats),
            opts,
            mask,
            None,
        );
    }

    /// Backward pass of
    /// [`flash_attention_v2_rope_with_stats`](Self::flash_attention_v2_rope_with_stats).
    ///
    /// `q` and `k` are the un-rotated tensors that call took, `out` and
    /// `stats` what it wrote, and `(theta, pos, inv_freq)` the same triple. `grad_q` and
    /// `grad_k` are the gradients with respect to the un-rotated `q` and `k`,
    /// so the transposed rotation is already applied. `grad_v` is as in
    /// [`flash_attention_v2_backward_with_stats`](Self::flash_attention_v2_backward_with_stats).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flash_attention_v2_backward_with_stats plus the rotation"
    )]
    pub fn flash_attention_v2_rope_backward_with_stats(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        grads: [&UnifiedTensor; 3],
        stats: &UnifiedTensor,
        opts: &AttentionOptions,
        (theta, pos, inv_freq): (f32, u32, Option<&RopeFreqs>),
    ) {
        let rope = Some(Rope {
            theta,
            pos,
            inv_freq,
        });
        self.attention_backward(
            ctx,
            q,
            k,
            v,
            out,
            grad_out,
            grads,
            Some(stats),
            opts,
            None,
            rope,
        );
    }

    /// Backward pass of
    /// [`flash_attention_v2_rope_segments_with_stats`](Self::flash_attention_v2_rope_segments_with_stats):
    /// [`flash_attention_v2_rope_backward_with_stats`](Self::flash_attention_v2_rope_backward_with_stats)
    /// over the same segment table.
    ///
    /// # Panics
    /// As the forward pass.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flash_attention_v2_rope_backward_with_stats plus the table"
    )]
    pub fn flash_attention_v2_rope_segments_backward_with_stats(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        grads: [&UnifiedTensor; 3],
        stats: &UnifiedTensor,
        opts: &AttentionOptions,
        segments: &UnifiedTensor,
        (theta, inv_freq): (f32, Option<&RopeFreqs>),
    ) {
        check_rope_segments(q, k, segments, opts);
        let rope = Some(Rope {
            theta,
            pos: 0,
            inv_freq,
        });
        self.attention_backward(
            ctx,
            q,
            k,
            v,
            out,
            grad_out,
            grads,
            Some(stats),
            opts,
            Some(segments),
            rope,
        );
    }

    /// `q` and `k` rotated by `rope` into new tensors, for the kernels that
    /// do not rotate as they load.
    fn rotated_copies(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        rope: Rope<'_>,
        segments: Option<&UnifiedTensor>,
    ) -> (UnifiedTensor, UnifiedTensor) {
        let q_rot = UnifiedTensor::empty_with_dtype(ctx, &q.shape, q.dtype);
        let k_rot = UnifiedTensor::empty_with_dtype(ctx, &k.shape, k.dtype);
        self.rotate_heads(ctx, (q, &q_rot), rope, segments, false);
        self.rotate_heads(ctx, (k, &k_rot), rope, segments, false);
        (q_rot, k_rot)
    }

    /// Rotates `[batch, seq, heads, head_dim]` rows of q or k into `out` as
    /// `rope` says, or back with `inverse` (the backward pass). With
    /// `segments` each row is rotated at its place in its own sequence.
    fn rotate_heads(
        &self,
        ctx: &WgpuContext,
        (input, out): (&UnifiedTensor, &UnifiedTensor),
        rope: Rope<'_>,
        segments: Option<&UnifiedTensor>,
        inverse: bool,
    ) {
        let head_dim = input.shape.last().copied().unwrap_or(1);
        let theta = (rope.theta, rope.inv_freq);
        let pos = rope.pos as usize;
        match segments {
            Some(table) => {
                // One table entry per row, with all its heads side by side.
                let by_row = |t: &UnifiedTensor| {
                    let rows = t.shape.iter().take(2).product::<usize>();
                    let width = t.shape.iter().skip(2).product::<usize>();
                    t.reshaped(&[rows, width])
                };
                let (input, out) = (by_row(input), by_row(out));
                self.rope_segments_to(ctx, (&input, &out), head_dim, table, theta, inverse);
            }
            None if inverse => {
                self.rope_freqs_inverse_to(ctx, (input, out), head_dim, pos, theta);
            }
            None => self.rope_freqs_to(ctx, (input, out), head_dim, pos, theta),
        }
    }

    /// Shared body of the backward entry points; without `saved` stats the
    /// kernel recomputes each row's log-sum-exp, and `rope` says `q` and `k`
    /// are un-rotated.
    #[expect(
        clippy::too_many_arguments,
        reason = "one argument per kernel binding and option"
    )]
    fn attention_backward(
        &self,
        ctx: &WgpuContext,
        q: &UnifiedTensor,
        k: &UnifiedTensor,
        v: &UnifiedTensor,
        out: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        [grad_q, grad_k, grad_v]: [&UnifiedTensor; 3],
        saved: Option<&UnifiedTensor>,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
        rope: Option<Rope<'_>>,
    ) {
        let dims = AttentionDims::new(q, k);
        if let Some(table) = rope.and_then(|r| r.inv_freq) {
            assert!(
                table.check(dims.head_dim as usize).is_ok(),
                "the RoPE table was made for head_dim {}, not {}",
                table.head_dim,
                dims.head_dim
            );
        }
        if let Some(s) = saved {
            dims.check_stats(s);
        }
        // The cooperative kernels need the saved log-sum-exp.
        let shape = dims.shape();
        let coop = saved.is_some() && self.flash_coop_routes(shape, opts, mask);
        if let Some(r) = rope {
            if !coop {
                // The other kernels see rotated copies, and what they write
                // for Q and K is the gradient of the rotated tensors: the
                // transposed rotation turns it into the gradient of the
                // un-rotated ones.
                let segments = mask.filter(|m| is_segment_table(m));
                let (q_rot, k_rot) = self.rotated_copies(ctx, q, k, r, segments);
                let gq = UnifiedTensor::empty_with_dtype(ctx, &grad_q.shape, grad_q.dtype);
                let gk = UnifiedTensor::empty_with_dtype(ctx, &grad_k.shape, grad_k.dtype);
                let grads = [&gq, &gk, grad_v];
                self.attention_backward(
                    ctx, &q_rot, &k_rot, v, out, grad_out, grads, saved, opts, mask, None,
                );
                self.rotate_heads(ctx, (&gq, grad_q), r, segments, true);
                self.rotate_heads(ctx, (&gk, grad_k), r, segments, true);
                return;
            }
        }
        // With grouped-query attention each query head's dK and dV go to a
        // partial that flash_group_sum adds up; with one query head per KV
        // head they go straight to the gradients.
        let group = dims.heads / dims.kv_heads;
        let params = dims.params_bwd(
            ctx,
            opts,
            mask,
            (saved.is_some(), group == 1, rope.is_some()),
        );
        let mask_buf = mask.map_or_else(|| self.stub_read(ctx), UnifiedTensor::buffer);
        // Per (batch, head, query) row: [Delta, LSE].
        let scratch;
        let stats: &dyn Arg = match saved {
            Some(s) => s.buffer(),
            None => {
                let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Flash Bwd Stats"),
                    size: (dims.batch * dims.heads * dims.seq_q).max(1) as u64 * 8,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                // Dropped at the end of this function, before the dispatches run.
                ctx.memory().count_dispatch_buffer(buffer.size());
                scratch = Scratch(buffer);
                &scratch
            }
        };
        let (b, h) = (dims.batch, dims.heads);
        if coop {
            self.flash_coop_dq(
                ctx,
                shape,
                [q, k, v, out, grad_out, grad_q],
                (stats, &params, rope),
                mask,
            );
        } else {
            self.run(
                ctx,
                &self.flash_attn_v2_bw_dq,
                &[
                    (0, q.buffer()),
                    (1, k.buffer()),
                    (2, v.buffer()),
                    (3, out.buffer()),
                    (4, grad_out.buffer()),
                    (5, grad_q.buffer()),
                    (8, &params),
                    (9, mask_buf),
                    (10, stats),
                ],
                (1, dims.seq_q.div_ceil(ATTENTION_ROWS), b * h),
            );
        }
        let dkdv_grid = (1, dims.seq_k.div_ceil(ATTENTION_ROWS), b * h);
        // dK and dV go to `grads`: the gradients themselves, or the
        // per-query-head partials.
        let dkdv = |grads: (&dyn Arg, &dyn Arg)| {
            if coop {
                self.flash_coop_dkdv(
                    ctx,
                    shape,
                    [q, k, v, grad_out],
                    grads,
                    (stats, &params, rope),
                    mask,
                );
                return;
            }
            self.run(
                ctx,
                &self.flash_attn_v2_bw_dkdv,
                &[
                    (0, q.buffer()),
                    (1, k.buffer()),
                    (2, v.buffer()),
                    (4, grad_out.buffer()),
                    (6, grads.0),
                    (7, grads.1),
                    (8, &params),
                    (9, mask_buf),
                    (10, stats),
                ],
                dkdv_grid,
            );
        };
        if group == 1 {
            dkdv((grad_k.buffer(), grad_v.buffer()));
            return;
        }
        // Per-query-head partials, [batch, seq_k, num_heads, head_dim], made for
        // this call like the stats scratch above.
        let partial_size = (b * dims.seq_k * h * dims.head_dim).max(1) as u64 * 4;
        let partial = |label: &'static str| {
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: partial_size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            ctx.memory().count_dispatch_buffer(buffer.size());
            Scratch(buffer)
        };
        let (dk_part, dv_part) = (
            partial("Flash Bwd dK Partial"),
            partial("Flash Bwd dV Partial"),
        );
        dkdv((&dk_part, &dv_part));
        let elements = b * dims.seq_k * dims.kv_heads * dims.head_dim;
        self.run(
            ctx,
            &self.flash_group_sum,
            &[
                (6, grad_k.buffer()),
                (7, grad_v.buffer()),
                (8, &params),
                (11, &dk_part),
                (12, &dv_part),
            ],
            grid(elements.div_ceil(256)),
        );
    }
}

/// Panics unless a rotation over a segment table has `segments` as one, with
/// the queries at offset 0 on the rows of the keys: the rotating kernels read
/// the table at each row of q and k.
fn check_rope_segments(
    q: &UnifiedTensor,
    k: &UnifiedTensor,
    segments: &UnifiedTensor,
    opts: &AttentionOptions,
) {
    assert!(
        is_segment_table(segments) && opts.causal_offset == 0 && q.shape.get(1) == k.shape.get(1),
        "RoPE over a segment table takes queries and keys on the same rows at offset 0, \
         got {:?}, {:?} and a table {:?} at {}",
        q.shape,
        k.shape,
        segments.shape,
        opts.causal_offset
    );
}

/// `[seq, dim]` tensor viewed as `[1, seq, 1, dim]`.
fn single_head_view(t: &UnifiedTensor) -> UnifiedTensor {
    assert_eq!(t.shape.len(), 2, "expected a [seq_len, head_dim] tensor");
    t.reshaped(&[1, t.shape[0], 1, t.shape[1]])
}

/// Shapes of a `[batch, seq, heads, head_dim]` attention call.
struct AttentionDims {
    batch: u32,
    seq_q: u32,
    seq_k: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
}

/// The widened cache, or a panic that names why the f16 cache could not be read.
#[expect(
    clippy::panic,
    reason = "attention returns no Result; a cache that cannot be widened is a caller error"
)]
fn widen_or_panic(
    widened: Result<(UnifiedTensor, UnifiedTensor), String>,
) -> (UnifiedTensor, UnifiedTensor) {
    match widened {
        Ok(pair) => pair,
        Err(e) => panic!("cannot read the f16 key-value cache: {e}"),
    }
}

impl AttentionDims {
    fn new(q: &UnifiedTensor, k: &UnifiedTensor) -> Self {
        assert_eq!(q.shape.len(), 4, "q must be [batch, seq, heads, head_dim]");
        assert_eq!(
            k.shape.len(),
            4,
            "k must be [batch, seq, kv_heads, head_dim]"
        );
        let dims = Self {
            batch: q.shape[0] as u32,
            seq_q: q.shape[1] as u32,
            heads: q.shape[2] as u32,
            head_dim: q.shape[3] as u32,
            seq_k: k.shape[1] as u32,
            kv_heads: k.shape[2] as u32,
        };
        assert!(
            dims.head_dim <= 128,
            "flash attention supports head_dim <= 128, got {}",
            dims.head_dim
        );
        assert!(
            dims.kv_heads > 0 && dims.heads.is_multiple_of(dims.kv_heads),
            "num_heads ({}) must be a multiple of num_kv_heads ({})",
            dims.heads,
            dims.kv_heads
        );
        dims
    }

    /// Panics unless `stats` holds two `f32` values per (batch, head, query) row.
    fn check_stats(&self, stats: &UnifiedTensor) {
        let rows = (self.batch * self.heads * self.seq_q) as usize;
        assert!(
            stats.dtype == DType::FP32 && stats.shape.iter().product::<usize>() == rows * 2,
            "attention stats must be {} f32 values (2 per batch, head and query), got {:?} {:?}",
            rows * 2,
            stats.dtype,
            stats.shape
        );
    }

    fn shape(&self) -> Shape {
        Shape {
            batch: self.batch,
            heads: self.heads,
            seq_q: self.seq_q,
            seq_k: self.seq_k,
            head_dim: self.head_dim,
        }
    }

    fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// Panics unless a segment table has one pair per key position and every
    /// query has a position in it, which the kernels index without a check.
    fn check_segments(&self, mask: Option<&UnifiedTensor>, opts: &AttentionOptions) {
        let Some(table) = mask.filter(|m| is_segment_table(m)) else {
            return;
        };
        let expected = [self.batch as usize, self.seq_k as usize, 2];
        assert!(
            table.dtype == DType::FP32 && table.shape == expected,
            "a segment table for these keys must be f32 {expected:?}, got {:?} {:?}",
            table.dtype,
            table.shape
        );
        assert!(
            u64::from(opts.causal_offset) + u64::from(self.seq_q) <= u64::from(self.seq_k),
            "queries at {}..+{} go past the {} positions of the segment table",
            opts.causal_offset,
            self.seq_q,
            self.seq_k
        );
    }

    /// Uniform for the forward kernel (`FlashV2Params`).
    fn params(
        &self,
        ctx: &WgpuContext,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
        (write_stats, rope): (bool, bool),
    ) -> Params {
        self.check_segments(mask, opts);
        let (has_mask, s) = mask_strides(mask);
        let params: [u32; 20] = [
            self.batch,
            self.heads,
            self.seq_q,
            self.seq_k,
            self.head_dim,
            opts.causal as u32,
            self.scale().to_bits(),
            self.kv_heads,
            opts.dropout_prob.to_bits(),
            opts.seed as u32,
            has_mask,
            opts.causal_offset,
            s[0],
            s[1],
            s[2],
            s[3],
            opts.window,
            (opts.seed >> 32) as u32,
            write_stats as u32,
            rope as u32,
        ];
        uniform(ctx, bytemuck::cast_slice(&params))
    }

    /// Uniform for the backward kernels (`FlashBwdParams`).
    fn params_bwd(
        &self,
        ctx: &WgpuContext,
        opts: &AttentionOptions,
        mask: Option<&UnifiedTensor>,
        (lse_saved, dkv_direct, rope): (bool, bool, bool),
    ) -> Params {
        self.check_segments(mask, opts);
        let (has_mask, s) = mask_strides(mask);
        let params: [u32; 20] = [
            self.batch,
            self.heads,
            self.seq_q,
            self.seq_k,
            self.head_dim,
            self.kv_heads,
            self.scale().to_bits(),
            opts.dropout_prob.to_bits(),
            opts.seed as u32,
            opts.causal as u32,
            has_mask,
            opts.causal_offset,
            s[0],
            s[1],
            s[2],
            s[3],
            opts.window,
            (opts.seed >> 32) as u32,
            // Bit 0: the log-sum-exp is saved; bit 1: the kernel rotates Q and K.
            (lse_saved as u32) | ((rope as u32) << 1),
            dkv_direct as u32,
        ];
        uniform(ctx, bytemuck::cast_slice(&params))
    }
}

/// Options for [`ComputeEngine::flash_attention_v2_with`] and
/// [`ComputeEngine::flash_attention_v2_backward_with`].
///
/// Query `i` sits at absolute position `i + causal_offset`; key `j` is
/// visible when `j <= i + causal_offset` (if `causal`) and
/// `|i + causal_offset - j| < window` (if `window > 0`).
#[derive(Debug, Clone, Copy, Default)]
pub struct AttentionOptions {
    /// Hide keys after each query's absolute position.
    pub causal: bool,
    /// Absolute position of the first query, e.g. the number of tokens
    /// already in a KV cache when decoding.
    pub causal_offset: u32,
    /// Sliding-window size in tokens; 0 means unlimited.
    pub window: u32,
    /// Attention dropout probability; 0.0 disables dropout.
    pub dropout_prob: f32,
    /// Seed for the dropout pattern (all 64 bits are used).
    pub seed: u64,
}

/// The attention mask that packs several sequences into one row: each position
/// attends only inside its own segment, with causal masking and the window
/// still applying on top. `lengths` are the consecutive segments of the row,
/// whose sum is its number of positions, at most 2^24.
///
/// The result is a `[1, positions, 2]` table holding each position's segment
/// start and end. Pass it as the `mask` of an attention call, forward and
/// backward; a `[batch, seq_k, 2]` table built the same way serves several
/// rows. It is not an additive mask and takes none with it. Positions for RoPE
/// or a position table are the caller's to restart in each segment.
pub fn segment_mask(ctx: &WgpuContext, lengths: &[usize]) -> UnifiedTensor {
    let positions: usize = lengths.iter().sum();
    assert!(
        positions <= 1 << 24,
        "a segment table holds positions as f32, exact up to 2^24, got {positions}"
    );
    let mut table = Vec::with_capacity(positions * 2);
    let mut start = 0;
    for &len in lengths {
        let end = start + len;
        for _ in 0..len {
            table.extend_from_slice(&[start as f32, end as f32]);
        }
        start = end;
    }
    UnifiedTensor::new(ctx, &table, &[1, positions, 2])
}

/// Whether `mask` is a segment table (see [`segment_mask`]), told from an
/// additive mask by its three dimensions, the last of size 2.
pub(super) fn is_segment_table(mask: &UnifiedTensor) -> bool {
    mask.shape.len() == 3 && mask.shape[2] == 2
}

/// The kind of `mask` for the kernels (0 none, 1 additive, 2 segment table)
/// and the broadcast strides `[b, h, q, k]` of an additive mask of shape
/// `[batch, heads, seq_q, seq_k]`; size-1 dimensions get stride 0.
fn mask_strides(mask: Option<&UnifiedTensor>) -> (u32, [u32; 4]) {
    let Some(m) = mask else {
        return (0, [0; 4]);
    };
    if is_segment_table(m) {
        return (2, [0; 4]);
    }
    let shape = &m.shape;
    if shape.len() != 4 {
        return (1, [0; 4]);
    }
    let dim_b = shape[0] as u32;
    let dim_h = shape[1] as u32;
    let dim_q = shape[2] as u32;
    let dim_k = shape[3] as u32;
    let s = |dim: u32, stride: u32| if dim > 1 { stride } else { 0 };
    (
        1,
        [
            s(dim_b, dim_k * dim_q * dim_h),
            s(dim_h, dim_k * dim_q),
            s(dim_q, dim_k),
            s(dim_k, 1),
        ],
    )
}
