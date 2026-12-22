//! Decode attention split over the key sequence: one query row per head, or a
//! few (a short prompt, a block of drafted tokens), against a KV cache, cut
//! into chunks of keys that run as separate workgroups, then combined by a
//! second pass (see flash_attention_decode_split.wgsl).

use super::{
    dummy_storage, immediate_params, uniform, Arg, AttentionOptions, ComputeEngine, Kernel,
};
use crate::{DType, UnifiedTensor, WgpuContext};

/// Most keys one workgroup takes, fixed by the shader's score storage.
const MAX_CHUNK: u32 = 128;

/// Fewest keys the router gives one workgroup when it shrinks chunks to fill the GPU.
const MIN_CHUNK: u32 = 32;

/// Workgroups the router aims for before it stops shrinking chunks.
// About two per streaming multiprocessor of the A10G. Not tuned yet.
const FILL_GROUPS: u32 = 160;

/// Most query heads one workgroup takes, fixed by the shader's storage. More
/// heads on one KV head are cut into parts of at most this many, each with its
/// own workgroups.
const MAX_GROUP: u32 = 8;

/// Most head size, a multiple of 4, fixed by the shader's storage.
const MAX_HEAD_DIM: u32 = 128;

/// Most query rows the router sends to the split kernels: the kernels for many
/// rows give a workgroup 16 rows and all the keys, so with fewer than two such
/// tiles a head they leave most of the GPU idle, where the split kernels make
/// a workgroup of every chunk of keys of every row.
pub(super) const MAX_ROWS: u32 = 31;

/// Threads of a workgroup, fixed by the shader.
const THREADS: u32 = 128;

/// Bytes of workgroup memory the split kernel declares: the queries, the
/// scores, the partial sums, the reduction slots and the chunk statistics.
const WORKGROUP_BYTES: u32 = 4096 + 4096 + 4096 + 512 + 64;

/// The largest dimension of a dispatch grid.
const MAX_GROUPS: u32 = 65_535;

/// The shapes of one decode attention call: `q` is
/// `[batch, rows, heads, head_dim]` and `k`, `v` are
/// `[batch, seq_k, kv_heads, head_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DecodeShape {
    pub(super) batch: u32,
    pub(super) rows: u32,
    pub(super) heads: u32,
    pub(super) kv_heads: u32,
    pub(super) head_dim: u32,
    pub(super) seq_k: u32,
}

/// How a decode call is cut up: the keys the first query row sees, the chunk
/// size, the chunks of the row that sees the most keys, and the equal parts the
/// query heads of a KV head are taken in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SplitPlan {
    pub(super) k_begin: u32,
    pub(super) k_end: u32,
    pub(super) chunk: u32,
    pub(super) chunks: u32,
    pub(super) parts: u32,
}

/// The fewest equal parts of at most [`MAX_GROUP`] query heads each that the
/// `heads / kv_heads` heads of a KV head make, or `None` when the KV heads do
/// not divide the heads.
fn head_parts(heads: u32, kv_heads: u32) -> Option<u32> {
    if kv_heads == 0 || heads == 0 || !heads.is_multiple_of(kv_heads) {
        return None;
    }
    let group = heads / kv_heads;
    (group.div_ceil(MAX_GROUP)..=group).find(|&parts| group.is_multiple_of(parts))
}

/// The keys `[begin, end)` the one query at `opts.causal_offset` sees.
// The same range as the per-key test of the many-query kernels: causal hides
// keys after the query, and a window hides keys a window or more away.
pub(super) fn visible_keys(seq_k: u32, opts: &AttentionOptions) -> (u32, u32) {
    let pos = opts.causal_offset;
    let mut end = seq_k;
    if opts.causal {
        end = end.min(pos.saturating_add(1));
    }
    let mut begin = 0;
    if opts.window > 0 {
        if pos >= opts.window {
            begin = pos - opts.window + 1;
        }
        if !opts.causal {
            end = end.min(pos.saturating_add(opts.window));
        }
    }
    (begin, end)
}

/// The split of `shape` under `opts`, or `None` when the split kernel cannot
/// run it. `chunk` fixes the chunk size; `None` lets the router pick one.
///
/// Row `i` of a causal call is at position `causal_offset + i`, so its keys end
/// one later than the row's before it and, once the window is full, begin one
/// later; the kernel works both out from the first row's. Several rows without
/// causality, or past the end of the cache, are refused.
pub(super) fn plan(
    shape: DecodeShape,
    opts: &AttentionOptions,
    chunk: Option<u32>,
) -> Option<SplitPlan> {
    let DecodeShape {
        batch,
        rows,
        heads,
        kv_heads,
        head_dim,
        seq_k,
    } = shape;
    let parts = head_parts(heads, kv_heads)?;
    if head_dim == 0 || head_dim > MAX_HEAD_DIM || !head_dim.is_multiple_of(4) {
        return None;
    }
    let (k_begin, k_end) = visible_keys(seq_k, opts);
    if k_end <= k_begin || batch == 0 || rows == 0 {
        return None;
    }
    let last_row = AttentionOptions {
        causal_offset: opts.causal_offset.checked_add(rows - 1)?,
        ..*opts
    };
    if rows > 1 && (!opts.causal || last_row.causal_offset >= seq_k) {
        return None;
    }
    // The rows see one key more each until the window is full.
    let (begin, end) = visible_keys(seq_k, &last_row);
    let visible = end - begin;
    let queries = batch.checked_mul(rows)?;
    let chunk = match chunk {
        Some(c) if (1..=MAX_CHUNK).contains(&c) => c,
        Some(_) => return None,
        None => {
            // A cache of one chunk keeps one pass, with no reduction.
            let mut c = MAX_CHUNK;
            while visible > MAX_CHUNK
                && c > MIN_CHUNK
                && queries * kv_heads * parts * visible.div_ceil(c) < FILL_GROUPS
            {
                c /= 2;
            }
            c
        }
    };
    let chunks = visible.div_ceil(chunk);
    // Grid dimensions: (chunks, kv_heads * parts, queries) and (heads, queries).
    if [chunks, queries, heads].iter().any(|&n| n > MAX_GROUPS) {
        return None;
    }
    Some(SplitPlan {
        k_begin,
        k_end,
        chunk,
        chunks,
        parts,
    })
}

/// The bindings and loads of `k` and `v` for an f32 cache.
const KV_F32: &str = "\
@group(0) @binding(1) var<storage, read> fds_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fds_v: array<f32>;
fn fds_load_k(i: u32) -> vec4<f32> { return fds_k[i]; }
fn fds_load_v(i: u32) -> f32 { return fds_v[i]; }
";

/// The bindings and loads of `k` and `v` for an f16 cache: two values per
/// u32 word, the first in the low half. A key vec4 is one `vec2<u32>`; a
/// value is picked from its word by the parity of its index.
const KV_F16: &str = "\
@group(0) @binding(1) var<storage, read> fds_k: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> fds_v: array<u32>;
fn fds_load_k(i: u32) -> vec4<f32> {
    let w = fds_k[i];
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}
fn fds_load_v(i: u32) -> f32 {
    let h = unpack2x16float(fds_v[i >> 1u]);
    return select(h.x, h.y, (i & 1u) == 1u);
}
";

/// The WGSL of the split kernels, which is a module of its own: the one for
/// an f16 cache when `half`, else the one for an f32 cache.
pub(super) fn source(half: bool) -> String {
    include_str!("../shaders/flash_attention_decode_split.wgsl")
        .replace("%FDS_KV%", if half { KV_F16 } else { KV_F32 })
}

/// Whether the split kernel can read the f16 cache of a layer with these
/// head counts and this head size (the limits of [`plan`], without a length).
pub(super) fn half_cache_shape_ok(heads: u32, kv_heads: u32, head_dim: u32) -> bool {
    head_parts(heads, kv_heads).is_some()
        && head_dim != 0
        && head_dim <= MAX_HEAD_DIM
        && head_dim.is_multiple_of(4)
}

/// The split and reduce kernels of one engine.
pub(super) struct SplitKernels {
    split: Kernel,
    reduce: Kernel,
}

impl SplitKernels {
    /// Compiles both kernels, or returns why the device refused them.
    // The module is its own, not part of the combined one, so a shader error
    // on one backend costs this route and not the engine.
    fn compile(ctx: &WgpuContext, immediates: bool, half: bool) -> Result<Self, String> {
        let mut src = source(half);
        if immediates {
            src = immediate_params(&src);
        }
        let module = ctx.catch_errors(|| {
            ctx.shader_checks()
                .module(&ctx.device, "flash_attention_decode_split", src)
        })?;
        ctx.catch_errors(|| Self {
            split: Kernel::new(ctx, &module, "flash_attention_decode_split"),
            reduce: Kernel::new(ctx, &module, "flash_attention_decode_reduce"),
        })
    }
}

impl ComputeEngine {
    /// The split kernels for an f16 cache when `half`, else for an f32 cache,
    /// compiled on the first call, or `None` when this device cannot build them.
    pub(super) fn decode_split_kernels(
        &self,
        ctx: &WgpuContext,
        half: bool,
    ) -> Option<&SplitKernels> {
        let cell = if half {
            &self.decode_split_half
        } else {
            &self.decode_split
        };
        cell.get_or_init(|| match SplitKernels::compile(ctx, self.immediates, half) {
            Ok(kernels) => Some(kernels),
            Err(e) => {
                log::warn!("split decode attention is off, the earlier kernel runs: {e}");
                None
            }
        })
        .as_ref()
    }

    /// Whether this device has the threads and workgroup memory of the split kernel.
    pub(super) fn decode_split_fits(&self) -> bool {
        THREADS <= self.small_m_max_threads && WORKGROUP_BYTES <= self.small_m_max_bytes
    }

    /// Runs attention of one or a few query rows through the split kernels when
    /// they can run it, and returns whether they did; `false` records nothing.
    // The caller has checked that there is no mask, no dropout and no saved
    // statistics. `chunk` is `None` outside tests.
    pub(super) fn flash_decode_split(
        &self,
        ctx: &WgpuContext,
        shape: DecodeShape,
        [q, k, v, out]: [&UnifiedTensor; 4],
        opts: &AttentionOptions,
        chunk: Option<u32>,
    ) -> bool {
        // q and out are f32. k and v are both f32 or both f16, which picks the kernel.
        let half = k.dtype == DType::FP16;
        let cache = if half { DType::FP16 } else { DType::FP32 };
        if [q, out].iter().any(|t| t.dtype != DType::FP32)
            || [k, v].iter().any(|t| t.dtype != cache)
            || !self.decode_split_fits()
        {
            return false;
        }
        let Some(plan) = plan(shape, opts, chunk) else {
            return false;
        };
        let Some(kernels) = self.decode_split_kernels(ctx, half) else {
            return false;
        };
        let scale = 1.0 / (shape.head_dim as f32).sqrt();
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                shape.heads,
                shape.kv_heads,
                shape.head_dim,
                shape.seq_k,
                plan.k_begin,
                plan.k_end,
                plan.chunk,
                plan.chunks,
                scale.to_bits(),
                plan.parts,
                shape.rows,
                opts.window,
            ]),
        );
        let queries = shape.batch * shape.rows;
        let groups = (plan.chunks, shape.kv_heads * plan.parts, queries);
        if plan.chunks == 1 {
            // The kernel writes the output itself; the partial buffers are unused.
            let (opart, ml) = (dummy_storage(ctx), dummy_storage(ctx));
            self.run(
                ctx,
                &kernels.split,
                &[
                    (0, q.buffer()),
                    (1, k.buffer()),
                    (2, v.buffer()),
                    (3, out.buffer()),
                    (4, &params),
                    (5, &opart),
                    (6, &ml),
                ],
                groups,
            );
            return true;
        }
        let rows = queries as usize * shape.heads as usize * plan.chunks as usize;
        let opart = UnifiedTensor::empty(ctx, &[rows, shape.head_dim as usize]);
        let ml = UnifiedTensor::empty(ctx, &[rows, 2]);
        self.run(
            ctx,
            &kernels.split,
            &[
                (0, q.buffer()),
                (1, k.buffer()),
                (2, v.buffer()),
                (3, out.buffer()),
                (4, &params),
                (5, opart.buffer()),
                (6, ml.buffer()),
            ],
            groups,
        );
        let reduce: [(u32, &dyn Arg); 4] = [
            (3, out.buffer()),
            (4, &params),
            (5, opart.buffer()),
            (6, ml.buffer()),
        ];
        self.run(ctx, &kernels.reduce, &reduce, (shape.heads, queries, 1));
        true
    }

    /// Runs attention through the split kernels with `chunk` keys per workgroup.
    ///
    /// # Errors
    ///
    /// Returns an error for tensors that are not `q` `[batch, rows, heads, head_dim]`,
    /// `k` and `v` `[batch, seq_k, kv_heads, head_dim]` and `out` shaped like `q`, for
    /// a nonzero dropout probability, and for a dimension above `u32::MAX`.
    ///
    /// `k` and `v` may be f16 (both or neither); `q` and `out` are f32.
    // Returns `Ok(false)`, with nothing recorded, when the kernels cannot run
    // the shape, the dtype or the chunk size. This is for tests of the chunk
    // boundaries; `flash_attention_v2_with` picks the chunk size itself.
    #[doc(hidden)]
    pub fn flash_attention_decode_split(
        &self,
        ctx: &WgpuContext,
        [q, k, v, out]: [&UnifiedTensor; 4],
        opts: &AttentionOptions,
        chunk: u32,
    ) -> Result<bool, String> {
        let [batch, rows, heads, head_dim] = q.shape[..] else {
            return Err(format!(
                "q must be [batch, rows, heads, head_dim], not {:?}",
                q.shape
            ));
        };
        let [k_batch, seq_k, kv_heads, k_dim] = k.shape[..] else {
            return Err(format!("k must have 4 dimensions, not {:?}", k.shape));
        };
        if k_batch != batch || k_dim != head_dim {
            return Err(format!("k {:?} does not match q {:?}", k.shape, q.shape));
        }
        if v.shape != k.shape {
            return Err(format!(
                "v {:?} is not shaped like k {:?}",
                v.shape, k.shape
            ));
        }
        if out.shape != q.shape {
            return Err(format!(
                "out {:?} is not shaped like q {:?}",
                out.shape, q.shape
            ));
        }
        if opts.dropout_prob != 0.0 {
            return Err("the split decode kernels have no dropout".to_string());
        }
        let to_u32 =
            |n: usize| u32::try_from(n).map_err(|_| format!("dimension {n} does not fit in a u32"));
        let shape = DecodeShape {
            batch: to_u32(batch)?,
            rows: to_u32(rows)?,
            heads: to_u32(heads)?,
            kv_heads: to_u32(kv_heads)?,
            head_dim: to_u32(head_dim)?,
            seq_k: to_u32(seq_k)?,
        };
        Ok(self.flash_decode_split(ctx, shape, [q, k, v, out], opts, Some(chunk)))
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        half_cache_shape_ok, head_parts, plan, source, visible_keys, AttentionOptions, DecodeShape,
        SplitPlan,
    };

    fn shape(batch: u32, heads: u32, kv_heads: u32, head_dim: u32, seq_k: u32) -> DecodeShape {
        DecodeShape {
            batch,
            rows: 1,
            heads,
            kv_heads,
            head_dim,
            seq_k,
        }
    }

    fn at(pos: u32, causal: bool, window: u32) -> AttentionOptions {
        AttentionOptions {
            causal,
            causal_offset: pos,
            window,
            ..AttentionOptions::default()
        }
    }

    #[test]
    fn the_visible_keys_follow_causality_and_the_window() {
        assert_eq!(visible_keys(300, &at(299, true, 0)), (0, 300));
        assert_eq!(visible_keys(300, &at(140, true, 0)), (0, 141));
        assert_eq!(visible_keys(300, &at(140, false, 0)), (0, 300));
        // Keys at distance 60 or more are hidden: 91..=150 when causal.
        assert_eq!(visible_keys(300, &at(150, true, 60)), (91, 151));
        assert_eq!(visible_keys(300, &at(150, false, 60)), (91, 210));
        // A window wider than the position starts at key 0.
        assert_eq!(visible_keys(300, &at(10, true, 60)), (0, 11));
        assert_eq!(visible_keys(300, &at(10, false, 60)), (0, 70));
        // Keys past the cache are cut off.
        assert_eq!(visible_keys(100, &at(90, false, 60)), (31, 100));
    }

    #[test]
    fn the_plan_covers_the_visible_keys_exactly() {
        // A fixed chunk size cuts [0, 257) into 3 chunks of at most 128.
        let got = plan(shape(1, 9, 3, 64, 4096), &at(256, true, 0), Some(128));
        assert_eq!(
            got,
            Some(SplitPlan {
                k_begin: 0,
                k_end: 257,
                chunk: 128,
                chunks: 3,
                parts: 1
            })
        );
        let got = plan(shape(1, 9, 3, 64, 4096), &at(255, true, 0), Some(128));
        assert_eq!(got.map(|p| p.chunks), Some(2));
        let got = plan(shape(1, 9, 3, 64, 4096), &at(0, true, 0), Some(128));
        assert_eq!(got.map(|p| (p.k_end, p.chunks)), Some((1, 1)));
    }

    #[test]
    fn the_router_shrinks_chunks_until_the_grid_is_full() {
        // 32 KV heads fill the GPU with the largest chunks.
        let big = plan(shape(1, 32, 32, 64, 2048), &at(1556, true, 0), None);
        assert_eq!(big.map(|p| p.chunk), Some(128));
        // 3 KV heads need smaller chunks, but never below the floor.
        let small = plan(shape(1, 9, 3, 64, 2048), &at(1556, true, 0), None);
        assert_eq!(small.map(|p| (p.chunk, p.chunks)), Some((32, 49)));
        // A cache that fits one chunk stays one chunk.
        let tiny = plan(shape(1, 9, 3, 64, 2048), &at(100, true, 0), None);
        assert_eq!(tiny.map(|p| (p.chunk, p.chunks)), Some((128, 1)));
    }

    #[test]
    fn the_plan_refuses_what_the_kernel_cannot_run() {
        let ok = at(10, true, 0);
        // A head size off 4, or over 128, and KV heads that do not divide the heads.
        assert_eq!(plan(shape(1, 2, 2, 6, 64), &ok, None), None);
        assert_eq!(plan(shape(1, 2, 2, 132, 64), &ok, None), None);
        assert_eq!(plan(shape(1, 3, 2, 64, 64), &ok, None), None);
        // A chunk size the shader cannot hold, and no visible key.
        assert_eq!(plan(shape(1, 2, 2, 64, 64), &ok, Some(0)), None);
        assert_eq!(plan(shape(1, 2, 2, 64, 64), &ok, Some(129)), None);
        assert_eq!(plan(shape(1, 2, 2, 64, 0), &ok, None), None);
    }

    #[test]
    fn many_query_heads_on_a_kv_head_are_taken_in_equal_parts() {
        for (heads, kv_heads, parts) in [
            (32, 32, 1),
            (8, 1, 1),
            (9, 3, 1),
            // 16 heads in 2 parts of 8, 12 in 2 of 6, 9 in 3 of 3, 24 in 3 of 8.
            (32, 2, 2),
            (12, 1, 2),
            (9, 1, 3),
            (24, 1, 3),
            // A prime number of heads leaves one head a part.
            (11, 1, 11),
        ] {
            assert_eq!(
                head_parts(heads, kv_heads),
                Some(parts),
                "{heads}/{kv_heads}"
            );
        }
        assert_eq!(head_parts(3, 2), None);
        assert_eq!(head_parts(4, 0), None);
        assert_eq!(head_parts(0, 1), None);
        // The parts count as workgroups when the router fills the GPU: 2 KV
        // heads of 16 query heads, 2048 keys.
        let got = plan(shape(1, 32, 2, 128, 4096), &at(3000, true, 2048), None);
        assert_eq!(
            got.map(|p| (p.k_begin, p.k_end, p.chunk, p.chunks, p.parts)),
            Some((953, 3001, 32, 64, 2))
        );
    }

    #[test]
    fn a_few_rows_are_cut_by_the_row_that_sees_the_most_keys() {
        let rows = |rows, seq_k| DecodeShape {
            rows,
            ..shape(1, 32, 2, 128, seq_k)
        };
        let cut = |s: DecodeShape, opts: AttentionOptions, chunk: Option<u32>| {
            plan(s, &opts, chunk).map(|p| (p.k_begin, p.k_end, p.chunk, p.chunks))
        };
        // Rows at 120 to 135 see 121 to 136 keys: two chunks for the last rows.
        let got = cut(rows(16, 4096), at(120, true, 0), Some(128));
        assert_eq!(got, Some((0, 121, 128, 2)));
        // A window of 100 is full from the first row on: 100 keys for each.
        let got = cut(rows(16, 4096), at(120, true, 100), Some(128));
        assert_eq!(got, Some((21, 121, 128, 1)));
        // 16 rows of 4 workgroups a chunk fill the GPU with the largest chunks.
        let got = cut(rows(16, 4096), at(3000, true, 2048), None);
        assert_eq!(got, Some((953, 3001, 128, 16)));
        // Rows past the cache, rows without causality, and no rows.
        assert!(cut(rows(16, 136), at(120, true, 0), None).is_some());
        assert!(cut(rows(16, 135), at(120, true, 0), None).is_none());
        assert!(cut(rows(16, 4096), at(120, false, 0), None).is_none());
        assert!(cut(rows(0, 4096), at(120, true, 0), None).is_none());
    }

    fn validate(src: &str, what: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(src));
        }
    }

    // The kernels are not in the combined module, so `combined_wgsl_validates`
    // does not cover them; this keeps a shader error a failure of plain
    // `cargo test`. Validation includes the uniformity of the barriers.
    #[test]
    fn the_split_shader_validates() {
        validate(
            &source(false),
            "split decode attention",
            naga::valid::Capabilities::empty(),
        );
    }

    // The f16 loads use unpack2x16float, which naga 30 gates by this capability;
    // wgpu grants it from the adapter's `SHADER_F16_IN_F32` downlevel flag.
    #[test]
    fn the_f16_split_shader_validates() {
        let src = source(true);
        assert!(!src.contains("%FDS_KV%"));
        validate(
            &src,
            "split decode attention over an f16 cache",
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
    }

    #[test]
    fn the_f32_shader_needs_no_f16_capability() {
        let src = source(false);
        assert!(!src.contains("%FDS_KV%"));
        assert!(!src.contains("unpack2x16float"));
    }

    #[test]
    fn the_split_shader_validates_with_immediates() {
        for (half, capabilities) in [
            (false, naga::valid::Capabilities::IMMEDIATES),
            (
                true,
                naga::valid::Capabilities::IMMEDIATES
                    | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            ),
        ] {
            let src = super::immediate_params(&source(half));
            assert!(!src.contains("var<uniform>"));
            validate(&src, "split decode attention with immediates", capabilities);
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
            };
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                super::super::IMMEDIATE_BYTES
            );
        }
    }

    #[test]
    fn the_f16_cache_shapes_match_the_plan_limits() {
        // Groups of 1, 3, 4, 7, 8, 9 and 16 with head sizes 64 and 128 are served.
        for (heads, kv_heads) in [
            (4, 4),
            (9, 3),
            (8, 2),
            (14, 2),
            (7, 1),
            (8, 1),
            (9, 1),
            (32, 2),
        ] {
            for head_dim in [64, 128] {
                assert!(half_cache_shape_ok(heads, kv_heads, head_dim));
                assert!(plan(
                    shape(1, heads, kv_heads, head_dim, 64),
                    &at(10, true, 0),
                    None
                )
                .is_some());
            }
        }
        // An uneven group, no KV heads, and head sizes off 4, zero, over 128.
        assert!(!half_cache_shape_ok(3, 2, 64));
        assert!(!half_cache_shape_ok(4, 0, 64));
        assert!(!half_cache_shape_ok(4, 4, 6));
        assert!(!half_cache_shape_ok(4, 4, 0));
        assert!(!half_cache_shape_ok(4, 4, 132));
    }
}
