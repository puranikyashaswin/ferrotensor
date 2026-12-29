//! Decode attention split over the key sequence: one query row per head, or a
//! few (a short prompt, a block of drafted tokens), against a KV cache, cut
//! into chunks of keys that run as separate workgroups, then combined by a
//! second pass (see flash_attention_decode_split.wgsl).

use super::{immediate_params, uniform, Arg, AttentionOptions, ComputeEngine, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Most keys one workgroup takes: each of its threads has one key. The router
/// always asks for this many, since a smaller chunk leaves threads idle and
/// gives the second pass more to add up.
const MAX_CHUNK: u32 = 128;

/// Most query heads one workgroup takes, fixed by the shader's storage. More
/// heads on one KV head are cut into parts of at most this many, each with its
/// own workgroups.
const MAX_GROUP: u32 = 8;

/// Most head size, a multiple of 4, fixed by the shader's storage.
const MAX_HEAD_DIM: u32 = 128;

/// Most query vectors (heads times rows) of a workgroup, which bounds the
/// registers of a thread: it adds up one vec4 for each of them.
const MAX_VECTORS: u32 = 32;

/// Query rows the router gives a workgroup. The kernels also take 2, 4 or 8, which
/// then read their keys and values once.
// On an RTX PRO 4500 Blackwell (22 December 2026) that is slower: 16 rows of Muse
// Glimmer 1.5's heads against 2,487 keys took 108 us with one row a workgroup, 430
// with 2 and 542 with 4, and a prompt of 2,471 rows 7.4, 33.7 and 32.2 ms.
const ROUTED_SHARE: u32 = 1;

/// Vec4s of workgroup memory the partial sums may take beyond the space of the
/// queries.
const SUMS_VEC4S: u32 = 1024;

/// Most query rows the router sends to the split kernels: the kernels for many
/// rows give a workgroup 16 rows and all the keys, so with fewer than two such
/// tiles a head they leave most of the GPU idle, where the split kernels make
/// a workgroup of every chunk of keys of every row.
const MAX_ROWS: u32 = 31;

/// Whether the router tries the split kernels for `rows` query rows: one row, or
/// a few that follow others in a cache, such as a block of drafted tokens. A
/// pass from position 0 sees no more keys than it has rows and stays on the
/// kernel for many rows, which is also the one a pass that records a gradient
/// takes: the two give the same bits.
pub(super) fn routes(rows: u32, opts: &AttentionOptions) -> bool {
    rows == 1 || (rows <= MAX_ROWS && opts.causal_offset > 0)
}

/// Threads of a workgroup, fixed by the shader.
const THREADS: u32 = 128;

/// Most partial sums the outputs of a chunk are added up in: with four, a
/// thread reads a quarter of the chunk's value rows.
const MAX_SUMS: u32 = 4;

/// The largest dimension of a dispatch grid.
const MAX_GROUPS: u32 = 65_535;

/// Most bytes of partial outputs of one pass: a call with more query rows runs in
/// several.
// 64 rows a pass, 16 MiB in the sliding layers of Muse Glimmer 1.5, were the
// fastest of 64, 128, 256 and 512 on an RTX PRO 4500 Blackwell (22 December 2026,
// 2471 tokens): 7.0 ms a layer against 7.5 at 256.
const PASS_BYTES: u64 = 16 << 20;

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

/// What one compiled pair of split kernels is specialised for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Variant {
    /// The cache holds f16 pairs.
    half: bool,
    /// Query heads of a workgroup (`FDS_G`).
    heads: u32,
    /// Query rows of a workgroup (`FDS_R`).
    share: u32,
    /// Vec4s of a head (`FDS_D4`).
    d4: u32,
    /// Partial sums of the outputs (`FDS_P`).
    sums: u32,
    /// Query vectors whose partial sums are in workgroup memory at once
    /// (`FDS_B`).
    batch: u32,
}

impl Variant {
    /// The kernels for `heads` query heads on `kv_heads` KV heads of `head_dim`
    /// values whose workgroups take `share` query rows, on a device with
    /// `max_bytes` of workgroup memory: as many partial sums as fit, of as many
    /// vectors at a time. `None` when the kernels cannot take the shape or it does
    /// not fit.
    fn of(
        (heads, kv_heads, head_dim): (u32, u32, u32),
        share: u32,
        half: bool,
        max_bytes: u32,
    ) -> Option<Self> {
        let parts = head_parts(heads, kv_heads)?;
        if head_dim == 0 || head_dim > MAX_HEAD_DIM || !head_dim.is_multiple_of(4) {
            return None;
        }
        let d4 = head_dim / 4;
        let heads = heads / (kv_heads * parts);
        let vectors = heads.checked_mul(share)?;
        if share == 0 || vectors > MAX_VECTORS {
            return None;
        }
        let room = (vectors * d4).max(SUMS_VEC4S);
        (1..=MAX_SUMS.min(THREADS / d4))
            .rev()
            .flat_map(|sums| {
                (1..=vectors)
                    .rev()
                    .filter(move |&b| vectors.is_multiple_of(b) && sums * b * d4 <= room)
                    .map(move |batch| Self {
                        half,
                        heads,
                        share,
                        d4,
                        sums,
                        batch,
                    })
            })
            .find(|v| v.workgroup_bytes() <= max_bytes)
    }

    /// Query vectors of a workgroup (`FDS_V`).
    fn vectors(self) -> u32 {
        self.heads * self.share
    }

    /// Bytes of workgroup memory the kernels declare: the queries, whose space
    /// the partial sums take over, the scores, the reduction slots and the chunk
    /// statistics.
    fn workgroup_bytes(self) -> u32 {
        let vectors = self.vectors();
        let tile = (vectors.max(self.sums * self.batch) * self.d4).max(THREADS);
        16 * tile + 4 * MAX_CHUNK * vectors + 4 * THREADS + 8 * vectors.max(8)
    }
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

impl SplitPlan {
    /// Query rows of one pass, whole workgroups of `share`: as many as keep its
    /// partial outputs within [`PASS_BYTES`], all of them when a chunk holds every
    /// key a row sees.
    fn pass_rows(&self, shape: DecodeShape, share: u32) -> u32 {
        let rows = if self.chunks == 1 {
            MAX_GROUPS
        } else {
            let row =
                4 * u64::from(shape.heads) * u64::from(self.chunks) * u64::from(shape.head_dim);
            u32::try_from(PASS_BYTES / row)
                .unwrap_or(MAX_GROUPS)
                .min(MAX_GROUPS)
        };
        (rows / share).max(1) * share
    }
}

/// Whether every pass of `pass` query rows fits within `max_groups` workgroups
/// in every dispatch dimension of both the split and reduce kernels.
fn pass_fits_dispatch(
    queries: u32,
    pass: u32,
    share: u32,
    shape: DecodeShape,
    plan: SplitPlan,
    max_groups: u32,
) -> bool {
    let max_count = pass.min(queries);
    let split_x = max_count.div_ceil(share);
    let split_y = shape.kv_heads.checked_mul(plan.parts);
    split_x <= max_groups
        && split_y.is_some_and(|y| y <= max_groups)
        && plan.chunks <= max_groups
        && (plan.chunks == 1 || (shape.heads <= max_groups && max_count <= max_groups))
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

/// The most keys between the first that the first row of a workgroup sees and
/// the last that its last row sees, when workgroups take `share` of the `rows`
/// causal rows from position `opts.causal_offset` on.
fn widest_span(rows: u32, opts: &AttentionOptions, share: u32) -> u32 {
    let end = |row: u32| opts.causal_offset + row + 1;
    let begin = |row: u32| match opts.window {
        0 => 0,
        window => end(row).saturating_sub(window),
    };
    // Spans grow until the window is full and then stay, so the widest is that of
    // the last workgroup, or of the one before it when the last is short of rows.
    let last = (rows - 1) / share * share;
    let whole = last.checked_sub(share).map(|at| end(last - 1) - begin(at));
    (end(rows - 1) - begin(last)).max(whole.unwrap_or(0))
}

/// The split of `shape` under `opts` for workgroups of `share` query rows, or
/// `None` when the split kernel cannot run it. `chunk` fixes the chunk size;
/// `None` lets the router pick one.
///
/// Row `i` of a causal call is at position `causal_offset + i`, so its keys end
/// one later than the row's before it and, once the window is full, begin one
/// later; the kernel works both out from the first row's. Several rows without
/// causality, or past the end of the cache, are refused.
pub(super) fn plan(
    shape: DecodeShape,
    opts: &AttentionOptions,
    chunk: Option<u32>,
    share: u32,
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
    // A workgroup's rows are of one batch.
    if share == 0 || (batch > 1 && !rows.is_multiple_of(share)) {
        return None;
    }
    let visible = if rows == 1 {
        k_end - k_begin
    } else {
        widest_span(rows, opts, share)
    };
    batch.checked_mul(rows)?;
    let chunk = match chunk {
        Some(c) if (1..=MAX_CHUNK).contains(&c) => c,
        Some(_) => return None,
        None => MAX_CHUNK,
    };
    let chunks = visible.div_ceil(chunk);
    // Grid dimensions: (queries of a pass, kv_heads * parts, chunks) and (heads,
    // queries of a pass).
    if [chunks, heads].iter().any(|&n| n > MAX_GROUPS) {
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
@group(0) @binding(2) var<storage, read> fds_v: array<vec4<f32>>;
fn fds_load_k(i: u32) -> vec4<f32> { return fds_k[i]; }
fn fds_load_v(i: u32) -> vec4<f32> { return fds_v[i]; }
";

/// The bindings and loads of `k` and `v` for an f16 cache: two values per u32
/// word, the first in the low half, so a vec4 is one `vec2<u32>`.
const KV_F16: &str = "\
@group(0) @binding(1) var<storage, read> fds_k: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> fds_v: array<vec2<u32>>;
fn fds_wide(w: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}
fn fds_load_k(i: u32) -> vec4<f32> { return fds_wide(fds_k[i]); }
fn fds_load_v(i: u32) -> vec4<f32> { return fds_wide(fds_v[i]); }
";

/// The partial sums of the vectors from `%FIRST%` on, `FDS_B` of them, through
/// workgroup memory to the output or the partial outputs.
const SUMS: &str = "\
    if (vp < FDS_P) {
        for (var i = 0u; i < FDS_B; i++) {
            fds_tile[(vp * FDS_B + i) * FDS_D4 + vd] = acc[%FIRST% + i];
        }
    }
    workgroupBarrier();
    for (var s = 0u; s < FDS_OUTPUTS; s++) {
        let i = lid + s * FDS_THREADS;
        let v = %FIRST% + i / FDS_D4;
        let r = v / FDS_G;
        if (i < FDS_B * FDS_D4 && r < rows) {
            var total = vec4<f32>(0.0);
            for (var part = 0u; part < FDS_P; part++) {
                total += fds_tile[part * FDS_B * FDS_D4 + i];
            }
            let head = (wg.x * FDS_R + r) * p.num_heads + first_head + v % FDS_G;
            let c = i % FDS_D4;
            if (p.chunks == 1u) {
                fds_out[(p.query0 * p.num_heads + head) * FDS_D4 + c] = total / fds_l[v];
            } else {
                fds_opart[(head * p.chunks + wg.z) * FDS_D4 + c] = total;
            }
        }
    }
";

/// The WGSL of the split kernels for `v`, which is a module of its own.
pub(super) fn source(v: Variant) -> String {
    source_from(
        include_str!("../shaders/flash_attention_decode_split.wgsl"),
        v,
    )
}

/// Renders `template` (normalising CRLF line endings from Windows checkouts)
/// into the WGSL module of `v`.
fn source_from(template: &str, v: Variant) -> String {
    let shape: Vec<String> = [
        ("G", v.heads),
        ("R", v.share),
        ("D4", v.d4),
        ("P", v.sums),
        ("B", v.batch),
    ]
    .iter()
    .map(|(name, value)| format!("const FDS_{name}: u32 = {value}u;"))
    .collect();
    let sums: String = (0..v.vectors())
        .step_by(v.batch as usize)
        .map(|first| {
            // The space of the queries is free by now; that of the last batch
            // once every thread has read it.
            let free = if first > 0 {
                "    workgroupBarrier();\n"
            } else {
                ""
            };
            format!("{free}{}", SUMS.replace("%FIRST%", &format!("{first}u")))
        })
        .collect();
    template
        .replace("\r\n", "\n")
        .replace("%FDS_SHAPE%", &shape.join("\n"))
        .replace("%FDS_KV%", if v.half { KV_F16 } else { KV_F32 })
        .replace("%FDS_SUMS%\n", &sums)
}

/// The compiled split and reduce kernels of one engine, by variant; `None` is
/// a variant this device refused.
pub(super) type SplitCache = Mutex<HashMap<Variant, Option<Arc<SplitKernels>>>>;

/// The split and reduce kernels of one variant.
pub(super) struct SplitKernels {
    split: Kernel,
    reduce: Kernel,
}

impl SplitKernels {
    /// Compiles both kernels, or returns why the device refused them.
    // The module is its own, not part of the combined one, so a shader error
    // on one backend costs this route and not the engine.
    fn compile(ctx: &WgpuContext, immediates: bool, v: Variant) -> Result<Self, String> {
        let mut src = source(v);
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
    /// The split kernels for `v`, compiled on the first call, or `None` when
    /// this device cannot build them.
    fn decode_split_kernels(&self, ctx: &WgpuContext, v: Variant) -> Option<Arc<SplitKernels>> {
        let mut cache = self
            .decode_split
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache
            .entry(v)
            .or_insert_with(|| match SplitKernels::compile(ctx, self.immediates, v) {
                Ok(kernels) => Some(Arc::new(kernels)),
                Err(e) => {
                    log::warn!("split decode attention is off, the earlier kernel runs: {e}");
                    None
                }
            })
            .clone()
    }

    /// The variant of the split kernels for a layer of `(heads, kv_heads,
    /// head_dim)` whose workgroups take `share` query rows, or `None` when they
    /// cannot take it or this device has too few threads or too little workgroup
    /// memory.
    fn decode_split_variant(
        &self,
        shape: (u32, u32, u32),
        share: u32,
        half: bool,
    ) -> Option<Variant> {
        if THREADS > self.small_m_max_threads {
            return None;
        }
        Variant::of(shape, share, half, self.small_m_max_bytes)
    }

    /// Whether the split kernels read the f16 cache of a layer of `(heads,
    /// kv_heads, head_dim)` on this device. Compiles them on the first call.
    pub(super) fn decode_split_reads_f16(&self, ctx: &WgpuContext, shape: (u32, u32, u32)) -> bool {
        self.decode_split_variant(shape, 1, true)
            .is_some_and(|v| self.decode_split_kernels(ctx, v).is_some())
    }

    /// Runs attention through the split kernels when they can run it, and
    /// returns whether they did; `false` records nothing.
    // The caller has checked that there is no mask, no dropout and no saved
    // statistics. `forced` is a chunk size, a number of query rows a pass and one
    // a workgroup, `None` outside tests and benchmarks.
    pub(super) fn flash_decode_split(
        &self,
        ctx: &WgpuContext,
        shape: DecodeShape,
        [q, k, values, out]: [&UnifiedTensor; 4],
        opts: &AttentionOptions,
        forced: Option<(u32, u32, u32)>,
    ) -> bool {
        // q and out are f32. k and v are both f32 or both f16, which picks the kernel.
        let half = k.dtype == DType::FP16;
        let cache = if half { DType::FP16 } else { DType::FP32 };
        if [q, out].iter().any(|t| t.dtype != DType::FP32)
            || [k, values].iter().any(|t| t.dtype != cache)
        {
            return false;
        }
        let heads = (shape.heads, shape.kv_heads, shape.head_dim);
        let share = forced.map_or(ROUTED_SHARE, |(_, _, share)| share);
        let Some(v) = self.decode_split_variant(heads, share, half) else {
            return false;
        };
        let Some(plan) = plan(shape, opts, forced.map(|(chunk, _, _)| chunk), v.share) else {
            return false;
        };
        let Some(kernels) = self.decode_split_kernels(ctx, v) else {
            return false;
        };
        let queries = shape.batch * shape.rows;
        let pass = forced.map_or_else(
            || plan.pass_rows(shape, v.share),
            |(_, rows, _)| (rows / v.share).max(1) * v.share,
        );
        let max_groups = ctx
            .device
            .limits()
            .max_compute_workgroups_per_dimension
            .min(MAX_GROUPS);
        if !pass_fits_dispatch(queries, pass, v.share, shape, plan, max_groups) {
            return false;
        }
        for query0 in (0..queries).step_by(pass as usize) {
            let count = pass.min(queries - query0);
            self.decode_split_pass(
                ctx,
                &kernels,
                (shape, plan, opts.window),
                [q, k, values, out],
                (query0, count, v.share),
            );
        }
        true
    }

    /// Records the pass over `count` query rows from `query0` on.
    fn decode_split_pass(
        &self,
        ctx: &WgpuContext,
        kernels: &SplitKernels,
        (shape, plan, window): (DecodeShape, SplitPlan, u32),
        [q, k, v, out]: [&UnifiedTensor; 4],
        (query0, count, share): (u32, u32, u32),
    ) {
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
                window,
                query0,
                shape.batch * shape.rows,
                0,
                0,
            ]),
        );
        let groups = (
            count.div_ceil(share),
            shape.kv_heads * plan.parts,
            plan.chunks,
        );
        let split = |opart: &dyn Arg, ml: &dyn Arg| {
            self.run(
                ctx,
                &kernels.split,
                &[
                    (0, q.buffer()),
                    (1, k.buffer()),
                    (2, v.buffer()),
                    (3, out.buffer()),
                    (4, &params),
                    (5, opart),
                    (6, ml),
                ],
                groups,
            );
        };
        if plan.chunks == 1 {
            // The kernel writes the output itself; the partial buffers are unused.
            split(self.stub_rw_a(ctx), self.stub_rw_b(ctx));
            return;
        }
        let rows = count as usize * shape.heads as usize * plan.chunks as usize;
        let opart = UnifiedTensor::empty(ctx, &[rows, shape.head_dim as usize]);
        let ml = UnifiedTensor::empty(ctx, &[rows, 2]);
        split(opart.buffer(), ml.buffer());
        let reduce: [(u32, &dyn Arg); 4] = [
            (3, out.buffer()),
            (4, &params),
            (5, opart.buffer()),
            (6, ml.buffer()),
        ];
        self.run(ctx, &kernels.reduce, &reduce, (shape.heads, count, 1));
    }

    /// Runs attention through the split kernels with `chunk` keys and `share`
    /// query rows (1, 2, 4 or 8) per workgroup and at most `pass` query rows in a
    /// pass, or whole workgroups of them.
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
    // boundaries and for benchmarks; `flash_attention_v2_with` picks both itself.
    #[doc(hidden)]
    pub fn flash_attention_decode_split(
        &self,
        ctx: &WgpuContext,
        [q, k, v, out]: [&UnifiedTensor; 4],
        opts: &AttentionOptions,
        (chunk, pass, share): (u32, u32, u32),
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
        let forced = Some((chunk, pass, share));
        Ok(self.flash_decode_split(ctx, shape, [q, k, v, out], opts, forced))
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        head_parts, pass_fits_dispatch, plan, routes, source, visible_keys, widest_span,
        AttentionOptions, DecodeShape, SplitPlan, Variant, MAX_GROUPS,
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
    fn the_router_sends_one_row_and_a_block_that_follows_others() {
        assert!(routes(1, &at(0, true, 0)));
        assert!(routes(1, &at(500, true, 0)));
        assert!(routes(16, &at(500, true, 0)));
        assert!(routes(31, &at(1, true, 0)));
        // A short prompt, and more rows than a block has.
        assert!(!routes(16, &at(0, true, 0)));
        assert!(!routes(32, &at(500, true, 0)));
    }

    #[test]
    fn the_plan_covers_the_visible_keys_exactly() {
        // A fixed chunk size cuts [0, 257) into 3 chunks of at most 128.
        let got = plan(shape(1, 9, 3, 64, 4096), &at(256, true, 0), Some(128), 1);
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
        let got = plan(shape(1, 9, 3, 64, 4096), &at(255, true, 0), Some(128), 1);
        assert_eq!(got.map(|p| p.chunks), Some(2));
        let got = plan(shape(1, 9, 3, 64, 4096), &at(0, true, 0), Some(128), 1);
        assert_eq!(got.map(|p| (p.k_end, p.chunks)), Some((1, 1)));
    }

    #[test]
    fn the_router_gives_every_thread_of_a_chunk_a_key() {
        let chunks = |shape, pos| {
            plan(shape, &at(pos, true, 0), None, 1).map(|p: SplitPlan| (p.chunk, p.chunks))
        };
        assert_eq!(chunks(shape(1, 32, 32, 64, 2048), 1556), Some((128, 13)));
        assert_eq!(chunks(shape(1, 9, 3, 64, 2048), 1556), Some((128, 13)));
        assert_eq!(chunks(shape(1, 9, 3, 64, 2048), 100), Some((128, 1)));
    }

    #[test]
    fn the_plan_refuses_what_the_kernel_cannot_run() {
        let ok = at(10, true, 0);
        // A head size off 4, or over 128, and KV heads that do not divide the heads.
        assert_eq!(plan(shape(1, 2, 2, 6, 64), &ok, None, 1), None);
        assert_eq!(plan(shape(1, 2, 2, 132, 64), &ok, None, 1), None);
        assert_eq!(plan(shape(1, 3, 2, 64, 64), &ok, None, 1), None);
        // A chunk size the shader cannot hold, and no visible key.
        assert_eq!(plan(shape(1, 2, 2, 64, 64), &ok, Some(0), 1), None);
        assert_eq!(plan(shape(1, 2, 2, 64, 64), &ok, Some(129), 1), None);
        assert_eq!(plan(shape(1, 2, 2, 64, 0), &ok, None, 1), None);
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
        // Muse Glimmer 1.5: 2 KV heads of 16 query heads, 2048 keys.
        let got = plan(shape(1, 32, 2, 128, 4096), &at(3000, true, 2048), None, 1);
        assert_eq!(
            got.map(|p| (p.k_begin, p.k_end, p.chunk, p.chunks, p.parts)),
            Some((953, 3001, 128, 16, 2))
        );
    }

    #[test]
    fn a_few_rows_are_cut_by_the_row_that_sees_the_most_keys() {
        let rows = |rows, seq_k| DecodeShape {
            rows,
            ..shape(1, 32, 2, 128, seq_k)
        };
        let cut = |s: DecodeShape, opts: AttentionOptions, chunk: Option<u32>| {
            plan(s, &opts, chunk, 1).map(|p| (p.k_begin, p.k_end, p.chunk, p.chunks))
        };
        // Rows at 120 to 135 see 121 to 136 keys: two chunks for the last rows.
        let got = cut(rows(16, 4096), at(120, true, 0), Some(128));
        assert_eq!(got, Some((0, 121, 128, 2)));
        // A window of 100 is full from the first row on: 100 keys for each.
        let got = cut(rows(16, 4096), at(120, true, 100), Some(128));
        assert_eq!(got, Some((21, 121, 128, 1)));
        let got = cut(rows(16, 4096), at(3000, true, 2048), None);
        assert_eq!(got, Some((953, 3001, 128, 16)));
        // Rows past the cache, rows without causality, and no rows.
        assert!(cut(rows(16, 136), at(120, true, 0), None).is_some());
        assert!(cut(rows(16, 135), at(120, true, 0), None).is_none());
        assert!(cut(rows(16, 4096), at(120, false, 0), None).is_none());
        assert!(cut(rows(0, 4096), at(120, true, 0), None).is_none());
    }

    #[test]
    fn a_prompt_runs_in_passes_that_keep_the_partial_outputs_small() {
        // A prompt of 2471 tokens in Muse Glimmer 1.5's sliding layers: 16
        // chunks of 32 heads of 512 bytes, 256 KiB a row.
        let prompt = DecodeShape {
            rows: 2471,
            ..shape(1, 32, 2, 128, 4096)
        };
        let pass = |opts: AttentionOptions, share| {
            plan(prompt, &opts, None, share).map(|p| (p.chunks, p.pass_rows(prompt, share)))
        };
        assert_eq!(pass(at(0, true, 2048), 1), Some((16, 64)));
        // Four rows of a workgroup see 2051 keys, and a pass has whole workgroups.
        assert_eq!(pass(at(0, true, 2048), 4), Some((17, 60)));
        // Without a window its last row sees 20 chunks.
        assert_eq!(pass(at(0, true, 0), 1), Some((20, 51)));
        assert_eq!(pass(at(0, true, 0), 4), Some((20, 48)));
        // Rows that see one chunk need no partial outputs.
        assert_eq!(pass(at(0, true, 100), 1), Some((1, 65_535)));
        assert_eq!(pass(at(0, true, 100), 4), Some((1, 65_532)));
    }

    #[test]
    fn a_workgroup_of_several_rows_spans_the_keys_of_all_of_them() {
        // Every group of rows by hand against `widest_span`.
        for share in [1, 2, 4, 8] {
            for rows in 2..40 {
                for (pos, window) in [(0, 0), (0, 20), (15, 20), (100, 20), (100, 0)] {
                    let opts = at(pos, true, window);
                    let end = |row: u32| pos + row + 1;
                    let begin = |row: u32| match window {
                        0 => 0,
                        w => end(row).saturating_sub(w),
                    };
                    let widest = (0..rows)
                        .step_by(share as usize)
                        .map(|first| end((first + share).min(rows) - 1) - begin(first))
                        .max();
                    assert_eq!(
                        Some(widest_span(rows, &opts, share)),
                        widest,
                        "{rows} rows from {pos}, window {window}, {share} a workgroup"
                    );
                }
            }
        }
        // Rows of two batches do not share a workgroup.
        let batch = |rows| DecodeShape {
            rows,
            ..shape(2, 32, 2, 128, 4096)
        };
        assert!(plan(batch(8), &at(5, true, 0), None, 4).is_some());
        assert!(plan(batch(6), &at(5, true, 0), None, 4).is_none());
    }

    fn validate(src: &str, what: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        let info = match validator.validate(&module) {
            Ok(info) => info,
            Err(e) => panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(src)),
        };
        // HLSL (DXC/FXC) rejects bitwise &, |, ^ on bool, which naga emits verbatim.
        let check_fn = |func: &naga::Function, f_info: &naga::valid::FunctionInfo| {
            for (_, expr) in func.expressions.iter() {
                if let naga::Expression::Binary {
                    op:
                        naga::BinaryOperator::And
                        | naga::BinaryOperator::InclusiveOr
                        | naga::BinaryOperator::ExclusiveOr,
                    left,
                    ..
                } = *expr
                {
                    let inner = f_info[left].ty.inner_with(&module.types);
                    assert_ne!(
                        inner.scalar_kind(),
                        Some(naga::ScalarKind::Bool),
                        "{what}: bitwise operator on bool fails HLSL/DXC compilation"
                    );
                }
            }
        };
        for (handle, func) in module.functions.iter() {
            check_fn(func, &info[handle]);
        }
        for (idx, ep) in module.entry_points.iter().enumerate() {
            check_fn(&ep.function, info.get_entry_point(idx));
        }
    }

    /// The shapes the kernels are compiled for in the tests: head layouts of
    /// 1 to 16 query heads per KV head, and head sizes down to one vec4 and off
    /// the vec4s a thread loads at once.
    fn shapes() -> Vec<(u32, u32, u32)> {
        let mut out = Vec::new();
        for (heads, kv_heads) in [(4, 4), (9, 3), (8, 2), (14, 2), (8, 1), (9, 1), (32, 2)] {
            for head_dim in [4, 36, 64, 128] {
                out.push((heads, kv_heads, head_dim));
            }
        }
        out
    }

    #[test]
    fn a_variant_takes_as_many_partial_sums_as_the_device_holds() {
        let gqa16 = |share, bytes| {
            Variant::of((32, 2, 128), share, false, bytes)
                .map(|v| (v.heads, v.d4, v.sums, v.batch, v.workgroup_bytes()))
        };
        // NVIDIA's 48 KB, 32 KB, and the 16 KB every WebGPU adapter offers.
        for bytes in [49_152, 32_768] {
            assert_eq!(gqa16(1, bytes), Some((8, 32, 4, 8, 21_056)));
            assert_eq!(gqa16(2, bytes), Some((8, 32, 4, 8, 25_216)));
        }
        assert_eq!(gqa16(1, 16_384), Some((8, 32, 4, 4, 12_864)));
        assert_eq!(gqa16(1, 8_192), None);
        // Four rows of eight heads are the most vectors, and need more than 32 KB.
        assert_eq!(gqa16(4, 49_152), Some((8, 32, 4, 8, 33_536)));
        assert_eq!(gqa16(4, 32_768), None);
        assert_eq!(gqa16(8, 1 << 20), None);
        // Every shape the kernels take runs within 16 KB.
        for shape in shapes() {
            for (bytes, half) in [(16_384, false), (16_384, true), (49_152, false)] {
                let v = Variant::of(shape, 1, half, bytes);
                assert!(v.is_some_and(|v| v.workgroup_bytes() <= bytes), "{shape:?}");
            }
        }
        // An uneven group, no KV heads, and head sizes off 4, zero, over 128.
        for shape in [(3, 2, 64), (4, 0, 64), (4, 4, 6), (4, 4, 0), (4, 4, 132)] {
            assert_eq!(Variant::of(shape, 1, true, 49_152), None, "{shape:?}");
        }
        // `heads * share` overflow must return None cleanly instead of overflowing.
        assert_eq!(Variant::of((2, 1, 4), u32::MAX, false, 49_152), None);
        assert_eq!(Variant::of((8, 1, 64), u32::MAX, false, 49_152), None);

        // Forced pass widths above MAX_GROUPS must be refused instead of panicking on dispatch.
        let wide = shape(70_000, 1, 1, 4, 1);
        let Some(p) = plan(wide, &at(0, true, 0), Some(128), 1) else {
            panic!("plan fits");
        };
        assert!(!pass_fits_dispatch(
            70_000,
            u32::MAX,
            1,
            wide,
            p,
            MAX_GROUPS
        ));
        assert!(pass_fits_dispatch(
            70_000, MAX_GROUPS, 1, wide, p, MAX_GROUPS
        ));
    }

    // The kernels are not in the combined module, so `combined_wgsl_validates`
    // does not cover them; this keeps a shader error a failure of plain
    // `cargo test`. Validation includes the uniformity of the barriers. The f16
    // loads use unpack2x16float, which naga 30 gates by a capability that wgpu
    // grants from the adapter's `SHADER_F16_IN_F32` downlevel flag; the f32
    // kernels must not need it.
    #[test]
    fn every_split_shader_validates_with_uniforms_and_with_immediates() {
        let f16 = naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        for shape in shapes() {
            for (share, bytes) in [(1, 16_384), (1, 49_152), (2, 49_152), (4, 49_152)] {
                for (half, needs) in [(false, naga::valid::Capabilities::empty()), (true, f16)] {
                    let Some(v) = Variant::of(shape, share, half, bytes) else {
                        // Four rows of more than eight heads are too many vectors.
                        assert!(share > 1, "no variant for {shape:?} in {bytes} bytes");
                        continue;
                    };
                    let src = source(v);
                    assert!(!src.contains("%FDS"), "a placeholder is left");
                    assert_eq!(src.contains("unpack2x16float"), half);
                    validate(&src, "split decode attention", needs);
                    let src = super::immediate_params(&src);
                    assert!(!src.contains("var<uniform>"));
                    let needs = needs | naga::valid::Capabilities::IMMEDIATES;
                    validate(&src, "split decode attention with immediates", needs);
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
        }
    }

    #[test]
    fn split_shader_template_handles_crlf_line_endings() {
        let crlf =
            include_str!("../shaders/flash_attention_decode_split.wgsl").replace('\n', "\r\n");
        let Some(v) = Variant::of((4, 2, 64), 1, false, 32_768) else {
            panic!("variant fits 32 KiB");
        };
        let src = super::source_from(&crlf, v);
        assert!(!src.contains("%FDS"), "a placeholder is left after CRLF");
        assert!(!src.contains('\r'), "CR left in rendered WGSL");
        validate(
            &src,
            "split decode attention from CRLF template",
            naga::valid::Capabilities::empty(),
        );
    }
}
