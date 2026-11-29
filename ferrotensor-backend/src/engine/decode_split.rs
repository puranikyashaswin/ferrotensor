//! Decode attention split over the key sequence: one query row per head
//! against a KV cache, cut into chunks of keys that run as separate
//! workgroups, then combined by a second pass (see
//! flash_attention_decode_split.wgsl).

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

/// Most query heads that share one KV head, fixed by the shader's storage.
const MAX_GROUP: u32 = 8;

/// Most head size, a multiple of 4, fixed by the shader's storage.
const MAX_HEAD_DIM: u32 = 128;

/// Threads of a workgroup, fixed by the shader.
const THREADS: u32 = 128;

/// Bytes of workgroup memory the split kernel declares: the queries, the
/// scores, the partial sums, the reduction slots and the chunk statistics.
const WORKGROUP_BYTES: u32 = 4096 + 4096 + 4096 + 512 + 64;

/// The largest dimension of a dispatch grid.
const MAX_GROUPS: u32 = 65_535;

/// The shapes of one decode attention call: `q` is `[batch, 1, heads, head_dim]`
/// and `k`, `v` are `[batch, seq_k, kv_heads, head_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DecodeShape {
    pub(super) batch: u32,
    pub(super) heads: u32,
    pub(super) kv_heads: u32,
    pub(super) head_dim: u32,
    pub(super) seq_k: u32,
}

/// How a decode call is cut up: the visible keys, the chunk size and count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SplitPlan {
    pub(super) k_begin: u32,
    pub(super) k_end: u32,
    pub(super) chunk: u32,
    pub(super) chunks: u32,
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
pub(super) fn plan(
    shape: DecodeShape,
    opts: &AttentionOptions,
    chunk: Option<u32>,
) -> Option<SplitPlan> {
    let DecodeShape {
        batch,
        heads,
        kv_heads,
        head_dim,
        seq_k,
    } = shape;
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) || heads / kv_heads > MAX_GROUP {
        return None;
    }
    if head_dim == 0 || head_dim > MAX_HEAD_DIM || !head_dim.is_multiple_of(4) {
        return None;
    }
    let (k_begin, k_end) = visible_keys(seq_k, opts);
    if k_end <= k_begin || batch == 0 {
        return None;
    }
    let visible = k_end - k_begin;
    let chunk = match chunk {
        Some(c) if (1..=MAX_CHUNK).contains(&c) => c,
        Some(_) => return None,
        None => {
            // A cache of one chunk keeps one pass, with no reduction.
            let mut c = MAX_CHUNK;
            while visible > MAX_CHUNK
                && c > MIN_CHUNK
                && batch * kv_heads * visible.div_ceil(c) < FILL_GROUPS
            {
                c /= 2;
            }
            c
        }
    };
    let chunks = visible.div_ceil(chunk);
    // Grid dimensions: (chunks, kv_heads, batch) and (heads, batch).
    if [chunks, kv_heads, batch, heads]
        .iter()
        .any(|&n| n > MAX_GROUPS)
    {
        return None;
    }
    Some(SplitPlan {
        k_begin,
        k_end,
        chunk,
        chunks,
    })
}

/// The WGSL of the split kernels, which is a module of its own.
pub(super) fn source() -> String {
    include_str!("../shaders/flash_attention_decode_split.wgsl").to_string()
}

/// The split and reduce kernels of one engine.
pub(super) struct SplitKernels {
    split: Kernel,
    reduce: Kernel,
}

impl SplitKernels {
    /// Compiles both kernels, or returns why the device refused them.
    // The module is its own, not part of the combined one, so a shader error
    // on one backend costs this route and not the engine. wgpu reports a
    // shader or pipeline error to the innermost error scope; without a scope
    // it would panic.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .shader_checks()
            .module(&ctx.device, "flash_attention_decode_split", src);
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(e.to_string());
        }
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let kernels = Self {
            split: Kernel::new(ctx, &module, "flash_attention_decode_split"),
            reduce: Kernel::new(ctx, &module, "flash_attention_decode_reduce"),
        };
        match pollster::block_on(scope.pop()) {
            Some(e) => Err(e.to_string()),
            None => Ok(kernels),
        }
    }
}

impl ComputeEngine {
    /// The split kernels, compiled on the first call, or `None` when this
    /// device cannot build them.
    fn decode_split_kernels(&self, ctx: &WgpuContext) -> Option<&SplitKernels> {
        self.decode_split
            .get_or_init(|| match SplitKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("split decode attention is off, the earlier kernel runs: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Whether this device has the threads and workgroup memory of the split kernel.
    fn decode_split_fits(&self) -> bool {
        THREADS <= self.small_m_max_threads && WORKGROUP_BYTES <= self.small_m_max_bytes
    }

    /// Runs one-query attention through the split kernels when they can run
    /// it, and returns whether they did; `false` records nothing.
    // The caller has checked that there is one query, no mask, no dropout and
    // no saved statistics. `chunk` is `None` outside tests.
    pub(super) fn flash_decode_split(
        &self,
        ctx: &WgpuContext,
        shape: DecodeShape,
        [q, k, v, out]: [&UnifiedTensor; 4],
        opts: &AttentionOptions,
        chunk: Option<u32>,
    ) -> bool {
        if [q, k, v, out].iter().any(|t| t.dtype != DType::FP32) || !self.decode_split_fits() {
            return false;
        }
        let Some(plan) = plan(shape, opts, chunk) else {
            return false;
        };
        let Some(kernels) = self.decode_split_kernels(ctx) else {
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
                0,
                0,
                0,
            ]),
        );
        let groups = (plan.chunks, shape.kv_heads, shape.batch);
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
        let rows = shape.batch as usize * shape.heads as usize * plan.chunks as usize;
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
        self.run(ctx, &kernels.reduce, &reduce, (shape.heads, shape.batch, 1));
        true
    }

    /// Runs one-query attention through the split kernels with `chunk` keys per workgroup.
    ///
    /// # Errors
    ///
    /// Returns an error for tensors that are not `q` `[batch, 1, heads, head_dim]`,
    /// `k` and `v` `[batch, seq_k, kv_heads, head_dim]` and `out` shaped like `q`, for
    /// a nonzero dropout probability, and for a dimension above `u32::MAX`.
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
        let [batch, 1, heads, head_dim] = q.shape[..] else {
            return Err(format!(
                "q must be [batch, 1, heads, head_dim], not {:?}",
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
    use super::{plan, source, visible_keys, AttentionOptions, DecodeShape, SplitPlan};

    fn shape(batch: u32, heads: u32, kv_heads: u32, head_dim: u32, seq_k: u32) -> DecodeShape {
        DecodeShape {
            batch,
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
                chunks: 3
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
        // More than 8 query heads per KV head, a head size off 4, over 128.
        assert_eq!(plan(shape(1, 16, 1, 64, 64), &ok, None), None);
        assert_eq!(plan(shape(1, 2, 2, 6, 64), &ok, None), None);
        assert_eq!(plan(shape(1, 2, 2, 132, 64), &ok, None), None);
        assert_eq!(plan(shape(1, 3, 2, 64, 64), &ok, None), None);
        // A chunk size the shader cannot hold, and no visible key.
        assert_eq!(plan(shape(1, 2, 2, 64, 64), &ok, Some(0)), None);
        assert_eq!(plan(shape(1, 2, 2, 64, 64), &ok, Some(129)), None);
        assert_eq!(plan(shape(1, 2, 2, 64, 0), &ok, None), None);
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
            &source(),
            "split decode attention",
            naga::valid::Capabilities::empty(),
        );
    }

    #[test]
    fn the_split_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(
            &src,
            "split decode attention with immediates",
            naga::valid::Capabilities::IMMEDIATES,
        );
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
