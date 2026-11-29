//! The decode matvec: one row of activations against an f32 or f16 weight
//! stored `[K, N]`, the product of every linear layer when decoding one token
//! (see matvec_decode.wgsl).

use super::small_m::{split_count, split_k};
use super::{grid, immediate_params, uniform, ComputeEngine, Epilogue, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Threads of one workgroup, fixed by the shader.
const THREADS: u32 = 128;

/// Output columns one workgroup covers, fixed by the shader.
const COLS: u32 = 16;

/// Bytes of workgroup memory of the largest variant: the shared-memory
/// reduction keeps 8 f32 partial sums per thread plus 8 slots of 16 columns.
const MAX_WORKGROUP_BYTES: u32 = 4 * (THREADS * 8 + 8 * COLS);

/// Rows of `w` one K split is a whole number of: a thread slice of the shader
/// reads 4 rows at a time, and a workgroup of 64 slices covers 256.
const SPLIT_ROWS: u32 = 16;

/// Most splits of K a decode matvec takes, which bounds the partial sums at
/// `MAX_SPLITS * N` f32 and the grid's y dimension.
pub(super) const MAX_SPLITS: u32 = 64;

/// Fewest columns and fewest K the router sends to the decode matvec.
// The floor keeps the products of a LoRA adapter of a small rank on the
// previous kernel. It is not tuned yet.
pub(super) const MIN_DIM: u32 = 128;

/// Whether the router sends `out[1, N] = a[1, K] @ b[K, N]` with a `dtype`
/// weight to the decode matvec.
// It takes an f32 or f16 weight with N a multiple of 8 (a thread loads 8
// whole columns), and N and K both at least MIN_DIM.
pub(super) fn routes(dtype: DType, (k, n): (u32, u32)) -> bool {
    matches!(dtype, DType::FP32 | DType::FP16)
        && n.is_multiple_of(8)
        && n >= MIN_DIM
        && k >= MIN_DIM
}

/// A split of K into ranges of `rows` rows, the last one possibly shorter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Split {
    pub(super) splits: u32,
    pub(super) rows: u32,
}

/// The split of `k` rows into about `requested` ranges of whole [`SPLIT_ROWS`] steps.
// The count is limited to 1 ..= MAX_SPLITS. The rounding can leave fewer
// ranges than requested, and none is empty.
pub(super) fn split_of(k: u32, requested: u32) -> Split {
    let (splits, rows) = split_k(k, SPLIT_ROWS, requested.clamp(1, MAX_SPLITS));
    Split { splits, rows }
}

/// Whether the router may split K of a decode product by itself.
// Off: on an NVIDIA A10G (29 Nov 2026) the split was slower than the single
// pass at decode in all 8 cells of the model and context grid (see the
// CHANGELOG). The kernel stays for the forced path,
// `MatmulPath::DecodeMatvecSplit`, for benchmarks and later tuning.
const AUTO_SPLIT: bool = false;

/// The split the router gives a decode product of `[K, N]` on a device whose
/// fill target is `target` workgroups, or `None` for the single pass.
// The single pass is the only automatic choice while AUTO_SPLIT is off.
pub(super) fn auto_split(k: u32, n: u32, target: u32) -> Option<Split> {
    if AUTO_SPLIT {
        fill_split(k, n, target)
    } else {
        None
    }
}

/// The split that fills a device whose fill target is `target` workgroups.
// A grid of N / 16 workgroups that reaches the target keeps the single pass.
// Below it K is split until the grid does, but never into ranges of fewer
// than 4 steps of SPLIT_ROWS (see `split_count`). The target is the one the
// small-M kernel uses: 160 on a discrete GPU, two workgroups per streaming
// multiprocessor of an A10G. It is not tuned for this kernel.
fn fill_split(k: u32, n: u32, target: u32) -> Option<Split> {
    let wanted = split_count(n.div_ceil(COLS), k, SPLIT_ROWS, target);
    let split = split_of(k, wanted);
    (split.splits > 1).then_some(split)
}

/// The fixed subgroup size of the device behind `ctx`, if it has subgroup operations.
// Every subgroup must have that size, a power of two that divides the
// workgroup, so the shader can size its workgroup memory by it.
pub(super) fn fixed_subgroup_size(ctx: &WgpuContext) -> Option<u32> {
    let info = ctx.adapter.get_info();
    let size = info.subgroup_min_size;
    (ctx.device.features().contains(wgpu::Features::SUBGROUP)
        && size == info.subgroup_max_size
        && size.is_power_of_two()
        && (4..=THREADS).contains(&size))
    .then_some(size)
}

/// The decode matvec kernels of one engine.
pub(super) struct DecodeMatvec {
    /// The device's fixed subgroup size, if it has one.
    pub(super) subgroup: Option<u32>,
    /// The kernels, compiled the first time a variant runs.
    kernels: Mutex<HashMap<Key, Arc<Kernel>>>,
    /// The split-K kernels, compiled the first time a variant runs; `None`
    /// is a variant this device refused.
    split_kernels: Mutex<HashMap<Key, Option<Arc<Kernel>>>>,
}

impl DecodeMatvec {
    pub(super) fn new(ctx: &WgpuContext) -> Self {
        Self {
            subgroup: fixed_subgroup_size(ctx),
            kernels: Mutex::new(HashMap::new()),
            split_kernels: Mutex::new(HashMap::new()),
        }
    }
}

/// A compiled variant: its subgroup size (`None`: reduce in workgroup memory) and weight storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    subgroup: Option<u32>,
    half_w: bool,
}

const TEMPLATE: &str = include_str!("../shaders/matvec_decode.wgsl");

const SPLIT_TEMPLATE: &str = include_str!("../shaders/matvec_decode_split.wgsl");

/// The row loader of f32 weights, shared with the wide kernel.
pub(super) const ROW_F32: &str = "\
// Columns 8 * c .. 8 * c + 8 of row k of w: two 16-byte loads.
fn mvd_row(k: u32, n8: u32, c: u32) -> MvdRow {
    let i = (k * n8 + c) * 2u;
    return MvdRow(mvd_w[i], mvd_w[i + 1u]);
}";

/// The row loader of f16 weights, shared with the wide kernel.
pub(super) const ROW_F16: &str = "\
// Columns 8 * c .. 8 * c + 8 of row k of w: one 16-byte load of 8 f16.
fn mvd_row(k: u32, n8: u32, c: u32) -> MvdRow {
    let v = mvd_w[k * n8 + c];
    return MvdRow(
        vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)),
        vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w)),
    );
}";

const ARGS_SUBGROUP: &str =
    "    @builtin(subgroup_invocation_id) sg_id: u32,\n    @builtin(subgroup_id) sg_index: u32,";

/// The reduction of the 64 K slices of a column in workgroup memory.
// Every thread stores its 8 sums, then each of the 128 threads adds 8
// slices of one column into one of 8 slots.
const REDUCE_SHARED: &str = "\
    let base = lid * 8u;
    mvd_raw[base] = acc.first.x;
    mvd_raw[base + 1u] = acc.first.y;
    mvd_raw[base + 2u] = acc.first.z;
    mvd_raw[base + 3u] = acc.first.w;
    mvd_raw[base + 4u] = acc.second.x;
    mvd_raw[base + 5u] = acc.second.y;
    mvd_raw[base + 6u] = acc.second.z;
    mvd_raw[base + 7u] = acc.second.w;
    workgroupBarrier();
    {
        // Column q of the workgroup is element q & 7 of block q >> 3, which
        // thread (q >> 3) + 2 * slice holds.
        let q = lid & 15u;
        let part = lid >> 4u;
        var total = 0.0;
        for (var u = 0u; u < 8u; u++) {
            let slice_of_part = part * 8u + u;
            total += mvd_raw[((q >> 3u) + 2u * slice_of_part) * 8u + (q & 7u)];
        }
        mvd_slots[part * MVD_COLS + q] = total;
    }";

/// The `(args, shared, reduce, slots)` text of the shader markers for a
/// reduction of the 64 K slices with `subgroup`.
// A `subgroup` of `None` reduces in workgroup memory. Both kernels share it,
// so the two stay one reduction.
fn reduction(subgroup: Option<u32>) -> (String, String, String, u32) {
    match subgroup {
        Some(size) => {
            let slots = THREADS / size;
            (
                ARGS_SUBGROUP.to_string(),
                format!("var<workgroup> mvd_slots: array<f32, {}>;", slots * COLS),
                format!(
                    "\
    // Threads 2 * s and 2 * s + 1 hold the two 8-column blocks of slice s, so
    // each block is summed over its subgroup on its own: the other block's
    // threads add zero.
    let odd = block == 1u;
    let zero = vec4<f32>(0.0);
    let lo_first = subgroupAdd(select(acc.first, zero, odd));
    let lo_second = subgroupAdd(select(acc.second, zero, odd));
    let hi_first = subgroupAdd(select(zero, acc.first, odd));
    let hi_second = subgroupAdd(select(zero, acc.second, odd));
    if (sg_id == 0u) {{
        // One slot of 16 columns per subgroup, which has {size} threads.
        let slot = sg_index * MVD_COLS;
        mvd_slots[slot] = lo_first.x;
        mvd_slots[slot + 1u] = lo_first.y;
        mvd_slots[slot + 2u] = lo_first.z;
        mvd_slots[slot + 3u] = lo_first.w;
        mvd_slots[slot + 4u] = lo_second.x;
        mvd_slots[slot + 5u] = lo_second.y;
        mvd_slots[slot + 6u] = lo_second.z;
        mvd_slots[slot + 7u] = lo_second.w;
        mvd_slots[slot + 8u] = hi_first.x;
        mvd_slots[slot + 9u] = hi_first.y;
        mvd_slots[slot + 10u] = hi_first.z;
        mvd_slots[slot + 11u] = hi_first.w;
        mvd_slots[slot + 12u] = hi_second.x;
        mvd_slots[slot + 13u] = hi_second.y;
        mvd_slots[slot + 14u] = hi_second.z;
        mvd_slots[slot + 15u] = hi_second.w;
    }}"
                ),
                slots,
            )
        }
        None => (
            String::new(),
            format!(
                "var<workgroup> mvd_raw: array<f32, {}>;\nvar<workgroup> mvd_slots: array<f32, {}>;",
                THREADS * 8,
                8 * COLS
            ),
            REDUCE_SHARED.to_string(),
            8,
        ),
    }
}

/// `template` with its markers filled for f16 (`half_w`) or f32 weights.
fn fill(template: &str, subgroup: Option<u32>, half_w: bool) -> String {
    let (args, shared, reduce, slots) = reduction(subgroup);
    template
        .replace("\r\n", "\n")
        .replace("%W_VEC4%", if half_w { "vec4<u32>" } else { "vec4<f32>" })
        .replace("%ROW%", if half_w { ROW_F16 } else { ROW_F32 })
        .replace("%SHARED%", &shared)
        .replace("%ARGS%", &args)
        .replace("%REDUCE%", &reduce)
        .replace("%SLOTS%", &format!("{slots}u"))
}

/// The WGSL of the decode matvec for f16 (`half_w`) or f32 weights, reduced with `subgroup`.
// The f16 weights are pairs in `u32` words. A `subgroup` of `None` reduces in
// workgroup memory.
pub(super) fn source(subgroup: Option<u32>, half_w: bool) -> String {
    fill(TEMPLATE, subgroup, half_w)
}

/// The WGSL of the split-K partial-sum kernel, a module of its own.
pub(super) fn split_source(subgroup: Option<u32>, half_w: bool) -> String {
    fill(SPLIT_TEMPLATE, subgroup, half_w)
}

impl ComputeEngine {
    /// Whether this device has the threads and workgroup memory the decode matvec needs.
    pub(super) fn decode_matvec_fits(&self) -> bool {
        THREADS <= self.small_m_max_threads && MAX_WORKGROUP_BYTES <= self.small_m_max_bytes
    }

    /// The subgroup size the decode matvec reduces with here, or `None` for workgroup memory.
    #[doc(hidden)]
    pub fn decode_matvec_subgroup_size(&self) -> Option<u32> {
        self.decode_matvec.subgroup
    }

    /// The decode matvec for `key`, compiled on first use.
    // Each variant is its own shader module, so a device without subgroups
    // never compiles the subgroup source.
    fn decode_matvec_kernel(&self, ctx: &WgpuContext, key: Key) -> Arc<Kernel> {
        let mut cache = self
            .decode_matvec
            .kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(cache.entry(key).or_insert_with(|| {
            let mut src = source(key.subgroup, key.half_w);
            if self.immediates {
                src = immediate_params(&src);
            }
            let module = ctx
                .shader_checks()
                .module(&ctx.device, "matvec_decode", src);
            Arc::new(Kernel::new(ctx, &module, "matvec_decode"))
        }))
    }

    /// Records `out[1, N] = alpha * a[1, K] @ w[K, N] + beta * out` (`ep`) with the decode matvec.
    // `w` is f32 or f16. The caller checks `routes` and `decode_matvec_fits`,
    // and that `subgroup` is `decode_matvec_subgroup_size` or `None`.
    pub(super) fn matvec_decode(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, w, out]: [&UnifiedTensor; 3],
        subgroup: Option<u32>,
        ep: Epilogue,
    ) {
        let half_w = matches!(w.dtype, DType::FP16);
        let kernel = self.decode_matvec_kernel(ctx, Key { subgroup, half_w });
        let label = KernelLabel {
            entry: if half_w {
                "matvec_decode_h"
            } else {
                "matvec_decode"
            },
            layout: "a@b",
            size_class: "m<=4",
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[k, n, ep.alpha.to_bits(), ep.beta.to_bits()]),
        );
        self.run_labeled(
            ctx,
            &kernel,
            label,
            &[
                (0, a.buffer()),
                (1, w.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            grid(n.div_ceil(COLS)),
        );
    }

    /// Records a decode product the way the router does: through the split
    /// kernels when [`auto_split`] asks for a split and this device built
    /// them, else through the single pass (always, while `AUTO_SPLIT` is off).
    // The caller checks `routes` and `decode_matvec_fits`, and that
    // `subgroup` is `decode_matvec_subgroup_size`.
    pub(super) fn matvec_decode_routed(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        tensors: [&UnifiedTensor; 3],
        subgroup: Option<u32>,
        ep: Epilogue,
    ) {
        let split_ran = auto_split(k, n, self.split_target).is_some_and(|split| {
            self.matvec_decode_split(ctx, (k, n), tensors, subgroup, split, ep)
        });
        if !split_ran {
            self.matvec_decode(ctx, (k, n), tensors, subgroup, ep);
        }
    }

    /// The split-K kernel for `key`, compiled on first use, or `None` when
    /// this device refused it.
    // The module is its own, so a shader error on one backend costs the split
    // and not the engine. `catch_errors` opens the scopes that wgpu needs to
    // report a validation or internal error; without them it would panic.
    fn decode_matvec_split_kernel(&self, ctx: &WgpuContext, key: Key) -> Option<Arc<Kernel>> {
        let mut cache = self
            .decode_matvec
            .split_kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache
            .entry(key)
            .or_insert_with(|| match compile_split(ctx, self.immediates, key) {
                Ok(kernel) => Some(Arc::new(kernel)),
                Err(e) => {
                    log::warn!("the split decode matvec is off, the single pass runs: {e}");
                    None
                }
            })
            .as_ref()
            .map(Arc::clone)
    }

    /// Records `out[1, N] = alpha * a[1, K] @ w[K, N] + beta * out` (`ep`) as
    /// partial sums over the ranges of `split` and a second kernel that adds
    /// them, and returns whether it did; `false` records nothing.
    // `w` is f32 or f16. The caller checks `routes` or the like,
    // `decode_matvec_fits`, a grid within the dispatch limit, and that
    // `subgroup` is `decode_matvec_subgroup_size` or `None`. The partial
    // sums have no epilogue; the reduction adds them in order and applies it.
    pub(super) fn matvec_decode_split(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, w, out]: [&UnifiedTensor; 3],
        subgroup: Option<u32>,
        split: Split,
        ep: Epilogue,
    ) -> bool {
        let half_w = matches!(w.dtype, DType::FP16);
        let Some(kernel) = self.decode_matvec_split_kernel(ctx, Key { subgroup, half_w }) else {
            return false;
        };
        let label = KernelLabel {
            entry: if half_w {
                "matvec_decode_split_h"
            } else {
                "matvec_decode_split"
            },
            layout: "a@b",
            size_class: "m<=4",
        };
        let parts = UnifiedTensor::empty(ctx, &[split.splits as usize, n as usize]);
        let params = uniform(ctx, bytemuck::cast_slice(&[k, n, split.rows, 0]));
        self.run_labeled(
            ctx,
            &kernel,
            label,
            &[
                (0, a.buffer()),
                (1, w.buffer()),
                (2, parts.buffer()),
                (3, &params),
            ],
            (n.div_ceil(COLS), split.splits, 1),
        );
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[n, split.splits, ep.alpha.to_bits(), ep.beta.to_bits()]),
        );
        self.run(
            ctx,
            &self.split_reduce,
            &[(0, parts.buffer()), (1, out.buffer()), (2, &params)],
            grid(n.div_ceil(256)),
        );
        true
    }
}

/// Builds the split-K kernel for `key`, or returns why the device refused it.
fn compile_split(ctx: &WgpuContext, immediates: bool, key: Key) -> Result<Kernel, String> {
    let mut src = split_source(key.subgroup, key.half_w);
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matvec_decode_split", src)
    })?;
    ctx.catch_errors(|| Kernel::new(ctx, &module, "matvec_decode_split"))
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        auto_split, fill_split, routes, source, split_of, split_source, Split, MAX_SPLITS,
        MAX_WORKGROUP_BYTES, MIN_DIM, THREADS,
    };
    use crate::DType;

    fn validate(src: &str, what: &str) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // `unpack2x16float` needs the first capability (see small_m.rs);
            // wgpu grants the second when the device has `Features::SUBGROUP`.
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::SUBGROUP,
        );
        if let Err(e) = validator.validate(&module) {
            panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn every_variant_validates_and_leaves_no_marker() {
        // Every subgroup size a fixed-size device can report, and none.
        for subgroup in [
            None,
            Some(4),
            Some(8),
            Some(16),
            Some(32),
            Some(64),
            Some(128),
        ] {
            for half_w in [false, true] {
                let src = source(subgroup, half_w);
                let what = format!("subgroup {subgroup:?} half_w {half_w}");
                assert!(
                    !["%W_VEC4%", "%ROW%", "%SHARED%", "%ARGS%", "%REDUCE%", "%SLOTS%"]
                        .iter()
                        .any(|marker| src.contains(marker)),
                    "{what}: a marker is left"
                );
                validate(&src, &what);
            }
        }
    }

    #[test]
    fn the_immediates_form_validates() {
        for subgroup in [None, Some(32)] {
            let src = super::immediate_params(&source(subgroup, true));
            assert!(!src.contains("var<uniform>"));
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
    fn slots_follow_the_subgroup_size() {
        // 128 threads in subgroups of 32 are 4 slots of 16 columns.
        assert!(source(Some(32), false).contains("array<f32, 64>"));
        assert!(source(Some(32), false).contains("i < 4u"));
        // A subgroup's slot is its own index, not a division of the thread index.
        assert!(source(Some(32), false).contains("@builtin(subgroup_id) sg_index: u32"));
        assert!(!source(None, false).contains("@builtin(subgroup"));
        assert!(source(Some(8), false).contains("array<f32, 256>"));
        // Workgroup memory: 1024 partial sums and 8 slots.
        assert!(source(None, false).contains("array<f32, 1024>"));
        assert!(source(None, false).contains("i < 8u"));
        assert_eq!(MAX_WORKGROUP_BYTES, 4608);
        assert_eq!(THREADS, 128);
    }

    #[test]
    fn router_takes_decode_projections_of_whole_columns() {
        // SmolLM2-135M and 1.7B projections, K x N.
        for (k, n) in [
            (576, 576),
            (576, 192),
            (576, 1536),
            (1536, 576),
            (576, 49152),
            (2048, 2048),
            (2048, 8192),
            (8192, 2048),
            (2048, 49152),
        ] {
            assert!(routes(DType::FP16, (k, n)), "{k} x {n} f16");
            assert!(routes(DType::FP32, (k, n)), "{k} x {n} f32");
        }
        // N not a multiple of 8: the previous kernel.
        assert!(!routes(DType::FP32, (577, 97)));
        assert!(!routes(DType::FP16, (576, 573)));
        // LoRA products of a small rank.
        assert!(!routes(DType::FP32, (2048, 8)));
        assert!(!routes(DType::FP32, (8, 2048)));
        assert!(routes(DType::FP32, (MIN_DIM, MIN_DIM)));
        assert!(!routes(DType::FP32, (MIN_DIM - 8, MIN_DIM)));
        // 4-bit weights keep their own kernel.
        assert!(!routes(DType::Q4, (2048, 2048)));
    }

    const MARKERS: [&str; 6] = [
        "%W_VEC4%", "%ROW%", "%SHARED%", "%ARGS%", "%REDUCE%", "%SLOTS%",
    ];

    // The split kernel is its own module, which the combined-module test of
    // engine/mod.rs does not cover; validation includes the uniformity of
    // its barriers and subgroup operations.
    #[test]
    fn every_split_variant_validates_and_leaves_no_marker() {
        for subgroup in [
            None,
            Some(4),
            Some(8),
            Some(16),
            Some(32),
            Some(64),
            Some(128),
        ] {
            for half_w in [false, true] {
                let src = split_source(subgroup, half_w);
                let what = format!("split, subgroup {subgroup:?} half_w {half_w}");
                assert!(
                    !MARKERS.iter().any(|marker| src.contains(marker)),
                    "{what}: a marker is left"
                );
                assert!(src.contains("fn matvec_decode_split("));
                validate(&src, &what);
            }
        }
    }

    #[test]
    fn the_split_immediates_form_validates() {
        for subgroup in [None, Some(32)] {
            for half_w in [false, true] {
                let src = super::immediate_params(&split_source(subgroup, half_w));
                assert!(!src.contains("var<uniform>"));
                let module = match naga::front::wgsl::parse_str(&src) {
                    Ok(m) => m,
                    Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
                };
                assert_eq!(
                    naga::valid::ImmediateSlots::size_for_module(&module),
                    super::super::IMMEDIATE_BYTES
                );
                let mut validator = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::IMMEDIATES
                        | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                        | naga::valid::Capabilities::SUBGROUP,
                );
                if let Err(e) = validator.validate(&module) {
                    panic!(
                        "split immediates, subgroup {subgroup:?} half_w {half_w}: \
                         WGSL validation error:\n{}",
                        e.emit_to_string(&src)
                    );
                }
            }
        }
    }

    #[test]
    fn the_split_kernel_reduces_like_the_single_pass() {
        // The reduction text is shared, so the slot counts and the workgroup
        // memory match for every subgroup size.
        for subgroup in [None, Some(8), Some(32)] {
            let single = source(subgroup, false);
            let split = split_source(subgroup, false);
            for needle in [
                "array<f32, 1024>",
                "array<f32, 64>",
                "array<f32, 256>",
                "i < 4u",
                "i < 8u",
                "i < 16u",
            ] {
                assert_eq!(
                    single.contains(needle),
                    split.contains(needle),
                    "subgroup {subgroup:?}: {needle}"
                );
            }
        }
        // The partial sums carry no epilogue: the split kernel never reads
        // alpha, beta or the output, and writes plane s of the partial sums.
        let split = split_source(Some(32), true);
        assert!(!split.contains("bitcast<f32>"));
        assert!(split.contains("mvd_parts[wg.y * n + col] = sum;"));
        // A range past the end of K is empty, and the last one is cut at K.
        assert!(split.contains("let hi = min(k, lo + mvd_params.z);"));
    }

    #[test]
    fn fill_heuristic_splits_narrow_products_and_keeps_wide_ones() {
        // The fill heuristic behind AUTO_SPLIT, which is off. A discrete GPU:
        // 160 workgroups. Every narrow shape of SmolLM2-135M, 360M and 1.7B, Qwen2.5-0.5B and Llama-3.2-1B, as (K, N, splits, rows).
        let discrete = 160;
        for (k, n, splits, rows) in [
            (576, 576, 5, 128),
            (576, 192, 9, 64),
            (576, 1536, 2, 288),
            (1536, 576, 5, 320),
            (960, 960, 3, 320),
            (960, 320, 8, 128),
            (2560, 960, 3, 864),
            (2048, 2048, 2, 1024),
            (8192, 2048, 2, 4096),
            (896, 896, 3, 304),
            (896, 128, 14, 64),
            (4864, 896, 3, 1632),
            (2048, 512, 5, 416),
        ] {
            assert_eq!(
                fill_split(k, n, discrete),
                Some(Split { splits, rows }),
                "{k} x {n}"
            );
            // The ranges cover K, and only the last one is short.
            assert!(splits * rows >= k && (splits - 1) * rows < k, "{k} x {n}");
        }
        // N = 192 splits; the wide products and the vocabulary projections
        // already fill the GPU and keep the single pass.
        assert!(fill_split(576, 192, discrete).is_some());
        for (k, n) in [
            (960, 2560),
            (2048, 8192),
            (896, 4864),
            (576, 49152),
            (2048, 49152),
            (2048, 128_256),
            (896, 151_936),
        ] {
            assert_eq!(fill_split(k, n, discrete), None, "{k} x {n}");
        }
        // A CPU adapter (target 8) never splits a routed shape; an integrated
        // GPU (target 48) splits fewer.
        assert_eq!(fill_split(576, 192, 8), None);
        assert_eq!(fill_split(576, 576, 8), None);
        assert_eq!(
            fill_split(576, 576, 48),
            Some(Split {
                splits: 2,
                rows: 288
            })
        );
        assert_eq!(fill_split(960, 960, 48), None);
        // Few rows keep ranges of at least 4 steps of 16: K = 128 gives 2.
        assert_eq!(
            fill_split(MIN_DIM, MIN_DIM, discrete),
            Some(Split {
                splits: 2,
                rows: 64
            })
        );
    }

    #[test]
    fn router_never_splits_by_itself() {
        // The shapes the fill heuristic splits at 160 workgroups still take
        // the single pass, on a discrete GPU, an integrated GPU and a CPU.
        for (k, n) in [
            (576, 576),
            (576, 192),
            (576, 1536),
            (1536, 576),
            (960, 960),
            (960, 320),
            (2560, 960),
            (2048, 2048),
            (8192, 2048),
            (896, 896),
            (896, 128),
            (4864, 896),
            (2048, 512),
            (MIN_DIM, MIN_DIM),
        ] {
            assert!(fill_split(k, n, 160).is_some(), "{k} x {n}");
            for target in [8, 48, 160] {
                assert_eq!(auto_split(k, n, target), None, "{k} x {n} at {target}");
            }
        }
        // The wide products and the vocabulary projections were never split.
        for (k, n) in [(960, 2560), (2048, 8192), (576, 49152), (896, 151_936)] {
            assert_eq!(auto_split(k, n, 160), None, "{k} x {n}");
        }
    }

    #[test]
    fn splits_are_whole_steps_and_none_is_empty() {
        assert_eq!(MAX_SPLITS, 64);
        assert_eq!(
            split_of(576, 5),
            Split {
                splits: 5,
                rows: 128
            }
        );
        // The last range is the short one: 131 rows in 2 ranges are 80 and 51.
        assert_eq!(
            split_of(131, 2),
            Split {
                splits: 2,
                rows: 80
            }
        );
        assert_eq!(
            split_of(1001, 3),
            Split {
                splits: 3,
                rows: 336
            }
        );
        // One split is one range as long as K rounded up to a step.
        assert_eq!(
            split_of(100, 1),
            Split {
                splits: 1,
                rows: 112
            }
        );
        // More splits than steps leave one range per step.
        assert_eq!(
            split_of(130, 64),
            Split {
                splits: 9,
                rows: 16
            }
        );
        assert_eq!(
            split_of(2048, 64),
            Split {
                splits: 64,
                rows: 32
            }
        );
        // A request past MAX_SPLITS is cut to it, and 0 is read as 1.
        assert_eq!(
            split_of(576, 1000),
            Split {
                splits: 36,
                rows: 16
            }
        );
        assert_eq!(
            split_of(2048, 1000),
            Split {
                splits: 64,
                rows: 32
            }
        );
        assert_eq!(split_of(576, 0).splits, 1);
        for k in [128, 130, 131, 576, 1001, 4864, 8192] {
            for requested in [1, 2, 3, 5, 9, 64] {
                let Split { splits, rows } = split_of(k, requested);
                assert_eq!(rows % 16, 0, "{k} / {requested}");
                assert!(
                    (1..=requested.max(1)).contains(&splits),
                    "{k} / {requested}"
                );
                assert!(
                    splits * rows >= k && (splits - 1) * rows < k,
                    "{k} / {requested}"
                );
            }
        }
    }
}
