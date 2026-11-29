//! The decode matvec: one row of activations against an f32 or f16 weight
//! stored `[K, N]`, the product of every linear layer when decoding one token
//! (see matvec_decode.wgsl).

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
}

impl DecodeMatvec {
    pub(super) fn new(ctx: &WgpuContext) -> Self {
        Self {
            subgroup: fixed_subgroup_size(ctx),
            kernels: Mutex::new(HashMap::new()),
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

const ROW_F32: &str = "\
// Columns 8 * c .. 8 * c + 8 of row k of w: two 16-byte loads.
fn mvd_row(k: u32, n8: u32, c: u32) -> MvdRow {
    let i = (k * n8 + c) * 2u;
    return MvdRow(mvd_w[i], mvd_w[i + 1u]);
}";

const ROW_F16: &str = "\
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

/// The WGSL of the decode matvec for f16 (`half_w`) or f32 weights, reduced with `subgroup`.
// The f16 weights are pairs in `u32` words. A `subgroup` of `None` reduces in
// workgroup memory.
pub(super) fn source(subgroup: Option<u32>, half_w: bool) -> String {
    let (args, shared, reduce, slots) = match subgroup {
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
    };
    TEMPLATE
        .replace("\r\n", "\n")
        .replace("%W_VEC4%", if half_w { "vec4<u32>" } else { "vec4<f32>" })
        .replace("%ROW%", if half_w { ROW_F16 } else { ROW_F32 })
        .replace("%SHARED%", &shared)
        .replace("%ARGS%", &args)
        .replace("%REDUCE%", &reduce)
        .replace("%SLOTS%", &format!("{slots}u"))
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
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{routes, source, MAX_WORKGROUP_BYTES, MIN_DIM, THREADS};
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
}
