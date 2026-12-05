//! The decode matvec for a weight stored `[N, K]`: one row of activations
//! against an f32 or f16 weight whose output column is one contiguous row of
//! `K` values, the order of a checkpoint (see matvec_decode_nk.wgsl). The
//! router sends one-row products against such a weight to it (see
//! [`routes`]), which is how the head of a tied model reads the embedding
//! table; `MatmulPath::DecodeMatvecNk` forces it.

use super::decode_matvec::{MIN_DIM, ROW_F16, ROW_F32};
use super::{grid, immediate_params, uniform, ComputeEngine, Epilogue, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::{Arc, OnceLock};

/// Threads of one workgroup, fixed by the shader.
const THREADS: u32 = 128;

/// Output columns of one workgroup, fixed by the shader.
pub(super) const COLS: u32 = 4;

/// The least K at which an f16 weight with fewer than `MIN_DIM` columns is
/// routed to the `[N, K]` decode matvec.
const NARROW_MIN_K: u32 = 1024;

/// Bytes of workgroup memory: 512 + 128 + 16 f32 of partial sums.
const WORKGROUP_BYTES: u32 = 4 * (512 + 128 + 16);

/// The `[N, K]` decode kernels of one engine, compiled the first time each
/// runs: index 0 for f32 weights, 1 for f16. `None` is a variant this device
/// refused.
#[derive(Default)]
pub(super) struct DecodeNk {
    kernels: [OnceLock<Option<Arc<Kernel>>>; 2],
    /// The few-lanes f16 kernel of Metal, see [`lanes_source`].
    lanes: OnceLock<Option<Arc<Kernel>>>,
}

const LANES_TEMPLATE: &str = include_str!("../shaders/matvec_decode_nk_lanes.wgsl");

/// Threads that share one column in the few-lanes kernel.
// On an Apple M2 (the tied head of SmolLM2-135M, K 576, N 49,152, weights
// rotated through 256 MB) 2 and 4 lanes ran in 599 and 603 us where 8, 16 and
// 32 took 616 to 635 us and the 128-slice kernel 798 us (3 December 2026).
const LANES: u32 = 4;

/// The WGSL of the few-lanes `[N, K]` decode matvec for f16 weights.
pub(super) fn lanes_source(lanes: u32) -> String {
    LANES_TEMPLATE
        .replace("\r\n", "\n")
        .replace("%W_VEC4%", "vec4<u32>")
        .replace("%ROW%", ROW_F16)
        .replace("%LANES%", &lanes.to_string())
}

const TEMPLATE: &str = include_str!("../shaders/matvec_decode_nk.wgsl");

/// Whether the router sends `out[1, N] = a[1, K] @ b[N, K]^T` with a `dtype`
/// weight to the `[N, K]` decode matvec.
// It takes an f32 or f16 weight with K a multiple of 8 (a thread loads 8
// values of a row), and N and K both at least MIN_DIM, as `decode_matvec::routes`
// does for a `[K, N]` weight. Without this route the head of a tied model ran
// on the general matmul kernels: 47 ms per token against 5.8 ms with it
// (SmolLM2-135M on an Apple M2).
//
// An f16 weight with a long K and fewer than MIN_DIM columns takes it too: the
// thin kernel runs such a product in one or two workgroups, each stepping
// through all of K (the four stream gates of a Qwen4 hyper-connection, K 8192
// and N 4, took 2 ms per dispatch on an Apple M2).
pub(super) fn routes(dtype: DType, (k, n): (u32, u32)) -> bool {
    let wide = matches!(dtype, DType::FP32 | DType::FP16) && k >= MIN_DIM && n >= MIN_DIM;
    let narrow = dtype == DType::FP16 && k >= NARROW_MIN_K && (1..MIN_DIM).contains(&n);
    (wide || narrow) && k.is_multiple_of(8)
}

/// The WGSL of the `[N, K]` decode matvec for f16 (`half_w`) or f32 weights.
// The row loaders are those of the `[K, N]` kernel: `mvd_row(column, K / 8,
// block)` reads block `block` of row `column`.
pub(super) fn source(half_w: bool) -> String {
    TEMPLATE
        .replace("\r\n", "\n")
        .replace("%W_VEC4%", if half_w { "vec4<u32>" } else { "vec4<f32>" })
        .replace("%ROW%", if half_w { ROW_F16 } else { ROW_F32 })
}

/// Builds the kernel for f16 (`half_w`) or f32 weights, or returns why the device refused it.
fn compile(ctx: &WgpuContext, immediates: bool, half_w: bool) -> Result<Kernel, String> {
    let mut src = source(half_w);
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matvec_decode_nk", src)
    })?;
    ctx.catch_errors(|| Kernel::new(ctx, &module, "matvec_decode_nk"))
}

impl ComputeEngine {
    /// Whether this device has the threads and workgroup memory the `[N, K]` decode matvec needs.
    pub(super) fn decode_matvec_nk_fits(&self) -> bool {
        THREADS <= self.small_m_max_threads && WORKGROUP_BYTES <= self.small_m_max_bytes
    }

    /// The kernel for f16 (`half_w`) or f32 weights, compiled on first use,
    /// or `None` when this device refused it.
    // The module is its own, so a shader error costs this kernel and not the
    // engine; `catch_errors` opens the scopes wgpu needs to report it.
    fn decode_nk_kernel(&self, ctx: &WgpuContext, half_w: bool) -> Option<Arc<Kernel>> {
        self.decode_nk.kernels[usize::from(half_w)]
            .get_or_init(|| match compile(ctx, self.immediates, half_w) {
                Ok(kernel) => Some(Arc::new(kernel)),
                Err(e) => {
                    log::warn!("the [N, K] decode matvec is off on this device: {e}");
                    None
                }
            })
            .as_ref()
            .map(Arc::clone)
    }

    /// The few-lanes f16 kernel, compiled on first use, or `None` when this
    /// device refused it.
    fn decode_nk_lanes_kernel(&self, ctx: &WgpuContext) -> Option<Arc<Kernel>> {
        self.decode_nk
            .lanes
            .get_or_init(|| {
                let mut src = lanes_source(LANES);
                if self.immediates {
                    src = immediate_params(&src);
                }
                let built = ctx
                    .catch_errors(|| {
                        ctx.shader_checks()
                            .module(&ctx.device, "matvec_decode_nk_lanes", src)
                    })
                    .and_then(|module| {
                        ctx.catch_errors(|| Kernel::new(ctx, &module, "matvec_decode_nk_lanes"))
                    });
                match built {
                    Ok(kernel) => Some(Arc::new(kernel)),
                    Err(e) => {
                        log::warn!("the few-lanes decode matvec is off on this device: {e}");
                        None
                    }
                }
            })
            .as_ref()
            .map(Arc::clone)
    }

    /// Records `out[1, N] = alpha * a[1, K] @ w[N, K]^T + beta * out` (`ep`)
    /// and returns whether it did; `false` records nothing.
    // `w` is f32 or f16 and `K` is a multiple of 8; the caller checks both
    // and `decode_matvec_nk_fits`.
    pub(super) fn matvec_decode_nk(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, w, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        let half_w = matches!(w.dtype, DType::FP16);
        // Few columns leave the few-lanes kernel with almost no threads at
        // work: the kernel that splits K over 128 threads takes them.
        let lanes = (half_w && self.decode_metal && n >= MIN_DIM)
            .then(|| self.decode_nk_lanes_kernel(ctx))
            .flatten();
        let (kernel, entry, cols) = if let Some(kernel) = lanes {
            (kernel, "matvec_decode_nk_lanes_h", THREADS / LANES)
        } else {
            let Some(kernel) = self.decode_nk_kernel(ctx, half_w) else {
                return false;
            };
            let entry = if half_w {
                "matvec_decode_nk_h"
            } else {
                "matvec_decode_nk"
            };
            (kernel, entry, COLS)
        };
        let label = KernelLabel {
            entry,
            layout: "a@bt",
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
            grid(n.div_ceil(cols)),
        );
        true
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{routes, source, THREADS, WORKGROUP_BYTES};
    use crate::DType;

    #[test]
    fn routes_take_wide_f16_and_f32_weights_with_k_a_multiple_of_8() {
        // The tied head of SmolLM2-135M, [vocab, hidden] f16.
        assert!(routes(DType::FP16, (576, 49_152)));
        assert!(routes(DType::FP32, (576, 49_152)));
        assert!(routes(DType::FP16, (128, 128)));
        // K off a multiple of 8, a side under 128, and the packed formats.
        assert!(!routes(DType::FP16, (130, 49_152)));
        assert!(!routes(DType::FP16, (576, 127)));
        assert!(!routes(DType::FP16, (576, 0)));
        assert!(!routes(DType::FP16, (120, 49_152)));
        assert!(!routes(DType::Q4, (576, 49_152)));
        assert!(!routes(DType::Q8, (576, 49_152)));
    }

    #[test]
    fn routes_take_a_narrow_f16_weight_only_with_a_long_k() {
        // The stream gates of a Qwen4 hyper-connection, and a narrow
        // projection of a DeltaNet layer.
        assert!(routes(DType::FP16, (8192, 4)));
        assert!(routes(DType::FP16, (2048, 32)));
        assert!(routes(DType::FP16, (1024, 127)));
        // A short K, a K off a multiple of 8, f32 and the packed formats.
        assert!(!routes(DType::FP16, (1016, 4)));
        assert!(!routes(DType::FP16, (8190, 4)));
        assert!(!routes(DType::FP32, (8192, 4)));
        assert!(!routes(DType::Q4, (8192, 4)));
    }

    fn validator(extra: naga::valid::Capabilities) -> naga::valid::Validator {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // `unpack2x16float` needs this capability (see decode_matvec.rs).
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32 | extra,
        )
    }

    #[test]
    fn both_variants_validate_and_leave_no_marker() {
        for half_w in [false, true] {
            let src = source(half_w);
            assert!(
                !["%W_VEC4%", "%ROW%"]
                    .iter()
                    .any(|marker| src.contains(marker)),
                "half_w {half_w}: a marker is left"
            );
            assert!(src.contains("fn matvec_decode_nk("));
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!(
                    "half_w {half_w}: WGSL parse error:\n{}",
                    e.emit_to_string(&src)
                ),
            };
            if let Err(e) = validator(naga::valid::Capabilities::empty()).validate(&module) {
                panic!(
                    "half_w {half_w}: WGSL validation error:\n{}",
                    e.emit_to_string(&src)
                );
            }
        }
    }

    #[test]
    fn the_immediates_form_validates() {
        for half_w in [false, true] {
            let src = super::immediate_params(&source(half_w));
            assert!(!src.contains("var<uniform>"));
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
            };
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                super::super::IMMEDIATE_BYTES
            );
            if let Err(e) = validator(naga::valid::Capabilities::IMMEDIATES).validate(&module) {
                panic!(
                    "nk immediates half_w {half_w}: WGSL validation error:\n{}",
                    e.emit_to_string(&src)
                );
            }
        }
    }

    #[test]
    fn the_few_lanes_variant_validates_and_leaves_no_marker() {
        let src = super::lanes_source(super::LANES);
        assert!(!["%W_VEC4%", "%ROW%", "%LANES%"]
            .iter()
            .any(|marker| src.contains(marker)));
        assert!(src.contains("fn matvec_decode_nk_lanes("));
        assert!(src.contains("const MVL_LANES: u32 = 4u;"));
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
        };
        if let Err(e) = validator(naga::valid::Capabilities::empty()).validate(&module) {
            panic!("WGSL validation error:\n{}", e.emit_to_string(&src));
        }
        let imm = super::immediate_params(&src);
        let module = match naga::front::wgsl::parse_str(&imm) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&imm)),
        };
        if let Err(e) = validator(naga::valid::Capabilities::IMMEDIATES).validate(&module) {
            panic!("immediates validation error:\n{}", e.emit_to_string(&imm));
        }
    }

    #[test]
    fn the_constants_match_the_shader() {
        let src = source(true);
        assert!(src.contains("const MVN_COLS: u32 = 4u;"));
        assert!(src.contains("const MVN_THREADS: u32 = 128u;"));
        assert!(src.contains("array<f32, 512>"));
        assert!(src.contains("array<f32, 128>"));
        assert!(src.contains("array<f32, 16>"));
        assert_eq!(THREADS, 128);
        assert_eq!(WORKGROUP_BYTES, 2624);
    }
}
