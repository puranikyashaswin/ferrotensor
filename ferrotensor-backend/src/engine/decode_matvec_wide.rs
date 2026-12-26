//! The wide decode matvec: one row of activations against an f32 or f16
//! weight stored `[K, N]`, like [`decode_matvec`](super::decode_matvec), with
//! a workgroup tile of 16, 32 or 64 columns and 1 to 8 rows loaded per thread
//! and step (see matvec_decode_wide.wgsl).

use super::{grid, immediate_params, uniform, ComputeEngine, Epilogue, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Threads of one workgroup, fixed by the shader.
pub(super) const THREADS: u32 = 128;

/// Bytes of workgroup memory: 8 f32 partial sums per thread and 128 slots.
const WORKGROUP_BYTES: u32 = 4 * (THREADS * 8 + THREADS);

/// The column tiles the shader is built for: 32, 64 and 128 contiguous bytes
/// of an f16 row.
pub(super) const TILE_COLS: [u32; 3] = [16, 32, 64];

/// Most rows a thread loads before it uses any.
pub(super) const MAX_ROWS: u32 = 8;

/// Fewest workgroups the router accepts for a tile: about one per
/// streaming multiprocessor of an A10G (72). With 8 rows of f16 per thread
/// that is 64 x 16 KiB = 1 MiB in flight, twice what 600 GB/s at 0.8 us of
/// latency needs. Not tuned on a GPU yet.
const MIN_GROUPS: u32 = 64;

/// The shape of one variant of the kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Tile {
    /// Output columns of a workgroup, one of [`TILE_COLS`].
    pub(super) cols: u32,
    /// Rows a thread loads per step, 1 ..= [`MAX_ROWS`].
    pub(super) rows: u32,
}

impl Tile {
    /// Whether the shader can be built for this tile.
    pub(super) fn is_valid(self) -> bool {
        TILE_COLS.contains(&self.cols) && (1..=MAX_ROWS).contains(&self.rows)
    }

    /// Threads that read one row: 8 columns each.
    pub(super) fn lanes(self) -> u32 {
        self.cols / 8
    }

    /// Rows one step of the whole workgroup covers.
    pub(super) fn stride(self) -> u32 {
        THREADS / self.lanes() * self.rows
    }
}

/// Environment variable that picks the kernel `Auto` runs for a decode
/// product: `wide` (the default) or `single`. A benchmarking switch.
pub(super) const DECODE_MATVEC_ENV: &str = "FERROTENSOR_DECODE_MATVEC";

/// Whether `Auto` takes the wide kernel when the variable is unset.
// On: in an NVIDIA A10G run (30 November 2026, benchmarks/RESULTS.md) the
// wide kernel decoded faster than the single pass for every model and prompt
// measured. `FERROTENSOR_DECODE_MATVEC=single` runs the single pass for
// comparison.
const AUTO_WIDE: bool = true;

/// The decode matvec kernel `Auto` runs, fixed when the engine is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DecodeMode {
    /// The single-pass kernel with 16 columns per workgroup.
    Single,
    /// The wide kernel, for the products [`wide_tile`] takes.
    Wide,
}

impl DecodeMode {
    /// The mode without the variable: [`DecodeMode::Wide`] while `AUTO_WIDE` is on.
    fn default_mode() -> Self {
        if AUTO_WIDE {
            Self::Wide
        } else {
            Self::Single
        }
    }

    /// The mode a value of [`DECODE_MATVEC_ENV`] asks for (`None`: unset), or
    /// the message for a value that is neither `single` nor `wide`.
    fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None => Ok(Self::default_mode()),
            Some("single") => Ok(Self::Single),
            Some("wide") => Ok(Self::Wide),
            Some(other) => Err(format!(
                "{DECODE_MATVEC_ENV}={other:?} is neither `single` nor `wide`"
            )),
        }
    }

    /// Reads [`DECODE_MATVEC_ENV`] once; a value that is not valid logs one
    /// warning and leaves the default.
    pub(super) fn from_env() -> Self {
        let value = std::env::var(DECODE_MATVEC_ENV).ok();
        Self::parse(value.as_deref()).unwrap_or_else(|message| {
            log::warn!("{message}; the default decode matvec runs");
            Self::default_mode()
        })
    }

    /// Resolves the `M=1` FP16 decode mode from environment overrides
    /// (`FERROTENSOR_DECODE_MATVEC` or `FERROTENSOR_SKINNY_*`) and, when unset,
    /// from the calibrated [`HardwareCalibration`](crate::calibrate::HardwareCalibration).
    pub(super) fn from_env_and_calibration(
        calibration: Option<&crate::calibrate::HardwareCalibration>,
    ) -> Self {
        let skinny_env_set = std::env::vars_os()
            .any(|(k, v)| k.to_string_lossy().starts_with("FERROTENSOR_SKINNY_") && !v.is_empty());
        Self::resolve_with_calibration(
            &|name| std::env::var(name).ok(),
            skinny_env_set,
            calibration,
        )
    }

    /// Pure resolver for `M=1` FP16 decode mode: explicit env overrides beat
    /// cached calibration, which beats the built-in default.
    pub(super) fn resolve_with_calibration(
        get: &dyn Fn(&str) -> Option<String>,
        skinny_env_set: bool,
        calibration: Option<&crate::calibrate::HardwareCalibration>,
    ) -> Self {
        if let Some(val) = get(DECODE_MATVEC_ENV).filter(|v| !v.trim().is_empty()) {
            return Self::parse(Some(&val)).unwrap_or_else(|message| {
                log::warn!("{message}; the default decode matvec runs");
                Self::default_mode()
            });
        }
        if skinny_env_set {
            if let Some(val) = get("FERROTENSOR_SKINNY_MODE").filter(|v| !v.trim().is_empty()) {
                return Self::parse(Some(&val)).unwrap_or_else(|message| {
                    log::warn!("{message}; the default decode matvec runs");
                    Self::default_mode()
                });
            }
            return Self::default_mode();
        }
        if let Some(cal) = calibration {
            match cal.decode_skinny.preferred_m1_f16_mode.trim() {
                "single" => return Self::Single,
                "wide" => return Self::Wide,
                _ => {}
            }
        }
        Self::default_mode()
    }

    /// Mode name (`"wide"` or `"single"`).
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Wide => "wide",
        }
    }
}

/// The tile `Auto` gives a decode product with `n` columns and a `dtype`
/// weight in `mode`, or `None` for the single-pass kernel.
pub(super) fn auto_tile(mode: DecodeMode, dtype: DType, n: u32) -> Option<Tile> {
    match mode {
        DecodeMode::Single => None,
        DecodeMode::Wide => wide_tile(dtype, n),
    }
}

/// The tile the wide heuristic gives a decode product with `n` columns and a
/// `dtype` weight, or `None` for the single-pass kernel.
// The widest tile whose grid has MIN_GROUPS workgroups, 64 columns before 32.
// A narrower product keeps the 16-column kernel, which has the most
// workgroups. An f32 row is twice the bytes of an f16 row, so it loads 4 rows
// per step where f16 loads 8, for the same bytes in flight.
pub(super) fn wide_tile(dtype: DType, n: u32) -> Option<Tile> {
    let rows = match dtype {
        DType::FP16 => 8,
        DType::FP32 => 4,
        DType::Q4 | DType::Q8 => return None,
    };
    [64, 32]
        .into_iter()
        .find(|&cols| n.div_ceil(cols) >= MIN_GROUPS)
        .map(|cols| Tile { cols, rows })
}

/// The tile `Auto` gives an f16 decode product on Metal, or `None` for the
/// heuristic of [`wide_tile`].
// On an Apple M2 (SmolLM2-135M shapes, weights rotated through 256 MB so the
// system cache does not hold them) 64 columns and 4 rows ran every projection
// as fast as or faster than the single pass and the 8-row tile: the fused QKV
// product (N 960) took 20.5 us against 25 to 37 us.
pub(super) fn metal_tile(dtype: DType, n: u32) -> Option<Tile> {
    (dtype == DType::FP16 && n >= METAL_MIN_N).then_some(Tile { cols: 64, rows: 4 })
}

/// Fewest columns of a product the Metal tile takes.
const METAL_MIN_N: u32 = 512;

/// A compiled variant: its tile and whether the weights are f16.
type Key = (Tile, bool);

/// The wide decode matvec kernels of one engine.
#[derive(Default)]
pub(super) struct DecodeWide {
    /// The kernels, compiled the first time a variant runs; `None` is a
    /// variant this device refused.
    kernels: Mutex<HashMap<Key, Option<Arc<Kernel>>>>,
}

/// The unrolled step of the shader: the loads of `rows` rows, then the products.
#[cfg(test)]
fn accumulate(rows: u32) -> String {
    super::decode_matvec_gen::emit_accumulate("mvd_accumulate", rows)
}

/// The WGSL of the wide decode matvec for `tile` and f16 (`half_w`) or f32 weights.
pub(super) fn source(tile: Tile, half_w: bool) -> String {
    super::decode_matvec_gen::wide(
        tile.cols,
        tile.lanes(),
        tile.rows,
        tile.stride(),
        THREADS / tile.cols,
        half_w,
    )
}

/// Builds the wide kernel of `tile`, or returns why the device refused it.
fn compile(
    ctx: &WgpuContext,
    immediates: bool,
    tile: Tile,
    half_w: bool,
) -> Result<Kernel, String> {
    let mut src = source(tile, half_w);
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matvec_decode_wide", src)
    })?;
    ctx.catch_errors(|| Kernel::new(ctx, &module, "matvec_decode_wide"))
}

impl ComputeEngine {
    /// Whether this device has the threads and workgroup memory the wide decode matvec needs.
    pub(super) fn decode_matvec_wide_fits(&self) -> bool {
        THREADS <= self.small_m_max_threads && WORKGROUP_BYTES <= self.small_m_max_bytes
    }

    /// The wide decode matvec for `tile`, compiled on first use, or `None`
    /// when this device refused it.
    // The module is its own, so a shader error on one backend costs this
    // kernel and not the engine; `catch_errors` opens the scopes wgpu needs
    // to report it instead of panicking.
    fn decode_wide_kernel(
        &self,
        ctx: &WgpuContext,
        tile: Tile,
        half_w: bool,
    ) -> Option<Arc<Kernel>> {
        let mut cache = self
            .decode_wide
            .kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache
            .entry((tile, half_w))
            .or_insert_with(|| match compile(ctx, self.immediates, tile, half_w) {
                Ok(kernel) => Some(Arc::new(kernel)),
                Err(e) => {
                    log::warn!(
                        "the wide decode matvec {tile:?} is off, the previous kernel runs: {e}"
                    );
                    None
                }
            })
            .as_ref()
            .map(Arc::clone)
    }

    /// Records `out[1, N] = alpha * a[1, K] @ w[K, N] + beta * out` (`ep`)
    /// with the wide decode matvec of `tile`, and returns whether it did;
    /// `false` records nothing.
    // `w` is f32 or f16. The caller checks `decode_matvec::routes` or the
    // like, `decode_matvec_wide_fits` and `tile.is_valid()`.
    pub(super) fn matvec_decode_wide(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, w, out]: [&UnifiedTensor; 3],
        tile: Tile,
        ep: Epilogue,
    ) -> bool {
        let half_w = matches!(w.dtype, DType::FP16);
        let Some(kernel) = self.decode_wide_kernel(ctx, tile, half_w) else {
            return false;
        };
        let label = KernelLabel {
            entry: if half_w {
                "matvec_decode_wide_h"
            } else {
                "matvec_decode_wide"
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
            grid(n.div_ceil(tile.cols)),
        );
        true
    }

    /// Records a decode product with the wide kernel when the engine's
    /// [`DecodeMode`] is `Wide` and [`wide_tile`] takes `n` columns, and
    /// returns whether it did; `false` records nothing and the caller runs
    /// the previous decode kernel.
    // The caller checks `decode_matvec::routes` and `decode_matvec_fits`.
    pub(super) fn matvec_decode_wide_routed(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        if !self.decode_matvec_wide_fits() {
            return false;
        }
        let mode = if tensors[1].dtype == DType::FP16 {
            self.decode_mode_f16
        } else {
            self.decode_mode
        };
        let metal = self
            .decode_metal
            .then(|| metal_tile(tensors[1].dtype, n))
            .flatten()
            .filter(|_| mode == DecodeMode::Wide);
        let Some(tile) = metal.or_else(|| auto_tile(mode, tensors[1].dtype, n)) else {
            return false;
        };
        self.matvec_decode_wide(ctx, (k, n), tensors, tile, ep)
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        accumulate, auto_tile, metal_tile, source, wide_tile, DecodeMode, Tile, DECODE_MATVEC_ENV,
        MAX_ROWS, THREADS, TILE_COLS, WORKGROUP_BYTES,
    };
    use crate::DType;

    const MARKERS: [&str; 9] = [
        "%W_VEC4%",
        "%ROW%",
        "%ACCUMULATE%",
        "%COLS%",
        "%LANES%",
        "%ROWS%",
        "%STRIDE%",
        "%PARTS%",
        "%SLOTS%",
    ];

    /// Every tile the shader is built for, with 1, 2, 3, 4 and 8 rows per step.
    fn tiles() -> Vec<Tile> {
        let mut all = Vec::new();
        for cols in TILE_COLS {
            for rows in [1, 2, 3, 4, MAX_ROWS] {
                all.push(Tile { cols, rows });
            }
        }
        all
    }

    fn validator(extra: naga::valid::Capabilities) -> naga::valid::Validator {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // `unpack2x16float` needs this capability (see decode_matvec.rs).
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32 | extra,
        )
    }

    #[test]
    fn every_variant_validates_and_leaves_no_marker() {
        for tile in tiles() {
            for half_w in [false, true] {
                let src = source(tile, half_w);
                let what = format!("wide {tile:?} half_w {half_w}");
                assert!(
                    !MARKERS.iter().any(|marker| src.contains(marker)),
                    "{what}: a marker is left"
                );
                assert!(src.contains("fn matvec_decode_wide("));
                let module = match naga::front::wgsl::parse_str(&src) {
                    Ok(m) => m,
                    Err(e) => panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(&src)),
                };
                if let Err(e) = validator(naga::valid::Capabilities::empty()).validate(&module) {
                    panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(&src));
                }
            }
        }
    }

    #[test]
    fn the_immediates_form_validates() {
        for tile in [
            Tile { cols: 16, rows: 4 },
            Tile { cols: 32, rows: 8 },
            Tile { cols: 64, rows: 8 },
        ] {
            for half_w in [false, true] {
                let src = super::immediate_params(&source(tile, half_w));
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
                        "wide immediates {tile:?} half_w {half_w}: WGSL validation error:\n{}",
                        e.emit_to_string(&src)
                    );
                }
            }
        }
    }

    #[test]
    fn the_constants_follow_the_tile() {
        // (cols, rows, lanes, stride, parts): 128 threads, so slices = 128 / lanes.
        for (cols, rows, lanes, stride, parts) in [
            (16, 4, 2, 256, 8),
            (32, 8, 4, 256, 4),
            (64, 8, 8, 128, 2),
            (64, 1, 8, 16, 2),
        ] {
            let src = source(Tile { cols, rows }, true);
            for line in [
                format!("const MVW_COLS: u32 = {cols}u;"),
                format!("const MVW_LANES: u32 = {lanes}u;"),
                format!("const MVW_ROWS: u32 = {rows}u;"),
                format!("const MVW_STRIDE: u32 = {stride}u;"),
                format!("const MVW_PARTS: u32 = {parts}u;"),
            ] {
                assert!(src.contains(&line), "{cols} x {rows}: {line}");
            }
        }
        // Workgroup memory is the previous kernel's shared variant: 4608 bytes.
        assert_eq!(WORKGROUP_BYTES, 4608);
        assert!(source(Tile { cols: 64, rows: 8 }, true).contains("array<f32, 1024>"));
        assert!(source(Tile { cols: 64, rows: 8 }, true).contains("array<f32, 128>"));
    }

    #[test]
    fn the_metal_tile_takes_wide_f16_products_only() {
        let tile = Some(Tile { cols: 64, rows: 4 });
        assert_eq!(metal_tile(DType::FP16, 960), tile);
        assert_eq!(metal_tile(DType::FP16, 576), tile);
        assert_eq!(metal_tile(DType::FP16, 512), tile);
        assert_eq!(metal_tile(DType::FP16, 511), None);
        assert_eq!(metal_tile(DType::FP32, 3072), None);
        assert_eq!(metal_tile(DType::Q8, 3072), None);
        assert!(tile.is_some_and(Tile::is_valid));
    }

    #[test]
    fn the_step_loads_every_row_before_the_first_product() {
        let step = accumulate(8);
        let last_load = step.rfind("mvd_row(").unwrap_or(0);
        let first_fma = step.find("fma(").unwrap_or(usize::MAX);
        assert!(last_load < first_fma);
        assert_eq!(step.matches("mvd_row(").count(), 8);
        assert_eq!(step.matches("fma(").count(), 16);
        assert!(step.contains("mvd_row(r + 7u, n8, c)"));
        assert!(step.contains("mvd_row(r, n8, c)"));
        assert_eq!(accumulate(1).matches("mvd_row(").count(), 1);
    }

    #[test]
    fn heuristic_takes_wide_products_and_keeps_narrow_ones() {
        // The heuristic behind `FERROTENSOR_DECODE_MATVEC=wide`.
        let f16 = |n| wide_tile(DType::FP16, n);
        // Llama-3.2-1B and SmolLM2-1.7B: q, o and down (N = 2048) get 32
        // columns and 64 workgroups, gate and up (8192) 64 columns and 128.
        assert_eq!(f16(2048), Some(Tile { cols: 32, rows: 8 }));
        assert_eq!(f16(8192), Some(Tile { cols: 64, rows: 8 }));
        assert_eq!(f16(5632), Some(Tile { cols: 64, rows: 8 }));
        // The vocabulary projections.
        for n in [49_152, 128_256, 151_936] {
            assert_eq!(f16(n), Some(Tile { cols: 64, rows: 8 }), "{n}");
        }
        // Qwen2.5-0.5B: 4864 gives 76 workgroups of 64 columns.
        assert_eq!(f16(4864), Some(Tile { cols: 64, rows: 8 }));
        // The narrow projections keep the 16-column kernel.
        for n in [128, 192, 320, 512, 576, 896, 960, 1536, 2008] {
            assert_eq!(f16(n), None, "{n}");
        }
        // The edge: 64 workgroups of 32 columns start at N = 2017.
        assert_eq!(f16(2016), None);
        assert_eq!(f16(2024), Some(Tile { cols: 32, rows: 8 }));
        assert_eq!(f16(4032), Some(Tile { cols: 32, rows: 8 }));
        assert_eq!(f16(4040), Some(Tile { cols: 64, rows: 8 }));
        // f32 loads 4 rows per step; 4-bit weights are never taken.
        assert_eq!(
            wide_tile(DType::FP32, 8192),
            Some(Tile { cols: 64, rows: 4 })
        );
        assert_eq!(wide_tile(DType::Q4, 8192), None);
        assert_eq!(wide_tile(DType::Q8, 8192), None);
        for tile in tiles() {
            assert!(tile.is_valid());
        }
        assert!(!Tile { cols: 128, rows: 4 }.is_valid());
        assert!(!Tile { cols: 24, rows: 4 }.is_valid());
        assert!(!Tile { cols: 32, rows: 0 }.is_valid());
        assert!(!Tile { cols: 32, rows: 9 }.is_valid());
    }

    #[test]
    fn auto_never_takes_wide_unless_the_mode_asks() {
        // Every shape of the heuristic test and the narrow ones, f16, f32 and 4-bit.
        let shapes = [
            128, 512, 896, 2016, 2024, 2048, 4040, 4864, 8192, 49_152, 128_256, 151_936,
        ];
        for dtype in [DType::FP16, DType::FP32, DType::Q4, DType::Q8] {
            for n in shapes {
                assert_eq!(
                    auto_tile(DecodeMode::Single, dtype, n),
                    None,
                    "{dtype:?} {n}"
                );
                assert_eq!(
                    auto_tile(DecodeMode::Wide, dtype, n),
                    wide_tile(dtype, n),
                    "{dtype:?} {n}"
                );
            }
        }
        assert_eq!(
            auto_tile(DecodeMode::Wide, DType::FP16, 8192),
            Some(Tile { cols: 64, rows: 8 })
        );
        assert_eq!(auto_tile(DecodeMode::Wide, DType::FP16, 512), None);
        // Without the variable the mode is the wide kernel.
        assert_eq!(DecodeMode::parse(None), Ok(DecodeMode::Wide));
        assert_eq!(DecodeMode::default_mode(), DecodeMode::Wide);
    }

    #[test]
    fn the_variable_value_picks_the_mode() {
        assert_eq!(DecodeMode::parse(Some("single")), Ok(DecodeMode::Single));
        assert_eq!(DecodeMode::parse(Some("wide")), Ok(DecodeMode::Wide));
        assert_eq!(DecodeMode::parse(Some(" wide\n")), Ok(DecodeMode::Wide));
        // A value that is not one of the two is an error for `from_env` to
        // turn into a warning and the default; `parse` names the variable.
        for bad in ["", "Wide", "split", "1", "on", "wide,single"] {
            let Err(message) = DecodeMode::parse(Some(bad)) else {
                panic!("{bad:?} was taken");
            };
            assert!(message.contains(DECODE_MATVEC_ENV), "{bad:?}: {message}");
            assert!(
                message.contains("`single` nor `wide`"),
                "{bad:?}: {message}"
            );
        }
    }

    /// Follows the index arithmetic of the shader on the CPU: every row of
    /// every 8-column block of `w` is read by exactly one thread, no thread
    /// reads past K, and the reduction adds each K slice of a column once.
    #[test]
    fn threads_cover_every_weight_once() {
        for tile in tiles() {
            let (lanes, stride) = (tile.lanes(), tile.stride());
            let slices = THREADS / lanes;
            let parts = THREADS / tile.cols;
            for k in [128u32, 130, 255, 256, 257, 1001, 2048] {
                // N = 8 times an odd number of blocks, so the last workgroup is short.
                for n8 in [1u32, 5, 9, 2 * lanes + 1] {
                    let groups = (n8 * 8).div_ceil(tile.cols);
                    let mut hits = vec![0u32; (k * n8) as usize];
                    for wg in 0..groups {
                        for lid in 0..THREADS {
                            let lane = lid & (lanes - 1);
                            let slice = lid / lanes;
                            let c = wg * lanes + lane;
                            if c >= n8 {
                                continue;
                            }
                            let full = k / stride * stride;
                            let mut rows = Vec::new();
                            let mut base = 0;
                            while base < full {
                                rows.extend((0..tile.rows).map(|j| base + slice * tile.rows + j));
                                base += stride;
                            }
                            let mut r = full + slice * tile.rows;
                            while r < k {
                                rows.extend((0..tile.rows).map(|j| r + j).filter(|&row| row < k));
                                r += stride;
                            }
                            for row in rows {
                                assert!(row < k, "{tile:?} k {k}: row {row} is past K");
                                hits[(row * n8 + c) as usize] += 1;
                            }
                        }
                    }
                    assert!(
                        hits.iter().all(|&h| h == 1),
                        "{tile:?} k {k} n8 {n8}: a weight is read 0 or 2 times"
                    );
                }
            }
            // The reduction: column q reads slice s = 8 part + u of its block,
            // from the thread that holds that block of that slice.
            for q in 0..tile.cols {
                let mut seen = vec![0u32; slices as usize];
                for part in 0..parts {
                    for u in 0..8 {
                        let s = part * 8 + u;
                        let thread = s * lanes + (q >> 3);
                        assert!(thread < THREADS, "{tile:?} q {q}: thread {thread}");
                        assert_eq!(thread & (lanes - 1), q >> 3, "{tile:?} q {q}: block");
                        assert_eq!(thread / lanes, s, "{tile:?} q {q}: slice");
                        seen[s as usize] += 1;
                    }
                }
                assert!(
                    seen.iter().all(|&h| h == 1),
                    "{tile:?} q {q}: slices {seen:?}"
                );
            }
        }
    }

    #[test]
    fn calibrated_m1_f16_decode_mode_seeds_default_and_yields_to_env() {
        use crate::calibrate::{
            AttentionFusionCalibration, DecodeSkinnyCalibration, HardwareCalibration,
            MatrixCoresCalibration, MemoryRoofline, CALIBRATION_SCHEMA_VERSION,
        };
        let cal = HardwareCalibration {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            ferrotensor_version: env!("CARGO_PKG_VERSION").to_owned(),
            adapter_name: "GPU".to_owned(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv".to_owned(),
            backend: "Vulkan".to_owned(),
            memory_roofline: MemoryRoofline {
                vram_gbps: 500.0,
                l2_gbps: 1200.0,
                reduction_gbps: 400.0,
                reduction_gelem_per_s: 100.0,
                subgroup_size: Some(32),
                large_buffer_bytes: 64 << 20,
                l2_buffer_bytes: 1 << 20,
            },
            matrix_cores: MatrixCoresCalibration {
                coop_available: true,
                peak_tflops: 50.0,
                buckets: Vec::new(),
            },
            decode_skinny: DecodeSkinnyCalibration {
                preferred_m1_f16_mode: "single".to_owned(),
                buckets: Vec::new(),
            },
            attention_fusion: AttentionFusionCalibration {
                qkv_fuse_min_rows: Some(256),
                gate_up_fuse_max_width_by_rows: std::collections::BTreeMap::new(),
                flash_rows: 32,
                flash_coop_preferred: true,
                buckets: Vec::new(),
            },
            multi_card_exchange: None,
            calibration_seconds: 1.0,
        };

        let none = |_: &str| None;
        // Without env overrides, calibration selects `Single`.
        assert_eq!(
            DecodeMode::resolve_with_calibration(&none, false, Some(&cal)),
            DecodeMode::Single
        );
        // Explicit `FERROTENSOR_DECODE_MATVEC=wide` overrides calibration.
        let wide_env = |name: &str| {
            if name == DECODE_MATVEC_ENV {
                Some("wide".to_owned())
            } else {
                None
            }
        };
        assert_eq!(
            DecodeMode::resolve_with_calibration(&wide_env, false, Some(&cal)),
            DecodeMode::Wide
        );
        // Any `FERROTENSOR_SKINNY_*` env override prevents calibration override.
        assert_eq!(
            DecodeMode::resolve_with_calibration(&none, true, Some(&cal)),
            DecodeMode::Wide
        );
    }
}
