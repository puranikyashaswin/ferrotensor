//! Matmuls on cooperative matrices: `out = alpha * a @ op(b) + beta * out`
//! with f32 `a`, f16 `b`, 16x16x16 f16 fragments and f32 accumulation.
//!
//! The kernel stages `a` (converted to f16) and `b` in workgroup memory, one
//! K step of 32 or 64 at a time (with two staging buffers the next step loads
//! while this one multiplies), and each subgroup of 32 threads multiplies its
//! own block of 16x16 fragments. The accumulators go back through workgroup
//! memory, so the epilogue and the edges of M and N that are not multiples
//! of 16 are handled per element. A product with too few output tiles to
//! fill the GPU splits K over the grid's third dimension, and the split-K
//! reduction adds the slices in order.
//!
//! A value of `a` that f16 cannot hold (beyond +-65504, or NaN) is clamped
//! for the product, counted in [`ComputeEngine::coop_f16_overflows`], and the
//! first element of that workgroup's output tile is set to NaN, so a dynamic
//! loss scaler sees the overflow as a non-finite gradient.
//!
//! Every workgroup array is a multiple of 16 bytes long. The driver packs
//! them one after another, and a cooperative load or store from an address
//! that is not 16-byte aligned reads or writes the aligned address below it
//! (on the A10G a 4-byte atomic among them shifted the results by elements).
//!
//! The module is split by what a later change touches: `tiles` holds the tile
//! shapes, `plan` the router that picks a tile and a K split, `loader` the
//! staging of the operands, `mainloop` the K loop and `epilogue` the writes
//! back, and `autotune` (with its cache file in `autotune_cache`) times the
//! candidates where they run, when `FERROTENSOR_AUTOTUNE=1`. `codes` writes a
//! kernel of its own for the tiles that multiply the codes of a 4-bit weight.
//! This file holds the kernel template, the cache of compiled kernels and the
//! engine methods.

use super::{grid, immediate_params, uniform, Arg, ComputeEngine, Epilogue, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::shader_checks::ShaderChecks;
use crate::{DType, ReadbackError, UnifiedTensor, WgpuContext};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

mod autotune;
pub(crate) mod autotune_cache;
#[cfg(any(
    windows,
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "netbsd",
))]
mod bytes;
mod codes;
#[cfg(any(test, feature = "coop-emulate"))]
#[allow(clippy::expect_used, clippy::panic)]
mod emulate;
mod epilogue;
mod fused;
mod loader;
mod mainloop;
mod plan;
pub(crate) mod selfcheck;
mod shared;
mod tiles;

pub(crate) use autotune::autotune_requested;
use autotune::{candidates, TuneKey, Tuner};
pub use autotune::{AutotuneReport, AUTOTUNE_ENV};
use codes::Rows;
pub(super) use codes::{rows_source, Prepared, ROWS_AT_ONCE};
use epilogue::{poison, store_fragment};
pub(super) use epilogue::{EpilogueKind, BIAS_BINDING, FIRST_BINDING, MAX_SEGMENTS};
use fused::params_vec4s;
pub(super) use fused::{params_vec4s as kind_params_vec4s, reference_source};
use loader::Q4_SCALES_BINDING;
pub(super) use loader::{LoaderKind, WeightKind, MAX_SOURCES, SOURCE_BINDING};
use mainloop::main_loop;
use plan::{grid_fits, plan, plan_codes, plan_fused, plan_metal, plan_q4, split_k};
pub use shared::SharedInput;
use tiles::PAD;
pub use tiles::{CoopConfig, CoopTile};

/// Fewest output rows routed to the kernel: a single row is a decode step and
/// stays on the matvec (592 us against 600 us for the head on an A10G). From 2
/// rows up the kernel reads the weight at the bandwidth of 32 rows, while the
/// thin and small-M kernels lose 1.2x to 5x. Head products of SmolLM2 1.7B on
/// an A10G (`matmul_bench --fused`, 1 December 2026), in microseconds, router
/// before this change against the coop kernel forced: at 4 rows 727 against
/// 603 (forward) and 2148 against 429 (input gradient), at 16 rows 716 against
/// 616 and 850 against 437, at 28 rows 1016 against 622 and 1064 against 445.
/// Earlier, at 32 to 63 rows the kernel with the planner's split beat the
/// small-M kernel in 46 of 48 products of SmolLM2 135M, 360M and 1.7B (20
/// November 2026).
pub const MIN_ROWS: u32 = 2;

/// Environment variable that controls cooperative-matrix routing for 4-bit and
/// 8-bit weights:
///
/// - Unset or empty: off on a bare engine (training, eval, tests), and turned
///   on automatically on measured `16x16` adapters (`Frag::Sixteen`) by
///   overflow-guarded inference paths (`serve`, `generate`, and `chat`) via
///   [`ComputeEngine::enable_inference_coop_quant`] with automatic `f32` step
///   retry when an `f16` staging overflow is seen. Off by default on `8x8`
///   adapters (Apple Metal), `--fast`, and `--speculate mtp`.
/// - `1`: forced on everywhere (training included).
/// - Any other non-empty value (such as `0`): forced off everywhere, even in
///   `serve`, `generate`, and `chat`.
///
/// Off, such a product runs on the kernels that decode the weight in f32. On,
/// an output differs from the exact product by the rounding below.
///
/// - A weight is decoded in f32 (`code * scale + min`, or `code * scale` for
///   8 bits) and rounded to f16 when it is staged. `a` is rounded to f16.
/// - The cooperative matrices accumulate in f32. A product of two f16 values
///   is exact in f32. The K terms are added in f32 in the order the hardware
///   picks (with K split, the partial sums are added afterwards), then `alpha`
///   and `beta` apply in f32. An output is within
///   `gamma * (|alpha| * sum |a_k * w_k| + |beta * old|)` of the exact result
///   on the rounded inputs, with `gamma = (K + 2) u / (1 - (K + 2) u)` and
///   `u = 2^-24`. This assumes that the f16 conversions round to nearest
///   (WGSL leaves the direction open) and that the hardware adds with at least
///   f32 precision.
/// - A decoded weight or a value of `a` beyond 65504 (or NaN) is clamped, the
///   first element of its workgroup's output tile is set to NaN, and it is
///   counted in [`ComputeEngine::coop_f16_overflows`].
const COOP_QUANT_ENV: &str = "FERROTENSOR_COOP_QUANT";

/// Parses [`COOP_QUANT_ENV`]: `None` when unset or empty (caller chooses: off
/// for training, on when inference calls [`ComputeEngine::enable_inference_coop_quant`]),
/// `Some(true)` for `"1"`, and `Some(false)` for any other non-empty value.
fn coop_quant_policy_from_env(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        None | Some("") => None,
        Some("1") => Some(true),
        Some(_) => Some(false),
    }
}

/// Whether `enable_inference_coop_quant` turns quantized cooperative routing on:
/// requires `FERROTENSOR_COOP_QUANT` to be unset and measured `16x16` fragments.
fn inference_coop_quant_allows(frag: Frag, quant_env: Option<bool>) -> bool {
    quant_env.is_none() && frag == Frag::Sixteen
}

/// Whether the router takes a product to the kernel on a device that runs it:
/// the shape suits it, and a 4-bit or 8-bit weight also needs `quant`, the
/// [`COOP_QUANT_ENV`] switch.
fn weight_routes(quant: bool, dtype: DType, dims: (u32, u32, u32)) -> bool {
    shape_routes(dtype, dims) && (quant || !matches!(dtype, DType::Q4 | DType::Q8))
}

/// Whether the shape of a product suits the kernel, apart from whether the
/// device runs it: an f16, 4-bit or 8-bit weight, at least [`MIN_ROWS`] rows,
/// and 16 or more for K and N.
fn shape_routes(dtype: DType, (m, k, n): (u32, u32, u32)) -> bool {
    matches!(dtype, DType::FP16 | DType::Q4 | DType::Q8) && m >= MIN_ROWS && k >= 16 && n >= 16
}

/// The cooperative-matrix weight loader for `dtype`, or `None` for dtypes
/// the kernel does not read (f32). [`coop_key`] settles how many 4-bit codes a
/// thread loads at once, which depends on the tile.
fn weight_kind(dtype: DType) -> Option<WeightKind> {
    match dtype {
        DType::FP16 => Some(WeightKind::F16),
        DType::Q4 => Some(WeightKind::Q4 { words: 1 }),
        DType::Q8 => Some(WeightKind::Q8),
        DType::FP32 => None,
    }
}

/// Orientation of the workgroup staging tile `sb` (`[bn][bk]` stride `AP`
/// when true, `[bk][bn]` stride `BP` when false).
///
/// For f16 weights this matches `transposed_b` directly. Q4 and Q8 weights
/// store a logical `[K, N]` matrix in `[N, K]` order, so `a @ b`
/// (`!transposed_b`) is contiguous along K (`sb` holds `[bn][bk]`) and
/// `a @ b^T` (`transposed_b`) is contiguous along N (`sb` holds `[bk][bn]`).
fn sb_transposed(weight: WeightKind, transposed_b: bool) -> bool {
    match weight {
        WeightKind::F16 => transposed_b,
        WeightKind::Q4 { .. } | WeightKind::Q4Codes { .. } | WeightKind::Q8 => !transposed_b,
    }
}

/// Fewest output rows of a product whose kernel is compiled without index
/// bounds clamps and without loop bounding (see [`Coop::kernel`]).
const UNCHECKED_MIN_ROWS: u32 = 256;

/// Row tiles that consecutive workgroups walk inside one column block before
/// the next column block starts (see the tile map in [`source`]).
const RASTER_GROUP: u32 = 8;

/// Column tiles from which a product walks the grid in groups. On an A10G
/// (notes/raster-2026-11-23.md) the grouped walk was 8 to 9% faster for the
/// gate products at 8192 columns (64 tiles of 128 columns) and 25% faster for
/// the head at 49152 columns, and no faster at 2048 columns (16 to 32 tiles).
/// With few column tiles a wave already spans all of them, so the order has
/// nothing to share. 48 lies between 32 and 64.
const GROUPED_MIN_TILES_N: u32 = 48;

/// Whether the kernel of a product walks the grid in groups of row tiles
/// (see [`RASTER_GROUP`]). Only a forward product against a wide weight stored
/// `[N, K]` and read by the plain loader gains from it. The `[K, N]` products
/// were no faster and the backward ones up to 13% slower (their `n` is the
/// model width, so the wave has little to share), and so was the fused qkv
/// backward, which reads its `a` through a fused loader. Those keep the
/// column-fastest order.
fn grouped_raster(loader: LoaderKind, transposed_b: bool, tile: CoopTile, n: u32) -> bool {
    loader == LoaderKind::Plain && transposed_b && n.div_ceil(tile.bn) >= GROUPED_MIN_TILES_N
}

/// [`RASTER_GROUP`], or the value of `FERROTENSOR_RASTER_GROUP` (read once, for
/// bench sweeps; 1 is the earlier column-fastest order for every product).
fn raster_group() -> u32 {
    static GROUP: OnceLock<u32> = OnceLock::new();
    *GROUP.get_or_init(|| {
        std::env::var("FERROTENSOR_RASTER_GROUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&g| g > 0)
            .unwrap_or(RASTER_GROUP)
    })
}

/// What one compiled kernel is specialised for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct CoopKey {
    tile: CoopTile,
    /// `b` stored `[N, K]` (true) or `[K, N]`.
    transposed_b: bool,
    /// `a` read as `vec4<f32>`, which needs K to be a multiple of 4.
    a_vec4: bool,
    /// `b` read 8 elements at a time, which needs its contiguous storage
    /// dimension (`k` when `transposed_b`, `n` otherwise) to be a multiple of 8.
    b_vec8: bool,
    /// Storage encoding of `b` in global memory.
    weight: WeightKind,
    /// How `a` reaches the staging tile.
    loader: LoaderKind,
    /// What happens to the accumulators.
    epilogue: EpilogueKind,
    /// Whether workgroups walk the grid in groups of row tiles (see
    /// [`grouped_raster`]) rather than along the columns first.
    grouped: bool,
}

/// The cooperative-matrix kernels of a device that has them.
pub(super) struct Coop {
    /// By key and whether the module was compiled without bounds checks.
    kernels: Mutex<HashMap<(CoopKey, bool), Arc<Kernel>>>,
    /// The passes that prepare the rows of `a` for the kernels that multiply codes, by
    /// the group size of the weight and what they round to.
    rows: Mutex<HashMap<(u32, Rows), Arc<Kernel>>>,
    /// The inputs whose prepared rows are kept (see `shared`).
    shared: Mutex<shared::Inputs>,
    /// Whether the device multiplies matrices of bytes (see `bytes.rs`).
    bytes: bool,
    /// The reduction passes of split fused products, by epilogue.
    fused_reduce: Mutex<HashMap<EpilogueKind, Arc<Kernel>>>,
    /// One `u32` counter of staging threads that clamped an `a` value (or a
    /// value the attention kernels staged).
    pub(super) overflows: UnifiedTensor,
    /// The hardware fragment the kernels are generated for.
    frag: Frag,
    /// The attention kernels, compiled with the matmul's.
    pub(super) flash: Option<super::flash_coop::FlashCoop>,
    /// Whether f16-weight matmuls are routed here: true from the start on a
    /// device that has the kernel, and cleared by the first-use check, an
    /// overflow guard or [`ComputeEngine::set_coop_routed`].
    routed: AtomicBool,
    /// Whether `FERROTENSOR_EXPERIMENTAL=1` forced the kernels on, so that
    /// the first-use check does not apply.
    forced: bool,
    /// Whether the first-use check failed, here or in an earlier run.
    refused: AtomicBool,
    /// Explicit override from [`COOP_QUANT_ENV`], or `None` when unset/empty.
    quant_env: Option<bool>,
    /// Whether 4-bit and 8-bit weights currently route here.
    quant: AtomicBool,
    /// Workgroups a grid aims for, as for the small-M kernel.
    target: u32,
    /// Whether the `TUNED` table of `plan` applies: it was measured on a discrete GPU.
    tuned: bool,
    max_bytes: u32,
    max_threads: u32,
    /// Whether the kernel reads its parameters from immediates.
    immediates: bool,
    /// Whether shaders have 16-bit integers.
    int16: bool,
    /// Whether the fragments can accumulate in f16, as the kernels that multiply codes
    /// do.
    f16_sums: bool,
    /// The autotuner; `None` unless `FERROTENSOR_AUTOTUNE` asks for it on a
    /// device that routes matmuls here and times dispatches.
    tuner: Option<Mutex<Tuner>>,
    /// Verified per-row-bucket winners seeded from on-disk [`HardwareCalibration`](crate::calibrate::HardwareCalibration).
    calibrated: BTreeMap<u32, CoopConfig>,
    /// Whether `FERROTENSOR_CALIBRATE=1|on` permits seeding cooperative
    /// matmuls directly when `FERROTENSOR_AUTOTUNE` is off.
    seed_without_tuner: bool,
    /// Whether loops stand in for the cooperative matrices (see `emulate`).
    #[cfg(any(test, feature = "coop-emulate"))]
    emulated: bool,
}

/// Whether a matmul falls inside Probe 2's measured regime: `f16` weight,
/// non-transposed B (`!sb_t`), plain loader, `AlphaBeta` store epilogue
/// (`beta == 0.0`), and `K >= 512 && N >= 512`.
fn calibration_applies_to_matmul(
    weight: WeightKind,
    sb_t: bool,
    kinds: (LoaderKind, EpilogueKind),
    is_store: bool,
    dims: (u32, u32, u32),
) -> bool {
    weight == WeightKind::F16
        && !sb_t
        && kinds == (LoaderKind::Plain, EpilogueKind::AlphaBeta)
        && is_store
        && dims.1 >= 512
        && dims.2 >= 512
}

/// Extracts verified `(m_bucket -> CoopConfig)` entries from cached hardware calibration.
fn calibrated_coop_buckets(
    calibration: &crate::calibrate::HardwareCalibration,
) -> BTreeMap<u32, CoopConfig> {
    let mut out = BTreeMap::new();
    for b in &calibration.matrix_cores.buckets {
        if !b.verified || b.spoilt {
            continue;
        }
        if let Some(tile) = CoopTile::by_name(&b.winning_kernel) {
            out.insert(
                b.m_bucket,
                CoopConfig {
                    tile,
                    split: b.winning_split.max(1),
                },
            );
        }
    }
    out
}

/// Maps `m` rows to its exact calibrated matrix-core bucket entry without
/// borrowing a neighbour bucket's tile when the built-in rule won `target`.
fn lookup_calibrated_bucket(calibrated: &BTreeMap<u32, CoopConfig>, m: u32) -> Option<CoopConfig> {
    let target = if m <= 128 {
        64
    } else if m <= 384 {
        256
    } else if m <= 768 {
        512
    } else {
        1024
    };
    calibrated.get(&target).copied()
}

/// Returns the calibrated matmul seed when `eligible` and `enabled`, falling
/// back to `static_cfg` otherwise.
fn select_calibrated_coop_config(
    m: u32,
    static_cfg: CoopConfig,
    calibrated: &BTreeMap<u32, CoopConfig>,
    eligible: bool,
    enabled: bool,
    usable: &dyn Fn(CoopConfig) -> bool,
) -> CoopConfig {
    if enabled && eligible {
        if let Some(cfg) = lookup_calibrated_bucket(calibrated, m) {
            if usable(cfg) {
                return cfg;
            }
        }
    }
    static_cfg
}

/// The adapter line of the autotune cache file for `ctx`: what a cached
/// choice depends on besides the shape.
fn adapter_header(ctx: &WgpuContext) -> String {
    let info = ctx.adapter.get_info();
    autotune_cache::header_text(
        (&info.name, info.vendor, info.device),
        (&info.driver, &info.driver_info),
        &format!("{:?}", info.backend),
    )
}

/// Whether a stored first-use check says the cooperative kernels fail on
/// `ctx`'s adapter and driver.
pub(crate) fn coop_check_failed(ctx: &WgpuContext) -> bool {
    selfcheck::check_path(
        &|name| std::env::var(name).ok(),
        autotune_cache::Platform::current(),
    )
    .and_then(|path| selfcheck::load(&path, &adapter_header(ctx)))
    .is_some_and(|verdict| matches!(verdict, selfcheck::Verdict::Fail(_)))
}

/// The kernel `tile` runs a product with `b` stored as `weight` (a 4-bit one in
/// groups of `q4_group` codes, in blocks or not, against rows rounded to `rows` where
/// `tile` multiplies them) and staged with `sb` orientation `sb_t`, `a` read
/// by `loader` (`Plain` or `TransposedA`), and K and N of `(k, n)`.
fn coop_key(
    tile: CoopTile,
    (weight, q4_group, rows, blocks): (WeightKind, u32, Rows, bool),
    (sb_t, loader): (bool, LoaderKind),
    (k, n): (u32, u32),
) -> CoopKey {
    let b_row = if sb_t { k } else { n };
    let weight = match weight {
        WeightKind::Q4 { .. } if tile.codes > 0 => WeightKind::Q4Codes {
            lg: q4_group.trailing_zeros() as u8,
            rows,
            blocks,
        },
        WeightKind::Q4 { .. } => WeightKind::Q4 {
            words: loader::q4_load_words(tile, b_row, q4_group),
        },
        other => other,
    };
    CoopKey {
        tile,
        transposed_b: sb_t,
        // A vec4 of `a` runs along K, which a `[K, M]` matrix does not store
        // side by side.
        a_vec4: k.is_multiple_of(4) && loader != LoaderKind::TransposedA,
        b_vec8: b_row.is_multiple_of(8),
        weight,
        loader,
        epilogue: EpilogueKind::AlphaBeta,
        grouped: grouped_raster(loader, sb_t, tile, n),
    }
}

/// `src` with its parameters moved to immediates. The `enable` directives
/// must stay first in the module, so only the text after them is rewritten.
pub(in crate::engine) fn immediate_source(src: &str) -> String {
    const LAST_ENABLE: &str = "enable wgpu_cooperative_matrix;\n";
    let split = src.find(LAST_ENABLE).map_or(0, |at| at + LAST_ENABLE.len());
    let (directives, body) = src.split_at(split);
    format!("{directives}{}", immediate_params(body))
}

/// The hardware matrix a device multiplies. The tiles, the staging and the
/// epilogue always use 16x16 logical fragments; on [`Frag::Eight`] each one is
/// four 8x8 fragments, and only the generated text differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Frag {
    /// `coop_mat8x8`: Metal on an Apple GPU.
    Eight,
    /// `coop_mat16x16`: Vulkan with 32-thread subgroups.
    Sixteen,
}

/// The fragment size `ctx` runs the kernel with: f16 in shaders and either
/// 16x16x16 f16 fragments accumulated in f32 with subgroups of exactly 32
/// threads, or, on Metal on an Apple GPU, 8x8x8 f16 fragments accumulated in
/// f32 (wgpu-hal reports its subgroup size as 4 to 64, and Apple GPUs run 32
/// wide simdgroups, which the kernel's `warp = li / 32u` needs).
fn device_supports(ctx: &WgpuContext) -> Option<Frag> {
    if !ctx.profile().has_f16 {
        return None;
    }
    match ctx.profile().coop_geometry {
        crate::CoopGeometry::Tile16x16 => Some(Frag::Sixteen),
        crate::CoopGeometry::Tile8x8 => Some(Frag::Eight),
        crate::CoopGeometry::None => None,
    }
}

impl Coop {
    /// The kernels for `ctx`, or `None` when its device cannot run them.
    pub(super) fn new(
        ctx: &WgpuContext,
        target: u32,
        calibration: Option<&crate::calibrate::HardwareCalibration>,
    ) -> Option<Self> {
        let frag = device_supports(ctx)?;
        let policy = crate::adapters::CoopPolicy::current();
        if policy == crate::adapters::CoopPolicy::Off {
            return None;
        }
        let forced = policy == crate::adapters::CoopPolicy::Forced;
        Some(Self::with(ctx, target, frag, forced, calibration))
    }

    /// The kernels for `ctx` on hardware fragments of size `frag`.
    fn with(
        ctx: &WgpuContext,
        target: u32,
        frag: Frag,
        forced: bool,
        calibration: Option<&crate::calibrate::HardwareCalibration>,
    ) -> Self {
        let profile = ctx.profile();
        let tuner = Tuner::from_env(
            &|name| std::env::var(name).ok(),
            (true, ctx.has_timestamps()),
            || adapter_header(ctx),
        );
        let calibrated = calibration.map(calibrated_coop_buckets).unwrap_or_default();
        let seed_without_tuner =
            crate::calibrate::CalibrateMode::current() == crate::calibrate::CalibrateMode::On;
        let quant_env = coop_quant_policy_from_env(std::env::var(COOP_QUANT_ENV).ok().as_deref());
        Self {
            kernels: Mutex::new(HashMap::new()),
            rows: Mutex::new(HashMap::new()),
            shared: Mutex::default(),
            fused_reduce: Mutex::new(HashMap::new()),
            overflows: UnifiedTensor::zeros(ctx, &[1]),
            frag,
            flash: Some(super::flash_coop::FlashCoop::new(frag, calibration)),
            routed: AtomicBool::new(true),
            forced,
            refused: AtomicBool::new(false),
            quant_env,
            quant: AtomicBool::new(quant_env.unwrap_or(false)),
            target,
            tuned: profile.is_discrete(),
            max_bytes: profile.max_workgroup_storage_bytes,
            max_threads: profile.max_workgroup_threads,
            immediates: ctx.uses_immediates(),
            int16: ctx.device.features().contains(wgpu::Features::SHADER_I16),
            f16_sums: profile.coop_f16_sums,
            bytes: profile.coop_bytes,
            tuner: tuner.map(Mutex::new),
            calibrated,
            seed_without_tuner,
            #[cfg(any(test, feature = "coop-emulate"))]
            emulated: false,
        }
    }

    fn tuner(&self) -> Option<MutexGuard<'_, Tuner>> {
        self.tuner
            .as_ref()
            .map(|t| t.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// The configuration and sample id to run an `m x k x n` product of the
    /// kernel variant `kinds` (its loader and epilogue) with when the static
    /// rules pick `static_cfg`: the tuner's pick, and the sample to tag the
    /// run with when it is a timing. Without a tuner, the static pick and no
    /// sample.
    fn autotuned(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        kinds: (LoaderKind, EpilogueKind),
        dims: (u32, u32, u32),
        static_cfg: CoopConfig,
    ) -> (CoopConfig, Option<u64>) {
        // Fused paths never match Probe 2's plain non-fused measurement.
        self.autotuned_weight(
            ctx,
            transposed_b,
            WeightKind::F16,
            kinds,
            false,
            dims,
            static_cfg,
            &|t| self.fits(t, transposed_b),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "carries exact Probe 2 eligibility bits alongside tuner key inputs and tile filter"
    )]
    fn autotuned_weight(
        &self,
        ctx: &WgpuContext,
        sb_t: bool,
        weight: WeightKind,
        kinds: (LoaderKind, EpilogueKind),
        is_store: bool,
        dims: (u32, u32, u32),
        static_cfg: CoopConfig,
        tile_fits: &dyn Fn(CoopTile) -> bool,
    ) -> (CoopConfig, Option<u64>) {
        let (m, _, n) = dims;
        let eligible = calibration_applies_to_matmul(weight, sb_t, kinds, is_store, dims);
        let usable = |c: CoopConfig| tile_fits(c.tile) && grid_fits(c.tile, m, n, c.split);
        let Some(mut tuner) = self.tuner() else {
            let picked = select_calibrated_coop_config(
                m,
                static_cfg,
                &self.calibrated,
                eligible,
                self.seed_without_tuner,
                &usable,
            );
            return (picked, None);
        };
        let key = TuneKey::with_weight(sb_t, weight, kinds, dims);
        if tuner.wants_samples() {
            for (sample, time) in ctx.take_tune_samples() {
                tuner.record(sample, time);
            }
        }
        let seeded_base =
            select_calibrated_coop_config(m, static_cfg, &self.calibrated, eligible, true, &usable);
        let list = || candidates(dims, key.m_bucket(), self.target, tile_fits);
        let pick = tuner.pick(key, m, seeded_base, &usable, &list);
        (pick.config, pick.sample)
    }

    /// The configuration the router runs an `m x k x n` product with: the
    /// Metal tile list on 8x8 fragments, else [`plan`].
    fn planned(
        &self,
        dims: (u32, u32, u32),
        transposed_b: bool,
        fits: impl Fn(CoopTile) -> bool,
    ) -> Option<CoopConfig> {
        match self.frag {
            Frag::Eight => plan_metal(dims, transposed_b, self.target, fits),
            Frag::Sixteen => plan(dims, transposed_b, (self.target, self.tuned), fits),
        }
    }

    /// As [`planned`](Self::planned) for a product against a `weight` staged
    /// with orientation `sb_t`.
    fn planned_for(
        &self,
        dims: (u32, u32, u32),
        (weight, sb_t): (WeightKind, bool),
        fits: impl Fn(CoopTile) -> bool,
    ) -> Option<CoopConfig> {
        let q4 = matches!(weight, WeightKind::Q4 { .. });
        if q4 && sb_t && self.tuned && self.frag == Frag::Sixteen {
            return plan_q4(dims, (self.target, self.tuned), fits);
        }
        self.planned(dims, sb_t, fits)
    }

    /// As [`planned`](Self::planned) for a weight gradient (`LoaderKind::TransposedA`).
    // The measured rows and the step rule are keyed on the `k` and `n` of a weight, and here `k` is
    // the token count and the weight is `m x n`, so the same key stands for another product (the
    // 8192 x 2048 rows of the 1.7B down projection matched a 768 x 8192 x 2048 gradient and ran it
    // at a third of the speed). The rule for any product plans it instead.
    fn planned_dw(
        &self,
        dims: (u32, u32, u32),
        fits: impl Fn(CoopTile) -> bool,
    ) -> Option<CoopConfig> {
        match self.frag {
            Frag::Eight => plan_metal(dims, false, self.target, fits),
            Frag::Sixteen => plan(dims, false, (self.target, false), fits),
        }
    }

    /// As [`planned`](Self::planned) for a fused product.
    fn planned_fused(
        &self,
        dims: (u32, u32, u32),
        transposed_b: bool,
        fits: impl Fn(CoopTile) -> bool,
    ) -> Option<CoopConfig> {
        match self.frag {
            Frag::Eight => plan_metal(dims, transposed_b, self.target, fits),
            Frag::Sixteen => plan_fused(dims, transposed_b, (self.target, self.tuned), fits),
        }
    }

    fn fits(&self, tile: CoopTile, transposed_b: bool) -> bool {
        tile.threads() <= self.max_threads && tile.workgroup_bytes(transposed_b) <= self.max_bytes
    }

    /// Whether `tile` takes a weight whose rows of `k` values are staged with
    /// orientation `sb_t`, a 4-bit one in groups of `group` codes and any other
    /// with a `group` of 0. Only a tile that multiplies codes is particular.
    fn takes(&self, tile: CoopTile, (group, k): (u32, u32), sb_t: bool) -> bool {
        tile.codes == 0 || (self.f16_sums && self.runs_codes(tile, (group, k), sb_t))
    }

    /// As [`takes`](Self::takes) for a tile that multiplies codes, whatever the numbers
    /// of its matrices.
    fn runs_codes(&self, tile: CoopTile, (group, k): (u32, u32), sb_t: bool) -> bool {
        self.frag == Frag::Sixteen && sb_t && group > 0 && codes::runs(tile, group, k)
    }

    /// Whether matrices of bytes run a product with `tile` against a weight whose rows of
    /// `k` codes, staged with orientation `sb_t`, are in groups of `group`.
    fn takes_bytes(&self, tile: CoopTile, (group, k): (u32, u32), sb_t: bool) -> bool {
        self.bytes
            && tile.codes > 0
            && tile.threads() <= self.max_threads
            && codes::workgroup_bytes(tile, Rows::Eight) <= self.max_bytes
            && self.runs_codes(tile, (group, k), sb_t)
    }

    /// Whether loops stand in for the cooperative matrices.
    #[cfg(any(
        windows,
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "netbsd",
    ))]
    fn emulated(&self) -> bool {
        #[cfg(any(test, feature = "coop-emulate"))]
        return self.emulated;
        #[cfg(not(any(test, feature = "coop-emulate")))]
        false
    }

    #[cfg(test)]
    pub(in crate::engine) fn set_quant_policy_for_test(&mut self, quant_env: Option<bool>) {
        self.quant_env = quant_env;
        self.quant.store(quant_env.unwrap_or(false), Relaxed);
    }

    /// The compiled kernel for `key`, for a product of `rows` output rows.
    fn kernel(&self, ctx: &WgpuContext, key: CoopKey, rows: u32) -> Arc<Kernel> {
        // From UNCHECKED_MIN_ROWS rows up, and while FERROTENSOR_SHADER_CHECKS is
        // unset, the module is built without bounds checks and without loop
        // bounding. That is safe because every global read and write of the
        // kernel has its own guard on `m`, `n` and `k` (`gr < m && gk < k` in
        // the `a` loads, `gn < n && gk < k` in the `b` loads, `r < m && col < n`
        // in every epilogue); the grid is `ceil(m / BM)` by `ceil(n / BN)`, so
        // `m0 < m` and `n0 < n` for the poison write (the grouped raster maps
        // the ids of that grid one to one onto its tiles); the host checks that each
        // buffer holds its shape; workgroup-memory indices are bounded by the
        // tile sizes; and every loop runs a constant number of times or
        // `steps` times. The access-by-access audit is in
        // notes/coop-unchecked-2026-11-22.md. Smaller products keep the
        // context's checks, and the two builds are cached apart. The kernel of
        // `codes.rs` has the same guards on every global access (the scales of a
        // column are read under `gn < n`), and it is for few rows, so it is built
        // that way at any number of them.
        let codes = matches!(key.weight, WeightKind::Q4Codes { .. });
        let unchecked = (rows >= UNCHECKED_MIN_ROWS || codes) && !ShaderChecks::env_is_set();
        let mut cache = self.kernels.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(cache.entry((key, unchecked)).or_insert_with(|| {
            let mut src = match key.weight {
                WeightKind::Q4Codes { lg, rows, .. } => {
                    codes::source(key, (u32::from(lg), rows), self.int16)
                }
                _ => source_with(key, self.frag),
            };
            if self.immediates {
                src = immediate_source(&src);
            }
            #[cfg(any(test, feature = "coop-emulate"))]
            if self.emulated {
                src = emulate::emulated(&src);
            }
            #[cfg(any(
                windows,
                target_os = "linux",
                target_os = "android",
                target_os = "freebsd",
                target_os = "netbsd",
            ))]
            {
                let eight = matches!(
                    key.weight,
                    WeightKind::Q4Codes {
                        rows: Rows::Eight,
                        ..
                    }
                );
                if eight && !self.emulated() {
                    return Arc::new(bytes::kernel(ctx, &src, self.immediates));
                }
            }
            let checks = if unchecked {
                ShaderChecks {
                    loop_bounding: false,
                    bounds: false,
                    ..ctx.shader_checks()
                }
            } else {
                ctx.shader_checks()
            };
            let module = checks.module(&ctx.device, "matmul_coop", src);
            let pipeline = Arc::new(ctx.device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("matmul_coop"),
                    layout: None,
                    module: &module,
                    entry_point: Some("matmul_coop"),
                    // The kernel writes every workgroup value before reading it.
                    compilation_options: wgpu::PipelineCompilationOptions {
                        zero_initialize_workgroup_memory: false,
                        ..Default::default()
                    },
                    cache: None,
                },
            ));
            let layout = pipeline.get_bind_group_layout(0);
            Arc::new(Kernel {
                pipeline,
                layout,
                entry_point: "matmul_coop",
                exact_sizes: false,
            })
        }))
    }
}

impl ComputeEngine {
    /// Whether this device can run matmuls on cooperative matrices (f16
    /// inputs, f32 accumulation), whether or not they are turned on.
    #[must_use]
    pub fn coop_matmul_available(&self) -> bool {
        self.coop.is_some()
    }

    /// Whether matmuls against f16 weights run on cooperative matrices: the
    /// device has them (see [`CoopPolicy`](crate::adapters::CoopPolicy)) and
    /// nothing has turned them off.
    #[must_use]
    pub fn coop_matmul_active(&self) -> bool {
        self.coop.as_ref().is_some_and(|c| c.routed.load(Relaxed))
    }

    /// Whether products against 4-bit and 8-bit weights run on cooperative
    /// matrices too: cooperative matmuls are active and either
    /// `FERROTENSOR_COOP_QUANT=1` was set or inference enabled them via
    /// [`enable_inference_coop_quant`](Self::enable_inference_coop_quant) while
    /// `FERROTENSOR_COOP_QUANT` was unset.
    #[doc(hidden)]
    #[must_use]
    pub fn coop_quant_active(&self) -> bool {
        self.coop_matmul_active() && self.coop.as_ref().is_some_and(|c| c.quant.load(Relaxed))
    }

    /// Enables cooperative-matrix routing for 4-bit and 8-bit weights when
    /// `FERROTENSOR_COOP_QUANT` is unset and the device uses measured `16x16`
    /// fragments (`Frag::Sixteen`). Callers must pair this with an `f32`
    /// overflow-retry guard; an explicit `FERROTENSOR_COOP_QUANT=0` keeps them
    /// off, `8x8` Metal adapters stay off when unset, and training never calls it.
    pub fn enable_inference_coop_quant(&self) {
        if let Some(coop) = self.coop.as_ref() {
            if inference_coop_quant_allows(coop.frag, coop.quant_env) {
                coop.quant.store(true, Relaxed);
            }
        }
    }

    /// Disables cooperative-matrix routing for 4-bit and 8-bit weights on this
    /// engine (even when `FERROTENSOR_COOP_QUANT=1` was set), for inference
    /// modes whose drafting path has no overflow-retry guard.
    pub fn disable_coop_quant(&self) {
        if let Some(coop) = self.coop.as_ref() {
            coop.quant.store(false, Relaxed);
        }
    }

    /// Creates an engine with real `16x16` cooperative matrices when the adapter
    /// provides them, or emulated `16x16` cooperative matrices on an `f16`
    /// adapter without hardware support (for cross-crate overflow-rollback tests).
    #[cfg(any(test, feature = "coop-emulate"))]
    #[doc(hidden)]
    #[must_use]
    pub fn new_coop_sixteen_or_emulated(ctx: &WgpuContext) -> Option<Self> {
        let mut engine = Self::build(ctx);
        if engine.coop_sixteen() {
            return Some(engine);
        }
        engine.coop = Coop::emulating_with(ctx, Frag::Sixteen, None);
        engine.coop.is_some().then_some(engine)
    }

    /// Whether [`matmul_at_mixed_into`](Self::matmul_at_mixed_into) runs on the cooperative-matrix
    /// kernel for a shape that tiles, which takes a device with 16x16 f16 matrices and routing on.
    // This is narrower than `coop_matmul_active`: an Apple GPU runs other matmuls on 8x8 matrices
    // and gives the weight gradient the f32 product, which rounds nothing to f16 and counts no f16
    // overflow. `matmul_at_coop` reads this same answer.
    #[must_use]
    pub fn coop_weight_gradient_active(&self) -> bool {
        self.coop_matmul_active() && self.coop.as_ref().is_some_and(|c| c.frag == Frag::Sixteen)
    }

    /// Whether the first-use self-check refused the cooperative-matrix kernels
    /// on this engine (never true when `FERROTENSOR_EXPERIMENTAL=1` forces them).
    #[must_use]
    pub fn coop_refused(&self) -> bool {
        self.coop.as_ref().is_some_and(|c| c.refused.load(Relaxed))
    }

    /// Turns the routing of matmuls to the cooperative-matrix kernels on or
    /// off, overriding the policy; a no-op on a device without them, and
    /// refused kernels cannot be switched back on.
    #[doc(hidden)]
    pub fn set_coop_routed(&self, on: bool) {
        if let Some(coop) = self.coop.as_ref() {
            coop.routed
                .store(on && !coop.refused.load(Relaxed), Relaxed);
        }
    }

    /// Turns off every cooperative-matrix kernel, matmul and attention, for
    /// the rest of the process; what the overflow guards call.
    pub fn disable_coop(&self) {
        self.set_coop_routed(false);
        self.set_flash_coop(false);
    }

    /// What the cooperative-matrix kernels are doing on this engine.
    #[must_use]
    pub fn coop_default(&self) -> crate::adapters::CoopDefault {
        use crate::adapters::CoopDefault;
        let Some(coop) = self.coop.as_ref() else {
            return CoopDefault::Off;
        };
        let routed = coop.routed.load(Relaxed);
        if coop.refused.load(Relaxed) {
            CoopDefault::Refused
        } else if !routed {
            CoopDefault::Off
        } else if coop.forced {
            CoopDefault::Forced
        } else {
            CoopDefault::On
        }
    }

    /// Staging threads of the cooperative-matrix matmul that met an input
    /// value beyond the f16 range (or NaN) since the engine was created; 0
    /// without the kernel. Reading it waits for the GPU.
    ///
    /// # Errors
    ///
    /// [`ReadbackError`] when wgpu cannot map the counter for reading.
    pub async fn coop_f16_overflows(&self, ctx: &WgpuContext) -> Result<u64, ReadbackError> {
        Ok(match self.coop.as_ref() {
            Some(coop) => coop
                .overflows
                .to_vec(ctx)
                .await?
                .first()
                .map_or(0, |v| u64::from(v.to_bits())),
            None => 0,
        })
    }

    /// The one-value counter behind [`coop_f16_overflows`](Self::coop_f16_overflows), a
    /// `u32` read as f32 bits, for a caller that reads it back together with other
    /// tensors; `None` without cooperative matrices.
    pub fn coop_overflow_counter(&self) -> Option<&UnifiedTensor> {
        self.coop.as_ref().map(|coop| &coop.overflows)
    }

    /// Whether some kernel multiplies the codes of 4-bit weights on cooperative matrices.
    pub(super) fn coop_multiplies_codes(&self) -> bool {
        self.coop
            .as_ref()
            .is_some_and(|c| c.frag == Frag::Sixteen && c.f16_sums)
    }

    /// Whether this device has the 16x16 f16-accumulating cooperative matrices
    /// that multiply 4-bit weight codes directly.
    #[doc(hidden)]
    #[must_use]
    pub fn coop_codes_available(&self) -> bool {
        self.coop_multiplies_codes()
    }

    /// Whether the cooperative matrices are those of 16x16 that a kernel of
    /// [`coop_text`](Self::coop_text) needs.
    pub(super) fn coop_sixteen(&self) -> bool {
        self.coop.as_ref().is_some_and(|c| c.frag == Frag::Sixteen)
    }

    /// The text of a kernel on 16x16 matrices outside this module as this device takes it.
    pub(super) fn coop_text(&self, mut src: String) -> String {
        if self.immediates {
            src = immediate_source(&src);
        }
        #[cfg(any(test, feature = "coop-emulate"))]
        if self.coop.as_ref().is_some_and(|c| c.emulated) {
            src = emulate::emulated(&src);
        }
        src
    }

    /// Whether [`matmul_run`](Self::matmul_run) sends an `m x k x n` product
    /// against a `dtype` weight to the cooperative-matrix kernel.
    pub(super) fn coop_routes(&self, dtype: DType, (m, k, n): (u32, u32, u32)) -> bool {
        self.coop_matmul_active()
            && weight_routes(
                self.coop.as_ref().is_some_and(|c| c.quant.load(Relaxed)),
                dtype,
                (m, k, n),
            )
    }

    /// As [`coop_routes`](Self::coop_routes) for an opt-in inference weight layout
    /// (blocked 4-bit weights or 8-bit inputs), which uses cooperative matrices
    /// whenever they are active without `FERROTENSOR_COOP_QUANT`.
    pub(super) fn coop_routes_optin(&self, dtype: DType, (m, k, n): (u32, u32, u32)) -> bool {
        self.coop_matmul_active() && shape_routes(dtype, (m, k, n))
    }

    /// Runs `out = alpha * a[M, K] @ op(b) + beta * out` (`ep`) on the
    /// cooperative-matrix kernel, with f16 `b` stored `[N, K]`
    /// (`transposed_b`) or `[K, N]`, whether or not the router would send
    /// the product there. A 4-bit or 8-bit `b` runs here too, without
    /// `FERROTENSOR_COOP_QUANT`, with the rounding described there.
    ///
    /// # Errors
    ///
    /// Returns an error when the device has no cooperative matrices, `b` is
    /// not f16, Q4 or Q8, the shapes do not match or no tile fits the device.
    #[doc(hidden)]
    pub fn matmul_coop_into(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> Result<(), String> {
        self.matmul_coop_config_into(ctx, transposed_b, tensors, None, ep)
            .map(|_| ())
    }

    /// Runs [`matmul_coop_into`](Self::matmul_coop_into) with `config`, or
    /// with the configuration the router would pick when it is `None`, and
    /// returns the configuration that ran (a split can come out smaller, so
    /// that no slice of K is empty).
    ///
    /// # Errors
    ///
    /// As [`matmul_coop_into`](Self::matmul_coop_into), and when `config`'s
    /// tile does not fit this device or its grid is past the dispatch limit.
    #[doc(hidden)]
    pub fn matmul_coop_config_into(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        [a, b, out]: [&UnifiedTensor; 3],
        config: Option<CoopConfig>,
        ep: Epilogue,
    ) -> Result<CoopConfig, String> {
        let Some(coop) = self.coop.as_ref() else {
            return Err("matmul_coop_into: this device has no f16 cooperative matrices".into());
        };
        let Some(weight) = weight_kind(b.dtype) else {
            return Err("matmul_coop_into: b must be f16, q4 or q8".into());
        };
        let ([m, k], [b0, b1]) = (a.shape.as_slice(), b.shape.as_slice()) else {
            return Err(format!(
                "matmul_coop_into: a and b must be 2-D, got {:?} and {:?}",
                a.shape, b.shape
            ));
        };
        let (b_k, n) = if transposed_b { (b1, b0) } else { (b0, b1) };
        if b_k != k || out.shape.iter().product::<usize>() != m * n {
            return Err(format!(
                "matmul_coop_into: a {:?}, b {:?} (transposed_b {transposed_b}) and out {:?} do not match",
                a.shape, b.shape, out.shape
            ));
        }
        if *m == 0 || *k == 0 || *n == 0 {
            return Err("matmul_coop_into: empty product".into());
        }
        let dims = (*m as u32, *k as u32, *n as u32);
        let sb_t = sb_transposed(weight, transposed_b);
        let group = b.q4_group().map_or(0, |g| g.size() as u32);
        // A weight that takes its inputs in 8 bits runs on matrices of bytes alone here.
        let bytes = b.inputs_in_8_bits() && !transposed_b;
        let fits = |t: CoopTile| {
            if bytes {
                coop.takes_bytes(t, (group, dims.1), sb_t)
            } else {
                coop.fits(t, sb_t)
                    && coop.takes(t, (group, dims.1), sb_t)
                    && (t.codes > 0 || !b.q4_in_blocks())
            }
        };
        let config = match config {
            Some(c) if fits(c.tile) && grid_fits(c.tile, dims.0, dims.2, c.split) => Some(c),
            Some(c) => {
                return Err(format!(
                    "matmul_coop_into: {} with split {} does not fit {m} x {n} on this device",
                    c.tile.name(),
                    c.split
                ));
            }
            None => coop.planned_for(dims, (weight, sb_t), fits),
        };
        let Some(config) = config else {
            return Err(format!(
                "matmul_coop_into: no tile fits {m} x {n} on this device"
            ));
        };
        let rows = if bytes { Rows::Eight } else { Rows::Half };
        self.matmul_coop_run(
            ctx,
            (transposed_b, LoaderKind::Plain, rows),
            dims,
            [a, b, out],
            (config, None),
            ep,
        )
        .ok_or_else(|| "matmul_coop_into: no cooperative-matrix kernel".into())
    }

    /// Records `a[M, K] @ b[K, N]` against a 4-bit weight on matrices of bytes, its rows
    /// rounded to 8 bits; false (recording nothing) when the device has none, the
    /// product has a single row, or no tile fits.
    pub(super) fn matmul_bytes(
        &self,
        ctx: &WgpuContext,
        dims: (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        let Some(coop) = self.coop.as_ref() else {
            return false;
        };
        if !coop.bytes || !self.coop_routes_optin(tensors[1].dtype, dims) {
            return false;
        }
        let group = tensors[1].q4_group().map_or(0, |g| g.size() as u32);
        let fits = |t: CoopTile| coop.takes_bytes(t, (group, dims.1), true);
        let Some(config) = plan_codes(dims, coop.target, fits) else {
            return false;
        };
        let kinds = (false, LoaderKind::Plain, Rows::Eight);
        self.matmul_coop_run(ctx, kinds, dims, tensors, (config, None), ep)
            .is_some()
    }

    /// Records the cooperative-matrix matmul, with `a` read by `loader`
    /// ([`LoaderKind::Plain`], or [`LoaderKind::TransposedA`] for an `a` stored
    /// `[K, M]`); false (recording nothing) when the device has no kernel or
    /// no tile fits.
    pub(super) fn matmul_coop(
        &self,
        ctx: &WgpuContext,
        (transposed_b, loader): (bool, LoaderKind),
        dims: (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        let Some(coop) = self.coop.as_ref() else {
            return false;
        };
        let Some(weight) = weight_kind(tensors[1].dtype) else {
            return false;
        };
        let sb_t = sb_transposed(weight, transposed_b);
        let group = tensors[1].q4_group().map_or(0, |g| g.size() as u32);
        // Only the tiles that multiply codes read them from blocks.
        let blocks = tensors[1].q4_in_blocks();
        let fits = |t: CoopTile| {
            coop.fits(t, sb_t) && coop.takes(t, (group, dims.1), sb_t) && (t.codes > 0 || !blocks)
        };
        let planned = if loader == LoaderKind::TransposedA {
            coop.planned_dw(dims, fits)
        } else {
            coop.planned_for(dims, (weight, sb_t), fits)
        };
        let Some(config) = planned else {
            return false;
        };
        let tune_weight = if blocks {
            WeightKind::Q4Codes {
                lg: group.trailing_zeros() as u8,
                rows: Rows::Half,
                blocks: true,
            }
        } else {
            weight
        };
        let (config, tune) = coop.autotuned_weight(
            ctx,
            sb_t,
            tune_weight,
            (loader, EpilogueKind::AlphaBeta),
            ep.beta == 0.0,
            dims,
            config,
            &fits,
        );
        self.matmul_coop_run(
            ctx,
            (transposed_b, loader, Rows::Half),
            dims,
            tensors,
            (config, tune),
            ep,
        )
        .is_some()
    }

    /// Records `out = alpha * x^T @ dy + beta * out` for the weight gradient of an f16-mixed linear
    /// layer (`x` is `[K, M]`, `dy` is `[K, N]`, both f32): `dy` is rounded to f16 once and the
    /// product runs on the cooperative-matrix kernel, which reads `x` as it is stored, rounds it to
    /// f16 and flags an overflow.
    // When the device or the shape does not route there (no 16x16 f16 cooperative matrices, routing
    // turned off, no tile fits), this is [`matmul_at_into`](Self::matmul_at_into) and nothing is
    // rounded.
    //
    // On the cooperative route the f16 rounding of `dy` limits what the product keeps. The rounding
    // is to nearest even and keeps subnormals, so the smallest magnitude kept is 2^-24 (5.96e-8); a
    // value of at most 2^-25 (2.98e-8) in magnitude becomes 0 and does not reach the gradient, and
    // a value below 2^-14 (6.1e-5) is kept with fewer than 11 significant bits (an absolute error
    // of at most 2^-25). With the loss scale of an f16-mixed run the `dy` of a layer is the true
    // gradient times that scale, so a true gradient entry is lost when its magnitude is at most
    // 2^-25 divided by the scale.
    //
    // A value above 65504 in `dy` (or a NaN or infinity) is not clamped: the f16 copy holds an
    // infinity, so every entry of `out` that reads it is not finite, and the overflow is counted in
    // [`coop_f16_overflows`](Self::coop_f16_overflows), which holds whether or not the layer's
    // input needs a gradient.
    //
    // The f16 copy of `dy` is a temporary of `K * N * 2` bytes. It is live only during this call
    // and goes back to the buffer pool when the call returns, but the pool keeps it, so the memory
    // held by the run grows by the size of the largest copy once (a probe with the tracker showed a
    // peak of exactly that size, 0 live after the call, and no further growth over four calls). The
    // largest copy is that of the output head, tokens times vocabulary times 2 bytes (134 MB, 128
    // MiB, at 8,192 tokens and a vocabulary of 8,192); that of a block is tokens times the wider of
    // its projections times 2 bytes (32 MiB for a 2,048-wide projection at 8,192 tokens).
    pub fn matmul_at_mixed_into(
        &self,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        dy: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) {
        if self.matmul_at_coop(ctx, x, dy, out, ep).is_none() {
            self.matmul_at_into(ctx, x, dy, out, ep);
        }
    }

    /// The cooperative-matrix route of
    /// [`matmul_at_mixed_into`](Self::matmul_at_mixed_into): `Some` when it
    /// recorded the product, `None` (recording nothing) when it does not
    /// route.
    fn matmul_at_coop(
        &self,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        dy: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) -> Option<()> {
        let coop = self.coop.as_ref()?;
        if !self.coop_weight_gradient_active() || x.dtype != DType::FP32 || dy.dtype != DType::FP32
        {
            return None;
        }
        let ([k, m], [dk, n]) = (x.shape.as_slice(), dy.shape.as_slice()) else {
            return None;
        };
        if k != dk || out.shape.iter().product::<usize>() != m * n {
            return None;
        }
        // The kernel indexes with 32 bits: a larger dimension is not routed
        // here, and the f32 path takes the product.
        let (Ok(m32), Ok(k32), Ok(n32)) = (u32::try_from(*m), u32::try_from(*k), u32::try_from(*n))
        else {
            return None;
        };
        let dims = (m32, k32, n32);
        // `kv_store_f16` packs pairs of values.
        if !self.coop_routes(DType::FP16, dims) || !(k * n).is_multiple_of(2) {
            return None;
        }
        coop.planned_dw(dims, |t| coop.fits(t, false))?;
        let dy16 = UnifiedTensor::empty_fp16(ctx, &[*k, *n]);
        if let Err(error) = self.store_f16_operand(ctx, dy, &dy16) {
            log::warn!("the weight gradient stays on the f32 kernel: {error}");
            return None;
        }
        self.matmul_coop(
            ctx,
            (false, LoaderKind::TransposedA),
            dims,
            [x, &dy16, out],
            ep,
        )
        .then_some(())
    }

    /// Reads the autotuner's timings that have arrived, settles every product
    /// still on trial on its fastest candidate timed so far, saves the cache
    /// file and reports what it did; `None` when autotuning is off (or the
    /// device has no cooperative matrices). It is meant for the end of a run,
    /// after the GPU work has been waited for; otherwise its last timings are
    /// missed.
    pub fn autotune_finish(&self, ctx: &WgpuContext) -> Option<AutotuneReport> {
        let mut tuner = self.coop.as_ref()?.tuner()?;
        for (sample, time) in ctx.take_tune_samples() {
            tuner.record(sample, time);
        }
        tuner.finish();
        Some(tuner.report())
    }

    /// Records the pass that prepares `a` (`[m, k]`) for the kernel of `tile` that
    /// multiplies the codes of a weight in groups of `group`: its rows rounded to `to`,
    /// and the factors and sums of each group of them.
    fn coop_rows(
        &self,
        ctx: &WgpuContext,
        coop: &Coop,
        a: &UnifiedTensor,
        (m, k): (u32, u32),
        (tile, group, to): (CoopTile, u32, Rows),
    ) -> (UnifiedTensor, UnifiedTensor) {
        let kernel = {
            let mut cache = coop.rows.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(cache.entry((group, to)).or_insert_with(|| {
                let mut src = codes::rows_source(group, Prepared::For(to));
                if coop.immediates {
                    src = super::immediate_params(&src);
                }
                let module = ctx.shader_checks().module(&ctx.device, "coop_rows", src);
                Arc::new(Kernel::new(ctx, &module, "coop_rows"))
            }))
        };
        let dims = (m as usize, k as usize);
        let (rows, sums) = codes::rows_len(dims, tile.bm as usize, group as usize, to);
        let rows = UnifiedTensor::empty(ctx, &[rows]);
        let sums = UnifiedTensor::empty(ctx, &[sums]);
        let params = uniform(ctx, bytemuck::cast_slice(&[m, k, tile.bm, tile.bk]));
        let entries: [(u32, &dyn Arg); 4] = [
            (0, a.buffer()),
            (1, rows.buffer()),
            (2, sums.buffer()),
            (3, &params),
        ];
        let groups = (k / group, m.div_ceil(codes::ROWS_AT_ONCE), 1);
        self.run(ctx, &kernel, &entries, groups);
        (rows, sums)
    }

    /// Records `config` for the product: one pass that applies `ep`, or with
    /// K split, one pass of partial sums and the reduction that adds them in
    /// slice order and applies `ep`. The dispatches carry the autotuner's
    /// sample id `tune` when the run is a timing. Returns the configuration
    /// that ran, or `None` (recording nothing) without the kernel. A tile that multiplies
    /// codes does so against rows rounded to `rows`.
    fn matmul_coop_run(
        &self,
        ctx: &WgpuContext,
        (transposed_b, loader, rows): (bool, LoaderKind, Rows),
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        (config, tune): (CoopConfig, Option<u64>),
        ep: Epilogue,
    ) -> Option<CoopConfig> {
        let coop = self.coop.as_ref()?;
        let weight = weight_kind(b.dtype)?;
        let sb_t = sb_transposed(weight, transposed_b);
        let tile = config.tile;
        let q4_group = b.q4_group().map_or(0, |g| g.size() as u32);
        let weight_of = (weight, q4_group, rows, b.q4_in_blocks());
        let key = coop_key(tile, weight_of, (sb_t, loader), (k, n));
        let step = match key.weight {
            WeightKind::Q4Codes { .. } => codes::slice_step(tile, q4_group),
            _ => tile.bk,
        };
        let (split, kps) = split_k(k, step, config.split);
        let compiling = Instant::now();
        let kernel = coop.kernel(ctx, key, m);
        if tune.is_some() {
            // A trial's compile time is part of what tuning costs.
            if let Some(mut tuner) = coop.tuner() {
                tuner.charge(compiling.elapsed());
            }
        }
        // With K split the kernel stores plain partial sums; the reduction
        // applies the epilogue once.
        let kernel_ep = if split == 1 { ep } else { Epilogue::STORE };
        let (alpha, beta) = (kernel_ep.alpha.to_bits(), kernel_ep.beta.to_bits());
        let q4_lg = match weight {
            WeightKind::Q4 { .. } | WeightKind::Q4Codes { .. } => q4_group.trailing_zeros(),
            WeightKind::F16 | WeightKind::Q8 => 0,
        };
        let words = [m, k, n, kps, alpha, beta, q4_lg, 0];
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        let label = KernelLabel {
            entry: "matmul_coop",
            layout: match (loader, key.weight, transposed_b) {
                (LoaderKind::TransposedA, _, _) => "aT@b",
                (_, WeightKind::Q4Codes { rows, .. }, _) => match rows {
                    Rows::Half => "a@b(q4 codes)",
                    Rows::Eight => "a@b(q4 codes, 8-bit rows)",
                },
                (_, WeightKind::F16, false) => "a@b",
                (_, WeightKind::F16, true) => "a@bT",
                (_, WeightKind::Q4 { .. }, false) => "a@b(q4)",
                (_, WeightKind::Q4 { .. }, true) => "a@bT(q4)",
                (_, WeightKind::Q8, false) => "a@b(q8)",
                (_, WeightKind::Q8, true) => "a@bT(q8)",
            },
            size_class: if m <= 256 { "m<=256" } else { "m>256" },
        };
        let (gx, gy) = tile.groups(m, n);
        let prepared = matches!(key.weight, WeightKind::Q4Codes { .. }).then(|| {
            let form = shared::Form::new((m, k), tile, q4_group, rows);
            coop.prepared_rows(a, form, || {
                self.coop_rows(ctx, coop, a, (m, k), (tile, q4_group, rows))
            })
        });
        let product = |out: &UnifiedTensor, split: u32| {
            let (rows, count) = match &prepared {
                Some((rows, sums)) => (rows, sums),
                None => (a, &coop.overflows),
            };
            let mut entries: Vec<(u32, &dyn Arg)> = vec![
                (0, rows.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
                (codes::SUMS_BINDING, count.buffer()),
            ];
            let scales = match key.weight {
                WeightKind::Q4 { words } => key.b_vec8 && words > 1,
                WeightKind::Q4Codes { .. } => true,
                WeightKind::F16 | WeightKind::Q8 => false,
            };
            if scales {
                entries.push((Q4_SCALES_BINDING, b.buffer()));
            }
            self.run_tagged(ctx, &kernel, label, &entries, (gx, gy, split), tune);
        };
        if split == 1 {
            product(out, 1);
        } else {
            let parts = UnifiedTensor::empty(ctx, &[split as usize, m as usize, n as usize]);
            product(&parts, split);
            let len = m * n;
            let params = uniform(
                ctx,
                bytemuck::cast_slice(&[len, split, ep.alpha.to_bits(), ep.beta.to_bits()]),
            );
            let reduce = KernelLabel {
                entry: self.split_reduce.entry_point,
                layout: "",
                size_class: "",
            };
            self.run_tagged(
                ctx,
                &self.split_reduce,
                reduce,
                &[(0, parts.buffer()), (1, out.buffer()), (2, &params)],
                grid(len.div_ceil(256)),
                tune,
            );
        }
        Some(CoopConfig { tile, split })
    }
}

/// The tile of workgroup `wg` when the grid is walked along the columns first.
const COLUMN_TILE_MAP: &str = "  let m0 = wg.y * BM;
  let n0 = wg.x * BN;
";

/// The tile of workgroup `wg` when the grid is walked in groups of row tiles.
const GROUPED_TILE_MAP: &str =
    "  // The grid is tiles_n by tiles_m, x fastest. Workgroup ids are dealt out in
  // groups of GROUP row tiles: a group walks down one column block, then moves
  // to the next, so the workgroups that run at the same time share the weight
  // columns they read. The last group has the row tiles that are left. This
  // is a one-to-one map of ids to tiles.
  let tiles_m = (m + BM - 1u) / BM;
  let tiles_n = (n + BN - 1u) / BN;
  let id = wg.y * tiles_n + wg.x;
  let first = (id / (GROUP * tiles_n)) * GROUP;
  let rows = min(tiles_m - first, GROUP);
  let within = id % (GROUP * tiles_n);
  let m0 = (first + within % rows) * BM;
  let n0 = (within / rows) * BN;
";

/// The 16x16 kernel for `key`: what the pinned source hashes of the tests
/// are taken of.
#[cfg(test)]
pub(super) fn source(key: CoopKey) -> String {
    source_with(key, Frag::Sixteen)
}

/// The WGSL of the kernel for `key` on hardware fragments of size `frag`,
/// entry point `matmul_coop`. Params are
/// `[M, K, N, K per slice]` and `[alpha bits, beta bits, 0, 0]`, then, for a
/// fused loader or epilogue, its column bounds; workgroup z is the slice of
/// K, whose sums go to `c[z * M * N ..]`.
pub(super) fn source_with(key: CoopKey, frag: Frag) -> String {
    let t = key.tile;
    let (ti, tj) = (t.wm / 16, t.wn / 16);
    let warps = t.warps();
    let mut init = String::new();
    let mut store = String::new();
    for i in 0..ti {
        for j in 0..tj {
            match frag {
                Frag::Sixteen => init.push_str(&format!(
                    "  var acc{i}_{j} = coopLoadT<coop_mat16x16<f32, C>>(&cs[0], 16u);\n"
                )),
                Frag::Eight => {
                    for q in 0..4 {
                        init.push_str(&format!(
                            "  var acc{i}_{j}_{q} = coopLoadT<coop_mat8x8<f32, C>>(&cs[0], 8u);\n"
                        ));
                    }
                }
            }
            store.push_str(&store_fragment(key.epilogue, frag, i, j));
        }
    }
    let (a_len, b_len) = (t.a_len(), t.b_len(key.transposed_b));
    let mut arrays = format!(
        "var<workgroup> sa0: array<f16, {a_len}>;\nvar<workgroup> sb0: array<f16, {b_len}>;\n"
    );
    if t.double {
        arrays.push_str(&format!(
            "var<workgroup> sa1: array<f16, {a_len}>;\nvar<workgroup> sb1: array<f16, {b_len}>;\n"
        ));
    }
    // A group of 1 is the column-fastest order, so that case keeps the plain
    // text: the kernel of every ungrouped product is the one from before the
    // raster, which the pinned hashes check.
    let group = raster_group();
    let (group_const, tile_map) = if key.grouped && group > 1 {
        (
            format!("\nconst GROUP: u32 = {group}u;"),
            GROUPED_TILE_MAP.to_string(),
        )
    } else {
        (String::new(), COLUMN_TILE_MAP.to_string())
    };
    let extra_bindings =
        loader::bindings(key.loader, key.a_vec4) + &epilogue::bindings(key.epilogue);
    let helpers = loader::helpers(key.loader, key.a_vec4)
        + &epilogue::helpers(key.epilogue)
        + &loader::q4_helpers(key);
    format!(
        "enable f16;
enable wgpu_cooperative_matrix;

@group(0) @binding(0) var<storage, read> a: array<{a_ty}>;
@group(0) @binding(1) var<storage, read> b: array<{b_ty}>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: array<vec4<u32>, {params_len}>;
@group(0) @binding(4) var<storage, read_write> overflows: array<atomic<u32>>;
{extra_bindings}
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const AP: u32 = {ap}u;
const BP: u32 = {bp}u;{group_const}
const F16_MAX: f32 = 65504.0;

{arrays}var<workgroup> cs: array<f32, {cs_len}>;
{helpers}
@compute @workgroup_size({nt})
fn matmul_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  let m = params[0].x;
  let k = params[0].y;
  let n = params[0].z;
  let alpha = bitcast<f32>(params[1].x);
  let beta = bitcast<f32>(params[1].y);
  let warp = li / 32u;
  let lane = li % 32u;
  let wr = (warp / {warps_n}u) * {wm}u;
  let wc = (warp % {warps_n}u) * {wn}u;
{tile_map}  // This workgroup's slice of K, [kb, ke), and where its sums go. Slices
  // are whole steps of BK, so a step never reads into the next slice.
  let kb = wg.z * params[0].w;
  let ke = min(k, kb + params[0].w);
  let steps = select(0u, (ke - kb + BK - 1u) / BK, kb < ke);
  let base = wg.z * m * n;
  for (var i = li; i < {cs_len}u; i += {nt}u) {{ cs[i] = 0.0; }}
  workgroupBarrier();
{init}  var overflow = false;
{main}{store}  // After the epilogue's writes, so the poison is the last write to that element.
  storageBarrier();
  if (overflow) {{
    atomicAdd(&overflows[0], 1u);
    {poison}
  }}
}}
",
        params_len = params_vec4s(key.loader, key.epilogue),
        poison = poison(key.epilogue),
        a_ty = if key.a_vec4 { "vec4<f32>" } else { "f32" },
        b_ty = match key.weight {
            WeightKind::F16 if key.b_vec8 => "vec4<u32>",
            WeightKind::Q4 { words } if key.b_vec8 => loader::q4_type(words),
            _ => "u32",
        },
        bm = t.bm,
        bn = t.bn,
        bk = t.bk,
        ap = t.bk + PAD,
        bp = t.bn + PAD,
        cs_len = warps * 256,
        nt = t.threads(),
        warps_n = t.bn / t.wn,
        wm = t.wm,
        wn = t.wn,
        main = main_loop(key, frag),
    )
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::{
        grouped_raster, immediate_source, plan, shape_routes, source, source_with, CoopKey,
        CoopTile, EpilogueKind, Frag, LoaderKind, WeightKind,
    };
    use crate::DType;

    #[test]
    fn products_of_two_rows_up_route_to_the_kernel_and_one_row_does_not() {
        // The head of Llama-3.2-1B (128256 columns) and a layer projection.
        for n in [128_256, 2048] {
            for m in [2, 8, 31, 32, 49, 256] {
                assert!(shape_routes(DType::FP16, (m, 2048, n)), "{m} rows, n {n}");
            }
            assert!(!shape_routes(DType::FP16, (1, 2048, n)), "decode, n {n}");
        }
        assert!(!shape_routes(DType::FP32, (8, 2048, 2048)), "f32 weight");
        assert!(!shape_routes(DType::FP16, (8, 8, 2048)), "k under 16");
        assert!(!shape_routes(DType::FP16, (8, 2048, 8)), "n under 16");
    }

    /// Every kernel, ungrouped and grouped, of `ALL` and of the Metal-only
    /// tiles. The pinned hashes cover [`keys_with`], which is `ALL` alone.
    fn keys() -> Vec<CoopKey> {
        let mut keys = keys_with(false);
        keys.extend(keys_with(true));
        for grouped in [false, true] {
            keys.extend(keys_of(&CoopTile::METAL_ONLY, grouped));
        }
        keys
    }

    fn keys_with(grouped: bool) -> Vec<CoopKey> {
        keys_of(&CoopTile::ALL, grouped)
    }

    fn keys_of(tiles: &[CoopTile], grouped: bool) -> Vec<CoopKey> {
        let mut keys = Vec::new();
        for &tile in tiles {
            for transposed_b in [false, true] {
                for a_vec4 in [false, true] {
                    for b_vec8 in [false, true] {
                        keys.push(CoopKey {
                            tile,
                            transposed_b,
                            a_vec4,
                            b_vec8,
                            weight: WeightKind::F16,
                            loader: LoaderKind::Plain,
                            epilogue: EpilogueKind::AlphaBeta,
                            grouped,
                        });
                    }
                }
            }
        }
        keys
    }

    /// The module of `src`, parsed and validated with cooperative matrices.
    fn validated(key: CoopKey, src: &str) -> (naga::Module, naga::valid::ModuleInfo) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{key:?}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::COOPERATIVE_MATRIX
                | naga::valid::Capabilities::SHADER_FLOAT16
                | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        match validator.validate(&module) {
            Ok(info) => (module, info),
            Err(e) => panic!("{key:?}: WGSL validation error:\n{}", e.emit_to_string(src)),
        }
    }

    #[test]
    fn every_kernel_validates_with_8x8_fragments_and_uses_no_16x16_one() {
        for key in keys() {
            let src = source_with(key, Frag::Eight);
            validated(key, &src);
            assert!(!src.contains("coop_mat16x16"), "{key:?}");
            assert!(src.contains("coop_mat8x8<f16, A>"), "{key:?}");
            assert!(src.contains("coop_mat8x8<f32, C>"), "{key:?}");
        }
    }

    /// naga's Metal writer turns the 8x8 fragments into simdgroup matrices.
    /// Only on macOS, where wgpu's Metal back end enables `naga/msl-out`.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_8x8_kernels_become_simdgroup_matrix_code_on_metal() {
        let options = naga::back::msl::Options {
            lang_version: (2, 3),
            ..Default::default()
        };
        for key in keys() {
            let src = source_with(key, Frag::Eight);
            let (module, info) = validated(key, &src);
            let (msl, _) = naga::back::msl::write_string(
                &module,
                &info,
                &options,
                &naga::back::msl::PipelineOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{key:?}: MSL error: {e}"));
            assert!(msl.contains("simdgroup_multiply_accumulate"), "{key:?}");
            assert!(msl.contains("simdgroup_half8x8"), "{key:?}");
            assert!(msl.contains("simdgroup_float8x8"), "{key:?}");
            assert!(msl.contains("simdgroup_load"), "{key:?}");
            assert!(msl.contains("simdgroup_store"), "{key:?}");
        }
    }

    #[test]
    fn every_kernel_validates_with_cooperative_matrices() {
        for key in keys() {
            let src = source(key);
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!("{key:?}: WGSL parse error:\n{}", e.emit_to_string(&src)),
            };
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::COOPERATIVE_MATRIX
                    | naga::valid::Capabilities::SHADER_FLOAT16
                    | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            );
            if let Err(e) = validator.validate(&module) {
                panic!(
                    "{key:?}: WGSL validation error:\n{}",
                    e.emit_to_string(&src)
                );
            }
        }
    }

    #[test]
    fn every_kernel_validates_with_immediates() {
        for key in keys() {
            let src = immediate_source(&source(key));
            assert!(!src.contains("var<uniform>"), "{key:?}");
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!("{key:?}: WGSL parse error:\n{}", e.emit_to_string(&src)),
            };
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                crate::engine::IMMEDIATE_BYTES,
                "{key:?}"
            );
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::COOPERATIVE_MATRIX
                    | naga::valid::Capabilities::SHADER_FLOAT16
                    | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                    | naga::valid::Capabilities::IMMEDIATES,
            );
            if let Err(e) = validator.validate(&module) {
                panic!(
                    "{key:?}: WGSL validation error:\n{}",
                    e.emit_to_string(&src)
                );
            }
        }
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// FNV-1a 64 of the WGSL of every key of [`keys_with`]`(false)` in order,
    /// taken from the generator before it was split out of `matmul_coop.rs`.
    /// They are also the hashes of the kernels before the grouped raster, so an
    /// ungrouped product runs the same WGSL as before it.
    const SOURCE_HASHES: [u64; 112] = [
        11561312270760404045,
        16338313531991227733,
        9010546721910603871,
        7214329663846250259,
        9607423787901123493,
        8128846506299421923,
        7239040440319821139,
        3412286513356263805,
        15595660647109403214,
        579611057845456106,
        601902565835543782,
        4099647960230469486,
        12502018620123221006,
        5459227258467642672,
        12443708731755832342,
        7308542388084856196,
        4897971386158317493,
        3297169156890725017,
        1984468199060606420,
        13158515166100180318,
        7814938532924414675,
        11530719362987660629,
        1999278991572451510,
        13220500856541170890,
        6941566466834223097,
        8836585966891193904,
        1915243291982673644,
        13435980326272029181,
        15919405857711020237,
        4359916927262016070,
        17201816066131280700,
        3909783345644213739,
        8991267765447629719,
        12874584056793892770,
        10502676686481907884,
        14285653725314264009,
        3551184382933523739,
        17457262648324930164,
        17192545923066284116,
        6716064907120819239,
        5705213084781656430,
        11196061078061873843,
        13844279647717840859,
        5231307273082178342,
        14140342794670242888,
        11761345679114077775,
        11380179797312661621,
        4381321902460619430,
        5647962463574057465,
        4695158620340452280,
        9175515654119603634,
        1132382089057769739,
        15278350468023714265,
        906434759824789146,
        5627191109216927730,
        7449795567811122673,
        8847409965015831360,
        1628376108900066209,
        10134675602787364615,
        5822001216917074486,
        699834945472453194,
        2817226727796315169,
        2542265629306818229,
        2475930343174372170,
        17603989580741825145,
        14400635087337062584,
        3253416376929679960,
        12421142389766028381,
        16379276515244398249,
        13872524082229259710,
        12865437715842395396,
        10758315331840950747,
        14657062585320360824,
        13990108799418449171,
        16011988347940110159,
        17992581380810958460,
        8817136085765490806,
        18202174108224877779,
        6070401494196168761,
        2075198274904942004,
        519087706390674095,
        18422322472158980160,
        6322005717419358751,
        4796521073218356314,
        1995258627920552639,
        17294978783991052974,
        15576576722883854715,
        3979962472191413516,
        8509402793535655015,
        15985314220800305542,
        12372349888182113975,
        13210012642405315192,
        1787528791770232875,
        11607010899401908800,
        13160061647858470851,
        17437721834362212862,
        13981647278746972373,
        7140709782510070004,
        2564830905277548225,
        5833933849203377918,
        18314251420692429939,
        3023482341568362160,
        12407080566531949459,
        6184908848448135830,
        5197016299101613876,
        11412694723498967743,
        7844484645919387129,
        8658057791489555218,
        10501481690006856666,
        9418398957548768311,
        13147694747433239255,
        15820869452388351058,
    ];

    /// FNV-1a 64 of the WGSL of every key of [`keys_with`]`(true)` in order,
    /// with the default group of 8 (it is the text of the grouped raster).
    const GROUPED_SOURCE_HASHES: [u64; 112] = [
        6409254719821465726,
        12362183355494718850,
        15724217108186389712,
        11668617656355535208,
        9719651257319491322,
        8293494478080373484,
        16295030883298495024,
        12859698817071569934,
        540297674645252651,
        10658145239872514443,
        12050547188158091923,
        1297259160391276743,
        5986572268384075491,
        6478711574162007969,
        13841112332921757851,
        8020721159636024397,
        5103651184425438876,
        16381412007240750802,
        13045909008299483855,
        9146265108996819443,
        5196042121664466334,
        797257188504858390,
        17565182107796691049,
        9275142482074149811,
        1136056083983508660,
        1460774266848722553,
        9311408699763658465,
        4171795012858325140,
        10946245121702566964,
        8930931523793068651,
        500208016450841981,
        2791364511894921822,
        8930936733909741208,
        16980034154305236529,
        4903541771078071739,
        18077472802244353906,
        16539328802203004492,
        12817736338331090323,
        17390872808263024427,
        16991360231045983000,
        7688463622823301383,
        17780756982753378778,
        16464147515971255666,
        14222557830619853127,
        10636574255179610325,
        17056612978974465310,
        4182295171909621776,
        10703687835416452247,
        17521176236745891206,
        1354671279833546389,
        2882876554257660297,
        4892634333482524134,
        17391363820225031778,
        1669044325063327267,
        4611401005809321461,
        18006808931115494048,
        7371630166445411503,
        2040917113426781502,
        6553671754278406528,
        17175777862459508865,
        13855144656847690329,
        5924165076393021146,
        3049904525599951774,
        8346549215981208825,
        12294945230972176142,
        16967527435461176355,
        7015402264277623439,
        12940895244026491846,
        1590231311568550966,
        14903266123847589449,
        15450239571772660619,
        888239506653986460,
        16701096443851315029,
        10057982485102487408,
        4798908403422832918,
        212270811267863791,
        13175965949027332711,
        1095109731542368084,
        1484381595441487988,
        11692233741700498955,
        7414066871514876192,
        6656576184238384643,
        17470947115036275750,
        17265234031058390951,
        15884799721923416488,
        1513370883630330513,
        6633129632407665882,
        4049683377432685649,
        2091009567624558328,
        8131410943789649271,
        16725003153120438866,
        3877737658727968387,
        14587069163867877576,
        15455140122993461525,
        14405987295919378506,
        2858241301269138357,
        819456684246469768,
        15495532619810523913,
        7724375070566913926,
        9760290101852179353,
        9880167061212023838,
        11424101815086477733,
        9271220207619149096,
        4807978026365330609,
        5882131738330346735,
        13823116172736357624,
        1238853389870761070,
        1332224315573234625,
        16048981656201170125,
        1203357970495176840,
        16917445978796897052,
        9024970674147165913,
    ];

    #[test]
    fn generated_wgsl_is_what_it_was_before_the_split() {
        let hashes = |grouped| -> Vec<u64> {
            keys_with(grouped)
                .into_iter()
                .map(|key| fnv1a(source(key).as_bytes()))
                .collect()
        };
        assert_eq!(hashes(false), SOURCE_HASHES);
        assert_eq!(hashes(true), GROUPED_SOURCE_HASHES);
    }

    /// The `(k, n)` of the base-weight products of SmolLM2 135M, 360M and 1.7B,
    /// plus shapes with no table row and no multiple of 8 or 16.
    const KN: [(u32, u32); 24] = [
        (576, 576),
        (576, 192),
        (192, 576),
        (576, 1536),
        (1536, 576),
        (576, 49152),
        (49152, 576),
        (960, 960),
        (960, 320),
        (320, 960),
        (960, 2560),
        (2560, 960),
        (960, 49152),
        (49152, 960),
        (2048, 2048),
        (2048, 8192),
        (8192, 2048),
        (2048, 49152),
        (49152, 2048),
        (1000, 1000),
        (33, 17),
        (64, 4096),
        (4096, 64),
        (2050, 130),
    ];

    const ROWS: [u32; 16] = [
        16, 33, 64, 96, 106, 130, 200, 256, 257, 512, 1000, 1200, 1500, 2048, 2049, 4096,
    ];

    /// FNV-1a 64 of the configuration the selector picks for every product of
    /// [`KN`] x [`ROWS`] on four device descriptions, taken before the split
    /// and retaken (it was 3834093253146709999) when the 1024-row rows joined
    /// the tuned table, which can only move products of 257 to 1024 rows on a
    /// tuned device, and retaken again (it was 17442595157898385172) when the
    /// 64 to 256-row rows replaced the 256-row ones, which moves products of up
    /// to 256 rows on a tuned device, and retaken a third time (it was
    /// 1620736337270207953, with 1200 rows added to [`ROWS`]) when the 1280-row
    /// rows joined the table and the 2048-row rows of 360M and 1.7B were
    /// replaced, which moves products of 1025 to 2048 rows on a tuned device,
    /// and retaken a fourth time (it was 4766422471105062887) when the rows of
    /// 320, 384, 512 and 640 rows joined the table and the 1024, 1280 and 360M
    /// 2048-row rows of 360M and 1.7B were retuned, which moves products of
    /// 257 to 2048 rows on a tuned device.
    const PLAN_HASH: u64 = 9955952549834230422;

    #[test]
    fn selector_picks_what_it_picked_before_the_split() {
        type Fits = fn(CoopTile) -> bool;
        let devices: [(&str, u32, bool, Fits); 4] = [
            ("all", 160, true, |_| true),
            ("untuned", 160, false, |_| true),
            ("single", 160, true, |t| !t.double),
            ("small", 64, true, |t| t.bm * t.bn <= 64 * 64),
        ];
        let mut lines = String::new();
        for (name, target, use_tuned, fits) in devices {
            for (k, n) in KN {
                for transposed_b in [false, true] {
                    for m in ROWS {
                        let picked = plan((m, k, n), transposed_b, (target, use_tuned), fits)
                            .map_or_else(
                                || "none".to_string(),
                                |c| format!("{} s{}", c.tile.name(), c.split),
                            );
                        lines
                            .push_str(&format!("{name} m{m} k{k} n{n} t{transposed_b} {picked}\n"));
                    }
                }
            }
        }
        assert_eq!(fnv1a(lines.as_bytes()), PLAN_HASH);
    }

    /// The 1.7B products of a training step as `(name, k, n, transposed_b,
    /// grouped)`: `k` and `n` as the product sees them, with the layout of `b`.
    const PRODUCTS_1_7B: [(&str, u32, u32, bool, bool); 6] = [
        ("head fwd", 2048, 49152, true, true),
        ("gate fwd", 2048, 8192, true, true),
        ("head dX", 49152, 2048, false, false),
        ("gate dX", 8192, 2048, false, false),
        ("o dX", 2048, 2048, false, false),
        ("down dX", 2048, 8192, false, false),
    ];

    #[test]
    fn grouped_raster_is_for_the_wide_forward_products_of_1_7b() {
        // The tile the router picks at the three row counts of a 1.7B step on
        // a tuned device, and every tile of 64 or 128 columns. A 256-column tile
        // halves the column tile count of the gate product to 32, under the
        // threshold, so it is left out of the sweep.
        for (name, k, n, transposed_b, want) in PRODUCTS_1_7B {
            let mut tiles: Vec<CoopTile> = CoopTile::ALL
                .into_iter()
                .chain(CoopTile::PIPELINED)
                .filter(|t| t.bn == 64 || t.bn == 128)
                .collect();
            for m in [896, 1024, 1352] {
                let config = plan((m, k, n), transposed_b, (160, true), |_| true)
                    .expect("a tile fits the product");
                tiles.push(config.tile);
            }
            for tile in tiles {
                assert_eq!(
                    grouped_raster(LoaderKind::Plain, transposed_b, tile, n),
                    want,
                    "{name} with {}",
                    tile.name()
                );
            }
        }
    }

    #[test]
    fn grouped_raster_leaves_the_fused_loaders_and_the_qkv_backward_in_column_order() {
        // qkv dX is a@bT with K = 2048 + 2 * 2048 + 24 and N = 2048, read through
        // the Sources loader; the gate/up backward reads two sources too.
        let tile = CoopTile::T128X64_W64X32_K32;
        for loader in [
            LoaderKind::Sources { count: 4 },
            LoaderKind::Sources { count: 2 },
            LoaderKind::SwiGlu,
        ] {
            // Even a width that would qualify with the plain loader stays put.
            assert!(!grouped_raster(loader, true, tile, 2048), "{loader:?}");
            assert!(!grouped_raster(loader, true, tile, 49152), "{loader:?}");
        }
        // As a plain product (the step-0 bench) it is 32 column tiles of 64.
        assert!(!grouped_raster(LoaderKind::Plain, true, tile, 2048));
    }

    #[test]
    fn grouped_raster_threshold_sits_between_32_and_64_column_tiles() {
        let tile = CoopTile::T128X64_W64X32_K32;
        assert_eq!(tile.bn, 64);
        // 32 column tiles: N = 2048.
        assert!(!grouped_raster(LoaderKind::Plain, true, tile, 2048));
        // 47 and 48 column tiles (the last one partial).
        assert!(!grouped_raster(LoaderKind::Plain, true, tile, 47 * 64));
        assert!(grouped_raster(LoaderKind::Plain, true, tile, 47 * 64 + 1));
        // 135M and 360M: the gate is narrow, the head is as wide as at 1.7B.
        assert!(!grouped_raster(LoaderKind::Plain, true, tile, 1536));
        assert!(!grouped_raster(LoaderKind::Plain, true, tile, 2560));
        assert!(grouped_raster(LoaderKind::Plain, true, tile, 49152));
    }

    #[test]
    fn an_ungrouped_kernel_has_the_old_tile_map_and_a_grouped_one_has_the_new() {
        let mut key = keys_with(false)[0];
        let ungrouped = source(key);
        assert!(ungrouped.contains("let m0 = wg.y * BM;\n  let n0 = wg.x * BN;\n"));
        assert!(!ungrouped.contains("const GROUP"));
        key.grouped = true;
        let grouped = source(key);
        assert!(grouped.contains("const GROUP: u32 = 8u;"));
        assert!(grouped.contains("let n0 = (within / rows) * BN;"));
        assert!(!grouped.contains("let m0 = wg.y * BM;"));
    }

    #[test]
    fn a_thread_loads_the_most_4_bit_codes_that_share_one_scale() {
        use super::loader::q4_load_words;
        // 32 codes a thread and step: one vec4 for Muse's rows of 6656 codes
        // in groups of 256.
        let k64 = CoopTile::T128X128_W64X32_K64_PF1;
        assert_eq!(k64.bn * k64.bk / k64.threads(), 32);
        assert_eq!(q4_load_words(k64, 6656, 256), 4);
        // 16 codes a thread and step: half of that.
        let db = CoopTile::T128X128_W64X32_K32_PF;
        assert_eq!(db.bn * db.bk / db.threads(), 16);
        assert_eq!(q4_load_words(db, 6656, 256), 2);
        // Groups of 16, and rows that are not whole vec4s or vec2s.
        assert_eq!(q4_load_words(k64, 6656, 16), 2);
        assert_eq!(q4_load_words(k64, 6656 + 16, 64), 2);
        assert_eq!(q4_load_words(k64, 6656 + 8, 64), 1);
    }

    #[test]
    fn q4_and_q8_shapes_route_and_orient_sb_along_their_contiguous_axis() {
        for dtype in [DType::Q4, DType::Q8] {
            for m in [2, 16, 17, 256, 512] {
                assert!(shape_routes(dtype, (m, 2048, 8192)), "{dtype:?} m={m}");
            }
            assert!(!shape_routes(dtype, (1, 2048, 8192)), "{dtype:?} decode");
            assert!(!shape_routes(dtype, (32, 8, 2048)), "{dtype:?} k<16");
            assert!(!shape_routes(dtype, (32, 2048, 8)), "{dtype:?} n<16");
        }
        let q4 = WeightKind::Q4 { words: 1 };
        assert!(super::sb_transposed(q4, false));
        assert!(!super::sb_transposed(q4, true));
        assert!(super::sb_transposed(WeightKind::Q8, false));
        assert!(!super::sb_transposed(WeightKind::Q8, true));
        assert!(!super::sb_transposed(WeightKind::F16, false));
        assert!(super::sb_transposed(WeightKind::F16, true));
    }

    #[test]
    fn every_q4_and_q8_coop_kernel_validates_for_16x16_and_8x8_and_immediates() {
        let tiles = [
            CoopTile::ALL[0],
            CoopTile::ALL[4],
            CoopTile::PIPELINED[0],
            CoopTile::T128X128_W64X32_K64_PF1,
            CoopTile::FEW_ROWS[0],
            CoopTile::METAL_ONLY[0],
        ];
        let q4 = |words: u8| WeightKind::Q4 { words };
        for weight in [q4(1), q4(2), q4(4), WeightKind::Q8] {
            for &tile in &tiles {
                // A tile whose threads do not get whole loads of this width.
                let codes = match weight {
                    WeightKind::Q4 { words } => 8 * u32::from(words),
                    _ => 8,
                };
                if !(tile.bn * tile.bk / tile.threads()).is_multiple_of(codes) {
                    continue;
                }
                for transposed_b in [false, true] {
                    for b_vec8 in [false, true] {
                        let key = CoopKey {
                            tile,
                            transposed_b,
                            a_vec4: b_vec8,
                            b_vec8,
                            weight,
                            loader: LoaderKind::Plain,
                            epilogue: EpilogueKind::AlphaBeta,
                            grouped: transposed_b,
                        };
                        let frag = if CoopTile::METAL_ONLY.contains(&tile) {
                            Frag::Eight
                        } else {
                            Frag::Sixteen
                        };
                        let src = source_with(key, frag);
                        let b_type = match weight {
                            WeightKind::Q4 { words } if b_vec8 => super::loader::q4_type(words),
                            _ => "u32",
                        };
                        assert!(
                            src.contains(&format!("var<storage, read> b: array<{b_type}>;")),
                            "{key:?} {frag:?}"
                        );
                        assert_eq!(src.contains("b_scales"), b_type != "u32", "{key:?}");
                        assert_eq!(
                            src.contains("var pb0"),
                            tile.prefetch && b_vec8,
                            "{key:?} {frag:?}"
                        );
                        validated(key, &src);
                        let imm = immediate_source(&src);
                        assert!(!imm.contains("var<uniform>"), "{key:?} {frag:?}");
                        let module = naga::front::wgsl::parse_str(&imm)
                            .unwrap_or_else(|e| panic!("{key:?}: {}", e.emit_to_string(&imm)));
                        let mut validator = naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(),
                            naga::valid::Capabilities::COOPERATIVE_MATRIX
                                | naga::valid::Capabilities::SHADER_FLOAT16
                                | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                                | naga::valid::Capabilities::IMMEDIATES,
                        );
                        if let Err(e) = validator.validate(&module) {
                            panic!("{key:?} {frag:?} imm:\n{}", e.emit_to_string(&imm));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_quant_switch_is_on_only_for_1() {
        assert_eq!(super::coop_quant_policy_from_env(Some("1")), Some(true));
        for value in [None, Some("")] {
            assert_eq!(super::coop_quant_policy_from_env(value), None, "{value:?}");
        }
        for value in [Some("0"), Some("yes"), Some("11"), Some("on")] {
            assert_eq!(
                super::coop_quant_policy_from_env(value),
                Some(false),
                "{value:?}"
            );
        }
        assert!(super::inference_coop_quant_allows(
            super::Frag::Sixteen,
            None
        ));
        assert!(!super::inference_coop_quant_allows(
            super::Frag::Eight,
            None
        ));
        assert!(!super::inference_coop_quant_allows(
            super::Frag::Sixteen,
            Some(false)
        ));
    }

    #[test]
    fn without_the_switch_no_4_or_8_bit_product_routes() {
        for m in [1, 2, 16, 17, 512] {
            for k in [8, 64, 2048] {
                for n in [8, 64, 8192] {
                    let dims = (m, k, n);
                    for dtype in [DType::Q4, DType::Q8] {
                        assert!(!super::weight_routes(false, dtype, dims), "{dims:?}");
                        assert_eq!(
                            super::weight_routes(true, dtype, dims),
                            shape_routes(dtype, dims)
                        );
                    }
                    for dtype in [DType::FP16, DType::FP32] {
                        for quant in [false, true] {
                            assert_eq!(
                                super::weight_routes(quant, dtype, dims),
                                shape_routes(dtype, dims),
                                "{dtype:?} {dims:?} {quant}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_4_and_8_bit_load_reports_a_weight_beyond_f16() {
        for weight in [
            WeightKind::Q4 { words: 1 },
            WeightKind::Q4 { words: 2 },
            WeightKind::Q4 { words: 4 },
            WeightKind::Q8,
        ] {
            for tile in CoopTile::every() {
                let words = match weight {
                    WeightKind::Q4 { words } => u32::from(words),
                    _ => 1,
                };
                if !(tile.bn * tile.bk / tile.threads()).is_multiple_of(8 * words) {
                    continue;
                }
                for transposed_b in [false, true] {
                    for b_vec8 in [false, true] {
                        let mut tile = tile;
                        // Without `b_vec8` these weights take the plain loop.
                        tile.prefetch &= b_vec8;
                        let key = CoopKey {
                            tile,
                            transposed_b,
                            a_vec4: b_vec8,
                            b_vec8,
                            weight,
                            loader: LoaderKind::Plain,
                            epilogue: EpilogueKind::AlphaBeta,
                            grouped: false,
                        };
                        let src = source_with(key, Frag::Sixteen);
                        if b_vec8 {
                            let stores = src.matches("[o + 7u] =").count() * words as usize;
                            let checks = src.matches("<= lim))) { overflow = true; }").count();
                            assert!(stores > 0, "{key:?}");
                            assert_eq!(checks, stores, "{key:?}");
                        } else {
                            let f16 = CoopKey {
                                weight: WeightKind::F16,
                                ..key
                            };
                            let flags = |src: &str| src.matches("overflow = true").count();
                            assert!(
                                flags(&src) > flags(&source_with(f16, Frag::Sixteen)),
                                "{key:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    // The eight-wide Q4 loads read one scale and minimum for the eight codes
    // of a word, so the word must lie in one group.
    #[test]
    fn eight_q4_codes_of_a_load_never_cross_a_group() {
        for tile in CoopTile::every() {
            for sb_t in [false, true] {
                for len in 16..=520u32 {
                    let (k, n) = if sb_t { (len, 64) } else { (64, len) };
                    let key = super::coop_key(
                        tile,
                        (WeightKind::Q4 { words: 1 }, 64, super::Rows::Half, false),
                        (sb_t, LoaderKind::Plain),
                        (k, n),
                    );
                    if !key.b_vec8 {
                        continue;
                    }
                    // A load starts at `row * len + k0 + q * 8` (or `n0`),
                    // where k0 counts steps of BK and n0 tiles of BN.
                    assert!(tile.bk.is_multiple_of(8) && tile.bn.is_multiple_of(8));
                    for split in 1..5 {
                        assert!(super::split_k(k, tile.bk, split).1.is_multiple_of(8));
                    }
                    for group in crate::q4::Q4Group::SIZES {
                        let lg = group.trailing_zeros();
                        for row in 0..3 {
                            for col in (0..len).step_by(8) {
                                let s = row * len + col;
                                assert_eq!(s >> lg, (s + 7) >> lg, "{len} {group} {row} {col}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn calibrated_matrix_buckets_only_seed_probe_two_regime_when_enabled() {
        use crate::calibrate::{HardwareCalibration, MatmulBucketResult};

        let cal_tile = CoopTile::T128X64_W32X32_K32_PF;
        let autotune_tile = CoopTile::T64X64_W16X32_K32_DB;
        let static_tile = CoopTile::T32X32_W16X16_K32;
        let mk_bucket = |m_bucket, kernel: String, split, verified, spoilt| MatmulBucketResult {
            m_bucket,
            k: 1024,
            n: 1024,
            winning_kernel: kernel,
            winning_split: split,
            time_us: 10.0,
            achieved_tflops: 50.0,
            sol_lower_bound_us: 5.0,
            candidates_timed: 3,
            max_abs_err: 1e-5,
            verified,
            spoilt,
        };

        let mut cal = HardwareCalibration::test_stub();
        cal.matrix_cores.buckets = vec![
            mk_bucket(256, cal_tile.name(), 2, true, false),
            mk_bucket(512, autotune_tile.name(), 1, false, false),
            mk_bucket(1024, autotune_tile.name(), 1, true, true),
        ];

        let buckets = super::calibrated_coop_buckets(&cal);
        assert_eq!(buckets.len(), 1, "unverified bucket must not be admitted");
        let expected_cal = super::CoopConfig {
            tile: cal_tile,
            split: 2,
        };
        assert_eq!(buckets.get(&256), Some(&expected_cal));

        let static_cfg = super::CoopConfig {
            tile: static_tile,
            split: 1,
        };
        let plain_store = (LoaderKind::Plain, EpilogueKind::AlphaBeta);
        // Strictly matches Probe 2's measured regime.
        assert!(super::calibration_applies_to_matmul(
            WeightKind::F16,
            false,
            plain_store,
            true,
            (256, 512, 512),
        ));
        // Rejects quantized weights, transposed B, TransposedA, non-store epilogues, and dims < 512.
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::Q4 { words: 1 },
            false,
            plain_store,
            true,
            (256, 1024, 1024),
        ));
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::Q8,
            false,
            plain_store,
            true,
            (256, 1024, 1024),
        ));
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::F16,
            true,
            plain_store,
            true,
            (256, 1024, 1024),
        ));
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::F16,
            false,
            (LoaderKind::TransposedA, EpilogueKind::AlphaBeta),
            true,
            (256, 1024, 1024),
        ));
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::F16,
            false,
            (LoaderKind::Plain, EpilogueKind::Residual),
            true,
            (256, 1024, 1024),
        ));
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::F16,
            false,
            plain_store,
            false,
            (256, 1024, 1024),
        ));
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::F16,
            false,
            plain_store,
            true,
            (256, 511, 1024),
        ));
        assert!(!super::calibration_applies_to_matmul(
            WeightKind::F16,
            false,
            plain_store,
            true,
            (256, 1024, 511),
        ));

        // Disabled (auto mode without tuner): static rules stay intact.
        assert_eq!(
            super::select_calibrated_coop_config(256, static_cfg, &buckets, true, false, &|_| true),
            static_cfg
        );
        // Enabled and eligible: uses calibrated winner.
        assert_eq!(
            super::select_calibrated_coop_config(256, static_cfg, &buckets, true, true, &|_| true),
            expected_cal
        );
        // Enabled but ineligible: keeps static rules.
        assert_eq!(
            super::select_calibrated_coop_config(256, static_cfg, &buckets, false, true, &|_| true),
            static_cfg
        );
    }

    #[test]
    fn non_coop_bucket_winner_does_not_borrow_neighbour_coop_tile() {
        use crate::calibrate::{HardwareCalibration, MatmulBucketResult};

        let large_tile = CoopTile::T128X64_W32X32_K32_PF;
        let static_cfg = super::CoopConfig {
            tile: CoopTile::T32X32_W16X16_K32,
            split: 1,
        };
        let mut cal = HardwareCalibration::test_stub();
        cal.matrix_cores.buckets = vec![
            MatmulBucketResult {
                m_bucket: 64,
                k: 1024,
                n: 1024,
                winning_kernel: "auto_f16".to_owned(),
                winning_split: 1,
                time_us: 8.0,
                achieved_tflops: 16.0,
                sol_lower_bound_us: 4.0,
                candidates_timed: 3,
                max_abs_err: 1e-5,
                verified: true,
                spoilt: false,
            },
            MatmulBucketResult {
                m_bucket: 1024,
                k: 1024,
                n: 1024,
                winning_kernel: large_tile.name(),
                winning_split: 1,
                time_us: 30.0,
                achieved_tflops: 70.0,
                sol_lower_bound_us: 18.0,
                candidates_timed: 3,
                max_abs_err: 1e-5,
                verified: true,
                spoilt: false,
            },
        ];
        let buckets = super::calibrated_coop_buckets(&cal);
        assert_eq!(
            super::select_calibrated_coop_config(64, static_cfg, &buckets, true, true, &|_| true),
            static_cfg,
            "M=64 won by built-in auto_f16 must not borrow M=1024's tile"
        );
    }
}
