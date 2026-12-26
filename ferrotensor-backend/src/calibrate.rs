//! Hardware-adaptive five-probe GPU calibrator and on-disk calibration cache.
//!
//! Runs five self-contained compute probes on the active GPU (and an optional
//! second rank for multi-card exchange) to measure actual memory bandwidth,
//! matrix-core tile throughput, decode matvec performance, attention and
//! projection fusion tradeoffs, and end-to-end inter-card exchange latency.
//! Results are verified numerically before admission and cached in a plain-text
//! key-value file keyed on `(adapter_name, vendor_id, device_id, driver,
//! backend, ferrotensor_version, schema_version)`.

use crate::engine::{CoopConfig, CoopTile, Epilogue, FusedA, FusedOut, FusedSpec, MatmulPath};
use crate::q4::Q4Group;
use crate::{ComputeEngine, ReadbackError, UnifiedTensor, WgpuContext};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Environment variable overriding the on-disk calibration cache file path.
pub const CALIBRATE_CACHE_ENV: &str = "FERROTENSOR_CALIBRATE_CACHE";

/// Environment variable controlling use of cached hardware calibration:
/// `0`/`off` disables loading it everywhere, `1`/`on` also seeds cooperative
/// matmuls without `FERROTENSOR_AUTOTUNE`, and unset (`auto`) keeps static
/// cooperative matmuls while applying unset Probe 3/4 defaults and seeding
/// `FERROTENSOR_AUTOTUNE=1` within Probe 2's measured regime.
pub const CALIBRATE_ENV: &str = "FERROTENSOR_CALIBRATE";

/// Policy controlling how cached hardware calibration is applied at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrateMode {
    /// Never load the default calibration cache (`FERROTENSOR_CALIBRATE=0|off`).
    Off,
    /// Default (`auto`): keep static cooperative matmuls when autotuning is off,
    /// seed `FERROTENSOR_AUTOTUNE=1` in Probe 2's regime, and apply unset Probe 3/4 defaults.
    Auto,
    /// Additionally seed cooperative matmuls in Probe 2's regime without autotuning (`1|on`).
    On,
}

impl CalibrateMode {
    /// Parses a [`CALIBRATE_ENV`] value (`None`: unset) into a [`CalibrateMode`].
    #[must_use]
    pub fn from_env_value(value: Option<&str>) -> Self {
        let Some(trimmed) = value.map(str::trim) else {
            return Self::Auto;
        };
        if trimmed.eq_ignore_ascii_case("0") || trimmed.eq_ignore_ascii_case("off") {
            Self::Off
        } else if trimmed.eq_ignore_ascii_case("1") || trimmed.eq_ignore_ascii_case("on") {
            Self::On
        } else {
            Self::Auto
        }
    }

    /// Reads [`CALIBRATE_ENV`] from the current process environment.
    #[must_use]
    pub fn current() -> Self {
        Self::from_env_value(std::env::var(CALIBRATE_ENV).ok().as_deref())
    }
}

/// Schema version of [`HardwareCalibration`]; incompatible cache files are ignored.
pub const CALIBRATION_SCHEMA_VERSION: u32 = 3;

/// Number of rotated round-robin rounds used by comparative probe timings
/// (`>= 5`; `7` ensures any 5-call slow spell hits each candidate at most `3/7`
/// times even for 2-candidate QKV/GateUp pairs under `(round + i) % n` rotation).
pub const INTERLEAVED_ROUNDS: usize = 7;

/// Default measured end-to-end inter-card exchange iterations for Probe 5.
pub const DEFAULT_EXCHANGE_ITERS: usize = 1000;

/// Warm-up end-to-end inter-card exchange iterations discarded before timing Probe 5.
pub const EXCHANGE_WARMUP_ITERS: usize = 20;

/// Element count for the 12 KB exchange payload (`3,072` `f32` values = 12,288 bytes).
pub const EXCHANGE_12KB_ELEMS: usize = 3_072;

/// Element count for the 1 MB exchange payload (`262,144` `f32` values = 1,048,576 bytes).
pub const EXCHANGE_1MB_ELEMS: usize = 262_144;

/// Representative row buckets timed by Probe 2 (matrix cores).
pub const MATRIX_CORE_ROW_BUCKETS: [u32; 4] = [64, 256, 512, 1024];

/// Representative row buckets timed by Probe 4 (attention and projection fusion).
pub const FUSION_ROW_BUCKETS: [u32; 3] = [256, 512, 1024];

/// Absolute tolerance floor for Probe 2 `f64` matmul parity verification.
pub const MATMUL_PARITY_ATOL: f64 = 1e-3;

/// Relative tolerance factor for Probe 2 `f64` matmul parity verification.
pub const MATMUL_PARITY_RTOL: f64 = 1e-4;

/// Default calibration cache filename stored beside `autotune.txt`.
const CACHE_FILE_NAME: &str = "calibrate.txt";

/// Errors raised while running calibration probes or persisting results.
#[derive(Debug)]
#[non_exhaustive]
pub enum CalibrationError {
    /// Reading back or synchronizing GPU buffers failed.
    Readback(ReadbackError),
    /// A GPU kernel or dispatch rejected its inputs.
    Kernel(String),
    /// A probe candidate failed numerical verification against its host reference.
    VerificationFailed(String),
    /// Invalid calibration arguments.
    InvalidInput(String),
    /// Reading or writing the calibration cache file failed.
    Io {
        /// File path involved.
        path: PathBuf,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Parsing a plain-text calibration cache file failed.
    CorruptCache {
        /// File path involved.
        path: PathBuf,
        /// 1-based line number of the malformed record.
        line: usize,
        /// Short description of the syntax or range error.
        reason: &'static str,
    },
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Readback(e) => write!(f, "calibration GPU readback failed: {e}"),
            Self::Kernel(msg) => write!(f, "calibration kernel error: {msg}"),
            Self::VerificationFailed(msg) => {
                write!(f, "calibration numerical verification failed: {msg}")
            }
            Self::InvalidInput(msg) => write!(f, "invalid calibration input: {msg}"),
            Self::Io { path, source } => {
                write!(
                    f,
                    "calibration cache I/O error at {}: {source}",
                    path.display()
                )
            }
            Self::CorruptCache { path, line, reason } => {
                write!(
                    f,
                    "corrupt calibration cache {} at line {line}: {reason}",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for CalibrationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Readback(e) => Some(e),
            Self::Io { source, .. } => Some(source),
            Self::Kernel(_)
            | Self::VerificationFailed(_)
            | Self::InvalidInput(_)
            | Self::CorruptCache { .. } => None,
        }
    }
}

impl From<ReadbackError> for CalibrationError {
    fn from(err: ReadbackError) -> Self {
        Self::Readback(err)
    }
}

/// Strips cache field delimiters (`;`, `\t`, `\r`, `\n`) from free-text values
/// so driver or adapter strings cannot break line/field boundaries.
fn sanitize_field(text: &str) -> String {
    text.replace([';', '\t', '\r', '\n'], " ")
}

/// Losslessly percent-encodes delimiters (`%`, `|`, `;`, `\t`, `\r`, `\n`) for
/// hardware identity components so distinct adapter/driver strings never collide.
fn identity_component(s: &str) -> String {
    s.replace('%', "%25")
        .replace('|', "%7C")
        .replace(';', "%3B")
        .replace('\t', "%09")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

/// Formats a lossless card identity label covering adapter name, PCI bus ID,
/// vendor ID, device ID, driver, and backend.
fn card_label(ctx: &WgpuContext) -> String {
    let k = CalibrationKey::from_context(ctx);
    format!(
        "{}|{:08x}|{:08x}|{}|{}",
        k.adapter_name, k.vendor_id, k.device_id, k.driver, k.backend,
    )
}

/// Identity tuple used to validate on-disk calibration cache entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationKey {
    /// Losslessly encoded `name|pci_bus_id` reported by the driver.
    pub adapter_name: String,
    /// PCI vendor ID (0 where omitted).
    pub vendor_id: u32,
    /// PCI device ID (`AdapterInfo::device`, 0 where omitted).
    pub device_id: u32,
    /// Losslessly encoded `driver|driver_info` reported by the backend.
    pub driver: String,
    /// Losslessly encoded backend name (`Vulkan`, `Metal`, `Dx12`, `Gl`, ...).
    pub backend: String,
}

impl CalibrationKey {
    /// Extracts the cache identity key from an open [`WgpuContext`].
    #[must_use]
    pub fn from_context(ctx: &WgpuContext) -> Self {
        let info = ctx.adapter.get_info();
        Self {
            adapter_name: format!(
                "{}|{}",
                identity_component(&info.name),
                identity_component(info.device_pci_bus_id.trim()),
            ),
            vendor_id: info.vendor,
            device_id: info.device,
            driver: format!(
                "{}|{}",
                identity_component(&info.driver),
                identity_component(&info.driver_info),
            ),
            backend: identity_component(&format!("{:?}", info.backend)),
        }
    }
}

/// Probe 1 output: streaming VRAM, L2-resident, and reduction throughput.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryRoofline {
    /// Sustained large-buffer streaming read+write bandwidth in GB/s.
    pub vram_gbps: f64,
    /// L2-resident small-buffer read+write bandwidth in GB/s.
    pub l2_gbps: f64,
    /// Effective workgroup/subgroup reduction bandwidth in GB/s.
    pub reduction_gbps: f64,
    /// Workgroup/subgroup reduction throughput in billion elements per second.
    pub reduction_gelem_per_s: f64,
    /// Fixed hardware subgroup size when available.
    pub subgroup_size: Option<u32>,
    /// Bytes per tensor used for the large-buffer streaming measurement.
    pub large_buffer_bytes: u64,
    /// Bytes per tensor used for the L2-resident measurement.
    pub l2_buffer_bytes: u64,
}

/// Probe 2 per-row-bucket matrix-core winner and parity check result.
#[derive(Clone, Debug, PartialEq)]
pub struct MatmulBucketResult {
    /// Representative row count bucket (`64`, `256`, `512`, or `1024`).
    pub m_bucket: u32,
    /// Inner dimension K used during timing.
    pub k: u32,
    /// Output width N used during timing.
    pub n: u32,
    /// Winning kernel or cooperative-matrix tile name.
    pub winning_kernel: String,
    /// Winning K-split factor (`1` when unsplit).
    pub winning_split: u32,
    /// Measured GPU time per matmul in microseconds.
    pub time_us: f64,
    /// Achieved compute throughput in TFLOP/s.
    pub achieved_tflops: f64,
    /// Diagnostic streaming-bandwidth traffic estimate in microseconds.
    pub sol_lower_bound_us: f64,
    /// Number of candidate configurations timed for this bucket.
    pub candidates_timed: usize,
    /// Number of candidates skipped (always `0`; all usable candidates are timed).
    pub candidates_pruned: usize,
    /// Maximum absolute error measured against the exact `f64` host reference.
    pub max_abs_err: f64,
    /// Whether the admitted winner passed the `1e-3 + 1e-4 * |want|` parity gate.
    pub verified: bool,
    /// True when the winning kernel/split stayed non-monotonic across row sizes
    /// after re-measurement.
    pub spoilt: bool,
}

/// Probe 2 output: matrix-core winners across representative row buckets.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixCoresCalibration {
    /// Whether cooperative-matrix kernels are available on this device.
    pub coop_available: bool,
    /// Highest achieved TFLOP/s across all verified buckets.
    pub peak_tflops: f64,
    /// Verified winners for each bucket in [`MATRIX_CORE_ROW_BUCKETS`].
    pub buckets: Vec<MatmulBucketResult>,
}

/// Timing and effective bandwidth of one decode matvec candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeKernelTiming {
    /// Candidate mode label (`wide`, `single`, `single_subgroup`, `q8`, `q4`, ...).
    pub mode: String,
    /// Weight storage dtype (`f16`, `q8`, `q4`).
    pub dtype: String,
    /// Measured time per dispatch in microseconds.
    pub time_us: f64,
    /// Effective memory bandwidth in GB/s.
    pub effective_gbps: f64,
    /// True when this mode stayed non-monotonic across batch sizes after re-measurement.
    pub spoilt: bool,
}

/// Probe 3 winner for one `(M, K, N)` decode shape bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeBucketResult {
    /// Token batch rows (`1`, `4`, or `16`).
    pub m: u32,
    /// Inner dimension K.
    pub k: u32,
    /// Output columns N.
    pub n: u32,
    /// Overall fastest candidate mode across tested dtypes.
    pub winning_mode: String,
    /// Fastest f16 candidate mode (`wide` vs `single` vs `auto_f16`, ...).
    pub winning_f16_mode: String,
    /// Effective GB/s achieved by `winning_mode`.
    pub effective_gbps: f64,
    /// Effective GB/s achieved by `winning_f16_mode`.
    pub f16_effective_gbps: f64,
    /// All candidate timings measured for this bucket.
    pub candidates: Vec<DecodeKernelTiming>,
}

/// Probe 3 output: single-token and small-batch decode matvec measurements.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeSkinnyCalibration {
    /// Recommended single-token (`M = 1`) f16 decode mode (`wide` or `single`).
    pub preferred_m1_f16_mode: String,
    /// Measured results across `M = 1, 4, 16`.
    pub buckets: Vec<DecodeBucketResult>,
}

/// Probe 4 per-row-bucket measurements for attention and projection fusion.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionFusionBucket {
    /// Sequence / token rows tested (`256`, `512`, or `1024`).
    pub rows: u32,
    /// Standard scalar flash attention time in microseconds.
    pub flash_standard_us: f64,
    /// Cooperative 32-row flash attention time in microseconds, when available.
    pub flash_coop_32_us: Option<f64>,
    /// Cooperative 64-row flash attention time in microseconds, when available.
    pub flash_coop_64_us: Option<f64>,
    /// Winning flash rows for this bucket (`32`, `64`, or `0` for standard).
    pub winning_flash_rows: u32,
    /// Fused QKV projection time in microseconds.
    pub qkv_fused_us: f64,
    /// Separate Q, K, V projections time in microseconds.
    pub qkv_separate_us: f64,
    /// Whether fused QKV beat separate QKV at this row count.
    pub qkv_fused_wins: bool,
    /// Narrow GateUp forward+backward fused vs separate timings `(width, fused_us, separate_us)`.
    pub gate_up_narrow: (u32, f64, f64),
    /// Wide GateUp forward+backward fused vs separate timings `(width, fused_us, separate_us)`.
    pub gate_up_wide: (u32, f64, f64),
    /// Extra-wide (`16384`) GateUp forward+backward fused vs separate timings when device memory permits.
    pub gate_up_xwide: Option<(u32, f64, f64)>,
    /// Maximum GateUp summed width at which fusion beat separate at this row count (`0` when separate won all).
    pub gate_up_max_fuse_width: u32,
    /// True when any flash-attention mode at this row count stayed non-monotonic after re-measurement.
    pub flash_spoilt: bool,
    /// True when QKV fused or separate timing at this row count stayed non-monotonic after re-measurement.
    pub qkv_spoilt: bool,
    /// GateUp summed widths whose timings at this row count stayed non-monotonic after re-measurement.
    pub gate_up_spoilt_widths: Vec<u32>,
}

/// Probe 4 output: attention row size and row-dependent projection fusion rules.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionFusionCalibration {
    /// Smallest row bucket where fused QKV beat separate projections (`None` if separate won everywhere).
    pub qkv_fuse_min_rows: Option<u32>,
    /// Maximum GateUp summed width to fuse, keyed by row bucket (`256`, `512`, `1024`).
    pub gate_up_fuse_max_width_by_rows: BTreeMap<u32, u32>,
    /// Winning flash-coop workgroup row size (`32` or `64`), or `0` when standard flash is preferred.
    pub flash_rows: u32,
    /// Whether cooperative flash attention beat standard flash attention overall.
    pub flash_coop_preferred: bool,
    /// Per-bucket detailed timing breakdown.
    pub buckets: Vec<AttentionFusionBucket>,
}

/// Recommended multi-card parallelism strategy derived from Probe 5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelMode {
    /// Replicate weights across cards and shard batches or requests.
    DataParallel,
    /// Partition layers sequentially across cards (only `cards - 1` handoffs per token).
    PipelineParallel,
    /// Shard matrices inside every layer (requires `2 * L` exchanges per token).
    TensorParallel,
}

impl fmt::Display for ParallelMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DataParallel => f.write_str("data_parallel"),
            Self::PipelineParallel => f.write_str("pipeline_parallel"),
            Self::TensorParallel => f.write_str("tensor_parallel"),
        }
    }
}

/// Quantitative comparison of tensor parallelism communication overhead `2 * L * E`
/// against ideal compute savings `T * (1 - 1 / cards)`.
#[derive(Clone, Debug, PartialEq)]
pub struct TpViability {
    /// Number of layer passes per token (`L`).
    pub layer_passes: u32,
    /// Number of participating GPU cards.
    pub cards: u32,
    /// Single-card token latency `T` in milliseconds.
    pub single_card_token_ms: f64,
    /// Measured per-exchange latency `E` in microseconds.
    pub exchange_median_us: f64,
    /// Total tensor-parallel communication overhead `2 * L * E` in milliseconds.
    pub tp_comm_overhead_ms: f64,
    /// Maximum compute savings `T * (1 - 1 / cards)` in milliseconds.
    pub max_compute_savings_ms: f64,
    /// Break-even exchange latency threshold in microseconds (`T * (1 - 1/cards) / (2 * L)`).
    pub max_viable_exchange_us: f64,
    /// Estimated tensor-parallel token latency `T / cards + 2 * L * E` in milliseconds.
    pub estimated_tp_token_ms: f64,
    /// Estimated tensor-parallel speedup `T / estimated_tp_token_ms`.
    pub estimated_tp_speedup: f64,
    /// Estimated pipeline-parallel handoff overhead `(cards - 1) * E` in milliseconds.
    pub pp_comm_overhead_ms: f64,
    /// True when `2 * L * E < T * (1 - 1 / cards)`.
    pub tp_viable: bool,
    /// Recommended multi-card parallelism strategy.
    pub recommended: ParallelMode,
}

/// Probe 5 output: end-to-end inter-card sequential exchange latency and bandwidth.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiCardExchange {
    /// Adapter summary (with PCI bus ID when available) for rank A (producer).
    pub card_a: String,
    /// Adapter summary (with PCI bus ID when available) for rank B (consumer).
    pub card_b: String,
    /// True when two distinct GPU adapters were opened; false on single-GPU two-context fallback.
    pub distinct_devices: bool,
    /// Measured end-to-end inter-card iterations per payload size.
    pub iterations: usize,
    /// Warm-up iterations discarded before timing.
    pub warmup_iterations: usize,
    /// Median 12 KB (`3,072` `f32`) sequential end-to-end inter-card latency in microseconds.
    pub exchange_12kb_median_us: f64,
    /// Minimum 12 KB end-to-end inter-card latency in microseconds.
    pub exchange_12kb_min_us: f64,
    /// 95th percentile 12 KB end-to-end inter-card latency in microseconds.
    pub exchange_12kb_p95_us: f64,
    /// Maximum 12 KB end-to-end inter-card latency in microseconds.
    pub exchange_12kb_max_us: f64,
    /// Median 1 MB (`262,144` `f32`) sequential end-to-end inter-card latency in microseconds.
    pub exchange_1mb_median_us: f64,
    /// Minimum 1 MB end-to-end inter-card latency in microseconds.
    pub exchange_1mb_min_us: f64,
    /// 95th percentile 1 MB end-to-end inter-card latency in microseconds.
    pub exchange_1mb_p95_us: f64,
    /// Maximum 1 MB end-to-end inter-card latency in microseconds.
    pub exchange_1mb_max_us: f64,
    /// Sustained 1 MB end-to-end inter-card bandwidth in GB/s (computed from median latency;
    /// counts both directions in bidirectional mode).
    pub exchange_1mb_gbps: f64,
    /// Whether the final verified output matched the exact host reference for both payloads
    /// (both Card A and Card B in bidirectional mode).
    pub verified: bool,
    /// True when measured in simultaneous bidirectional `A <-> B` mode.
    pub bidirectional: bool,
    /// True when both adapters expose `wgpu::Features::MAPPABLE_PRIMARY_BUFFERS`.
    pub mappable_primary_buffers: bool,
    /// Median non-blocking `PollType::Poll` spin-wait duration in microseconds during
    /// bidirectional readback mapping (`None` in unidirectional mode).
    pub spin_poll_us: Option<f64>,
}

impl MultiCardExchange {
    /// Evaluates whether Tensor Parallelism beats Data or Pipeline Parallelism
    /// for a model with `layer_passes` layers (`L`) running at
    /// `single_card_token_ms` (`T`) across `cards` GPUs using the measured
    /// 12 KB median exchange latency (`E`).
    #[must_use]
    pub fn evaluate_tp_viability(
        &self,
        layer_passes: u32,
        single_card_token_ms: f64,
        cards: u32,
    ) -> TpViability {
        let mut result = evaluate_tp_viability_from_us(
            layer_passes,
            single_card_token_ms,
            cards,
            self.exchange_12kb_median_us,
        );
        if !self.distinct_devices || !self.verified {
            result.tp_viable = false;
            result.recommended = ParallelMode::DataParallel;
        }
        result
    }
}

/// Evaluates `2 * L * E` against `T * (1 - 1 / cards)` for an explicit
/// per-exchange latency `exchange_median_us` (in microseconds).
#[must_use]
pub fn evaluate_tp_viability_from_us(
    layer_passes: u32,
    single_card_token_ms: f64,
    cards: u32,
    exchange_median_us: f64,
) -> TpViability {
    let valid = cards >= 2
        && layer_passes > 0
        && single_card_token_ms.is_finite()
        && single_card_token_ms > 0.0
        && exchange_median_us.is_finite()
        && exchange_median_us > 0.0;

    let exchange_ms = if valid {
        exchange_median_us / 1000.0
    } else {
        0.0
    };
    let tp_comm_overhead_ms = 2.0 * f64::from(layer_passes) * exchange_ms;
    let pp_comm_overhead_ms = f64::from(cards.saturating_sub(1)) * exchange_ms;

    if !valid || !tp_comm_overhead_ms.is_finite() || !pp_comm_overhead_ms.is_finite() {
        return TpViability {
            layer_passes,
            cards,
            single_card_token_ms,
            exchange_median_us,
            tp_comm_overhead_ms: if tp_comm_overhead_ms.is_finite() {
                tp_comm_overhead_ms
            } else {
                0.0
            },
            max_compute_savings_ms: 0.0,
            max_viable_exchange_us: 0.0,
            estimated_tp_token_ms: if single_card_token_ms.is_finite() {
                single_card_token_ms.max(0.0)
            } else {
                0.0
            },
            estimated_tp_speedup: 1.0,
            pp_comm_overhead_ms: if pp_comm_overhead_ms.is_finite() {
                pp_comm_overhead_ms
            } else {
                0.0
            },
            tp_viable: false,
            recommended: ParallelMode::DataParallel,
        };
    }

    let cards_f = f64::from(cards);
    let max_compute_savings_ms = single_card_token_ms * (1.0 - 1.0 / cards_f);
    let max_viable_exchange_us =
        (max_compute_savings_ms / (2.0 * f64::from(layer_passes))) * 1000.0;
    let estimated_tp_token_ms = (single_card_token_ms / cards_f) + tp_comm_overhead_ms;
    let estimated_tp_speedup = if estimated_tp_token_ms > 0.0 {
        single_card_token_ms / estimated_tp_token_ms
    } else {
        0.0
    };
    let tp_viable = tp_comm_overhead_ms < max_compute_savings_ms;

    let recommended = if tp_viable {
        ParallelMode::TensorParallel
    } else if layer_passes >= 64 && pp_comm_overhead_ms < 0.10 * single_card_token_ms {
        ParallelMode::PipelineParallel
    } else {
        ParallelMode::DataParallel
    };

    TpViability {
        layer_passes,
        cards,
        single_card_token_ms,
        exchange_median_us,
        tp_comm_overhead_ms,
        max_compute_savings_ms,
        max_viable_exchange_us,
        estimated_tp_token_ms,
        estimated_tp_speedup,
        pp_comm_overhead_ms,
        tp_viable,
        recommended,
    }
}

/// Complete versioned hardware calibration snapshot cached on disk.
#[derive(Clone, Debug, PartialEq)]
pub struct HardwareCalibration {
    /// Serialization schema version ([`CALIBRATION_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Ferrotensor crate version that produced this calibration.
    pub ferrotensor_version: String,
    /// Adapter name reported by the driver.
    pub adapter_name: String,
    /// PCI vendor ID.
    pub vendor_id: u32,
    /// PCI device ID.
    pub device_id: u32,
    /// Driver description reported by the backend.
    pub driver: String,
    /// Backend name (`Vulkan`, `Metal`, `Dx12`, ...).
    pub backend: String,
    /// Probe 1: memory bandwidth and reduction roofline.
    pub memory_roofline: MemoryRoofline,
    /// Probe 2: verified matrix-core tile winners by row bucket.
    pub matrix_cores: MatrixCoresCalibration,
    /// Probe 3: single-token and small-batch decode matvec winners.
    pub decode_skinny: DecodeSkinnyCalibration,
    /// Probe 4: flash attention row size and projection fusion rules.
    pub attention_fusion: AttentionFusionCalibration,
    /// Probe 5: two-card exchange latency and bandwidth, when run.
    pub multi_card_exchange: Option<MultiCardExchange>,
    /// Total wall seconds spent executing the probes.
    pub calibration_seconds: f64,
}

impl HardwareCalibration {
    /// Returns the cache identity key recorded in this calibration.
    #[must_use]
    pub fn cache_key(&self) -> CalibrationKey {
        CalibrationKey {
            adapter_name: self.adapter_name.clone(),
            vendor_id: self.vendor_id,
            device_id: self.device_id,
            driver: self.driver.clone(),
            backend: self.backend.clone(),
        }
    }

    /// True when this calibration matches `key`, [`CALIBRATION_SCHEMA_VERSION`],
    /// and the current crate version.
    #[must_use]
    pub fn matches_key(&self, key: &CalibrationKey) -> bool {
        self.schema_version == CALIBRATION_SCHEMA_VERSION
            && self.ferrotensor_version == env!("CARGO_PKG_VERSION")
            && self.cache_key() == *key
    }

    /// Returns whether calibrated rules recommend fusing QKV at `rows`, or
    /// `None` when the matching bucket is spoilt or no rule applies.
    /// Checks exact measured buckets first, and reuses the `256`-row bucket
    /// for smaller row counts so default fusion is preserved below 256 rows.
    #[must_use]
    pub fn recommends_fuse_qkv(&self, rows: u32) -> Option<bool> {
        let bucket = nearest_fusion_bucket(rows);
        if let Some(b) = self
            .attention_fusion
            .buckets
            .iter()
            .find(|b| b.rows == bucket)
        {
            return (!b.qkv_spoilt).then_some(b.qkv_fused_wins);
        }
        self.attention_fusion
            .qkv_fuse_min_rows
            .map(|min_rows| rows >= min_rows)
    }

    /// Returns whether calibrated rules recommend fusing GateUp of summed width
    /// `width` at `rows`, preferring exact non-spoilt measured widths in the
    /// matching bucket and returning `None` when the width or bucket is spoilt
    /// and omitted from `gate_up_fuse_max_width_by_rows`.
    #[must_use]
    pub fn recommends_fuse_gate_up(&self, rows: u32, width: u32) -> Option<bool> {
        let bucket = nearest_fusion_bucket(rows);
        if let Some(b) = self
            .attention_fusion
            .buckets
            .iter()
            .find(|b| b.rows == bucket)
        {
            if b.gate_up_spoilt_widths.contains(&width) {
                return None;
            }
            for (w, fused, separate) in [
                Some(b.gate_up_narrow),
                Some(b.gate_up_wide),
                b.gate_up_xwide,
            ]
            .into_iter()
            .flatten()
            {
                if w == width {
                    return Some(fusion_beats_separate(fused, separate));
                }
            }
        }
        self.attention_fusion
            .gate_up_fuse_max_width_by_rows
            .get(&bucket)
            .copied()
            .map(|max_width| max_width > 0 && width <= max_width)
    }
}

/// Maps `rows` to the closest bucket in [`FUSION_ROW_BUCKETS`].
fn nearest_fusion_bucket(rows: u32) -> u32 {
    if rows <= 384 {
        256
    } else if rows <= 768 {
        512
    } else {
        1024
    }
}

/// Options controlling [`calibrate_hardware`].
#[derive(Clone, Debug)]
pub struct CalibrateOptions {
    /// Ignore any cached calibration and re-run all probes.
    pub retune: bool,
    /// Explicit cache file path overriding [`CALIBRATE_CACHE_ENV`] and defaults.
    pub cache_path: Option<PathBuf>,
    /// Measured exchange iterations for Probe 5 (default [`DEFAULT_EXCHANGE_ITERS`]).
    pub exchange_iters: usize,
    /// Run Probe 5 in simultaneous bidirectional `A <-> B` mode without
    /// trailing per-round `try_synchronize()` calls.
    pub bidirectional_exchange: bool,
}

impl Default for CalibrateOptions {
    fn default() -> Self {
        Self {
            retune: false,
            cache_path: None,
            exchange_iters: DEFAULT_EXCHANGE_ITERS,
            bidirectional_exchange: false,
        }
    }
}

/// Result of [`calibrate_hardware`], including cache hit provenance.
#[derive(Clone, Debug)]
pub struct CalibrationOutcome {
    /// The active calibration (loaded from cache or newly measured).
    pub calibration: HardwareCalibration,
    /// True when the result was served directly from disk without running probes.
    pub from_cache: bool,
    /// Cache path read or written, when a cache location was resolved.
    pub cache_path: Option<PathBuf>,
}

/// Resolves the default calibration cache path from environment variables
/// read via `std::env::var_os`.
///
/// Order of precedence:
/// 1. `FERROTENSOR_CALIBRATE_CACHE` (if set and non-empty).
/// 2. Sibling `calibrate.txt` beside `FERROTENSOR_AUTOTUNE_CACHE` (if set).
/// 3. Platform user cache directory (`LOCALAPPDATA`, `HOME/Library/Caches`,
///    or `XDG_CACHE_HOME` / `HOME/.cache`) + `ferrotensor/calibrate.txt`.
#[must_use]
pub fn default_calibration_cache_path() -> Option<PathBuf> {
    resolve_cache_path(
        &|name| std::env::var_os(name),
        cfg!(windows),
        cfg!(target_os = "macos"),
    )
}

/// Pure, testable path resolution matching [`default_calibration_cache_path`].
#[must_use]
pub fn resolve_cache_path(
    get: &dyn Fn(&str) -> Option<OsString>,
    is_windows: bool,
    is_macos: bool,
) -> Option<PathBuf> {
    let non_empty = |name: &str| {
        get(name).filter(|v| !v.is_empty() && v.to_str().is_none_or(|s| !s.trim().is_empty()))
    };
    if let Some(path) = non_empty(CALIBRATE_CACHE_ENV) {
        return Some(PathBuf::from(path));
    }
    if let Some(autotune_path) = non_empty("FERROTENSOR_AUTOTUNE_CACHE") {
        let p = PathBuf::from(autotune_path);
        let sibling = p.with_file_name(CACHE_FILE_NAME);
        return Some(if sibling == p {
            p.with_file_name("hardware-calibration.txt")
        } else {
            sibling
        });
    }
    let base = if is_windows {
        PathBuf::from(non_empty("LOCALAPPDATA")?)
    } else if is_macos {
        PathBuf::from(non_empty("HOME")?).join("Library/Caches")
    } else {
        match non_empty("XDG_CACHE_HOME") {
            Some(dir) => PathBuf::from(dir),
            None => PathBuf::from(non_empty("HOME")?).join(".cache"),
        }
    };
    Some(base.join("ferrotensor").join(CACHE_FILE_NAME))
}

/// Formats an optional `f64` with exact Ryū round-trip syntax or `"none"`.
fn fmt_opt_f64(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{v:?}"),
        None => "none".to_owned(),
    }
}

/// Formats an optional `u32` or `"none"`.
fn fmt_opt_u32(val: Option<u32>) -> String {
    match val {
        Some(v) => v.to_string(),
        None => "none".to_owned(),
    }
}

/// Formats a list of `u32` widths as comma-separated decimals or `"none"`.
fn fmt_u32_list(vals: &[u32]) -> String {
    if vals.is_empty() {
        "none".to_owned()
    } else {
        vals.iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Renders `cal` into deterministic plain-text tagged `key=value` lines
/// following the same line-oriented structure as `autotune_cache.rs`.
fn render_calibration_cache(cal: &HardwareCalibration) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str(&format!(
        "adapter={};vendor={};device={};driver={};backend={};ferrotensor={};schema={}\n",
        cal.adapter_name,
        cal.vendor_id,
        cal.device_id,
        cal.driver,
        cal.backend,
        sanitize_field(&cal.ferrotensor_version),
        cal.schema_version,
    ));

    let r = &cal.memory_roofline;
    out.push_str(&format!(
        "roofline\tvram_gbps={:?};l2_gbps={:?};reduction_gbps={:?};reduction_gelem_per_s={:?};subgroup_size={};large_buffer_bytes={};l2_buffer_bytes={}\n",
        r.vram_gbps,
        r.l2_gbps,
        r.reduction_gbps,
        r.reduction_gelem_per_s,
        fmt_opt_u32(r.subgroup_size),
        r.large_buffer_bytes,
        r.l2_buffer_bytes,
    ));

    let mc = &cal.matrix_cores;
    out.push_str(&format!(
        "matrix_cores\tcoop_available={};peak_tflops={:?};calibration_seconds={:?}\n",
        mc.coop_available, mc.peak_tflops, cal.calibration_seconds,
    ));
    for b in &mc.buckets {
        out.push_str(&format!(
            "matrix_bucket\tm={};k={};n={};kernel={};split={};time_us={:?};tflops={:?};sol_us={:?};timed={};pruned={};err={:?};verified={};spoilt={}\n",
            b.m_bucket,
            b.k,
            b.n,
            sanitize_field(&b.winning_kernel),
            b.winning_split,
            b.time_us,
            b.achieved_tflops,
            b.sol_lower_bound_us,
            b.candidates_timed,
            b.candidates_pruned,
            b.max_abs_err,
            b.verified,
            b.spoilt,
        ));
    }

    let ds = &cal.decode_skinny;
    out.push_str(&format!(
        "decode_skinny\tpreferred_m1_f16_mode={}\n",
        sanitize_field(&ds.preferred_m1_f16_mode),
    ));
    for b in &ds.buckets {
        out.push_str(&format!(
            "decode_bucket\tm={};k={};n={};win={};win_f16={};gbps={:?};f16_gbps={:?}\n",
            b.m,
            b.k,
            b.n,
            sanitize_field(&b.winning_mode),
            sanitize_field(&b.winning_f16_mode),
            b.effective_gbps,
            b.f16_effective_gbps,
        ));
        for c in &b.candidates {
            out.push_str(&format!(
                "decode_cand\tm={};mode={};dtype={};time_us={:?};gbps={:?};spoilt={}\n",
                b.m,
                sanitize_field(&c.mode),
                sanitize_field(&c.dtype),
                c.time_us,
                c.effective_gbps,
                c.spoilt,
            ));
        }
    }

    let af = &cal.attention_fusion;
    out.push_str(&format!(
        "attention_fusion\tqkv_min={};flash_rows={};flash_coop={}\n",
        fmt_opt_u32(af.qkv_fuse_min_rows),
        af.flash_rows,
        af.flash_coop_preferred,
    ));
    for (&rows, &max_w) in &af.gate_up_fuse_max_width_by_rows {
        out.push_str(&format!("gu_rule\trows={rows};max_w={max_w}\n"));
    }
    for b in &af.buckets {
        let (xw_w, xw_f, xw_s) = match b.gate_up_xwide {
            Some((w, f, s)) => (w.to_string(), format!("{f:?}"), format!("{s:?}")),
            None => ("none".to_owned(), "none".to_owned(), "none".to_owned()),
        };
        out.push_str(&format!(
            "fusion_bucket\trows={};std_us={:?};c32_us={};c64_us={};win_rows={};qkv_f_us={:?};qkv_s_us={:?};qkv_wins={};gun_w={};gun_f={:?};gun_s={:?};guw_w={};guw_f={:?};guw_s={:?};guw2_w={};guw2_f={};guw2_s={};gu_max_w={};flash_spoilt={};qkv_spoilt={};gu_spoilt={}\n",
            b.rows,
            b.flash_standard_us,
            fmt_opt_f64(b.flash_coop_32_us),
            fmt_opt_f64(b.flash_coop_64_us),
            b.winning_flash_rows,
            b.qkv_fused_us,
            b.qkv_separate_us,
            b.qkv_fused_wins,
            b.gate_up_narrow.0,
            b.gate_up_narrow.1,
            b.gate_up_narrow.2,
            b.gate_up_wide.0,
            b.gate_up_wide.1,
            b.gate_up_wide.2,
            xw_w,
            xw_f,
            xw_s,
            b.gate_up_max_fuse_width,
            b.flash_spoilt,
            b.qkv_spoilt,
            fmt_u32_list(&b.gate_up_spoilt_widths),
        ));
    }

    if let Some(ex) = &cal.multi_card_exchange {
        out.push_str(&format!(
            "multi_card\tcard_a={};card_b={};distinct_devices={};iters={};warmup={};m12k_med={:?};m12k_min={:?};m12k_p95={:?};m12k_max={:?};m1m_med={:?};m1m_min={:?};m1m_p95={:?};m1m_max={:?};m1m_gbps={:?};verified={};bidirectional={};mappable_primary={};spin_poll_us={}\n",
            ex.card_a,
            ex.card_b,
            ex.distinct_devices,
            ex.iterations,
            ex.warmup_iterations,
            ex.exchange_12kb_median_us,
            ex.exchange_12kb_min_us,
            ex.exchange_12kb_p95_us,
            ex.exchange_12kb_max_us,
            ex.exchange_1mb_median_us,
            ex.exchange_1mb_min_us,
            ex.exchange_1mb_p95_us,
            ex.exchange_1mb_max_us,
            ex.exchange_1mb_gbps,
            ex.verified,
            ex.bidirectional,
            ex.mappable_primary_buffers,
            fmt_opt_f64(ex.spin_poll_us),
        ));
    }

    out.push_str("end\n");
    out
}

/// Parses `;`-separated `key=value` fields from one cache line.
fn parse_kv_fields<'a>(
    fields_str: &'a str,
    path: &Path,
    line: usize,
) -> Result<BTreeMap<&'a str, &'a str>, CalibrationError> {
    let mut map = BTreeMap::new();
    for part in fields_str.split(';') {
        let (k, v) = part
            .split_once('=')
            .ok_or_else(|| CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "missing '=' in key=value field",
            })?;
        if k.is_empty() || map.insert(k, v).is_some() {
            return Err(CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "empty or duplicate field key",
            });
        }
    }
    Ok(map)
}

fn req_str<'a>(
    fields: &BTreeMap<&'a str, &'a str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<&'a str, CalibrationError> {
    fields
        .get(key)
        .copied()
        .ok_or_else(|| CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line,
            reason: "missing required field",
        })
}

fn req_u32(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<u32, CalibrationError> {
    req_str(fields, key, path, line)?
        .parse::<u32>()
        .map_err(|_| CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line,
            reason: "invalid u32 value",
        })
}

fn req_u64(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<u64, CalibrationError> {
    req_str(fields, key, path, line)?
        .parse::<u64>()
        .map_err(|_| CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line,
            reason: "invalid u64 value",
        })
}

fn req_usize(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<usize, CalibrationError> {
    req_str(fields, key, path, line)?
        .parse::<usize>()
        .map_err(|_| CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line,
            reason: "invalid usize value",
        })
}

fn req_bool(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<bool, CalibrationError> {
    req_str(fields, key, path, line)?
        .parse::<bool>()
        .map_err(|_| CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line,
            reason: "invalid bool value",
        })
}

fn req_f64(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<f64, CalibrationError> {
    let val = req_str(fields, key, path, line)?
        .parse::<f64>()
        .map_err(|_| CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line,
            reason: "invalid f64 value",
        })?;
    if !val.is_finite()
        || val < 0.0
        || (val == 0.0 && !matches!(key, "err" | "calibration_seconds" | "sol_us"))
    {
        return Err(CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line,
            reason: "invalid measurement range",
        });
    }
    Ok(val)
}

fn req_opt_u32(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<Option<u32>, CalibrationError> {
    let raw = req_str(fields, key, path, line)?;
    if raw == "none" {
        Ok(None)
    } else {
        raw.parse::<u32>()
            .map(Some)
            .map_err(|_| CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "invalid optional u32 value",
            })
    }
}

fn req_opt_f64(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<Option<f64>, CalibrationError> {
    let raw = req_str(fields, key, path, line)?;
    if raw == "none" {
        Ok(None)
    } else {
        let val = raw
            .parse::<f64>()
            .map_err(|_| CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "invalid optional f64 value",
            })?;
        let invalid = if key == "spin_poll_us" {
            !val.is_finite() || val < 0.0
        } else {
            !val.is_finite() || val <= 0.0
        };
        if invalid {
            return Err(CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "invalid measurement range",
            });
        }
        Ok(Some(val))
    }
}

fn req_u32_list(
    fields: &BTreeMap<&str, &str>,
    key: &str,
    path: &Path,
    line: usize,
) -> Result<Vec<u32>, CalibrationError> {
    let raw = req_str(fields, key, path, line)?;
    if raw == "none" {
        return Ok(Vec::new());
    }
    let mut vals = Vec::new();
    let mut prev: Option<u32> = None;
    for part in raw.split(',') {
        let v = part
            .parse::<u32>()
            .map_err(|_| CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "invalid u32 list entry",
            })?;
        if prev.is_some_and(|p| v <= p) {
            return Err(CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "unsorted or duplicate spoilt width",
            });
        }
        prev = Some(v);
        vals.push(v);
    }
    Ok(vals)
}

/// Parses a plain-text tagged calibration cache file into [`HardwareCalibration`].
fn parse_calibration_cache(
    path: &Path,
    text: &str,
) -> Result<HardwareCalibration, CalibrationError> {
    let body = text
        .strip_suffix("end\n")
        .ok_or_else(|| CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line: text.lines().count().max(1),
            reason: "missing calibration completion marker",
        })?;
    let mut lines = body.lines().enumerate();
    let Some((_, header_line)) = lines.next() else {
        return Err(CalibrationError::CorruptCache {
            path: path.to_path_buf(),
            line: 1,
            reason: "empty calibration cache file",
        });
    };
    let hdr = parse_kv_fields(header_line, path, 1)?;
    let adapter_name = req_str(&hdr, "adapter", path, 1)?.to_owned();
    let vendor_id = req_u32(&hdr, "vendor", path, 1)?;
    let device_id = req_u32(&hdr, "device", path, 1)?;
    let driver = req_str(&hdr, "driver", path, 1)?.to_owned();
    let backend = req_str(&hdr, "backend", path, 1)?.to_owned();
    let ferrotensor_version = req_str(&hdr, "ferrotensor", path, 1)?.to_owned();
    let schema_version = req_u32(&hdr, "schema", path, 1)?;

    let mut singleton_tags = std::collections::BTreeSet::new();
    let mut memory_roofline: Option<MemoryRoofline> = None;
    let mut coop_available: Option<bool> = None;
    let mut peak_tflops: Option<f64> = None;
    let mut calibration_seconds: Option<f64> = None;
    let mut matrix_buckets: Vec<MatmulBucketResult> = Vec::new();
    let mut preferred_m1_f16_mode: Option<String> = None;
    let mut decode_buckets: Vec<DecodeBucketResult> = Vec::new();
    let mut qkv_fuse_min_rows: Option<Option<u32>> = None;
    let mut flash_rows: Option<u32> = None;
    let mut flash_coop_preferred: Option<bool> = None;
    let mut gate_up_rules: BTreeMap<u32, u32> = BTreeMap::new();
    let mut fusion_buckets: Vec<AttentionFusionBucket> = Vec::new();
    let mut multi_card_exchange: Option<MultiCardExchange> = None;

    for (idx, raw_line) in lines {
        let line_no = idx + 1;
        if raw_line.trim().is_empty() {
            continue;
        }
        let (tag, body) =
            raw_line
                .split_once('\t')
                .ok_or_else(|| CalibrationError::CorruptCache {
                    path: path.to_path_buf(),
                    line: line_no,
                    reason: "missing tab separator after record tag",
                })?;
        if matches!(
            tag,
            "roofline" | "matrix_cores" | "decode_skinny" | "attention_fusion" | "multi_card"
        ) && !singleton_tags.insert(tag)
        {
            return Err(CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line: line_no,
                reason: "duplicate singleton record",
            });
        }
        let f = parse_kv_fields(body, path, line_no)?;
        match tag {
            "roofline" => {
                memory_roofline = Some(MemoryRoofline {
                    vram_gbps: req_f64(&f, "vram_gbps", path, line_no)?,
                    l2_gbps: req_f64(&f, "l2_gbps", path, line_no)?,
                    reduction_gbps: req_f64(&f, "reduction_gbps", path, line_no)?,
                    reduction_gelem_per_s: req_f64(&f, "reduction_gelem_per_s", path, line_no)?,
                    subgroup_size: req_opt_u32(&f, "subgroup_size", path, line_no)?,
                    large_buffer_bytes: req_u64(&f, "large_buffer_bytes", path, line_no)?,
                    l2_buffer_bytes: req_u64(&f, "l2_buffer_bytes", path, line_no)?,
                });
            }
            "matrix_cores" => {
                coop_available = Some(req_bool(&f, "coop_available", path, line_no)?);
                peak_tflops = Some(req_f64(&f, "peak_tflops", path, line_no)?);
                calibration_seconds = Some(req_f64(&f, "calibration_seconds", path, line_no)?);
            }
            "matrix_bucket" => {
                matrix_buckets.push(MatmulBucketResult {
                    m_bucket: req_u32(&f, "m", path, line_no)?,
                    k: req_u32(&f, "k", path, line_no)?,
                    n: req_u32(&f, "n", path, line_no)?,
                    winning_kernel: req_str(&f, "kernel", path, line_no)?.to_owned(),
                    winning_split: req_u32(&f, "split", path, line_no)?,
                    time_us: req_f64(&f, "time_us", path, line_no)?,
                    achieved_tflops: req_f64(&f, "tflops", path, line_no)?,
                    sol_lower_bound_us: req_f64(&f, "sol_us", path, line_no)?,
                    candidates_timed: req_usize(&f, "timed", path, line_no)?,
                    candidates_pruned: req_usize(&f, "pruned", path, line_no)?,
                    max_abs_err: req_f64(&f, "err", path, line_no)?,
                    verified: req_bool(&f, "verified", path, line_no)?,
                    spoilt: req_bool(&f, "spoilt", path, line_no)?,
                });
            }
            "decode_skinny" => {
                preferred_m1_f16_mode =
                    Some(req_str(&f, "preferred_m1_f16_mode", path, line_no)?.to_owned());
            }
            "decode_bucket" => {
                decode_buckets.push(DecodeBucketResult {
                    m: req_u32(&f, "m", path, line_no)?,
                    k: req_u32(&f, "k", path, line_no)?,
                    n: req_u32(&f, "n", path, line_no)?,
                    winning_mode: req_str(&f, "win", path, line_no)?.to_owned(),
                    winning_f16_mode: req_str(&f, "win_f16", path, line_no)?.to_owned(),
                    effective_gbps: req_f64(&f, "gbps", path, line_no)?,
                    f16_effective_gbps: req_f64(&f, "f16_gbps", path, line_no)?,
                    candidates: Vec::new(),
                });
            }
            "decode_cand" => {
                let m = req_u32(&f, "m", path, line_no)?;
                let target = decode_buckets
                    .iter_mut()
                    .rev()
                    .find(|b| b.m == m)
                    .ok_or_else(|| CalibrationError::CorruptCache {
                        path: path.to_path_buf(),
                        line: line_no,
                        reason: "decode_cand precedes matching decode_bucket",
                    })?;
                target.candidates.push(DecodeKernelTiming {
                    mode: req_str(&f, "mode", path, line_no)?.to_owned(),
                    dtype: req_str(&f, "dtype", path, line_no)?.to_owned(),
                    time_us: req_f64(&f, "time_us", path, line_no)?,
                    effective_gbps: req_f64(&f, "gbps", path, line_no)?,
                    spoilt: req_bool(&f, "spoilt", path, line_no)?,
                });
            }
            "attention_fusion" => {
                qkv_fuse_min_rows = Some(req_opt_u32(&f, "qkv_min", path, line_no)?);
                flash_rows = Some(req_u32(&f, "flash_rows", path, line_no)?);
                flash_coop_preferred = Some(req_bool(&f, "flash_coop", path, line_no)?);
            }
            "gu_rule" => {
                let rows = req_u32(&f, "rows", path, line_no)?;
                let max_w = req_u32(&f, "max_w", path, line_no)?;
                if gate_up_rules.insert(rows, max_w).is_some() {
                    return Err(CalibrationError::CorruptCache {
                        path: path.to_path_buf(),
                        line: line_no,
                        reason: "duplicate GateUp rule",
                    });
                }
            }
            "fusion_bucket" => {
                let xw_w = req_opt_u32(&f, "guw2_w", path, line_no)?;
                let xw_f = req_opt_f64(&f, "guw2_f", path, line_no)?;
                let xw_s = req_opt_f64(&f, "guw2_s", path, line_no)?;
                let gate_up_xwide = match (xw_w, xw_f, xw_s) {
                    (Some(w), Some(fu), Some(su)) => Some((w, fu, su)),
                    (None, None, None) => None,
                    _ => {
                        return Err(CalibrationError::CorruptCache {
                            path: path.to_path_buf(),
                            line: line_no,
                            reason: "inconsistent gate_up_xwide optional fields",
                        });
                    }
                };
                let rows = req_u32(&f, "rows", path, line_no)?;
                let gate_up_max_fuse_width = req_u32(&f, "gu_max_w", path, line_no)?;
                let flash_spoilt = req_bool(&f, "flash_spoilt", path, line_no)?;
                let qkv_spoilt = req_bool(&f, "qkv_spoilt", path, line_no)?;
                let gate_up_spoilt_widths = req_u32_list(&f, "gu_spoilt", path, line_no)?;
                let gun_w = req_u32(&f, "gun_w", path, line_no)?;
                let guw_w = req_u32(&f, "guw_w", path, line_no)?;
                if gate_up_spoilt_widths
                    .iter()
                    .any(|&w| w != gun_w && w != guw_w && Some(w) != xw_w)
                {
                    return Err(CalibrationError::CorruptCache {
                        path: path.to_path_buf(),
                        line: line_no,
                        reason: "spoilt width does not match measured widths",
                    });
                }
                fusion_buckets.push(AttentionFusionBucket {
                    rows,
                    flash_standard_us: req_f64(&f, "std_us", path, line_no)?,
                    flash_coop_32_us: req_opt_f64(&f, "c32_us", path, line_no)?,
                    flash_coop_64_us: req_opt_f64(&f, "c64_us", path, line_no)?,
                    winning_flash_rows: req_u32(&f, "win_rows", path, line_no)?,
                    qkv_fused_us: req_f64(&f, "qkv_f_us", path, line_no)?,
                    qkv_separate_us: req_f64(&f, "qkv_s_us", path, line_no)?,
                    qkv_fused_wins: req_bool(&f, "qkv_wins", path, line_no)?,
                    gate_up_narrow: (
                        gun_w,
                        req_f64(&f, "gun_f", path, line_no)?,
                        req_f64(&f, "gun_s", path, line_no)?,
                    ),
                    gate_up_wide: (
                        guw_w,
                        req_f64(&f, "guw_f", path, line_no)?,
                        req_f64(&f, "guw_s", path, line_no)?,
                    ),
                    gate_up_xwide,
                    gate_up_max_fuse_width,
                    flash_spoilt,
                    qkv_spoilt,
                    gate_up_spoilt_widths,
                });
            }
            "multi_card" => {
                multi_card_exchange = Some(MultiCardExchange {
                    card_a: req_str(&f, "card_a", path, line_no)?.to_owned(),
                    card_b: req_str(&f, "card_b", path, line_no)?.to_owned(),
                    distinct_devices: req_bool(&f, "distinct_devices", path, line_no)?,
                    iterations: req_usize(&f, "iters", path, line_no)?,
                    warmup_iterations: req_usize(&f, "warmup", path, line_no)?,
                    exchange_12kb_median_us: req_f64(&f, "m12k_med", path, line_no)?,
                    exchange_12kb_min_us: req_f64(&f, "m12k_min", path, line_no)?,
                    exchange_12kb_p95_us: req_f64(&f, "m12k_p95", path, line_no)?,
                    exchange_12kb_max_us: req_f64(&f, "m12k_max", path, line_no)?,
                    exchange_1mb_median_us: req_f64(&f, "m1m_med", path, line_no)?,
                    exchange_1mb_min_us: req_f64(&f, "m1m_min", path, line_no)?,
                    exchange_1mb_p95_us: req_f64(&f, "m1m_p95", path, line_no)?,
                    exchange_1mb_max_us: req_f64(&f, "m1m_max", path, line_no)?,
                    exchange_1mb_gbps: req_f64(&f, "m1m_gbps", path, line_no)?,
                    verified: req_bool(&f, "verified", path, line_no)?,
                    bidirectional: req_bool(&f, "bidirectional", path, line_no)?,
                    mappable_primary_buffers: req_bool(&f, "mappable_primary", path, line_no)?,
                    spin_poll_us: req_opt_f64(&f, "spin_poll_us", path, line_no)?,
                });
            }
            _ => {
                return Err(CalibrationError::CorruptCache {
                    path: path.to_path_buf(),
                    line: line_no,
                    reason: "unknown record tag",
                });
            }
        }
    }

    let missing = |reason| CalibrationError::CorruptCache {
        path: path.to_path_buf(),
        line: 1,
        reason,
    };

    if !matrix_buckets
        .iter()
        .map(|b| b.m_bucket)
        .eq(MATRIX_CORE_ROW_BUCKETS)
    {
        return Err(missing("missing, duplicate, or unordered matrix buckets"));
    }
    if !decode_buckets.iter().map(|b| b.m).eq([1, 4, 16]) {
        return Err(missing("missing, duplicate, or unordered decode buckets"));
    }
    if !fusion_buckets.iter().map(|b| b.rows).eq(FUSION_ROW_BUCKETS) {
        return Err(missing("missing, duplicate, or unordered fusion buckets"));
    }
    if gate_up_rules
        .keys()
        .any(|r| !FUSION_ROW_BUCKETS.contains(r))
    {
        return Err(missing("unknown GateUp rule row bucket"));
    }
    for b in &fusion_buckets {
        match gate_up_rules.get(&b.rows) {
            Some(&rule_w) => {
                if !b.gate_up_spoilt_widths.is_empty() || rule_w != b.gate_up_max_fuse_width {
                    return Err(missing("GateUp rule disagrees with fusion bucket"));
                }
            }
            None => {
                if b.gate_up_spoilt_widths.is_empty() {
                    return Err(missing("missing GateUp rule for clean fusion bucket"));
                }
            }
        }
    }
    if let Some(Some(min_rows)) = qkv_fuse_min_rows {
        if !fusion_buckets
            .iter()
            .any(|b| b.rows == min_rows && !b.qkv_spoilt && b.qkv_fused_wins)
        {
            return Err(missing(
                "qkv_fuse_min_rows references invalid or spoilt bucket",
            ));
        }
    }
    if matrix_buckets.iter().any(|b| {
        !b.verified
            || b.k == 0
            || b.n == 0
            || b.winning_split == 0
            || b.candidates_timed == 0
            || b.winning_kernel.is_empty()
    }) {
        return Err(missing("invalid or unverified matrix winner"));
    }
    if decode_buckets.iter().any(|b| {
        b.k == 0
            || b.n == 0
            || !b
                .candidates
                .iter()
                .any(|c| c.mode == b.winning_mode && c.effective_gbps == b.effective_gbps)
            || !b.candidates.iter().any(|c| {
                c.dtype == "f16"
                    && c.mode == b.winning_f16_mode
                    && c.effective_gbps == b.f16_effective_gbps
            })
    }) {
        return Err(missing("invalid decode winner"));
    }
    if !matches!(flash_rows, Some(0 | 32 | 64)) {
        return Err(missing("invalid flash row count"));
    }
    if let Some(ex) = &multi_card_exchange {
        if !ex.verified
            || ex.iterations == 0
            || ex.exchange_12kb_min_us > ex.exchange_12kb_median_us
            || ex.exchange_12kb_median_us > ex.exchange_12kb_p95_us
            || ex.exchange_12kb_p95_us > ex.exchange_12kb_max_us
            || ex.exchange_1mb_min_us > ex.exchange_1mb_median_us
            || ex.exchange_1mb_median_us > ex.exchange_1mb_p95_us
            || ex.exchange_1mb_p95_us > ex.exchange_1mb_max_us
        {
            return Err(missing("invalid exchange measurements"));
        }
    }

    Ok(HardwareCalibration {
        schema_version,
        ferrotensor_version,
        adapter_name,
        vendor_id,
        device_id,
        driver,
        backend,
        memory_roofline: memory_roofline.ok_or_else(|| missing("missing roofline section"))?,
        matrix_cores: MatrixCoresCalibration {
            coop_available: coop_available
                .ok_or_else(|| missing("missing matrix_cores section"))?,
            peak_tflops: peak_tflops.ok_or_else(|| missing("missing matrix_cores section"))?,
            buckets: matrix_buckets,
        },
        decode_skinny: DecodeSkinnyCalibration {
            preferred_m1_f16_mode: preferred_m1_f16_mode
                .ok_or_else(|| missing("missing decode_skinny section"))?,
            buckets: decode_buckets,
        },
        attention_fusion: AttentionFusionCalibration {
            qkv_fuse_min_rows: qkv_fuse_min_rows
                .ok_or_else(|| missing("missing attention_fusion section"))?,
            gate_up_fuse_max_width_by_rows: gate_up_rules,
            flash_rows: flash_rows.ok_or_else(|| missing("missing attention_fusion section"))?,
            flash_coop_preferred: flash_coop_preferred
                .ok_or_else(|| missing("missing attention_fusion section"))?,
            buckets: fusion_buckets,
        },
        multi_card_exchange,
        calibration_seconds: calibration_seconds
            .ok_or_else(|| missing("missing matrix_cores section"))?,
    })
}

/// Loads a cached [`HardwareCalibration`] from `path` when it exists, parses,
/// and matches `expected_key`, [`CALIBRATION_SCHEMA_VERSION`], and the current
/// Ferrotensor crate version.
#[must_use]
pub fn load_calibration_cache(
    path: &Path,
    expected_key: &CalibrationKey,
) -> Option<HardwareCalibration> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            log::warn!("calibration cache {} cannot be read: {e}", path.display());
            return None;
        }
    };
    let parsed = match parse_calibration_cache(path, &text) {
        Ok(cal) => cal,
        Err(e) => {
            log::warn!("ignoring unreadable calibration cache: {e}");
            return None;
        }
    };
    if !parsed.matches_key(expected_key) {
        log::info!(
            "calibration cache {} is for another adapter, device, driver, backend, version, or schema; ignoring",
            path.display()
        );
        return None;
    }
    Some(parsed)
}

/// Loads the matching on-disk [`HardwareCalibration`] from the default cache
/// location for `ctx`, if present and valid. Always returns `None` when
/// `FERROTENSOR_CALIBRATE=0|off`.
#[must_use]
pub fn load_default_calibration_cache(ctx: &WgpuContext) -> Option<HardwareCalibration> {
    if CalibrateMode::current() == CalibrateMode::Off {
        return None;
    }
    let path = default_calibration_cache_path()?;
    let key = CalibrationKey::from_context(ctx);
    load_calibration_cache(&path, &key)
}

/// Persists `calibration` to `path` atomically via an exclusively created
/// temporary file, `sync_all`, and rename in the same directory.
///
/// # Errors
/// Returns [`CalibrationError::InvalidInput`] / [`CalibrationError::CorruptCache`]
/// if `calibration` fails round-trip validation, or [`CalibrationError::Io`] on I/O failure.
pub fn save_calibration_cache(
    path: &Path,
    calibration: &HardwareCalibration,
) -> Result<(), CalibrationError> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let text = render_calibration_cache(calibration);
    let checked = parse_calibration_cache(path, &text)?;
    if checked != *calibration {
        return Err(CalibrationError::InvalidInput(
            "calibration does not round-trip through cache serialization".into(),
        ));
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|source| CalibrationError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
    }
    let (temp, mut file) = loop {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_file_name(format!(
            ".ferrotensor-calibration.{}.{seq}.tmp",
            std::process::id(),
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
        {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(source) => {
                return Err(CalibrationError::Io { path: temp, source });
            }
        }
    };
    let write_res = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    if let Err(source) = write_res.and_then(|()| std::fs::rename(&temp, path)) {
        match std::fs::remove_file(&temp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => log::warn!("cannot remove temporary file {}: {e}", temp.display()),
        }
        return Err(CalibrationError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

/// Runs hardware calibration (or serves a valid cached calibration) for `rank_a`,
/// plus Probe 5 when `rank_b` is supplied.
///
/// # Errors
/// Returns [`CalibrationError`] if any probe fails GPU execution, numerical
/// verification, or cache persistence fails when an explicit cache path was set.
pub fn calibrate_hardware(
    rank_a: (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    rank_b: Option<(&Arc<WgpuContext>, &Arc<ComputeEngine>)>,
    options: &CalibrateOptions,
) -> Result<CalibrationOutcome, CalibrationError> {
    if rank_b.is_some() && options.exchange_iters == 0 {
        return Err(CalibrationError::InvalidInput(
            "exchange_iters must be positive".into(),
        ));
    }
    let (ctx, engine) = rank_a;
    let key = CalibrationKey::from_context(ctx);
    let explicit_cache = options.cache_path.is_some();
    let cache_path = options
        .cache_path
        .clone()
        .or_else(default_calibration_cache_path);

    if !options.retune {
        if let Some(path) = &cache_path {
            if let Some(mut cached) = load_calibration_cache(path, &key) {
                match rank_b {
                    None => {
                        cached.multi_card_exchange = None;
                        return Ok(CalibrationOutcome {
                            calibration: cached,
                            from_cache: true,
                            cache_path,
                        });
                    }
                    Some(peer) => {
                        let expected_card_a = card_label(ctx);
                        let expected_card_b = card_label(peer.0);
                        let expected_distinct = crate::context::are_distinct_devices(ctx, peer.0);
                        let identifiable =
                            !ctx.adapter.get_info().device_pci_bus_id.trim().is_empty()
                                && !peer
                                    .0
                                    .adapter
                                    .get_info()
                                    .device_pci_bus_id
                                    .trim()
                                    .is_empty();
                        let exchange_matches = identifiable
                            && cached.multi_card_exchange.as_ref().is_some_and(|ex| {
                                ex.verified
                                    && ex.card_a == expected_card_a
                                    && ex.card_b == expected_card_b
                                    && ex.distinct_devices == expected_distinct
                                    && ex.bidirectional == options.bidirectional_exchange
                                    && ex.iterations >= options.exchange_iters
                                    && ex.warmup_iterations == EXCHANGE_WARMUP_ITERS
                            });
                        if exchange_matches {
                            return Ok(CalibrationOutcome {
                                calibration: cached,
                                from_cache: true,
                                cache_path,
                            });
                        }
                        // Probes 1 to 4 were cached; run Probe 5 for this peer and update cache.
                        let started = Instant::now();
                        let exchange = probe_multi_card_exchange_with_mode(
                            rank_a,
                            peer,
                            options.exchange_iters,
                            options.bidirectional_exchange,
                        )?;
                        cached.multi_card_exchange = Some(exchange);
                        cached.calibration_seconds += started.elapsed().as_secs_f64();
                        persist_cache(path, &cached, explicit_cache)?;
                        return Ok(CalibrationOutcome {
                            calibration: cached,
                            from_cache: false,
                            cache_path,
                        });
                    }
                }
            }
        }
    }

    let started = Instant::now();
    let memory_roofline = probe_memory_roofline(ctx, engine)?;
    let matrix_cores = probe_matrix_cores(ctx, engine, &memory_roofline)?;
    let decode_skinny = probe_decode_skinny(ctx, engine)?;
    let attention_fusion = probe_attention_and_fusion(ctx, engine)?;
    let multi_card_exchange = match rank_b {
        Some(peer) => Some(probe_multi_card_exchange_with_mode(
            rank_a,
            peer,
            options.exchange_iters,
            options.bidirectional_exchange,
        )?),
        None => None,
    };

    let calibration = HardwareCalibration {
        schema_version: CALIBRATION_SCHEMA_VERSION,
        ferrotensor_version: env!("CARGO_PKG_VERSION").to_owned(),
        adapter_name: key.adapter_name,
        vendor_id: key.vendor_id,
        device_id: key.device_id,
        driver: key.driver,
        backend: key.backend,
        memory_roofline,
        matrix_cores,
        decode_skinny,
        attention_fusion,
        multi_card_exchange,
        calibration_seconds: started.elapsed().as_secs_f64(),
    };

    if let Some(path) = &cache_path {
        persist_cache(path, &calibration, explicit_cache)?;
    }

    Ok(CalibrationOutcome {
        calibration,
        from_cache: false,
        cache_path,
    })
}

fn persist_cache(
    path: &Path,
    calibration: &HardwareCalibration,
    strict: bool,
) -> Result<(), CalibrationError> {
    match save_calibration_cache(path, calibration) {
        Ok(()) => Ok(()),
        Err(err) if strict => Err(err),
        Err(err) => {
            log::warn!("cannot persist calibration cache: {err}");
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Shared timing and deterministic host helpers
// ---------------------------------------------------------------------------

/// Runs `rounds` interleaved round-robin passes over `num_candidates`
/// timings, visiting candidates in rotated order `(round + i) % num_candidates`
/// each round, and returns the median timing per candidate.
///
/// # Errors
/// Returns [`CalibrationError::InvalidInput`] if `rounds == 0`, propagates any
/// error from `time_one`, or returns [`CalibrationError::Kernel`] on non-finite
/// or non-positive samples.
pub fn select_interleaved_medians(
    num_candidates: usize,
    rounds: usize,
    mut time_one: impl FnMut(usize) -> Result<f64, CalibrationError>,
) -> Result<Vec<f64>, CalibrationError> {
    if rounds == 0 {
        return Err(CalibrationError::InvalidInput(
            "interleaved rounds must be positive".into(),
        ));
    }
    if num_candidates == 0 {
        return Ok(Vec::new());
    }
    let mut samples = vec![Vec::with_capacity(rounds); num_candidates];
    for round in 0..rounds {
        for i in 0..num_candidates {
            let idx = (round + i) % num_candidates;
            let us = time_one(idx)?;
            if !us.is_finite() || us <= 0.0 {
                return Err(CalibrationError::Kernel(
                    "invalid interleaved timing measurement".into(),
                ));
            }
            samples[idx].push(us);
        }
    }
    let mut medians = Vec::with_capacity(num_candidates);
    for cand_samples in &samples {
        let (_, median, _, _) = latency_stats(cand_samples).ok_or_else(|| {
            CalibrationError::Kernel("failed to compute interleaved median".into())
        })?;
        medians.push(median);
    }
    Ok(medians)
}

/// Times `num_candidates` closures over [`INTERLEAVED_ROUNDS`] rotated
/// round-robin turns (`(round + i) % n`), executing `iters` dispatches per
/// turn, and returns the median time per dispatch in microseconds for each
/// candidate.
fn measure_interleaved_us(
    ctx: &WgpuContext,
    num_candidates: usize,
    iters: usize,
    mut run_one: impl FnMut(usize) -> Result<(), CalibrationError>,
) -> Result<Vec<f64>, CalibrationError> {
    select_interleaved_medians(num_candidates, INTERLEAVED_ROUNDS, |idx| {
        let secs = measure_gpu_seconds(ctx, || {
            for _ in 0..iters {
                run_one(idx)?;
            }
            Ok(())
        })?;
        Ok((secs / iters as f64) * 1e6)
    })
}

/// Checks monotone non-decreasing timings across strictly ascending row sizes.
///
/// Given `(size, median_us)` pairs sorted in ascending `size` order (e.g.
/// `[(256, t256), (512, t512), (1024, t1024)]`), returns every smaller `size`
/// whose median time is strictly greater than the median time of the next
/// larger size (`t_small > t_large`).
#[must_use]
pub fn detect_spoilt_buckets(series: &[(u32, f64)]) -> Vec<u32> {
    let mut spoilt = Vec::new();
    for pair in series.windows(2) {
        let (m_small, t_small) = pair[0];
        let (m_large, t_large) = pair[1];
        if m_small < m_large && t_small.is_finite() && t_large.is_finite() && t_small > t_large {
            spoilt.push(m_small);
        }
    }
    spoilt
}

/// Checks monotonicity across ascending `rows` (largest pair downward),
/// re-measuring any violating `(small_idx, ref_idx)` pair once via
/// `remeasure_pair`. Persistently violating buckets are flagged `true` and
/// skipped as reference points for smaller buckets.
fn resolve_spoilt_series(
    rows: &[u32],
    timings: &mut [f64],
    mut remeasure_pair: impl FnMut(usize, usize) -> Result<(f64, f64), CalibrationError>,
) -> Result<(Vec<bool>, usize), CalibrationError> {
    let n = rows.len();
    let mut spoilt = vec![false; n];
    let mut remeasures = 0usize;
    if n < 2 {
        return Ok((spoilt, remeasures));
    }
    let mut ref_idx = n - 1;
    for small_idx in (0..n - 1).rev() {
        if !detect_spoilt_buckets(&[
            (rows[small_idx], timings[small_idx]),
            (rows[ref_idx], timings[ref_idx]),
        ])
        .is_empty()
        {
            remeasures += 1;
            let (fresh_small, fresh_large) = remeasure_pair(small_idx, ref_idx)?;
            timings[small_idx] = timings[small_idx].min(fresh_small);
            timings[ref_idx] = timings[ref_idx].min(fresh_large);
            if !detect_spoilt_buckets(&[
                (rows[small_idx], timings[small_idx]),
                (rows[ref_idx], timings[ref_idx]),
            ])
            .is_empty()
            {
                spoilt[small_idx] = true;
                continue;
            }
        }
        ref_idx = small_idx;
    }
    Ok((spoilt, remeasures))
}

/// Pairwise variant of [`resolve_spoilt_series`] for `(fused_us, separate_us)`
/// timing pairs: a bucket is spoilt if either its fused or separate median
/// strictly exceeds the next larger non-spoilt bucket's corresponding median.
fn resolve_spoilt_pairs(
    rows: &[u32],
    timings: &mut [(f64, f64)],
    mut remeasure_pair: impl FnMut(usize, usize) -> Result<((f64, f64), (f64, f64)), CalibrationError>,
) -> Result<(Vec<bool>, usize), CalibrationError> {
    let n = rows.len();
    let mut spoilt = vec![false; n];
    let mut remeasures = 0usize;
    if n < 2 {
        return Ok((spoilt, remeasures));
    }
    let mut ref_idx = n - 1;
    for small_idx in (0..n - 1).rev() {
        let pair_spoilt = |s: (f64, f64), l: (f64, f64)| {
            !detect_spoilt_buckets(&[(rows[small_idx], s.0), (rows[ref_idx], l.0)]).is_empty()
                || !detect_spoilt_buckets(&[(rows[small_idx], s.1), (rows[ref_idx], l.1)])
                    .is_empty()
        };
        if pair_spoilt(timings[small_idx], timings[ref_idx]) {
            remeasures += 1;
            let (fresh_small, fresh_large) = remeasure_pair(small_idx, ref_idx)?;
            timings[small_idx] = (
                timings[small_idx].0.min(fresh_small.0),
                timings[small_idx].1.min(fresh_small.1),
            );
            timings[ref_idx] = (
                timings[ref_idx].0.min(fresh_large.0),
                timings[ref_idx].1.min(fresh_large.1),
            );
            if pair_spoilt(timings[small_idx], timings[ref_idx]) {
                spoilt[small_idx] = true;
                continue;
            }
        }
        ref_idx = small_idx;
    }
    Ok((spoilt, remeasures))
}

/// Measures elapsed synchronized wall seconds for GPU work encoded by `f`
/// so all candidates in a bucket share one clock source.
fn measure_gpu_seconds(
    ctx: &WgpuContext,
    f: impl FnOnce() -> Result<(), CalibrationError>,
) -> Result<f64, CalibrationError> {
    ctx.try_synchronize()?;
    let start = Instant::now();
    f()?;
    ctx.try_synchronize()?;
    let secs = start.elapsed().as_secs_f64();
    if !secs.is_finite() || secs <= 0.0 {
        return Err(CalibrationError::Kernel(
            "invalid synchronized GPU measurement".into(),
        ));
    }
    Ok(secs)
}

/// Deterministic pseudo-random `f32` values in `[-1.0, 1.0)` with no RNG crate.
fn deterministic_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Computes `(min, median, p95, max)` from a non-empty slice of non-negative finite samples.
#[must_use]
pub fn latency_stats(samples: &[f64]) -> Option<(f64, f64, f64, f64)> {
    if samples.is_empty() || samples.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let min = sorted[0];
    let max = sorted[n - 1];
    let median = if n.is_multiple_of(2) {
        sorted[n / 2 - 1].midpoint(sorted[n / 2])
    } else {
        sorted[n / 2]
    };
    let p95_idx = n - n / 20 - 1;
    let p95 = sorted[p95_idx];
    Some((min, median, p95, max))
}

/// Allocates an `f32` GPU tensor filled with deterministic non-zero
/// pseudo-random values tiled from a 64 KiB host seed block via
/// [`WgpuContext::copy_buffer_range`], preventing hardware zero-cacheline
/// compression from inflating streaming bandwidth measurements.
fn non_zero_gpu_tensor(ctx: &WgpuContext, shape: &[usize], seed: u64, scale: f32) -> UnifiedTensor {
    const SEED_ELEMS: usize = 16_384; // 64 KiB of f32
    let elems: usize = shape.iter().product();
    let tile_elems = elems.clamp(1, SEED_ELEMS);
    let mut tile_host = deterministic_vec(tile_elems, seed);
    for (i, v) in tile_host.iter_mut().enumerate() {
        let base = if v.abs() < 1e-3 {
            if i.is_multiple_of(2) {
                0.125
            } else {
                -0.125
            }
        } else {
            *v
        };
        *v = base * scale;
    }
    let seed_tensor = UnifiedTensor::new(ctx, &tile_host, &[tile_elems]);
    if elems <= SEED_ELEMS {
        return seed_tensor.reshaped(shape);
    }
    let dst = UnifiedTensor::empty(ctx, shape);
    let mut offset_elems = 0usize;
    while offset_elems < elems {
        let chunk = (elems - offset_elems).min(tile_elems);
        ctx.copy_buffer_range(
            seed_tensor.buffer(),
            0,
            dst.buffer(),
            (offset_elems * 4) as u64,
            (chunk * 4) as u64,
        );
        offset_elems += chunk;
    }
    dst
}

// ---------------------------------------------------------------------------
// Probe 1: Memory roofline (VRAM streaming, L2 streaming, reduction rate)
// ---------------------------------------------------------------------------

fn verify_add_output(
    ctx: &WgpuContext,
    a: &UnifiedTensor,
    b: &UnifiedTensor,
    out: &UnifiedTensor,
) -> Result<(), CalibrationError> {
    let av = pollster::block_on(a.to_vec(ctx))?;
    let bv = pollster::block_on(b.to_vec(ctx))?;
    let ov = pollster::block_on(out.to_vec(ctx))?;
    if av.len() != bv.len()
        || av.len() != ov.len()
        || av
            .iter()
            .zip(&bv)
            .zip(&ov)
            .any(|((&x, &y), &z)| !z.is_finite() || z != x + y)
    {
        return Err(CalibrationError::VerificationFailed(
            "roofline add output mismatch".into(),
        ));
    }
    Ok(())
}

/// Allocates an `[m, n]` f32 tensor poisoned with `f32::NAN` so untouched
/// output elements can never pass verification from stale data.
fn poisoned_output(ctx: &WgpuContext, m: u32, n: u32) -> Result<UnifiedTensor, CalibrationError> {
    let elems = (m as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| CalibrationError::InvalidInput("output shape overflows usize".into()))?;
    Ok(UnifiedTensor::new(
        ctx,
        &vec![f32::NAN; elems],
        &[m as usize, n as usize],
    ))
}

/// Probe 1: measures effective large-buffer streaming read+write bandwidth,
/// small-buffer streaming bandwidth, and workgroup/subgroup reduction rate.
///
/// # Errors
/// Returns [`CalibrationError`] on invalid device limits, GPU failure, or
/// output verification mismatch.
pub fn probe_memory_roofline(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<MemoryRoofline, CalibrationError> {
    let software = ctx.profile().is_software();
    let limit_bytes = ctx
        .profile()
        .max_storage_binding_size
        .min(ctx.profile().max_buffer_size);
    let max_elems_allowed = usize::try_from(limit_bytes / 4).unwrap_or(usize::MAX);
    let target_large_elems: usize = if software { 1 << 20 } else { 16 << 20 };
    if max_elems_allowed < 65_536 {
        return Err(CalibrationError::InvalidInput(
            "device binding limit too small for roofline probe".into(),
        ));
    }
    let large_elems = target_large_elems.min(max_elems_allowed);
    let large_bytes = (large_elems * 4) as u64;
    let large_iters: usize = if software { 3 } else { 6 };

    let a_large = non_zero_gpu_tensor(ctx, &[large_elems], 11, 1.0);
    let b_large = non_zero_gpu_tensor(ctx, &[large_elems], 29, 1.0);
    let out_large = UnifiedTensor::empty(ctx, &[large_elems]);

    // Warm up pipeline and clocks.
    for _ in 0..2 {
        engine.add(ctx, &a_large, &b_large, &out_large);
    }
    ctx.try_synchronize()?;

    let large_secs = measure_gpu_seconds(ctx, || {
        for _ in 0..large_iters {
            engine.add(ctx, &a_large, &b_large, &out_large);
        }
        Ok(())
    })?;
    // `add` reads a + b and writes out: 3 * large_bytes moved per dispatch.
    let vram_gbps = (3.0 * (large_bytes as f64) * (large_iters as f64)) / (large_secs * 1e9);
    verify_add_output(ctx, &a_large, &b_large, &out_large)?;

    drop(a_large);
    drop(b_large);
    drop(out_large);

    // Small-buffer streaming set (1 MiB per tensor on hardware, 256 KiB on software).
    let l2_elems: usize = (if software { 65_536 } else { 262_144 }).min(max_elems_allowed);
    let l2_bytes = (l2_elems * 4) as u64;
    let l2_iters: usize = if software { 8 } else { 24 };

    let a_l2 = non_zero_gpu_tensor(ctx, &[l2_elems], 47, 1.0);
    let b_l2 = non_zero_gpu_tensor(ctx, &[l2_elems], 61, 1.0);
    let out_l2 = UnifiedTensor::empty(ctx, &[l2_elems]);

    for _ in 0..4 {
        engine.add(ctx, &a_l2, &b_l2, &out_l2);
    }
    ctx.try_synchronize()?;

    let l2_secs = measure_gpu_seconds(ctx, || {
        for _ in 0..l2_iters {
            engine.add(ctx, &a_l2, &b_l2, &out_l2);
        }
        Ok(())
    })?;
    let l2_gbps = (3.0 * (l2_bytes as f64) * (l2_iters as f64)) / (l2_secs * 1e9);
    verify_add_output(ctx, &a_l2, &b_l2, &out_l2)?;

    // Workgroup / subgroup tree reduction via `sum_squares_partial`.
    let red_elems: usize = if software { 262_144 } else { 4 << 20 };
    let red_elems = red_elems
        .min(max_elems_allowed)
        .max(crate::SUM_SQUARES_CHUNK.min(max_elems_allowed));
    let red_chunks = red_elems.div_ceil(crate::SUM_SQUARES_CHUNK);
    let red_iters: usize = if software { 4 } else { 12 };

    let src_red = non_zero_gpu_tensor(ctx, &[red_elems], 73, 0.25);
    let out_red = UnifiedTensor::empty(ctx, &[red_chunks]);

    for _ in 0..2 {
        let _chunks = engine.sum_squares_partial(ctx, &src_red, &out_red, 0);
    }
    ctx.try_synchronize()?;

    let red_secs = measure_gpu_seconds(ctx, || {
        for _ in 0..red_iters {
            let _chunks = engine.sum_squares_partial(ctx, &src_red, &out_red, 0);
        }
        Ok(())
    })?;
    let partials = pollster::block_on(out_red.to_vec(ctx))?;
    if partials.len() != red_chunks || partials.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(CalibrationError::VerificationFailed(
            "invalid sum_squares_partial output".into(),
        ));
    }
    let red_bytes_per_dispatch = ((red_elems + red_chunks) * 4) as f64;
    let reduction_gbps = (red_bytes_per_dispatch * (red_iters as f64)) / (red_secs * 1e9);
    let reduction_gelem_per_s = ((red_elems as f64) * (red_iters as f64)) / (red_secs * 1e9);

    Ok(MemoryRoofline {
        vram_gbps,
        l2_gbps,
        reduction_gbps,
        reduction_gelem_per_s,
        subgroup_size: ctx.profile().fixed_subgroup_size,
        large_buffer_bytes: large_bytes,
        l2_buffer_bytes: l2_bytes,
    })
}

// ---------------------------------------------------------------------------
// Probe 2: Matrix cores with roofline pruning and f64 parity gate
// ---------------------------------------------------------------------------

/// Result of verifying a GPU matmul output against an exact `f64` host reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatmulParityResult {
    /// Whether every element passed `|got - want| <= atol + rtol * |want|`.
    pub passed: bool,
    /// Largest observed `|got - want|` (infinite on NaN or length mismatch).
    pub max_abs_err: f64,
    /// Tolerance bound at the worst-error element.
    pub worst_allowed_err: f64,
}

/// Diagnostic streaming-bandwidth traffic estimate in microseconds for an
/// `[m, k] @ [k, n]` matmul with f32 A, f16 B, f32 C, and `split` K-slices.
#[must_use]
pub fn sol_matmul_lower_bound_us(m: u32, k: u32, n: u32, split: u32, vram_gbps: f64) -> f64 {
    if !vram_gbps.is_finite() || vram_gbps <= 0.0 {
        return 0.0;
    }
    let m64 = f64::from(m);
    let k64 = f64::from(k);
    let n64 = f64::from(n);
    let base_bytes = m64 * k64 * 4.0 + k64 * n64 * 2.0 + m64 * n64 * 4.0;
    let split_overhead_bytes = if split > 1 {
        // Partial sums written by the split pass and read back by split_reduce.
        2.0 * f64::from(split) * m64 * n64 * 4.0
    } else {
        0.0
    };
    ((base_bytes + split_overhead_bytes) / (vram_gbps * 1e9)) * 1e6
}

/// Returns true when a candidate tile/split is provably dominated by the
/// current fastest measured time `best_measured_us` under the Speed-of-Light
/// roofline bound from Probe 1.
#[must_use]
pub fn should_prune_candidate(
    sol_bound_us: f64,
    best_measured_us: f64,
    tile_bm: u32,
    m: u32,
    base_sol_us: f64,
) -> bool {
    if !best_measured_us.is_finite() || best_measured_us <= 0.0 {
        return false;
    }
    if sol_bound_us.is_finite() && sol_bound_us >= best_measured_us {
        return true;
    }
    // Prune oversized row tiles that waste more than half their rows once a
    // smaller dense tile is already near the memory roofline.
    tile_bm > 2 * m && base_sol_us > 0.0 && best_measured_us <= base_sol_us * 1.25
}

/// Verifies `got` (`[m, n]` f32) against an exact `f64` host reference of
/// `a_f16[m, k] @ b_f16[k, n]` (with `b` stored `[n, k]` when `transposed_b`)
/// under tolerance `1e-3 + 1e-4 * |want|` per element, parallelized across rows.
#[must_use]
pub fn verify_matmul_f64(
    got: &[f32],
    a_f16: &[f32],
    b_f16: &[f32],
    (m, k, n): (usize, usize, usize),
    transposed_b: bool,
) -> MatmulParityResult {
    if m.checked_mul(n) != Some(got.len())
        || m.checked_mul(k) != Some(a_f16.len())
        || k.checked_mul(n) != Some(b_f16.len())
    {
        return MatmulParityResult {
            passed: false,
            max_abs_err: f64::INFINITY,
            worst_allowed_err: 0.0,
        };
    }
    if m == 0 || n == 0 {
        return MatmulParityResult {
            passed: true,
            max_abs_err: 0.0,
            worst_allowed_err: MATMUL_PARITY_ATOL,
        };
    }
    let chunk_rows = (m / 32).max(1);
    let ranges: Vec<std::ops::Range<usize>> = (0..m)
        .step_by(chunk_rows)
        .map(|start| start..start.saturating_add(chunk_rows).min(m))
        .collect();

    let partials = crate::par::map(ranges, |row_range| {
        let mut passed = true;
        let mut max_abs_err = 0.0f64;
        let mut worst_allowed_err = MATMUL_PARITY_ATOL;
        let mut acc = if transposed_b {
            Vec::new()
        } else {
            vec![0.0f64; n]
        };
        for i in row_range {
            let a_row = &a_f16[i * k..(i + 1) * k];
            let g_row = &got[i * n..(i + 1) * n];
            if transposed_b {
                for j in 0..n {
                    let b_row = &b_f16[j * k..(j + 1) * k];
                    let mut sum = 0.0f64;
                    for p in 0..k {
                        sum += f64::from(a_row[p]) * f64::from(b_row[p]);
                    }
                    let g = g_row[j];
                    let tol = MATMUL_PARITY_ATOL + MATMUL_PARITY_RTOL * sum.abs();
                    if !g.is_finite() || !sum.is_finite() {
                        return MatmulParityResult {
                            passed: false,
                            max_abs_err: f64::INFINITY,
                            worst_allowed_err: if tol.is_finite() { tol } else { 0.0 },
                        };
                    }
                    let err = (f64::from(g) - sum).abs();
                    if err > tol {
                        passed = false;
                    }
                    if err > max_abs_err {
                        max_abs_err = err;
                        worst_allowed_err = tol;
                    }
                }
            } else {
                acc.fill(0.0);
                for (p, &av) in a_row.iter().enumerate() {
                    let a_val = f64::from(av);
                    let b_row = &b_f16[p * n..(p + 1) * n];
                    for (sum, &bv) in acc.iter_mut().zip(b_row) {
                        *sum += a_val * f64::from(bv);
                    }
                }
                for (&g, &sum) in g_row.iter().zip(&acc) {
                    let tol = MATMUL_PARITY_ATOL + MATMUL_PARITY_RTOL * sum.abs();
                    if !g.is_finite() || !sum.is_finite() {
                        return MatmulParityResult {
                            passed: false,
                            max_abs_err: f64::INFINITY,
                            worst_allowed_err: if tol.is_finite() { tol } else { 0.0 },
                        };
                    }
                    let err = (f64::from(g) - sum).abs();
                    if err > tol {
                        passed = false;
                    }
                    if err > max_abs_err {
                        max_abs_err = err;
                        worst_allowed_err = tol;
                    }
                }
            }
        }
        MatmulParityResult {
            passed,
            max_abs_err,
            worst_allowed_err,
        }
    });

    let mut passed = true;
    let mut max_abs_err = 0.0f64;
    let mut worst_allowed_err = MATMUL_PARITY_ATOL;
    for part in partials {
        if !part.passed {
            passed = false;
        }
        if !part.max_abs_err.is_finite() {
            return MatmulParityResult {
                passed: false,
                max_abs_err: f64::INFINITY,
                worst_allowed_err: part.worst_allowed_err,
            };
        }
        if part.max_abs_err > max_abs_err {
            max_abs_err = part.max_abs_err;
            worst_allowed_err = part.worst_allowed_err;
        }
    }
    MatmulParityResult {
        passed,
        max_abs_err,
        worst_allowed_err,
    }
}

#[derive(Clone)]
enum MatmulCandidate {
    Coop {
        config: CoopConfig,
        name: String,
    },
    Path {
        path: MatmulPath,
        name: String,
        split: u32,
    },
}

impl MatmulCandidate {
    fn name(&self) -> &str {
        match self {
            Self::Coop { name, .. } | Self::Path { name, .. } => name,
        }
    }

    fn split(&self) -> u32 {
        match self {
            Self::Coop { config, .. } => config.split,
            Self::Path { split, .. } => *split,
        }
    }

    fn dispatch(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        match self {
            Self::Coop { config, .. } => engine
                .matmul_coop_config_into(ctx, false, [a, b, out], Some(*config), Epilogue::STORE)
                .map(|_| ()),
            Self::Path { path, .. } => engine
                .matmul_with_path(ctx, false, a, b, out, *path)
                .map(|_| ()),
        }
    }
}

fn coop_tile_fits_device(tile: CoopTile, ctx: &WgpuContext) -> bool {
    let warps = (tile.bm / tile.wm) * (tile.bn / tile.wn);
    let threads = warps * 32;
    let profile = ctx.profile();
    threads <= profile.max_workgroup_threads
        && tile.workgroup_bytes(false) <= profile.max_workgroup_storage_bytes
}

/// Order-preserving deduplication capped at `limit` items.
fn dedup_preserve_order<T: PartialEq>(items: Vec<T>, limit: usize) -> Vec<T> {
    let mut unique = Vec::with_capacity(limit);
    for item in items {
        if !unique.contains(&item) {
            unique.push(item);
            if unique.len() == limit {
                break;
            }
        }
    }
    unique
}

fn build_matrix_candidates(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    m: u32,
    n: u32,
) -> Vec<MatmulCandidate> {
    let mut out = Vec::new();
    if engine.coop_matmul_available() {
        let mut tiles: Vec<CoopTile> = CoopTile::ALL
            .into_iter()
            .chain(CoopTile::PIPELINED)
            .chain(CoopTile::METAL_ONLY)
            .filter(|&t| coop_tile_fits_device(t, ctx))
            .collect();
        // Prioritize balanced dense tiles near the bucket's row size first.
        tiles.sort_by_key(|t| {
            let overshoot = t.bm.saturating_sub(m);
            let area = t.bm * t.bn;
            (
                overshoot,
                std::cmp::Reverse(area),
                std::cmp::Reverse(u32::from(t.prefetch)),
            )
        });
        let tiles = dedup_preserve_order(tiles, 6);

        let fill_target = u64::from(ctx.profile().fill_target_workgroups());
        // Emit dense unsplit (`split = 1`) candidates first, then split-K candidates.
        for &tile in &tiles {
            out.push(MatmulCandidate::Coop {
                config: CoopConfig { tile, split: 1 },
                name: tile.name(),
            });
        }
        for &tile in tiles.iter().take(3) {
            let gx = u64::from(n.div_ceil(tile.bn));
            let gy = u64::from(m.div_ceil(tile.bm));
            if gx * gy < 2 * fill_target {
                for split in [2u32, 4] {
                    out.push(MatmulCandidate::Coop {
                        config: CoopConfig { tile, split },
                        name: tile.name(),
                    });
                }
            }
        }
    }
    {
        out.push(MatmulCandidate::Path {
            path: MatmulPath::Auto,
            name: "auto_f16".to_owned(),
            split: 1,
        });
        out.push(MatmulCandidate::Path {
            path: MatmulPath::Previous,
            name: "blocked_64x64".to_owned(),
            split: 1,
        });
        if m <= 256 {
            out.push(MatmulCandidate::Path {
                path: MatmulPath::SmallM {
                    tile: None,
                    split: Some(1),
                },
                name: "small_m".to_owned(),
                split: 1,
            });
            out.push(MatmulCandidate::Path {
                path: MatmulPath::SmallM {
                    tile: None,
                    split: Some(2),
                },
                name: "small_m".to_owned(),
                split: 2,
            });
        }
    }
    out
}

/// Probe 2: pre-warms matmul candidates, times all usable tiles and K-splits
/// across `[64, 256, 512, 1024]` using rotated interleaved turns, re-measures
/// any non-monotonic `(kernel, split)` pairs across row sizes, records the
/// diagnostic streaming-bandwidth traffic estimate, and verifies every winner
/// on a fresh NaN-poisoned buffer against an exact `f64` host matmul within
/// `1e-3 + 1e-4 * |want|`.
///
/// # Errors
/// Returns [`CalibrationError`] if no candidate passes `f64` parity verification
/// or GPU execution fails.
pub fn probe_matrix_cores(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    roofline: &MemoryRoofline,
) -> Result<MatrixCoresCalibration, CalibrationError> {
    struct MatrixBucketState {
        m: u32,
        a_host: Vec<f32>,
        a_tensor: UnifiedTensor,
        out_tensor: UnifiedTensor,
        usable: Vec<MatmulCandidate>,
        times_us: Vec<f64>,
        spoilt_flags: Vec<bool>,
    }

    let software = ctx.profile().is_software();
    let (k, n): (u32, u32) = if software { (128, 128) } else { (1024, 1024) };
    let timing_iters: usize = if software { 2 } else { 4 };
    let coop_available = engine.coop_matmul_available();

    let mut b_host = deterministic_vec((k * n) as usize, 202);
    UnifiedTensor::round_through_f16(&mut b_host);
    let b_tensor = UnifiedTensor::from_f32_as_f16(ctx, &b_host, &[k as usize, n as usize]);

    let mut states = Vec::with_capacity(MATRIX_CORE_ROW_BUCKETS.len());
    for (bucket_idx, &m) in MATRIX_CORE_ROW_BUCKETS.iter().enumerate() {
        let mut a_host = deterministic_vec((m * k) as usize, 100 + bucket_idx as u64);
        UnifiedTensor::round_through_f16(&mut a_host);
        let a_tensor = UnifiedTensor::new(ctx, &a_host, &[m as usize, k as usize]);
        let out_tensor = UnifiedTensor::empty(ctx, &[m as usize, n as usize]);

        let raw_candidates = build_matrix_candidates(ctx, engine, m, n);
        // Pre-warm every usable candidate pipeline before timing to eliminate
        // shader compilation and cold-clock skew.
        let mut usable = Vec::with_capacity(raw_candidates.len());
        for cand in raw_candidates {
            match cand.dispatch(ctx, engine, &a_tensor, &b_tensor, &out_tensor) {
                Ok(()) => usable.push(cand),
                Err(why) => {
                    log::trace!(
                        "probe_matrix_cores skipping {} (split {}) at M={m}: {why}",
                        cand.name(),
                        cand.split()
                    );
                }
            }
        }
        ctx.try_synchronize()?;

        if usable.is_empty() {
            return Err(CalibrationError::Kernel(format!(
                "no matmul candidate could run at M={m}, K={k}, N={n}"
            )));
        }

        let times_us = measure_interleaved_us(ctx, usable.len(), timing_iters, |idx| {
            usable[idx]
                .dispatch(ctx, engine, &a_tensor, &b_tensor, &out_tensor)
                .map_err(CalibrationError::Kernel)
        })?;
        let spoilt_flags = vec![false; usable.len()];
        states.push(MatrixBucketState {
            m,
            a_host,
            a_tensor,
            out_tensor,
            usable,
            times_us,
            spoilt_flags,
        });
    }

    // Cross-size monotonicity check across M = 64 < 256 < 512 < 1024 for each (kernel, split).
    let mut keys: Vec<(String, u32)> = Vec::new();
    for state in &states {
        for cand in &state.usable {
            let key = (cand.name().to_owned(), cand.split());
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    for (name, split) in &keys {
        let present: Vec<(usize, usize)> = states
            .iter()
            .enumerate()
            .filter_map(|(bi, st)| {
                st.usable
                    .iter()
                    .position(|c| c.name() == name.as_str() && c.split() == *split)
                    .map(|ci| (bi, ci))
            })
            .collect();
        if present.len() < 2 {
            continue;
        }
        let rows: Vec<u32> = present.iter().map(|&(bi, _)| states[bi].m).collect();
        let mut series: Vec<f64> = present
            .iter()
            .map(|&(bi, ci)| states[bi].times_us[ci])
            .collect();
        let (spoilt, _) = resolve_spoilt_series(&rows, &mut series, |s, l| {
            let (bs, cs) = present[s];
            let (bl, cl) = present[l];
            let pair = measure_interleaved_us(ctx, 2, timing_iters, |idx| {
                let (bi, ci) = if idx == 0 { (bs, cs) } else { (bl, cl) };
                let st = &states[bi];
                st.usable[ci]
                    .dispatch(ctx, engine, &st.a_tensor, &b_tensor, &st.out_tensor)
                    .map_err(CalibrationError::Kernel)
            })?;
            Ok((pair[0], pair[1]))
        })?;
        for ((&(bi, ci), &t), &sp) in present.iter().zip(&series).zip(&spoilt) {
            states[bi].times_us[ci] = t;
            states[bi].spoilt_flags[ci] = sp;
        }
    }

    let mut buckets = Vec::with_capacity(states.len());
    let mut peak_tflops = 0.0f64;

    for state in states {
        let base_sol_us = sol_matmul_lower_bound_us(state.m, k, n, 1, roofline.vram_gbps);
        let mut order: Vec<(usize, f64, bool)> = state
            .times_us
            .iter()
            .copied()
            .zip(state.spoilt_flags.iter().copied())
            .enumerate()
            .map(|(idx, (t, sp))| (idx, t, sp))
            .collect();
        // Prefer non-spoilt candidates in fastest-first order.
        order.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.1.total_cmp(&b.1)));

        let mut admitted: Option<MatmulBucketResult> = None;
        for (idx, time_us, spoilt) in &order {
            let cand = &state.usable[*idx];
            let out_tensor = poisoned_output(ctx, state.m, n)?;
            if let Err(why) = cand.dispatch(ctx, engine, &state.a_tensor, &b_tensor, &out_tensor) {
                log::warn!(
                    "matrix core candidate {} split {} failed verification dispatch: {why}",
                    cand.name(),
                    cand.split()
                );
                continue;
            }
            let got = pollster::block_on(out_tensor.to_vec(ctx))?;
            let parity = verify_matmul_f64(
                &got,
                &state.a_host,
                &b_host,
                (state.m as usize, k as usize, n as usize),
                false,
            );
            if parity.passed {
                let flops = 2.0 * f64::from(state.m) * f64::from(k) * f64::from(n);
                let tflops = flops / (*time_us * 1e6);
                if tflops > peak_tflops {
                    peak_tflops = tflops;
                }
                admitted = Some(MatmulBucketResult {
                    m_bucket: state.m,
                    k,
                    n,
                    winning_kernel: cand.name().to_owned(),
                    winning_split: cand.split(),
                    time_us: *time_us,
                    achieved_tflops: tflops,
                    sol_lower_bound_us: base_sol_us,
                    candidates_timed: order.len(),
                    candidates_pruned: 0,
                    max_abs_err: parity.max_abs_err,
                    verified: true,
                    spoilt: *spoilt,
                });
                break;
            }
            log::warn!(
                "rejecting matmul candidate {} split {} at M={}: max_abs_err {:.3e} > tol {:.3e}",
                cand.name(),
                cand.split(),
                state.m,
                parity.max_abs_err,
                parity.worst_allowed_err
            );
        }

        let winner = admitted.ok_or_else(|| {
            CalibrationError::VerificationFailed(format!(
                "no matmul candidate passed f64 parity gate at M={}",
                state.m
            ))
        })?;
        buckets.push(winner);
    }

    Ok(MatrixCoresCalibration {
        coop_available,
        peak_tflops,
        buckets,
    })
}

// ---------------------------------------------------------------------------
// Probe 3: Decode / skinny matvec (M = 1, 4, 16)
// ---------------------------------------------------------------------------

fn check_decode_output(
    ctx: &WgpuContext,
    out: &UnifiedTensor,
    m: u32,
    n: u32,
) -> Result<(), CalibrationError> {
    let expected = (m as usize).checked_mul(n as usize).ok_or_else(|| {
        CalibrationError::InvalidInput("decode output shape overflows usize".into())
    })?;
    let got = pollster::block_on(out.to_vec(ctx))?;
    if got.len() != expected || got.iter().any(|v| !v.is_finite()) || got.iter().all(|v| *v == 0.0)
    {
        return Err(CalibrationError::VerificationFailed(
            "invalid decode output".into(),
        ));
    }
    Ok(())
}

/// Probe 3: times single-token and small-batch (`M = 1, 4, 16`) matvec kernels
/// (`wide` vs `single` vs `q8`/`q4` where available) using rotated interleaved
/// turns, checks monotonicity across `M = 1 < 4 < 16` with single re-measurement,
/// verifies each candidate into a fresh NaN-poisoned output buffer, and records
/// winning decode modes and effective GB/s per shape bucket.
///
/// # Errors
/// Returns [`CalibrationError`] on GPU execution, verification, or quantization failure.
pub fn probe_decode_skinny(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<DecodeSkinnyCalibration, CalibrationError> {
    #[derive(Clone, Copy)]
    enum DecodeKind {
        F16(MatmulPath),
        Q8,
        Q4,
    }

    struct DecodeCandState {
        mode: String,
        dtype: String,
        kind: DecodeKind,
        out: UnifiedTensor,
        bytes: f64,
        time_us: f64,
        effective_gbps: f64,
        spoilt: bool,
    }

    struct DecodeBucketState {
        m: u32,
        a: UnifiedTensor,
        cands: Vec<DecodeCandState>,
    }

    let software = ctx.profile().is_software();
    let (k, n): (u32, u32) = if software { (256, 512) } else { (2048, 4096) };
    let iters: usize = if software { 3 } else { 12 };

    let w_host = deterministic_vec((k * n) as usize, 505);
    let w_f16 = UnifiedTensor::from_f32_as_f16(ctx, &w_host, &[k as usize, n as usize]);
    let w_q4 =
        UnifiedTensor::from_f32_as_q4(ctx, &w_host, &[k as usize, n as usize], Q4Group::DEFAULT)
            .map_err(|e| CalibrationError::Kernel(format!("q4 weight preparation failed: {e}")))?;
    let w_q8 = if engine.q8_available(ctx) {
        Some(
            UnifiedTensor::from_f32_as_q8(ctx, &w_host, &[k as usize, n as usize]).map_err(
                |e| CalibrationError::Kernel(format!("q8 weight preparation failed: {e}")),
            )?,
        )
    } else {
        None
    };

    let dispatch_decode = |kind: DecodeKind,
                           a: &UnifiedTensor,
                           out: &UnifiedTensor|
     -> Result<(), CalibrationError> {
        match kind {
            DecodeKind::F16(path) => engine
                .matmul_with_path(ctx, false, a, &w_f16, out, path)
                .map(|_| ())
                .map_err(CalibrationError::Kernel),
            DecodeKind::Q8 => {
                let q8_tensor = w_q8
                    .as_ref()
                    .ok_or_else(|| CalibrationError::Kernel("q8 tensor unavailable".into()))?;
                engine.matmul_q8b(ctx, a, q8_tensor, out);
                Ok(())
            }
            DecodeKind::Q4 => {
                engine.matmul_q4b(ctx, a, &w_q4, out);
                Ok(())
            }
        }
    };

    let mut states = Vec::with_capacity(3);
    for &m in &[1u32, 4, 16] {
        let a_host = deterministic_vec((m * k) as usize, 600 + u64::from(m));
        let a = UnifiedTensor::new(ctx, &a_host, &[m as usize, k as usize]);

        let mut specs: Vec<(&str, &str, DecodeKind, u64)> = Vec::new();
        if m == 1 {
            specs.push((
                "wide",
                "f16",
                DecodeKind::F16(MatmulPath::DecodeMatvecWide { cols: 64, rows: 8 }),
                w_f16.size_in_bytes(),
            ));
            specs.push((
                "wide_32",
                "f16",
                DecodeKind::F16(MatmulPath::DecodeMatvecWide { cols: 32, rows: 8 }),
                w_f16.size_in_bytes(),
            ));
            specs.push((
                "single",
                "f16",
                DecodeKind::F16(MatmulPath::DecodeMatvec { subgroup: false }),
                w_f16.size_in_bytes(),
            ));
            if ctx.profile().fixed_subgroup_size.is_some() {
                specs.push((
                    "single_subgroup",
                    "f16",
                    DecodeKind::F16(MatmulPath::DecodeMatvec { subgroup: true }),
                    w_f16.size_in_bytes(),
                ));
            }
        } else if m == 4 {
            specs.push((
                "multirow",
                "f16",
                DecodeKind::F16(MatmulPath::MultiRow {
                    cols: None,
                    rows: None,
                }),
                w_f16.size_in_bytes(),
            ));
            specs.push((
                "auto_f16",
                "f16",
                DecodeKind::F16(MatmulPath::Auto),
                w_f16.size_in_bytes(),
            ));
            specs.push((
                "previous_f16",
                "f16",
                DecodeKind::F16(MatmulPath::Previous),
                w_f16.size_in_bytes(),
            ));
        } else {
            specs.push((
                "small_m",
                "f16",
                DecodeKind::F16(MatmulPath::SmallM {
                    tile: None,
                    split: None,
                }),
                w_f16.size_in_bytes(),
            ));
            specs.push((
                "auto_f16",
                "f16",
                DecodeKind::F16(MatmulPath::Auto),
                w_f16.size_in_bytes(),
            ));
            specs.push((
                "previous_f16",
                "f16",
                DecodeKind::F16(MatmulPath::Previous),
                w_f16.size_in_bytes(),
            ));
        }
        if let Some(q8_tensor) = &w_q8 {
            specs.push(("q8", "q8", DecodeKind::Q8, q8_tensor.size_in_bytes()));
        }
        specs.push(("q4", "q4", DecodeKind::Q4, w_q4.size_in_bytes()));

        let mut cands = Vec::with_capacity(specs.len());
        for (mode, dtype, kind, weight_bytes) in specs {
            let out = UnifiedTensor::empty(ctx, &[m as usize, n as usize]);
            if let Err(err) = dispatch_decode(kind, &a, &out) {
                if matches!(kind, DecodeKind::F16(_)) {
                    log::trace!("probe_decode_skinny skipping {mode} at M={m}: {err}");
                    continue;
                }
                return Err(err);
            }
            let verify_out = poisoned_output(ctx, m, n)?;
            dispatch_decode(kind, &a, &verify_out)?;
            check_decode_output(ctx, &verify_out, m, n)?;
            let bytes = (u64::from(m * k) * 4 + weight_bytes + u64::from(m * n) * 4) as f64;
            cands.push(DecodeCandState {
                mode: mode.to_owned(),
                dtype: dtype.to_owned(),
                kind,
                out,
                bytes,
                time_us: 0.0,
                effective_gbps: 0.0,
                spoilt: false,
            });
        }
        ctx.try_synchronize()?;

        if cands.is_empty() {
            return Err(CalibrationError::Kernel(format!(
                "no decode candidate ran at M={m}"
            )));
        }

        let times = measure_interleaved_us(ctx, cands.len(), iters, |idx| {
            dispatch_decode(cands[idx].kind, &a, &cands[idx].out)
        })?;
        for (cand, time_us) in cands.iter_mut().zip(times) {
            cand.time_us = time_us;
            cand.effective_gbps = cand.bytes / (time_us * 1e-6 * 1e9);
        }

        states.push(DecodeBucketState { m, a, cands });
    }

    // Cross-size monotonicity check across M = 1 < 4 < 16 for matching modes.
    let mut modes: Vec<String> = Vec::new();
    for st in &states {
        for c in &st.cands {
            if !modes.contains(&c.mode) {
                modes.push(c.mode.clone());
            }
        }
    }
    for mode in &modes {
        let present: Vec<(usize, usize)> = states
            .iter()
            .enumerate()
            .filter_map(|(bi, st)| {
                st.cands
                    .iter()
                    .position(|c| c.mode == mode.as_str())
                    .map(|ci| (bi, ci))
            })
            .collect();
        if present.len() < 2 {
            continue;
        }
        let rows: Vec<u32> = present.iter().map(|&(bi, _)| states[bi].m).collect();
        let mut series: Vec<f64> = present
            .iter()
            .map(|&(bi, ci)| states[bi].cands[ci].time_us)
            .collect();
        let (spoilt, _) = resolve_spoilt_series(&rows, &mut series, |s, l| {
            let (bs, cs) = present[s];
            let (bl, cl) = present[l];
            let pair = measure_interleaved_us(ctx, 2, iters, |idx| {
                let (bi, ci) = if idx == 0 { (bs, cs) } else { (bl, cl) };
                let st = &states[bi];
                dispatch_decode(st.cands[ci].kind, &st.a, &st.cands[ci].out)
            })?;
            Ok((pair[0], pair[1]))
        })?;
        for ((&(bi, ci), &t), &sp) in present.iter().zip(&series).zip(&spoilt) {
            let cand = &mut states[bi].cands[ci];
            cand.time_us = t;
            cand.effective_gbps = cand.bytes / (t * 1e-6 * 1e9);
            cand.spoilt = sp;
        }
    }

    let mut buckets = Vec::with_capacity(states.len());
    let mut preferred_m1_f16_mode = "single".to_owned();
    for st in states {
        let candidates: Vec<DecodeKernelTiming> = st
            .cands
            .into_iter()
            .map(|c| DecodeKernelTiming {
                mode: c.mode,
                dtype: c.dtype,
                time_us: c.time_us,
                effective_gbps: c.effective_gbps,
                spoilt: c.spoilt,
            })
            .collect();
        let best = candidates
            .iter()
            .min_by(|x, y| {
                x.spoilt
                    .cmp(&y.spoilt)
                    .then_with(|| x.time_us.total_cmp(&y.time_us))
            })
            .ok_or_else(|| {
                CalibrationError::Kernel(format!("no decode candidate ran at M={}", st.m))
            })?;
        let best_f16 = candidates
            .iter()
            .filter(|c| c.dtype == "f16")
            .min_by(|x, y| {
                x.spoilt
                    .cmp(&y.spoilt)
                    .then_with(|| x.time_us.total_cmp(&y.time_us))
            })
            .ok_or_else(|| {
                CalibrationError::Kernel(format!("no usable f16 decode candidate at M={}", st.m))
            })?;

        if st.m == 1 {
            preferred_m1_f16_mode = if best_f16.mode.starts_with("wide") {
                "wide".to_owned()
            } else {
                "single".to_owned()
            };
        }

        buckets.push(DecodeBucketResult {
            m: st.m,
            k,
            n,
            winning_mode: best.mode.clone(),
            winning_f16_mode: best_f16.mode.clone(),
            effective_gbps: best.effective_gbps,
            f16_effective_gbps: best_f16.effective_gbps,
            candidates,
        });
    }

    Ok(DecodeSkinnyCalibration {
        preferred_m1_f16_mode,
        buckets,
    })
}

// ---------------------------------------------------------------------------
// Probe 4: Attention (Flash-Coop 32 vs 64 vs standard) and QKV / GateUp fusion
// ---------------------------------------------------------------------------

/// Required improvement margin (`3%`) for a fused projection to beat separate execution.
const FUSION_WIN_MARGIN: f64 = 1.03;

fn fusion_beats_separate(fused_us: f64, separate_us: f64) -> bool {
    fused_us.is_finite() && separate_us.is_finite() && fused_us * FUSION_WIN_MARGIN < separate_us
}

/// Computes derived Probe 4 summary fields from finalized per-bucket timings.
///
/// Buckets flagged `flash_spoilt` are excluded from global `flash_rows` voting,
/// buckets flagged `qkv_spoilt` are excluded from `qkv_fuse_min_rows` (and have
/// `qkv_fused_wins` cleared), and any bucket with a non-empty
/// `gate_up_spoilt_widths` list is omitted from `gate_up_fuse_max_width_by_rows`.
fn finalize_attention_fusion(
    mut buckets: Vec<AttentionFusionBucket>,
) -> AttentionFusionCalibration {
    let mut gate_up_fuse_max_width_by_rows = BTreeMap::new();
    let mut qkv_fuse_min_rows: Option<u32> = None;
    let mut votes_32 = 0usize;
    let mut votes_64 = 0usize;
    let mut votes_std = 0usize;

    for bucket in &mut buckets {
        bucket.gate_up_spoilt_widths.sort_unstable();
        bucket.gate_up_spoilt_widths.dedup();

        let mut best_flash_us = bucket.flash_standard_us;
        let mut winning_flash_rows = 0u32;
        if let Some(t32) = bucket.flash_coop_32_us {
            if t32 < best_flash_us {
                best_flash_us = t32;
                winning_flash_rows = 32;
            }
        }
        if let Some(t64) = bucket.flash_coop_64_us {
            if t64 < best_flash_us {
                winning_flash_rows = 64;
            }
        }
        bucket.winning_flash_rows = winning_flash_rows;
        if !bucket.flash_spoilt {
            match winning_flash_rows {
                32 => votes_32 += 1,
                64 => votes_64 += 1,
                _ => votes_std += 1,
            }
        }

        if bucket.qkv_spoilt {
            bucket.qkv_fused_wins = false;
        } else {
            bucket.qkv_fused_wins =
                fusion_beats_separate(bucket.qkv_fused_us, bucket.qkv_separate_us);
            if bucket.qkv_fused_wins && qkv_fuse_min_rows.is_none() {
                qkv_fuse_min_rows = Some(bucket.rows);
            }
        }

        // Do not stop at the first loss so non-monotonic widths are evaluated fully.
        let mut max_w = 0u32;
        for &(w, fused_us, sep_us) in [
            Some(bucket.gate_up_narrow),
            Some(bucket.gate_up_wide),
            bucket.gate_up_xwide,
        ]
        .iter()
        .flatten()
        {
            if !bucket.gate_up_spoilt_widths.contains(&w) && fusion_beats_separate(fused_us, sep_us)
            {
                max_w = w;
            }
        }
        bucket.gate_up_max_fuse_width = max_w;
        if bucket.gate_up_spoilt_widths.is_empty() {
            gate_up_fuse_max_width_by_rows.insert(bucket.rows, max_w);
        }
    }

    let flash_rows = if votes_64 >= votes_32 && votes_64 > votes_std {
        64
    } else if votes_32 > votes_std {
        32
    } else {
        0
    };

    AttentionFusionCalibration {
        qkv_fuse_min_rows,
        gate_up_fuse_max_width_by_rows,
        flash_rows,
        flash_coop_preferred: flash_rows > 0,
        buckets,
    }
}

struct GateUpWork {
    g_out: UnifiedTensor,
    u_out: UnifiedTensor,
    act_out: UnifiedTensor,
    d_act: UnifiedTensor,
    dg: UnifiedTensor,
    du: UnifiedTensor,
    dx_sep: UnifiedTensor,
    dx_fused: UnifiedTensor,
    packed_dgu: Option<UnifiedTensor>,
}

impl GateUpWork {
    fn new(
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        rows_usize: usize,
        hidden: usize,
        inter: usize,
    ) -> Self {
        let width = 2 * inter;
        let packs = engine.matmul_fused_takes_coop((rows_usize, width, hidden), true)
            && ComputeEngine::pack_columns_fits(ctx, rows_usize, width);
        Self {
            g_out: UnifiedTensor::empty(ctx, &[rows_usize, inter]),
            u_out: UnifiedTensor::empty(ctx, &[rows_usize, inter]),
            act_out: UnifiedTensor::empty(ctx, &[rows_usize, inter]),
            d_act: non_zero_gpu_tensor(ctx, &[rows_usize, inter], 850 + inter as u64, 0.25),
            dg: UnifiedTensor::empty(ctx, &[rows_usize, inter]),
            du: UnifiedTensor::empty(ctx, &[rows_usize, inter]),
            dx_sep: UnifiedTensor::empty(ctx, &[rows_usize, hidden]),
            dx_fused: UnifiedTensor::empty(ctx, &[rows_usize, hidden]),
            packed_dgu: packs.then(|| UnifiedTensor::empty(ctx, &[rows_usize, width])),
        }
    }

    fn run_separate(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        wg: &UnifiedTensor,
        wu: &UnifiedTensor,
    ) {
        engine.matmul_f16b(ctx, x, wg, &self.g_out);
        engine.matmul_f16b(ctx, x, wu, &self.u_out);
        engine.silu_gate_fused(ctx, &self.g_out, &self.u_out, &self.act_out);
        engine.silu_gate_backward(
            ctx,
            &self.g_out,
            &self.u_out,
            &self.d_act,
            &self.dg,
            &self.du,
        );
        engine.matmul_bt_f16b(ctx, &self.dg, wg, &self.dx_sep);
        engine.matmul_bt_into(ctx, &self.du, wu, &self.dx_sep, Epilogue::ACCUMULATE);
    }

    fn run_fused(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        wgu: &UnifiedTensor,
    ) -> Result<(), CalibrationError> {
        let outs = [&self.g_out, &self.u_out];
        let fwd_gu = FusedSpec {
            a: FusedA::Plain(x),
            b: wgu,
            transposed_b: false,
            out: FusedOut::Split {
                outs: &outs,
                bias: None,
                alpha: 1.0,
            },
        };
        engine
            .matmul_fused_into(ctx, &fwd_gu)
            .map_err(CalibrationError::Kernel)?;
        engine.silu_gate_fused(ctx, &self.g_out, &self.u_out, &self.act_out);
        engine.silu_gate_backward(
            ctx,
            &self.g_out,
            &self.u_out,
            &self.d_act,
            &self.dg,
            &self.du,
        );
        let sources = [&self.dg, &self.du];
        if let Some(packed) = &self.packed_dgu {
            engine
                .pack_columns(ctx, &sources, packed)
                .map_err(CalibrationError::Kernel)?;
        }
        let bwd_gu = FusedSpec {
            a: self
                .packed_dgu
                .as_ref()
                .map_or(FusedA::Sources(&sources), FusedA::Plain),
            b: wgu,
            transposed_b: true,
            out: FusedOut::AlphaBeta {
                out: &self.dx_fused,
                epilogue: Epilogue::STORE,
            },
        };
        engine
            .matmul_fused_into(ctx, &bwd_gu)
            .map_err(CalibrationError::Kernel)
    }
}

type GateUpSeriesResult = (Vec<(u32, f64, f64)>, Vec<bool>);

#[expect(
    clippy::too_many_arguments,
    reason = "times one GateUp width across all row buckets with interleaved turns and spoilt re-measurement"
)]
fn measure_gate_up_width_series(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    rows_list: &[u32],
    xs: &[UnifiedTensor],
    hidden: usize,
    inter: usize,
    iters: usize,
    wg: &UnifiedTensor,
    wu: &UnifiedTensor,
    wgu: &UnifiedTensor,
) -> Result<GateUpSeriesResult, CalibrationError> {
    let width = (2 * inter) as u32;
    let mut pairs = Vec::with_capacity(rows_list.len());
    for (&rows, x) in rows_list.iter().zip(xs) {
        let work = GateUpWork::new(ctx, engine, rows as usize, hidden, inter);
        work.run_separate(ctx, engine, x, wg, wu);
        work.run_fused(ctx, engine, x, wgu)?;
        ctx.try_synchronize()?;
        let medians = measure_interleaved_us(ctx, 2, iters, |idx| {
            if idx == 0 {
                work.run_separate(ctx, engine, x, wg, wu);
                Ok(())
            } else {
                work.run_fused(ctx, engine, x, wgu)
            }
        })?;
        // `(fused_us, separate_us)`
        pairs.push((medians[1], medians[0]));
    }

    let (spoilt, _) = resolve_spoilt_pairs(rows_list, &mut pairs, |small_idx, large_idx| {
        let ws = GateUpWork::new(ctx, engine, rows_list[small_idx] as usize, hidden, inter);
        let wl = GateUpWork::new(ctx, engine, rows_list[large_idx] as usize, hidden, inter);
        let xs_s = &xs[small_idx];
        let xs_l = &xs[large_idx];
        ws.run_separate(ctx, engine, xs_s, wg, wu);
        ws.run_fused(ctx, engine, xs_s, wgu)?;
        wl.run_separate(ctx, engine, xs_l, wg, wu);
        wl.run_fused(ctx, engine, xs_l, wgu)?;
        ctx.try_synchronize()?;
        let medians = measure_interleaved_us(ctx, 4, iters, |idx| match idx {
            0 => {
                ws.run_separate(ctx, engine, xs_s, wg, wu);
                Ok(())
            }
            1 => ws.run_fused(ctx, engine, xs_s, wgu),
            2 => {
                wl.run_separate(ctx, engine, xs_l, wg, wu);
                Ok(())
            }
            _ => wl.run_fused(ctx, engine, xs_l, wgu),
        })?;
        Ok(((medians[1], medians[0]), (medians[3], medians[2])))
    })?;

    let results = pairs
        .into_iter()
        .map(|(fused_us, sep_us)| (width, fused_us, sep_us))
        .collect();
    Ok((results, spoilt))
}

/// RAII guard restoring [`ComputeEngine`]'s flash-coop switch and raw row override.
struct FlashCoopGuard<'a> {
    engine: &'a ComputeEngine,
    was_active: bool,
    was_rows: u32,
}

impl Drop for FlashCoopGuard<'_> {
    fn drop(&mut self) {
        self.engine.set_flash_rows(self.was_rows);
        self.engine.set_flash_coop(self.was_active);
    }
}

/// Probe 4: times Flash-Coop (`32` vs `64` rows) vs standard flash attention
/// and fused vs separate `QKV` and `GateUp` projections across `[256, 512, 1024]`
/// using rotated interleaved turns (`INTERLEAVED_ROUNDS`), checks cross-size
/// monotonicity with single pair re-measurement, and omits persistently spoilt
/// buckets from cached fusion overrides (3% margin).
///
/// # Errors
/// Returns [`CalibrationError`] on GPU execution or kernel dispatch failure.
pub fn probe_attention_and_fusion(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<AttentionFusionCalibration, CalibrationError> {
    let software = ctx.profile().is_software();
    let attn_heads: usize = if software { 1 } else { 8 };
    let head_dim: usize = 64;
    let iters: usize = if software { 1 } else { 4 };

    let hidden: usize = if software { 128 } else { 1024 };
    let q_dim: usize = hidden;
    let kv_dim: usize = if software { 64 } else { 256 };
    let qkv_width: usize = q_dim + 2 * kv_dim;

    let gu_narrow_inter: usize = if software { 128 } else { 1536 };
    let gu_wide_inter: usize = if software { 256 } else { 4096 };
    let gu_xwide_inter: usize = 8192;
    let xwide_env_off = std::env::var_os("FERROTENSOR_CALIBRATE_XWIDE")
        .is_some_and(|v| v.to_string_lossy().trim() == "0");
    let xwide_needed = (1024u64 * (2 * gu_xwide_inter as u64) * 4)
        .max((hidden as u64) * (2 * gu_xwide_inter as u64) * 2);
    let run_xwide = !software
        && !xwide_env_off
        && ctx.profile().max_storage_binding_size >= xwide_needed * 2
        && ctx.profile().max_buffer_size >= xwide_needed * 4;

    let rows_list = &FUSION_ROW_BUCKETS;
    let _guard = FlashCoopGuard {
        engine,
        was_active: engine.flash_coop_active(),
        was_rows: engine.flash_rows_override(),
    };

    // 1. Attention: standard vs Flash-Coop 32 vs Flash-Coop 64 (interleaved per bucket).
    let has_c32 = engine.flash_coop_available();
    let has_c64 = has_c32 && engine.flash_coop_fragment() == 16;
    let flash_bufs: Vec<(UnifiedTensor, UnifiedTensor, UnifiedTensor, UnifiedTensor)> = rows_list
        .iter()
        .map(|&rows| {
            let rows_usize = rows as usize;
            let attn_shape = [1, rows_usize, attn_heads, head_dim];
            let attn_elems = rows_usize * attn_heads * head_dim;
            let q = UnifiedTensor::new(ctx, &deterministic_vec(attn_elems, 801), &attn_shape);
            let k = UnifiedTensor::new(ctx, &deterministic_vec(attn_elems, 802), &attn_shape);
            let v = UnifiedTensor::new(ctx, &deterministic_vec(attn_elems, 803), &attn_shape);
            let attn_out = UnifiedTensor::empty(ctx, &attn_shape);
            (q, k, v, attn_out)
        })
        .collect();

    let run_flash_mode = |bi: usize, mode_rows: u32| {
        let (q, k, v, attn_out) = &flash_bufs[bi];
        if mode_rows == 0 {
            engine.set_flash_coop(false);
        } else {
            engine.set_flash_coop(true);
            engine.set_flash_rows(mode_rows);
        }
        engine.flash_attention_v2(ctx, q, k, v, attn_out, true, 0.0, 0, None);
    };

    let mut flash_modes = vec![0u32];
    if has_c32 {
        flash_modes.push(32);
    }
    if has_c64 {
        flash_modes.push(64);
    }

    let mut flash_std = vec![0.0f64; rows_list.len()];
    let mut flash_c32: Vec<Option<f64>> = vec![None; rows_list.len()];
    let mut flash_c64: Vec<Option<f64>> = vec![None; rows_list.len()];
    let mut flash_spoilt = vec![false; rows_list.len()];

    for bi in 0..rows_list.len() {
        for &mode_rows in &flash_modes {
            run_flash_mode(bi, mode_rows);
        }
        ctx.try_synchronize()?;
        let medians = measure_interleaved_us(ctx, flash_modes.len(), iters, |idx| {
            run_flash_mode(bi, flash_modes[idx]);
            Ok(())
        })?;
        for (&mode_rows, &us) in flash_modes.iter().zip(&medians) {
            match mode_rows {
                0 => flash_std[bi] = us,
                32 => flash_c32[bi] = Some(us),
                64 => flash_c64[bi] = Some(us),
                _ => {}
            }
        }
    }

    // Cross-size monotonicity check for each flash mode across 256 < 512 < 1024.
    let (sp_std, _) = resolve_spoilt_series(rows_list, &mut flash_std, |s, l| {
        let pair = measure_interleaved_us(ctx, 2, iters, |idx| {
            run_flash_mode(if idx == 0 { s } else { l }, 0);
            Ok(())
        })?;
        Ok((pair[0], pair[1]))
    })?;
    for (dst, sp) in flash_spoilt.iter_mut().zip(sp_std) {
        *dst |= sp;
    }
    if has_c32 {
        let mut series: Vec<f64> = flash_c32.iter().map(|v| v.unwrap_or(0.0)).collect();
        let (sp_c32, _) = resolve_spoilt_series(rows_list, &mut series, |s, l| {
            let pair = measure_interleaved_us(ctx, 2, iters, |idx| {
                run_flash_mode(if idx == 0 { s } else { l }, 32);
                Ok(())
            })?;
            Ok((pair[0], pair[1]))
        })?;
        for (slot, us) in flash_c32.iter_mut().zip(series) {
            *slot = Some(us);
        }
        for (dst, sp) in flash_spoilt.iter_mut().zip(sp_c32) {
            *dst |= sp;
        }
    }
    if has_c64 {
        let mut series: Vec<f64> = flash_c64.iter().map(|v| v.unwrap_or(0.0)).collect();
        let (sp_c64, _) = resolve_spoilt_series(rows_list, &mut series, |s, l| {
            let pair = measure_interleaved_us(ctx, 2, iters, |idx| {
                run_flash_mode(if idx == 0 { s } else { l }, 64);
                Ok(())
            })?;
            Ok((pair[0], pair[1]))
        })?;
        for (slot, us) in flash_c64.iter_mut().zip(series) {
            *slot = Some(us);
        }
        for (dst, sp) in flash_spoilt.iter_mut().zip(sp_c64) {
            *dst |= sp;
        }
    }
    drop(flash_bufs);

    // Shared activations `x` across the three row buckets.
    let xs: Vec<UnifiedTensor> = rows_list
        .iter()
        .map(|&rows| {
            UnifiedTensor::new(
                ctx,
                &deterministic_vec((rows as usize) * hidden, 810 + u64::from(rows)),
                &[rows as usize, hidden],
            )
        })
        .collect();

    // 2. QKV: interleaved fused Split vs 3 separate projections + monotonicity check.
    let w_q = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * q_dim, 701),
        &[hidden, q_dim],
    );
    let w_k = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * kv_dim, 702),
        &[hidden, kv_dim],
    );
    let w_v = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * kv_dim, 703),
        &[hidden, kv_dim],
    );
    let w_qkv = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * qkv_width, 704),
        &[hidden, qkv_width],
    );

    let qkv_outs: Vec<(UnifiedTensor, UnifiedTensor, UnifiedTensor)> = rows_list
        .iter()
        .map(|&rows| {
            let r = rows as usize;
            (
                UnifiedTensor::empty(ctx, &[r, q_dim]),
                UnifiedTensor::empty(ctx, &[r, kv_dim]),
                UnifiedTensor::empty(ctx, &[r, kv_dim]),
            )
        })
        .collect();

    let run_qkv_sep = |bi: usize| {
        let (q_out, k_out, v_out) = &qkv_outs[bi];
        engine.matmul_f16b(ctx, &xs[bi], &w_q, q_out);
        engine.matmul_f16b(ctx, &xs[bi], &w_k, k_out);
        engine.matmul_f16b(ctx, &xs[bi], &w_v, v_out);
    };
    let run_qkv_fused = |bi: usize| -> Result<(), CalibrationError> {
        let (q_out, k_out, v_out) = &qkv_outs[bi];
        let outs = [q_out, k_out, v_out];
        let spec = FusedSpec {
            a: FusedA::Plain(&xs[bi]),
            b: &w_qkv,
            transposed_b: false,
            out: FusedOut::Split {
                outs: &outs,
                bias: None,
                alpha: 1.0,
            },
        };
        engine
            .matmul_fused_into(ctx, &spec)
            .map_err(CalibrationError::Kernel)
    };

    let mut qkv_pairs = Vec::with_capacity(rows_list.len());
    for bi in 0..rows_list.len() {
        run_qkv_sep(bi);
        run_qkv_fused(bi)?;
        ctx.try_synchronize()?;
        let medians = measure_interleaved_us(ctx, 2, iters, |idx| {
            if idx == 0 {
                run_qkv_sep(bi);
                Ok(())
            } else {
                run_qkv_fused(bi)
            }
        })?;
        qkv_pairs.push((medians[1], medians[0]));
    }
    let (qkv_spoilt, _) = resolve_spoilt_pairs(rows_list, &mut qkv_pairs, |s, l| {
        let medians = measure_interleaved_us(ctx, 4, iters, |idx| match idx {
            0 => {
                run_qkv_sep(s);
                Ok(())
            }
            1 => run_qkv_fused(s),
            2 => {
                run_qkv_sep(l);
                Ok(())
            }
            _ => run_qkv_fused(l),
        })?;
        Ok(((medians[1], medians[0]), (medians[3], medians[2])))
    })?;
    drop(qkv_outs);
    drop(w_q);
    drop(w_k);
    drop(w_v);
    drop(w_qkv);

    // 3. GateUp narrow and wide widths across the three row buckets.
    let w_gn = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * gu_narrow_inter, 711),
        &[hidden, gu_narrow_inter],
    );
    let w_un = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * gu_narrow_inter, 712),
        &[hidden, gu_narrow_inter],
    );
    let w_gun = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * (2 * gu_narrow_inter), 713),
        &[hidden, 2 * gu_narrow_inter],
    );
    let (narrow_res, narrow_spoilt) = measure_gate_up_width_series(
        ctx,
        engine,
        rows_list,
        &xs,
        hidden,
        gu_narrow_inter,
        iters,
        &w_gn,
        &w_un,
        &w_gun,
    )?;
    drop(w_gn);
    drop(w_un);
    drop(w_gun);

    let w_gw = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * gu_wide_inter, 721),
        &[hidden, gu_wide_inter],
    );
    let w_uw = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * gu_wide_inter, 722),
        &[hidden, gu_wide_inter],
    );
    let w_guw = UnifiedTensor::from_f32_as_f16(
        ctx,
        &deterministic_vec(hidden * (2 * gu_wide_inter), 723),
        &[hidden, 2 * gu_wide_inter],
    );
    let (wide_res, wide_spoilt) = measure_gate_up_width_series(
        ctx,
        engine,
        rows_list,
        &xs,
        hidden,
        gu_wide_inter,
        iters,
        &w_gw,
        &w_uw,
        &w_guw,
    )?;
    drop(w_gw);
    drop(w_uw);
    drop(w_guw);

    let mut buckets: Vec<AttentionFusionBucket> = (0..rows_list.len())
        .map(|bi| {
            let mut spoilt_widths = Vec::new();
            if narrow_spoilt[bi] {
                spoilt_widths.push(narrow_res[bi].0);
            }
            if wide_spoilt[bi] {
                spoilt_widths.push(wide_res[bi].0);
            }
            AttentionFusionBucket {
                rows: rows_list[bi],
                flash_standard_us: flash_std[bi],
                flash_coop_32_us: flash_c32[bi],
                flash_coop_64_us: flash_c64[bi],
                winning_flash_rows: 0,
                qkv_fused_us: qkv_pairs[bi].0,
                qkv_separate_us: qkv_pairs[bi].1,
                qkv_fused_wins: false,
                gate_up_narrow: narrow_res[bi],
                gate_up_wide: wide_res[bi],
                gate_up_xwide: None,
                gate_up_max_fuse_width: 0,
                flash_spoilt: flash_spoilt[bi],
                qkv_spoilt: qkv_spoilt[bi],
                gate_up_spoilt_widths: spoilt_widths,
            }
        })
        .collect();

    if run_xwide {
        let xwide_alloc = ctx.catch_errors(|| {
            let w_gxw = UnifiedTensor::from_f32_as_f16(
                ctx,
                &deterministic_vec(hidden * gu_xwide_inter, 731),
                &[hidden, gu_xwide_inter],
            );
            let w_uxw = UnifiedTensor::from_f32_as_f16(
                ctx,
                &deterministic_vec(hidden * gu_xwide_inter, 732),
                &[hidden, gu_xwide_inter],
            );
            let w_guxw = UnifiedTensor::from_f32_as_f16(
                ctx,
                &deterministic_vec(hidden * (2 * gu_xwide_inter), 733),
                &[hidden, 2 * gu_xwide_inter],
            );
            (w_gxw, w_uxw, w_guxw)
        });
        match xwide_alloc {
            Ok((w_gxw, w_uxw, w_guxw)) => {
                match measure_gate_up_width_series(
                    ctx,
                    engine,
                    rows_list,
                    &xs,
                    hidden,
                    gu_xwide_inter,
                    iters,
                    &w_gxw,
                    &w_uxw,
                    &w_guxw,
                ) {
                    Ok((xw_res, xw_spoilt)) => {
                        for ((bucket, res), sp) in buckets.iter_mut().zip(xw_res).zip(xw_spoilt) {
                            bucket.gate_up_xwide = Some(res);
                            if sp {
                                bucket.gate_up_spoilt_widths.push(res.0);
                            }
                        }
                    }
                    Err(err) => {
                        log::warn!("skipping extra-wide GateUp probe: {err}");
                    }
                }
            }
            Err(err) => {
                log::warn!("skipping extra-wide GateUp allocation: {err}");
            }
        }
    }

    Ok(finalize_attention_fusion(buckets))
}

// ---------------------------------------------------------------------------
// Probe 5: Multi-card sequential end-to-end inter-card exchange (12 KB & 1 MB)
// ---------------------------------------------------------------------------

const EXCHANGE_RESET_PERIOD: usize = 4_096;

/// Returns the bounded step count since the last periodic reset (`1..=EXCHANGE_RESET_PERIOD`)
/// so `x0 + effective_rounds * delta` remains bit-exact in `f32` for any iteration count.
const fn exchange_effective_rounds(total_rounds: usize) -> usize {
    if total_rounds == 0 {
        0
    } else {
        ((total_rounds - 1) % EXCHANGE_RESET_PERIOD) + 1
    }
}

/// Runs one payload size (`elems` `f32` values) of Probe 5 across two
/// independent GPU contexts and verifies exact numerical parity on Card B.
fn run_exchange_payload(
    (ctx_a, engine_a): (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    (ctx_b, engine_b): (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    elems: usize,
    iterations: usize,
) -> Result<(f64, f64, f64, f64), CalibrationError> {
    let bytes = (elems * 4) as u64;
    // Exact dyadic values (multiples of 2^-10) with periodic reset every 4096
    // rounds keep `f32` sums bit-exact for arbitrary `--exchange-iters`.
    let x0: Vec<f32> = (0..elems)
        .map(|i| (((i % 256) as f32) - 128.0) / 256.0)
        .collect();
    let delta: Vec<f32> = (0..elems)
        .map(|i| ((((i * 7 + 3) % 16) as f32) - 8.0) / 1024.0)
        .collect();
    let bias: Vec<f32> = (0..elems)
        .map(|i| ((((i * 13 + 5) % 32) as f32) - 16.0) / 1024.0)
        .collect();

    let a_buf0 = UnifiedTensor::new(ctx_a, &x0, &[elems]);
    let a_buf1 = UnifiedTensor::empty(ctx_a, &[elems]);
    let a_delta = UnifiedTensor::new(ctx_a, &delta, &[elems]);
    let total_rounds = EXCHANGE_WARMUP_ITERS + iterations;
    let a_x0 =
        (total_rounds > EXCHANGE_RESET_PERIOD).then(|| UnifiedTensor::new(ctx_a, &x0, &[elems]));
    let readback_a = ctx_a.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe5_persistent_readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let b_recv = UnifiedTensor::empty(ctx_b, &[elems]);
    let b_bias = UnifiedTensor::new(ctx_b, &bias, &[elems]);
    let b_out = UnifiedTensor::empty(ctx_b, &[elems]);

    // Ensure initial uploads settle before measuring.
    ctx_a.try_synchronize()?;
    ctx_b.try_synchronize()?;

    let mut samples_us = Vec::with_capacity(iterations);

    for round in 0..total_rounds {
        let (a_curr, a_next) = if round.is_multiple_of(2) {
            (&a_buf0, &a_buf1)
        } else {
            (&a_buf1, &a_buf0)
        };

        let round_start = Instant::now();

        // 1. Producer kernel on Card A transforms the payload buffer.
        engine_a.add(ctx_a, a_curr, &a_delta, a_next);
        // 2. Copy producer output into persistent host-mapped readback buffer.
        ctx_a.record(|encoder| {
            encoder.copy_buffer_to_buffer(a_next.buffer(), 0, &readback_a, 0, bytes);
        });
        ctx_a.flush();

        // 3. Map and sync readback buffer on Card A.
        let slice = readback_a.slice(..);
        let view = crate::tensor::map_for_read(ctx_a, &slice)?;

        // 4. Upload payload bytes to Card B through persistent upload staging.
        ctx_b
            .upload_staged(b_recv.buffer(), 0, &view)
            .map_err(CalibrationError::Kernel)?;
        drop(view);
        readback_a.unmap();

        // 5. Dependent consumer kernel on Card B reads transferred buffer and writes output.
        engine_b.add(ctx_b, &b_recv, &b_bias, &b_out);
        ctx_b.try_synchronize()?;

        let elapsed_us = round_start.elapsed().as_secs_f64() * 1e6;
        if round >= EXCHANGE_WARMUP_ITERS {
            samples_us.push(elapsed_us);
        }

        // Reset producer buffer outside the timed interval so sums never drift in f32.
        if round + 1 < total_rounds && (round + 1).is_multiple_of(EXCHANGE_RESET_PERIOD) {
            if let Some(x0_ref) = &a_x0 {
                ctx_a.copy_buffer_range(x0_ref.buffer(), 0, a_next.buffer(), 0, bytes);
                ctx_a.try_synchronize()?;
            }
        }
    }

    // Verify final Card B output against exact host reference (zero silent corruption).
    let got = pollster::block_on(b_out.to_vec(ctx_b))?;
    if got.len() != elems {
        return Err(CalibrationError::VerificationFailed(format!(
            "probe 5 Card B output length {} != expected {elems}",
            got.len()
        )));
    }
    let rounds_f = exchange_effective_rounds(total_rounds) as f64;
    for i in 0..elems {
        let want = f64::from(x0[i]) + rounds_f * f64::from(delta[i]) + f64::from(bias[i]);
        let g = got[i];
        let err = (f64::from(g) - want).abs();
        if !g.is_finite() || err > 1e-4 {
            return Err(CalibrationError::VerificationFailed(format!(
                "probe 5 payload {elems} elems mismatch at index {i}: got {g}, want {want} (err {err:.3e})"
            )));
        }
    }

    let stats = latency_stats(&samples_us).ok_or_else(|| {
        CalibrationError::VerificationFailed("probe 5 produced invalid latency samples".to_owned())
    })?;
    Ok(stats)
}

/// Maps two `MAP_READ` slices concurrently using non-blocking `PollType::Poll`
/// spin polling on both contexts, returning both views and the elapsed spin
/// duration in microseconds.
fn map_pair_for_read<'a, 'b>(
    ctx_a: &WgpuContext,
    slice_a: &'a wgpu::BufferSlice<'a>,
    ctx_b: &WgpuContext,
    slice_b: &'b wgpu::BufferSlice<'b>,
) -> Result<(wgpu::BufferView, wgpu::BufferView, f64), ReadbackError> {
    use std::sync::atomic::Ordering;

    let state_a = crate::tensor::request_map(ctx_a, slice_a);
    let state_b = crate::tensor::request_map(ctx_b, slice_b);
    let spin_us = ctx_a.spin_poll_pair_until_us(
        ctx_b,
        || state_a.load(Ordering::Acquire) != 0,
        || state_b.load(Ordering::Acquire) != 0,
    )?;
    if state_a.load(Ordering::Acquire) == crate::tensor::MAP_FAILED
        || state_b.load(Ordering::Acquire) == crate::tensor::MAP_FAILED
    {
        return Err(ReadbackError::Map(wgpu::BufferAsyncError));
    }
    let view_a = slice_a.get_mapped_range().map_err(ReadbackError::Range)?;
    let view_b = slice_b.get_mapped_range().map_err(ReadbackError::Range)?;
    Ok((view_a, view_b, spin_us))
}

/// Runs one payload size (`elems` `f32` values) in simultaneous bidirectional
/// `A <-> B` mode without a trailing `try_synchronize()` inside the timed loop,
/// syncing once at the end and verifying exact numerical parity on both cards.
fn run_exchange_payload_bidirectional(
    (ctx_a, engine_a): (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    (ctx_b, engine_b): (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    elems: usize,
    iterations: usize,
) -> Result<(f64, f64, f64, f64, f64), CalibrationError> {
    let bytes = (elems * 4) as u64;
    // Distinct exact dyadic inputs per direction so accidental self-loops or swaps fail parity.
    let x0_a: Vec<f32> = (0..elems)
        .map(|i| (((i % 256) as f32) - 128.0) / 256.0)
        .collect();
    let delta_a: Vec<f32> = (0..elems)
        .map(|i| ((((i * 7 + 3) % 16) as f32) - 8.0) / 1024.0)
        .collect();
    let bias_a: Vec<f32> = (0..elems)
        .map(|i| ((((i * 11 + 1) % 32) as f32) - 16.0) / 1024.0)
        .collect();

    let x0_b: Vec<f32> = (0..elems)
        .map(|i| ((((i * 3 + 17) % 256) as f32) - 128.0) / 256.0)
        .collect();
    let delta_b: Vec<f32> = (0..elems)
        .map(|i| ((((i * 5 + 9) % 16) as f32) - 8.0) / 1024.0)
        .collect();
    let bias_b: Vec<f32> = (0..elems)
        .map(|i| ((((i * 13 + 5) % 32) as f32) - 16.0) / 1024.0)
        .collect();

    let total_rounds = EXCHANGE_WARMUP_ITERS + iterations;
    let a_buf0 = UnifiedTensor::new(ctx_a, &x0_a, &[elems]);
    let a_buf1 = UnifiedTensor::empty(ctx_a, &[elems]);
    let a_delta = UnifiedTensor::new(ctx_a, &delta_a, &[elems]);
    let a_x0 =
        (total_rounds > EXCHANGE_RESET_PERIOD).then(|| UnifiedTensor::new(ctx_a, &x0_a, &[elems]));
    let readback_a = ctx_a.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe5_bidir_readback_a"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let a_recv = UnifiedTensor::empty(ctx_a, &[elems]);
    let a_bias = UnifiedTensor::new(ctx_a, &bias_a, &[elems]);
    let a_out = UnifiedTensor::empty(ctx_a, &[elems]);

    let b_buf0 = UnifiedTensor::new(ctx_b, &x0_b, &[elems]);
    let b_buf1 = UnifiedTensor::empty(ctx_b, &[elems]);
    let b_delta = UnifiedTensor::new(ctx_b, &delta_b, &[elems]);
    let b_x0 =
        (total_rounds > EXCHANGE_RESET_PERIOD).then(|| UnifiedTensor::new(ctx_b, &x0_b, &[elems]));
    let readback_b = ctx_b.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe5_bidir_readback_b"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b_recv = UnifiedTensor::empty(ctx_b, &[elems]);
    let b_bias = UnifiedTensor::new(ctx_b, &bias_b, &[elems]);
    let b_out = UnifiedTensor::empty(ctx_b, &[elems]);

    ctx_a.try_synchronize()?;
    ctx_b.try_synchronize()?;

    let mut samples_us = Vec::with_capacity(iterations);
    let mut spin_samples_us = Vec::with_capacity(iterations);

    for round in 0..total_rounds {
        let (a_curr, a_next) = if round.is_multiple_of(2) {
            (&a_buf0, &a_buf1)
        } else {
            (&a_buf1, &a_buf0)
        };
        let (b_curr, b_next) = if round.is_multiple_of(2) {
            (&b_buf0, &b_buf1)
        } else {
            (&b_buf1, &b_buf0)
        };

        let round_start = Instant::now();

        // 1. Producer kernels + copy to persistent readback buffers on both cards simultaneously.
        engine_a.add(ctx_a, a_curr, &a_delta, a_next);
        ctx_a.record(|encoder| {
            encoder.copy_buffer_to_buffer(a_next.buffer(), 0, &readback_a, 0, bytes);
        });
        ctx_a.flush();

        engine_b.add(ctx_b, b_curr, &b_delta, b_next);
        ctx_b.record(|encoder| {
            encoder.copy_buffer_to_buffer(b_next.buffer(), 0, &readback_b, 0, bytes);
        });
        ctx_b.flush();

        // 2. Simultaneously map both readback buffers via short non-blocking spin poll.
        let slice_a = readback_a.slice(..);
        let slice_b = readback_b.slice(..);
        let (view_a, view_b, spin_us) = map_pair_for_read(ctx_a, &slice_a, ctx_b, &slice_b)?;

        // 3. Cross-upload A -> B and B -> A via persistent upload staging.
        ctx_b
            .upload_staged(b_recv.buffer(), 0, &view_a)
            .map_err(CalibrationError::Kernel)?;
        ctx_a
            .upload_staged(a_recv.buffer(), 0, &view_b)
            .map_err(CalibrationError::Kernel)?;
        drop(view_a);
        drop(view_b);
        readback_a.unmap();
        readback_b.unmap();

        // 4. Dependent consumer kernels on both cards without a trailing `try_synchronize()`.
        engine_a.add(ctx_a, &a_recv, &a_bias, &a_out);
        engine_b.add(ctx_b, &b_recv, &b_bias, &b_out);
        ctx_a.flush();
        ctx_b.flush();

        let elapsed_us = round_start.elapsed().as_secs_f64() * 1e6;
        if round >= EXCHANGE_WARMUP_ITERS {
            samples_us.push(elapsed_us);
            spin_samples_us.push(spin_us);
        }

        if round + 1 < total_rounds && (round + 1).is_multiple_of(EXCHANGE_RESET_PERIOD) {
            if let (Some(ax0), Some(bx0)) = (&a_x0, &b_x0) {
                ctx_a.copy_buffer_range(ax0.buffer(), 0, a_next.buffer(), 0, bytes);
                ctx_b.copy_buffer_range(bx0.buffer(), 0, b_next.buffer(), 0, bytes);
                ctx_a.try_synchronize()?;
                ctx_b.try_synchronize()?;
            }
        }
    }

    // Sync once at the end of the bidirectional batch before verifying both outputs.
    ctx_a.try_synchronize()?;
    ctx_b.try_synchronize()?;

    let got_a = pollster::block_on(a_out.to_vec(ctx_a))?;
    let got_b = pollster::block_on(b_out.to_vec(ctx_b))?;
    if got_a.len() != elems || got_b.len() != elems {
        return Err(CalibrationError::VerificationFailed(format!(
            "probe 5 bidirectional output lengths ({}, {}) != expected {elems}",
            got_a.len(),
            got_b.len()
        )));
    }
    let rounds_f = exchange_effective_rounds(total_rounds) as f64;
    for i in 0..elems {
        let want_a = f64::from(x0_b[i]) + rounds_f * f64::from(delta_b[i]) + f64::from(bias_a[i]);
        let ga = got_a[i];
        let err_a = (f64::from(ga) - want_a).abs();
        if !ga.is_finite() || err_a > 1e-4 {
            return Err(CalibrationError::VerificationFailed(format!(
                "probe 5 bidirectional payload {elems} Card A mismatch at index {i}: got {ga}, want {want_a} (err {err_a:.3e})"
            )));
        }
        let want_b = f64::from(x0_a[i]) + rounds_f * f64::from(delta_a[i]) + f64::from(bias_b[i]);
        let gb = got_b[i];
        let err_b = (f64::from(gb) - want_b).abs();
        if !gb.is_finite() || err_b > 1e-4 {
            return Err(CalibrationError::VerificationFailed(format!(
                "probe 5 bidirectional payload {elems} Card B mismatch at index {i}: got {gb}, want {want_b} (err {err_b:.3e})"
            )));
        }
    }

    let (min, med, p95, max) = latency_stats(&samples_us).ok_or_else(|| {
        CalibrationError::VerificationFailed(
            "probe 5 bidirectional produced invalid latency samples".to_owned(),
        )
    })?;
    let (_, spin_med, _, _) = latency_stats(&spin_samples_us).ok_or_else(|| {
        CalibrationError::VerificationFailed(
            "probe 5 bidirectional produced invalid spin-poll samples".to_owned(),
        )
    })?;
    Ok((min, med, p95, max, spin_med))
}

/// Probe 5: measures end-to-end inter-card sequential exchange latency across
/// two independent GPU contexts for both `12 KB` (`3,072` `f32`) and `1 MB`
/// (`262,144` `f32`) payloads, verifying Card B's consumer output against an
/// exact host reference.
///
/// # Errors
/// Returns [`CalibrationError::InvalidInput`] when `iterations == 0`,
/// [`CalibrationError::VerificationFailed`] on any numerical mismatch, or
/// [`CalibrationError::Readback`] / [`CalibrationError::Kernel`] on GPU failure.
pub fn probe_multi_card_exchange(
    rank_a: (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    rank_b: (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    iterations: usize,
) -> Result<MultiCardExchange, CalibrationError> {
    probe_multi_card_exchange_with_mode(rank_a, rank_b, iterations, false)
}

/// Probe 5 with selectable sequential (`bidirectional = false`) or simultaneous
/// bidirectional `A <-> B` (`bidirectional = true`) exchange mode.
///
/// Bidirectional mode runs both directions simultaneously without a trailing
/// per-round `try_synchronize()`, spin-polls both `MAP_READ` buffers via
/// `PollType::Poll`, reports `MAPPABLE_PRIMARY_BUFFERS` exposure on the
/// adapters, and verifies both Card A and Card B outputs after syncing once.
///
/// # Errors
/// Returns [`CalibrationError::InvalidInput`] when `iterations == 0`,
/// [`CalibrationError::VerificationFailed`] on any numerical mismatch, or
/// [`CalibrationError::Readback`] / [`CalibrationError::Kernel`] on GPU failure.
pub fn probe_multi_card_exchange_with_mode(
    rank_a: (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    rank_b: (&Arc<WgpuContext>, &Arc<ComputeEngine>),
    iterations: usize,
    bidirectional: bool,
) -> Result<MultiCardExchange, CalibrationError> {
    if iterations == 0 {
        return Err(CalibrationError::InvalidInput(
            "exchange iterations must be at least 1".to_owned(),
        ));
    }

    let mappable_primary_buffers = rank_a
        .0
        .adapter
        .features()
        .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS)
        && rank_b
            .0
            .adapter
            .features()
            .contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);

    let (
        (min_12k, med_12k, p95_12k, max_12k),
        (min_1m, med_1m, p95_1m, max_1m),
        spin_poll_us,
        bytes_per_round_1m,
    ) = if bidirectional {
        let (min_12k, med_12k, p95_12k, max_12k, spin_12k) =
            run_exchange_payload_bidirectional(rank_a, rank_b, EXCHANGE_12KB_ELEMS, iterations)?;
        let (min_1m, med_1m, p95_1m, max_1m, spin_1m) =
            run_exchange_payload_bidirectional(rank_a, rank_b, EXCHANGE_1MB_ELEMS, iterations)?;
        (
            (min_12k, med_12k, p95_12k, max_12k),
            (min_1m, med_1m, p95_1m, max_1m),
            Some(spin_12k.midpoint(spin_1m)),
            (EXCHANGE_1MB_ELEMS * 4 * 2) as f64,
        )
    } else {
        let s12 = run_exchange_payload(rank_a, rank_b, EXCHANGE_12KB_ELEMS, iterations)?;
        let s1m = run_exchange_payload(rank_a, rank_b, EXCHANGE_1MB_ELEMS, iterations)?;
        (s12, s1m, None, (EXCHANGE_1MB_ELEMS * 4) as f64)
    };

    let exchange_1mb_gbps = bytes_per_round_1m / (med_1m * 1e-6 * 1e9);

    Ok(MultiCardExchange {
        card_a: card_label(rank_a.0),
        card_b: card_label(rank_b.0),
        distinct_devices: crate::context::are_distinct_devices(rank_a.0, rank_b.0),
        iterations,
        warmup_iterations: EXCHANGE_WARMUP_ITERS,
        exchange_12kb_median_us: med_12k,
        exchange_12kb_min_us: min_12k,
        exchange_12kb_p95_us: p95_12k,
        exchange_12kb_max_us: max_12k,
        exchange_1mb_median_us: med_1m,
        exchange_1mb_min_us: min_1m,
        exchange_1mb_p95_us: p95_1m,
        exchange_1mb_max_us: max_1m,
        exchange_1mb_gbps,
        verified: true,
        bidirectional,
        mappable_primary_buffers,
        spin_poll_us,
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn sample_calibration(key: &CalibrationKey) -> HardwareCalibration {
        let mut gu = BTreeMap::new();
        gu.insert(256, 8192);
        gu.insert(512, 8192);
        gu.insert(1024, 3072);
        let matrix_buckets = MATRIX_CORE_ROW_BUCKETS
            .into_iter()
            .map(|m_bucket| MatmulBucketResult {
                m_bucket,
                k: 1024,
                n: 1024,
                winning_kernel: "64x64/w32x32/k32/db/pf".to_owned(),
                winning_split: 1,
                time_us: 12.5,
                achieved_tflops: 42.9,
                sol_lower_bound_us: 6.99,
                candidates_timed: 5,
                candidates_pruned: 0,
                max_abs_err: 2.5e-5,
                verified: true,
                spoilt: false,
            })
            .collect();
        let decode_buckets = [1u32, 4, 16]
            .into_iter()
            .map(|m| DecodeBucketResult {
                m,
                k: 2048,
                n: 4096,
                winning_mode: "wide".to_owned(),
                winning_f16_mode: "wide".to_owned(),
                effective_gbps: 520.0,
                f16_effective_gbps: 520.0,
                candidates: vec![DecodeKernelTiming {
                    mode: "wide".to_owned(),
                    dtype: "f16".to_owned(),
                    time_us: 32.3,
                    effective_gbps: 520.0,
                    spoilt: false,
                }],
            })
            .collect();
        let fusion_buckets = [(256u32, 8192u32), (512, 8192), (1024, 3072)]
            .into_iter()
            .map(|(rows, max_w)| AttentionFusionBucket {
                rows,
                flash_standard_us: 120.5,
                flash_coop_32_us: Some(45.25),
                flash_coop_64_us: Some(51.75),
                winning_flash_rows: 32,
                qkv_fused_us: 80.125,
                qkv_separate_us: 95.5,
                qkv_fused_wins: true,
                gate_up_narrow: (3072, 110.0, 125.0),
                gate_up_wide: (8192, 260.0, if max_w >= 8192 { 275.0 } else { 250.0 }),
                gate_up_xwide: Some((16384, 590.0, 540.0)),
                gate_up_max_fuse_width: max_w,
                flash_spoilt: false,
                qkv_spoilt: false,
                gate_up_spoilt_widths: Vec::new(),
            })
            .collect();
        HardwareCalibration {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            ferrotensor_version: env!("CARGO_PKG_VERSION").to_owned(),
            adapter_name: key.adapter_name.clone(),
            vendor_id: key.vendor_id,
            device_id: key.device_id,
            driver: key.driver.clone(),
            backend: key.backend.clone(),
            memory_roofline: MemoryRoofline {
                vram_gbps: 600.123456789,
                l2_gbps: 1800.5,
                reduction_gbps: 450.25,
                reduction_gelem_per_s: 112.5625,
                subgroup_size: Some(32),
                large_buffer_bytes: 64 << 20,
                l2_buffer_bytes: 1 << 20,
            },
            matrix_cores: MatrixCoresCalibration {
                coop_available: true,
                peak_tflops: 85.125,
                buckets: matrix_buckets,
            },
            decode_skinny: DecodeSkinnyCalibration {
                preferred_m1_f16_mode: "wide".to_owned(),
                buckets: decode_buckets,
            },
            attention_fusion: AttentionFusionCalibration {
                qkv_fuse_min_rows: Some(256),
                gate_up_fuse_max_width_by_rows: gu,
                flash_rows: 32,
                flash_coop_preferred: true,
                buckets: fusion_buckets,
            },
            multi_card_exchange: Some(MultiCardExchange {
                card_a: "NVIDIA RTX PRO 4500|0000:41:00.0|000010de|00002bb1|drv|info|Vulkan"
                    .to_owned(),
                card_b: "NVIDIA RTX PRO 4500|0000:42:00.0|000010de|00002bb1|drv|info|Vulkan"
                    .to_owned(),
                distinct_devices: true,
                iterations: 1000,
                warmup_iterations: 20,
                exchange_12kb_median_us: 145.5,
                exchange_12kb_min_us: 120.25,
                exchange_12kb_p95_us: 179.75,
                exchange_12kb_max_us: 240.0,
                exchange_1mb_median_us: 320.125,
                exchange_1mb_min_us: 290.0,
                exchange_1mb_p95_us: 380.5,
                exchange_1mb_max_us: 450.25,
                exchange_1mb_gbps: 3.2755,
                verified: true,
                bidirectional: false,
                mappable_primary_buffers: false,
                spin_poll_us: None,
            }),
            calibration_seconds: 3.4,
        }
    }

    #[test]
    fn calibrate_mode_env_parsing_covers_off_auto_and_on() {
        assert_eq!(CalibrateMode::from_env_value(None), CalibrateMode::Auto);
        assert_eq!(CalibrateMode::from_env_value(Some("")), CalibrateMode::Auto);
        assert_eq!(
            CalibrateMode::from_env_value(Some("auto")),
            CalibrateMode::Auto
        );
        assert_eq!(CalibrateMode::from_env_value(Some("0")), CalibrateMode::Off);
        assert_eq!(
            CalibrateMode::from_env_value(Some(" OFF ")),
            CalibrateMode::Off
        );
        assert_eq!(CalibrateMode::from_env_value(Some("1")), CalibrateMode::On);
        assert_eq!(CalibrateMode::from_env_value(Some("on")), CalibrateMode::On);
    }

    #[test]
    fn cache_path_follows_env_and_sits_beside_autotune_cache() {
        let make_env = |pairs: &'static [(&str, &str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| OsString::from(v))
            }
        };

        let direct = make_env(&[
            (CALIBRATE_CACHE_ENV, "/tmp/custom-cal.txt"),
            ("FERROTENSOR_AUTOTUNE_CACHE", "/tmp/other/autotune.txt"),
            ("HOME", "/home/u"),
        ]);
        assert_eq!(
            resolve_cache_path(&direct, false, false),
            Some(PathBuf::from("/tmp/custom-cal.txt"))
        );

        let beside_autotune = make_env(&[
            ("FERROTENSOR_AUTOTUNE_CACHE", "/var/cache/ft/autotune.txt"),
            ("HOME", "/home/u"),
        ]);
        assert_eq!(
            resolve_cache_path(&beside_autotune, false, false),
            Some(PathBuf::from("/var/cache/ft/calibrate.txt"))
        );

        let collision = make_env(&[
            ("FERROTENSOR_AUTOTUNE_CACHE", "/tmp/calibrate.txt"),
            ("HOME", "/home/u"),
        ]);
        assert_eq!(
            resolve_cache_path(&collision, false, false),
            Some(PathBuf::from("/tmp/hardware-calibration.txt"))
        );

        let xdg = make_env(&[("XDG_CACHE_HOME", "/xdg"), ("HOME", "/home/u")]);
        assert_eq!(
            resolve_cache_path(&xdg, false, false),
            Some(PathBuf::from("/xdg/ferrotensor/calibrate.txt"))
        );

        let linux_home = make_env(&[("HOME", "/home/u")]);
        assert_eq!(
            resolve_cache_path(&linux_home, false, false),
            Some(PathBuf::from("/home/u/.cache/ferrotensor/calibrate.txt"))
        );
        assert_eq!(
            resolve_cache_path(&linux_home, false, true),
            Some(PathBuf::from(
                "/home/u/Library/Caches/ferrotensor/calibrate.txt"
            ))
        );

        let windows = make_env(&[("LOCALAPPDATA", "C:/Users/u/AppData/Local")]);
        assert_eq!(
            resolve_cache_path(&windows, true, false),
            Some(PathBuf::from(
                "C:/Users/u/AppData/Local/ferrotensor/calibrate.txt"
            ))
        );
        assert_eq!(resolve_cache_path(&make_env(&[]), false, false), None);
    }

    #[test]
    fn calibration_cache_round_trips_and_rejects_mismatched_adapter_device_version_or_schema() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-calibrate-cache-{}",
            std::process::id()
        ));
        let path = dir.join("calibrate.txt");
        let key = CalibrationKey {
            adapter_name: "NVIDIA RTX PRO 6000".to_owned(),
            vendor_id: 0x10de,
            device_id: 0x2bb1,
            driver: "NVIDIA 570.124".to_owned(),
            backend: "Vulkan".to_owned(),
        };
        let cal = sample_calibration(&key);
        save_calibration_cache(&path, &cal).expect("save calibration");

        let loaded = load_calibration_cache(&path, &key).expect("load calibration");
        assert_eq!(loaded, cal);

        let other_driver = CalibrationKey {
            driver: "NVIDIA 575.00".to_owned(),
            ..key.clone()
        };
        assert_eq!(load_calibration_cache(&path, &other_driver), None);

        let other_device = CalibrationKey {
            device_id: 0x2bb2,
            ..key.clone()
        };
        assert_eq!(load_calibration_cache(&path, &other_device), None);

        let mut bad_version = cal.clone();
        bad_version.ferrotensor_version = "0.0.0-old".to_owned();
        save_calibration_cache(&path, &bad_version).expect("save mismatched version");
        assert_eq!(load_calibration_cache(&path, &key), None);

        let mut bad_schema = cal.clone();
        bad_schema.schema_version = CALIBRATION_SCHEMA_VERSION + 1;
        save_calibration_cache(&path, &bad_schema).expect("save mismatched schema");
        assert_eq!(load_calibration_cache(&path, &key), None);

        // Losslessly percent-encoded identity components distinguish delimiters from spaces.
        assert_ne!(identity_component("GPU;A"), identity_component("GPU A"));
        assert_ne!(identity_component("GPU\tA"), identity_component("GPU A"));
        assert_ne!(identity_component("GPU\nA"), identity_component("GPU A"));
        assert_ne!(
            format!(
                "{}|{}",
                identity_component("Mesa"),
                identity_component("RADV 25")
            ),
            format!(
                "{}|{}",
                identity_component("Mesa RADV"),
                identity_component("25")
            ),
        );
        let encoded_key = CalibrationKey {
            adapter_name: format!(
                "{}|{}",
                identity_component("GPU;tab\tname\n"),
                identity_component("0000:41:00.0")
            ),
            driver: format!(
                "{}|{}",
                identity_component("drv;1"),
                identity_component("2\r\n3")
            ),
            ..key.clone()
        };
        let encoded_cal = sample_calibration(&encoded_key);
        save_calibration_cache(&path, &encoded_cal).expect("save encoded strings");
        assert_eq!(
            load_calibration_cache(&path, &encoded_key),
            Some(encoded_cal)
        );

        // Writer rejects non-finite calibration before touching the existing cache file.
        let mut nan_cal = cal.clone();
        nan_cal.memory_roofline.vram_gbps = f64::NAN;
        assert!(save_calibration_cache(&path, &nan_cal).is_err());
        assert!(load_calibration_cache(&path, &encoded_key).is_some());

        // Missing end marker, duplicate singleton/gu_rule, and invalid ranges fail parsing.
        let valid_text = render_calibration_cache(&cal);
        let truncated = valid_text.strip_suffix("end\n").expect("end marker");
        assert!(parse_calibration_cache(&path, truncated).is_err());
        let dup_af = format!(
            "{truncated}attention_fusion\tqkv_min=256;flash_rows=32;flash_coop=true\nend\n"
        );
        assert!(parse_calibration_cache(&path, &dup_af).is_err());
        let dup_gu = format!("{truncated}gu_rule\trows=256;max_w=4096\nend\n");
        assert!(parse_calibration_cache(&path, &dup_gu).is_err());
        let bad_range = valid_text.replace("time_us=12.5", "time_us=-1.0");
        assert!(parse_calibration_cache(&path, &bad_range).is_err());
        let unverified = valid_text.replace("verified=true", "verified=false");
        assert!(parse_calibration_cache(&path, &unverified).is_err());
        let bad_order = valid_text.replace("m12k_min=120.25", "m12k_min=200.0");
        assert!(parse_calibration_cache(&path, &bad_order).is_err());

        // Corrupt line yields CalibrationError::CorruptCache and load returns None.
        std::fs::write(&path, "adapter=X;vendor=1;device=2;driver=D;backend=Vulkan;ferrotensor=0.7.6;schema=3\nunknown_tag\tfoo=bar\nend\n")
            .expect("write corrupt cache");
        let err = parse_calibration_cache(&path, &std::fs::read_to_string(&path).expect("read"))
            .expect_err("reject corrupt cache");
        assert!(matches!(
            err,
            CalibrationError::CorruptCache { line: 2, .. }
        ));
        assert_eq!(load_calibration_cache(&path, &key), None);

        // Bidirectional exchange fields round-trip cleanly.
        let mut bidir = cal.clone();
        if let Some(ex) = bidir.multi_card_exchange.as_mut() {
            ex.bidirectional = true;
            ex.mappable_primary_buffers = true;
            ex.spin_poll_us = Some(4.25);
        }
        save_calibration_cache(&path, &bidir).expect("save bidirectional cache");
        assert_eq!(load_calibration_cache(&path, &key), Some(bidir));

        // Schema v3 rejects spoilt bucket with a lingering gu_rule or qkv_min reference.
        let mut spoilt_cal = cal.clone();
        spoilt_cal.attention_fusion.buckets[1].gate_up_spoilt_widths = vec![8192];
        spoilt_cal.attention_fusion.buckets[1].gate_up_max_fuse_width = 3072;
        spoilt_cal
            .attention_fusion
            .gate_up_fuse_max_width_by_rows
            .remove(&512);
        save_calibration_cache(&path, &spoilt_cal).expect("save spoilt cache");
        assert_eq!(
            load_calibration_cache(&path, &key),
            Some(spoilt_cal.clone())
        );
        let bad_gu_rule = format!(
            "{}gu_rule\trows=512;max_w=3072\nend\n",
            render_calibration_cache(&spoilt_cal)
                .strip_suffix("end\n")
                .expect("end marker")
        );
        assert!(parse_calibration_cache(&path, &bad_gu_rule).is_err());

        let mut bad_qkv_min = cal.clone();
        bad_qkv_min.attention_fusion.buckets[0].qkv_spoilt = true;
        bad_qkv_min.attention_fusion.qkv_fuse_min_rows = Some(256);
        assert!(parse_calibration_cache(&path, &render_calibration_cache(&bad_qkv_min)).is_err());

        std::fs::remove_dir_all(&dir).expect("clean up cache test dir");
    }

    #[test]
    fn fusion_recommendations_check_measured_buckets_and_non_monotonic_widths() {
        let key = CalibrationKey {
            adapter_name: "GPU|0".to_owned(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv|1".to_owned(),
            backend: "Vulkan".to_owned(),
        };
        let mut cal = sample_calibration(&key);
        cal.attention_fusion.buckets[0].qkv_fused_wins = true;
        cal.attention_fusion.buckets[1].qkv_fused_wins = false;
        cal.attention_fusion.buckets[2].qkv_fused_wins = true;
        cal.attention_fusion.buckets[1].gate_up_narrow = (3072, 120.0, 110.0);
        cal.attention_fusion.buckets[1].gate_up_wide = (8192, 200.0, 220.0);
        // Exact measured QKV buckets win, and rows < 256 reuse the 256 bucket.
        assert_eq!(cal.recommends_fuse_qkv(128), Some(true));
        assert_eq!(cal.recommends_fuse_qkv(256), Some(true));
        assert_eq!(cal.recommends_fuse_qkv(512), Some(false));
        assert_eq!(cal.recommends_fuse_qkv(1024), Some(true));
        // Non-monotonic GateUp widths follow the measured bucket directly.
        assert_eq!(cal.recommends_fuse_gate_up(512, 3072), Some(false));
        assert_eq!(cal.recommends_fuse_gate_up(512, 8192), Some(true));
    }

    #[test]
    fn interleaved_medians_survive_five_call_slow_spell_across_all_positions() {
        // 1. With 5 rounds and 3 candidates, a 5-call slow spell in the middle
        //    (calls 5..10) leaves the true winner (index 1, 80 us) unpoisoned.
        let true_3 = [100.0, 80.0, 120.0];
        let mut call_no = 0usize;
        let mut order = Vec::with_capacity(true_3.len() * 5);
        let med5 = select_interleaved_medians(true_3.len(), 5, |idx| {
            order.push(idx);
            let in_spell = (5..10).contains(&call_no);
            call_no += 1;
            Ok(if in_spell {
                true_3[idx] * 10.0
            } else {
                true_3[idx]
            })
        })
        .expect("5-round interleaved medians");
        assert_eq!(order[0..3], [0, 1, 2]);
        assert_eq!(order[3..6], [1, 2, 0]);
        assert_eq!(order[6..9], [2, 0, 1]);
        assert_eq!(med5[1], 80.0);
        let winner5 = med5
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .expect("winner")
            .0;
        assert_eq!(winner5, 1);

        // 2. With INTERLEAVED_ROUNDS (7), EVERY 5-call slow spell at ANY start
        //    position leaves ALL medians exact for both n=2 (QKV/GateUp) and n=3 (Flash).
        for true_us in [&[100.0, 80.0][..], &[100.0, 80.0, 120.0][..]] {
            let total_calls = true_us.len() * INTERLEAVED_ROUNDS;
            for spell_start in 0..=(total_calls - 5) {
                let mut call_no = 0usize;
                let medians =
                    select_interleaved_medians(true_us.len(), INTERLEAVED_ROUNDS, |idx| {
                        let in_spell = (spell_start..spell_start + 5).contains(&call_no);
                        call_no += 1;
                        Ok(if in_spell {
                            true_us[idx] * 10.0
                        } else {
                            true_us[idx]
                        })
                    })
                    .expect("interleaved medians");
                assert_eq!(
                    medians,
                    true_us,
                    "n={}, spell_start={spell_start}",
                    true_us.len()
                );
                let winner = medians
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .expect("winner")
                    .0;
                assert_eq!(winner, 1, "n={}, spell_start={spell_start}", true_us.len());
            }
        }
    }

    #[test]
    fn spoilt_512_bucket_recovers_on_remeasurement() {
        let rows = [256u32, 512, 1024];
        // Synthetic monotonicity inversion: rows=512 timing exceeds rows=1024.
        let mut pairs = vec![(500.0, 520.0), (6_467.9, 4_255.7), (1_155.5, 1_101.9)];
        assert_eq!(
            detect_spoilt_buckets(&[(256, pairs[0].0), (512, pairs[1].0), (1024, pairs[2].0)]),
            vec![512]
        );
        let (spoilt, remeasures) =
            resolve_spoilt_pairs(&rows, &mut pairs, |small_idx, large_idx| {
                assert_eq!((rows[small_idx], rows[large_idx]), (512, 1024));
                // Recovers on re-measurement.
                Ok(((700.0, 760.0), (1_150.0, 1_100.0)))
            })
            .expect("resolve spoilt pairs");
        assert_eq!(remeasures, 1);
        assert_eq!(spoilt, vec![false, false, false]);
        assert_eq!(pairs[1], (700.0, 760.0));
        assert_eq!(pairs[2], (1_150.0, 1_100.0));

        let key = CalibrationKey {
            adapter_name: "GPU|0".to_owned(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv|1".to_owned(),
            backend: "Vulkan".to_owned(),
        };
        let mut base = sample_calibration(&key);
        base.attention_fusion.buckets[1].gate_up_wide = (8192, pairs[1].0, pairs[1].1);
        base.attention_fusion.buckets[2].gate_up_wide = (8192, pairs[2].0, pairs[2].1);
        let finalized = finalize_attention_fusion(base.attention_fusion.buckets);
        assert_eq!(
            finalized.gate_up_fuse_max_width_by_rows.get(&512),
            Some(&8192)
        );
    }

    #[test]
    fn persistently_spoilt_512_bucket_is_omitted_from_cache_and_recommendations() {
        let rows = [256u32, 512, 1024];
        let mut pairs = vec![(500.0, 520.0), (6_467.9, 4_255.7), (1_155.5, 1_101.9)];
        let (spoilt, remeasures) =
            resolve_spoilt_pairs(&rows, &mut pairs, |small_idx, large_idx| {
                assert_eq!((rows[small_idx], rows[large_idx]), (512, 1024));
                // Remains spoilt even after re-measurement.
                Ok(((5_900.0, 3_900.0), (1_150.0, 1_100.0)))
            })
            .expect("resolve spoilt pairs");
        assert_eq!(remeasures, 1);
        assert_eq!(spoilt, vec![false, true, false]);

        let key = CalibrationKey {
            adapter_name: "GPU|0".to_owned(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv|1".to_owned(),
            backend: "Vulkan".to_owned(),
        };
        let mut cal = sample_calibration(&key);
        cal.attention_fusion.buckets[1].gate_up_wide = (8192, pairs[1].0, pairs[1].1);
        cal.attention_fusion.buckets[1].gate_up_spoilt_widths = vec![8192];
        cal.attention_fusion.buckets[2].gate_up_wide = (8192, pairs[2].0, pairs[2].1);
        // Also verify persistently spoilt QKV at rows=256 is excluded from qkv_fuse_min_rows.
        cal.attention_fusion.buckets[0].qkv_spoilt = true;
        cal.attention_fusion = finalize_attention_fusion(cal.attention_fusion.buckets);

        assert!(!cal
            .attention_fusion
            .gate_up_fuse_max_width_by_rows
            .contains_key(&512));
        assert_eq!(
            cal.attention_fusion
                .gate_up_fuse_max_width_by_rows
                .get(&256),
            Some(&8192)
        );
        assert_eq!(cal.recommends_fuse_gate_up(512, 8192), None);
        assert_eq!(cal.recommends_fuse_gate_up(512, 4096), None);
        assert_eq!(cal.recommends_fuse_gate_up(512, 3072), Some(true));
        assert_eq!(cal.attention_fusion.qkv_fuse_min_rows, Some(512));
        assert_eq!(cal.recommends_fuse_qkv(256), None);
        assert_eq!(cal.recommends_fuse_qkv(128), None);

        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-calibrate-spoilt-{}",
            std::process::id()
        ));
        let path = dir.join("calibrate.txt");
        save_calibration_cache(&path, &cal).expect("save spoilt calibration");
        let text = std::fs::read_to_string(&path).expect("read cache text");
        assert!(!text.contains("gu_rule\trows=512;"), "{text}");
        let loaded = load_calibration_cache(&path, &key).expect("reload spoilt calibration");
        assert_eq!(loaded, cal);
        assert!(!loaded
            .attention_fusion
            .gate_up_fuse_max_width_by_rows
            .contains_key(&512));
        assert_eq!(loaded.recommends_fuse_gate_up(512, 8192), None);
        std::fs::remove_dir_all(&dir).expect("clean up spoilt cache test dir");
    }

    #[test]
    fn dedup_preserve_order_removes_non_adjacent_duplicates() {
        assert_eq!(
            dedup_preserve_order(vec![1, 2, 1, 3, 2, 4], 3),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn sol_roofline_prunes_dominated_split_k_candidates() {
        let base_sol = sol_matmul_lower_bound_us(256, 1024, 1024, 1, 500.0);
        let split4_sol = sol_matmul_lower_bound_us(256, 1024, 1024, 4, 500.0);
        assert!(split4_sol > base_sol);
        // Suppose dense split=1 ran in 14 us while split=4 has a 24 us memory lower bound.
        assert!(should_prune_candidate(split4_sol, 14.0, 64, 256, base_sol));
        // If dense split=1 was slow (e.g. 80 us), split=4 is not pruned.
        assert!(!should_prune_candidate(split4_sol, 80.0, 64, 256, base_sol));
    }

    #[test]
    fn f64_matmul_parity_gate_accepts_accurate_and_rejects_corrupt_results() {
        let (m, k, n) = (8, 16, 6);
        let mut a = deterministic_vec(m * k, 11);
        let mut b = deterministic_vec(k * n, 22);
        UnifiedTensor::round_through_f16(&mut a);
        UnifiedTensor::round_through_f16(&mut b);

        let mut exact = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let s: f64 = (0..k)
                    .map(|p| f64::from(a[i * k + p]) * f64::from(b[p * n + j]))
                    .sum();
                exact[i * n + j] = s as f32;
            }
        }
        let ok = verify_matmul_f64(&exact, &a, &b, (m, k, n), false);
        assert!(ok.passed, "{ok:?}");
        assert!(ok.max_abs_err < 1e-5);

        let mut bad = exact.clone();
        bad[3] += 0.05;
        let fail = verify_matmul_f64(&bad, &a, &b, (m, k, n), false);
        assert!(!fail.passed, "{fail:?}");

        let mut nan = exact;
        nan[0] = f32::NAN;
        let nan_fail = verify_matmul_f64(&nan, &a, &b, (m, k, n), false);
        assert!(!nan_fail.passed);
        assert!(nan_fail.max_abs_err.is_infinite());

        // Non-finite reference inputs must fail instead of passing NaN > tol == false.
        let ref_nan = verify_matmul_f64(&[0.0], &[f32::NAN], &[1.0], (1, 1, 1), false);
        assert!(!ref_nan.passed);
        assert!(ref_nan.max_abs_err.is_infinite());
        assert_eq!(ref_nan.worst_allowed_err, 0.0);
        let ref_inf =
            verify_matmul_f64(&[f32::INFINITY], &[f32::INFINITY], &[1.0], (1, 1, 1), false);
        assert!(!ref_inf.passed);
        assert!(ref_inf.max_abs_err.is_infinite());

        // Dimension multiplication overflow returns failed verification without panicking.
        let overflow = verify_matmul_f64(&[], &[], &[], (usize::MAX, 0, 2), false);
        assert!(!overflow.passed);
        assert!(overflow.max_abs_err.is_infinite());
    }

    #[test]
    fn tp_viability_evaluates_glm54_106_layers_and_qwen4_deepseek_40_layers() {
        // Case 1: L = 106 (GLM-5.4), T = 20 ms/token, 2 cards.
        // Max compute savings = 20 * (1 - 1/2) = 10 ms.
        // Break-even E = 10 ms / (2 * 106) = 47.1698 us.
        let pcie_exchange = MultiCardExchange {
            card_a: "GPU 0".to_owned(),
            card_b: "GPU 1".to_owned(),
            distinct_devices: true,
            iterations: 1000,
            warmup_iterations: 20,
            exchange_12kb_median_us: 150.0,
            exchange_12kb_min_us: 120.0,
            exchange_12kb_p95_us: 180.0,
            exchange_12kb_max_us: 240.0,
            exchange_1mb_median_us: 320.0,
            exchange_1mb_min_us: 290.0,
            exchange_1mb_p95_us: 380.0,
            exchange_1mb_max_us: 450.0,
            exchange_1mb_gbps: 3.28,
            verified: true,
            bidirectional: false,
            mappable_primary_buffers: false,
            spin_poll_us: None,
        };
        let glm_pcie = pcie_exchange.evaluate_tp_viability(106, 20.0, 2);
        assert!(!glm_pcie.tp_viable);
        assert!((glm_pcie.tp_comm_overhead_ms - 31.8).abs() < 1e-9);
        assert!((glm_pcie.max_compute_savings_ms - 10.0).abs() < 1e-9);
        assert!((glm_pcie.max_viable_exchange_us - (10_000.0 / 212.0)).abs() < 1e-6);
        assert_eq!(glm_pcie.recommended, ParallelMode::PipelineParallel);

        // Over fast interconnect (E = 15 us): 2 * 106 * 0.015 = 3.18 ms < 10.0 ms -> TP wins.
        let glm_fast = evaluate_tp_viability_from_us(106, 20.0, 2, 15.0);
        assert!(glm_fast.tp_viable);
        assert!((glm_fast.tp_comm_overhead_ms - 3.18).abs() < 1e-9);
        assert_eq!(glm_fast.recommended, ParallelMode::TensorParallel);
        assert!(glm_fast.estimated_tp_speedup > 1.4);

        // Case 2: L = 40 (Qwen4 / DeepSeek), T = 10 ms/token, 2 cards.
        // Max compute savings = 10 * 0.5 = 5.0 ms.
        // Break-even E = 5.0 ms / (2 * 40) = 62.5 us.
        let qwen_pcie = pcie_exchange.evaluate_tp_viability(40, 10.0, 2);
        assert!(!qwen_pcie.tp_viable);
        assert!((qwen_pcie.tp_comm_overhead_ms - 12.0).abs() < 1e-9);
        assert!((qwen_pcie.max_compute_savings_ms - 5.0).abs() < 1e-9);
        assert!((qwen_pcie.max_viable_exchange_us - 62.5).abs() < 1e-6);
        assert_eq!(qwen_pcie.recommended, ParallelMode::DataParallel);

        // Over fast interconnect (E = 25 us): 2 * 40 * 0.025 = 2.0 ms < 5.0 ms -> TP wins.
        let qwen_fast = evaluate_tp_viability_from_us(40, 10.0, 2, 25.0);
        assert!(qwen_fast.tp_viable);
        assert!((qwen_fast.tp_comm_overhead_ms - 2.0).abs() < 1e-9);
        assert_eq!(qwen_fast.recommended, ParallelMode::TensorParallel);
        assert!((qwen_fast.estimated_tp_token_ms - 7.0).abs() < 1e-9);

        // 4 cards raises compute savings to 75% of T: 7.5 ms / 80 = 93.75 us crossover.
        let qwen_4card = evaluate_tp_viability_from_us(40, 10.0, 4, 80.0);
        assert!(qwen_4card.tp_viable);
        assert!((qwen_4card.max_viable_exchange_us - 93.75).abs() < 1e-6);
        assert_eq!(qwen_4card.recommended, ParallelMode::TensorParallel);
    }

    #[test]
    fn latency_stats_computes_exact_quantiles() {
        let samples: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        let (min, med, p95, max) = latency_stats(&samples).expect("stats");
        assert_eq!(min, 1.0);
        assert_eq!(med, 50.5);
        assert_eq!(p95, 95.0);
        assert_eq!(max, 100.0);
        assert_eq!(latency_stats(&[]), None);
        assert_eq!(latency_stats(&[1.0, f64::NAN]), None);
        assert_eq!(latency_stats(&[-1.0, 2.0]), None);
        let max_stats = latency_stats(&[f64::MAX, f64::MAX]).expect("finite midpoint");
        assert!(max_stats.1.is_finite());
        assert_eq!(max_stats.1, f64::MAX);
    }

    #[test]
    fn tp_viability_rejects_invalid_inputs_and_non_distinct_or_unverified_exchanges() {
        let neg = evaluate_tp_viability_from_us(100, 20.0, 2, -100.0);
        assert!(!neg.tp_viable);
        assert_eq!(neg.recommended, ParallelMode::DataParallel);

        let zero_layers = evaluate_tp_viability_from_us(0, 20.0, 2, 10.0);
        assert!(!zero_layers.tp_viable);
        assert_eq!(zero_layers.recommended, ParallelMode::DataParallel);

        let non_distinct = MultiCardExchange {
            card_a: "GPU|0".to_owned(),
            card_b: "GPU|1".to_owned(),
            distinct_devices: false,
            iterations: 100,
            warmup_iterations: 20,
            exchange_12kb_median_us: 1.0,
            exchange_12kb_min_us: 1.0,
            exchange_12kb_p95_us: 1.0,
            exchange_12kb_max_us: 1.0,
            exchange_1mb_median_us: 10.0,
            exchange_1mb_min_us: 10.0,
            exchange_1mb_p95_us: 10.0,
            exchange_1mb_max_us: 10.0,
            exchange_1mb_gbps: 100.0,
            verified: true,
            bidirectional: false,
            mappable_primary_buffers: false,
            spin_poll_us: None,
        };
        let res = non_distinct.evaluate_tp_viability(40, 10.0, 2);
        assert!(!res.tp_viable);
        assert_eq!(res.recommended, ParallelMode::DataParallel);

        assert_eq!(exchange_effective_rounds(1020), 1020);
        assert_eq!(exchange_effective_rounds(4096), 4096);
        assert_eq!(exchange_effective_rounds(4097), 1);
        assert!((1..=EXCHANGE_RESET_PERIOD).contains(&exchange_effective_rounds(2_500_020)));
    }
}
