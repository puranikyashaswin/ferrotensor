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
pub const CALIBRATION_SCHEMA_VERSION: u32 = 2;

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
    /// Sustained 1 MB end-to-end inter-card bandwidth in GB/s (computed from median latency).
    pub exchange_1mb_gbps: f64,
    /// Whether the final Card B output matched the exact host reference for both payloads.
    pub verified: bool,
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

    /// Returns whether calibrated rules recommend fusing QKV at `rows`.
    /// Checks exact measured buckets first, and reuses the `256`-row bucket
    /// for smaller row counts so default fusion is preserved below 256 rows.
    #[must_use]
    pub fn recommends_fuse_qkv(&self, rows: u32) -> bool {
        if let Some(b) = self
            .attention_fusion
            .buckets
            .iter()
            .find(|b| b.rows == rows)
        {
            return b.qkv_fused_wins;
        }
        if rows < FUSION_ROW_BUCKETS[0] {
            if let Some(b) = self
                .attention_fusion
                .buckets
                .iter()
                .find(|b| b.rows == FUSION_ROW_BUCKETS[0])
            {
                return b.qkv_fused_wins;
            }
        }
        self.attention_fusion
            .qkv_fuse_min_rows
            .is_some_and(|min_rows| rows >= min_rows)
    }

    /// Returns whether calibrated rules recommend fusing GateUp of summed width
    /// `width` at `rows`, preferring exact measured widths in the matching bucket.
    #[must_use]
    pub fn recommends_fuse_gate_up(&self, rows: u32, width: u32) -> bool {
        let bucket = nearest_fusion_bucket(rows);
        if let Some(b) = self
            .attention_fusion
            .buckets
            .iter()
            .find(|b| b.rows == bucket)
        {
            for (w, fused, separate) in [
                Some(b.gate_up_narrow),
                Some(b.gate_up_wide),
                b.gate_up_xwide,
            ]
            .into_iter()
            .flatten()
            {
                if w == width {
                    return fusion_beats_separate(fused, separate);
                }
            }
        }
        self.attention_fusion
            .gate_up_fuse_max_width_by_rows
            .get(&bucket)
            .copied()
            .is_some_and(|max_width| max_width > 0 && width <= max_width)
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
}

impl Default for CalibrateOptions {
    fn default() -> Self {
        Self {
            retune: false,
            cache_path: None,
            exchange_iters: DEFAULT_EXCHANGE_ITERS,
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
            "matrix_bucket\tm={};k={};n={};kernel={};split={};time_us={:?};tflops={:?};sol_us={:?};timed={};pruned={};err={:?};verified={}\n",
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
                "decode_cand\tm={};mode={};dtype={};time_us={:?};gbps={:?}\n",
                b.m,
                sanitize_field(&c.mode),
                sanitize_field(&c.dtype),
                c.time_us,
                c.effective_gbps,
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
            "fusion_bucket\trows={};std_us={:?};c32_us={};c64_us={};win_rows={};qkv_f_us={:?};qkv_s_us={:?};qkv_wins={};gun_w={};gun_f={:?};gun_s={:?};guw_w={};guw_f={:?};guw_s={:?};guw2_w={};guw2_f={};guw2_s={};gu_max_w={}\n",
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
        ));
    }

    if let Some(ex) = &cal.multi_card_exchange {
        out.push_str(&format!(
            "multi_card\tcard_a={};card_b={};distinct_devices={};iters={};warmup={};m12k_med={:?};m12k_min={:?};m12k_p95={:?};m12k_max={:?};m1m_med={:?};m1m_min={:?};m1m_p95={:?};m1m_max={:?};m1m_gbps={:?};verified={}\n",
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
        if !val.is_finite() || val <= 0.0 {
            return Err(CalibrationError::CorruptCache {
                path: path.to_path_buf(),
                line,
                reason: "invalid measurement range",
            });
        }
        Ok(Some(val))
    }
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
                        req_u32(&f, "gun_w", path, line_no)?,
                        req_f64(&f, "gun_f", path, line_no)?,
                        req_f64(&f, "gun_s", path, line_no)?,
                    ),
                    gate_up_wide: (
                        req_u32(&f, "guw_w", path, line_no)?,
                        req_f64(&f, "guw_f", path, line_no)?,
                        req_f64(&f, "guw_s", path, line_no)?,
                    ),
                    gate_up_xwide,
                    gate_up_max_fuse_width,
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
    if !gate_up_rules.keys().copied().eq(FUSION_ROW_BUCKETS) {
        return Err(missing("invalid GateUp rule coverage"));
    }
    if fusion_buckets
        .iter()
        .any(|b| gate_up_rules.get(&b.rows) != Some(&b.gate_up_max_fuse_width))
    {
        return Err(missing("GateUp rule disagrees with fusion bucket"));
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
                        let exchange =
                            probe_multi_card_exchange(rank_a, peer, options.exchange_iters)?;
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
        Some(peer) => Some(probe_multi_card_exchange(
            rank_a,
            peer,
            options.exchange_iters,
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
/// across `[64, 256, 512, 1024]`, records the diagnostic streaming-bandwidth
/// traffic estimate, and verifies every winner on a fresh NaN-poisoned buffer
/// against an exact `f64` host matmul within `1e-3 + 1e-4 * |want|`.
///
/// # Errors
/// Returns [`CalibrationError`] if no candidate passes `f64` parity verification
/// or GPU execution fails.
pub fn probe_matrix_cores(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    roofline: &MemoryRoofline,
) -> Result<MatrixCoresCalibration, CalibrationError> {
    let software = ctx.profile().is_software();
    let (k, n): (u32, u32) = if software { (128, 128) } else { (1024, 1024) };
    let timing_iters: usize = if software { 2 } else { 4 };
    let coop_available = engine.coop_matmul_available();

    let mut b_host = deterministic_vec((k * n) as usize, 202);
    UnifiedTensor::round_through_f16(&mut b_host);
    let b_tensor = UnifiedTensor::from_f32_as_f16(ctx, &b_host, &[k as usize, n as usize]);

    let mut buckets = Vec::with_capacity(MATRIX_CORE_ROW_BUCKETS.len());
    let mut peak_tflops = 0.0f64;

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

        let base_sol_us = sol_matmul_lower_bound_us(m, k, n, 1, roofline.vram_gbps);
        let mut timed_results: Vec<(usize, f64)> = Vec::new();
        let pruned_count = 0usize;

        for (idx, cand) in usable.iter().enumerate() {
            let secs = measure_gpu_seconds(ctx, || {
                for _ in 0..timing_iters {
                    cand.dispatch(ctx, engine, &a_tensor, &b_tensor, &out_tensor)
                        .map_err(CalibrationError::Kernel)?;
                }
                Ok(())
            })?;
            let per_iter_us = (secs / timing_iters as f64) * 1e6;
            timed_results.push((idx, per_iter_us));
        }

        timed_results.sort_by(|a, b| a.1.total_cmp(&b.1));

        // Verify candidates in fastest-first order into a fresh NaN-poisoned output.
        let mut admitted: Option<MatmulBucketResult> = None;
        for (idx, time_us) in &timed_results {
            let cand = &usable[*idx];
            let out_tensor = poisoned_output(ctx, m, n)?;
            if let Err(why) = cand.dispatch(ctx, engine, &a_tensor, &b_tensor, &out_tensor) {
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
                &a_host,
                &b_host,
                (m as usize, k as usize, n as usize),
                false,
            );
            if parity.passed {
                let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
                let tflops = flops / (*time_us * 1e6);
                if tflops > peak_tflops {
                    peak_tflops = tflops;
                }
                admitted = Some(MatmulBucketResult {
                    m_bucket: m,
                    k,
                    n,
                    winning_kernel: cand.name().to_owned(),
                    winning_split: cand.split(),
                    time_us: *time_us,
                    achieved_tflops: tflops,
                    sol_lower_bound_us: base_sol_us,
                    candidates_timed: timed_results.len(),
                    candidates_pruned: pruned_count,
                    max_abs_err: parity.max_abs_err,
                    verified: true,
                });
                break;
            }
            log::warn!(
                "rejecting matmul candidate {} split {} at M={m}: max_abs_err {:.3e} > tol {:.3e}",
                cand.name(),
                cand.split(),
                parity.max_abs_err,
                parity.worst_allowed_err
            );
        }

        let winner = admitted.ok_or_else(|| {
            CalibrationError::VerificationFailed(format!(
                "no matmul candidate passed f64 parity gate at M={m}"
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
/// (`wide` vs `single` vs `q8`/`q4` where available), verifies each candidate
/// into a fresh NaN-poisoned output buffer, and records winning decode modes
/// and effective GB/s per shape bucket.
///
/// # Errors
/// Returns [`CalibrationError`] on GPU execution, verification, or quantization failure.
pub fn probe_decode_skinny(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<DecodeSkinnyCalibration, CalibrationError> {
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

    let mut buckets = Vec::with_capacity(3);
    let mut preferred_m1_f16_mode = "single".to_owned();

    for &m in &[1u32, 4, 16] {
        let a_host = deterministic_vec((m * k) as usize, 600 + u64::from(m));
        let a = UnifiedTensor::new(ctx, &a_host, &[m as usize, k as usize]);

        let mut candidates = Vec::new();

        // Helper closure to warm up, time, and verify one candidate on a fresh poisoned output.
        let mut try_f16_path = |mode: &str, path: MatmulPath| -> Result<(), CalibrationError> {
            let out = UnifiedTensor::empty(ctx, &[m as usize, n as usize]);
            match engine.matmul_with_path(ctx, false, &a, &w_f16, &out, path) {
                Ok(_) => {}
                Err(why) => {
                    log::trace!("probe_decode_skinny skipping {mode} at M={m}: {why}");
                    return Ok(());
                }
            }
            ctx.try_synchronize()?;
            let secs = measure_gpu_seconds(ctx, || {
                for _ in 0..iters {
                    engine
                        .matmul_with_path(ctx, false, &a, &w_f16, &out, path)
                        .map_err(CalibrationError::Kernel)?;
                }
                Ok(())
            })?;
            let verify_out = poisoned_output(ctx, m, n)?;
            engine
                .matmul_with_path(ctx, false, &a, &w_f16, &verify_out, path)
                .map_err(CalibrationError::Kernel)?;
            check_decode_output(ctx, &verify_out, m, n)?;
            let time_us = (secs / iters as f64) * 1e6;
            let bytes =
                (u64::from(m * k) * 4 + w_f16.size_in_bytes() + u64::from(m * n) * 4) as f64;
            let effective_gbps = (bytes * (iters as f64)) / (secs * 1e9);
            candidates.push(DecodeKernelTiming {
                mode: mode.to_owned(),
                dtype: "f16".to_owned(),
                time_us,
                effective_gbps,
            });
            Ok(())
        };

        if m == 1 {
            try_f16_path("wide", MatmulPath::DecodeMatvecWide { cols: 64, rows: 8 })?;
            try_f16_path(
                "wide_32",
                MatmulPath::DecodeMatvecWide { cols: 32, rows: 8 },
            )?;
            try_f16_path("single", MatmulPath::DecodeMatvec { subgroup: false })?;
            if ctx.profile().fixed_subgroup_size.is_some() {
                try_f16_path(
                    "single_subgroup",
                    MatmulPath::DecodeMatvec { subgroup: true },
                )?;
            }
        } else if m == 4 {
            try_f16_path(
                "multirow",
                MatmulPath::MultiRow {
                    cols: None,
                    rows: None,
                },
            )?;
            try_f16_path("auto_f16", MatmulPath::Auto)?;
            try_f16_path("previous_f16", MatmulPath::Previous)?;
        } else {
            try_f16_path(
                "small_m",
                MatmulPath::SmallM {
                    tile: None,
                    split: None,
                },
            )?;
            try_f16_path("auto_f16", MatmulPath::Auto)?;
            try_f16_path("previous_f16", MatmulPath::Previous)?;
        }

        // Q8 decode timing when supported on this device.
        if let Some(q8_tensor) = &w_q8 {
            let out = UnifiedTensor::empty(ctx, &[m as usize, n as usize]);
            engine.matmul_q8b(ctx, &a, q8_tensor, &out);
            ctx.try_synchronize()?;
            let secs = measure_gpu_seconds(ctx, || {
                for _ in 0..iters {
                    engine.matmul_q8b(ctx, &a, q8_tensor, &out);
                }
                Ok(())
            })?;
            let verify_out = poisoned_output(ctx, m, n)?;
            engine.matmul_q8b(ctx, &a, q8_tensor, &verify_out);
            check_decode_output(ctx, &verify_out, m, n)?;
            let time_us = (secs / iters as f64) * 1e6;
            let bytes =
                (u64::from(m * k) * 4 + q8_tensor.size_in_bytes() + u64::from(m * n) * 4) as f64;
            let effective_gbps = (bytes * (iters as f64)) / (secs * 1e9);
            candidates.push(DecodeKernelTiming {
                mode: "q8".to_owned(),
                dtype: "q8".to_owned(),
                time_us,
                effective_gbps,
            });
        }

        // Q4 decode timing.
        let q4_out = UnifiedTensor::empty(ctx, &[m as usize, n as usize]);
        engine.matmul_q4b(ctx, &a, &w_q4, &q4_out);
        ctx.try_synchronize()?;
        let q4_secs = measure_gpu_seconds(ctx, || {
            for _ in 0..iters {
                engine.matmul_q4b(ctx, &a, &w_q4, &q4_out);
            }
            Ok(())
        })?;
        let verify_q4 = poisoned_output(ctx, m, n)?;
        engine.matmul_q4b(ctx, &a, &w_q4, &verify_q4);
        check_decode_output(ctx, &verify_q4, m, n)?;
        let q4_time_us = (q4_secs / iters as f64) * 1e6;
        let q4_bytes = (u64::from(m * k) * 4 + w_q4.size_in_bytes() + u64::from(m * n) * 4) as f64;
        let q4_gbps = (q4_bytes * (iters as f64)) / (q4_secs * 1e9);
        candidates.push(DecodeKernelTiming {
            mode: "q4".to_owned(),
            dtype: "q4".to_owned(),
            time_us: q4_time_us,
            effective_gbps: q4_gbps,
        });

        let best = candidates
            .iter()
            .min_by(|x, y| x.time_us.total_cmp(&y.time_us))
            .ok_or_else(|| CalibrationError::Kernel(format!("no decode candidate ran at M={m}")))?;
        let best_f16 = candidates
            .iter()
            .filter(|c| c.dtype == "f16")
            .min_by(|x, y| x.time_us.total_cmp(&y.time_us))
            .ok_or_else(|| {
                CalibrationError::Kernel(format!("no usable f16 decode candidate at M={m}"))
            })?;

        if m == 1 {
            preferred_m1_f16_mode = if best_f16.mode.starts_with("wide") {
                "wide".to_owned()
            } else {
                "single".to_owned()
            };
        }

        buckets.push(DecodeBucketResult {
            m,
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

fn median_of_three_us(
    ctx: &WgpuContext,
    iters: usize,
    mut run: impl FnMut() -> Result<(), CalibrationError>,
) -> Result<f64, CalibrationError> {
    let mut samples = [0.0f64; 3];
    for slot in &mut samples {
        let secs = measure_gpu_seconds(ctx, || {
            for _ in 0..iters {
                run()?;
            }
            Ok(())
        })?;
        *slot = (secs / iters as f64) * 1e6;
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[1])
}

#[expect(
    clippy::too_many_arguments,
    reason = "times one GateUp width across separate and fused forward+backward passes"
)]
fn time_gate_up_width(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    x: &UnifiedTensor,
    rows_usize: usize,
    hidden: usize,
    inter: usize,
    iters: usize,
    wg: &UnifiedTensor,
    wu: &UnifiedTensor,
    wgu: &UnifiedTensor,
) -> Result<(u32, f64, f64), CalibrationError> {
    let width = 2 * inter;
    let g_out = UnifiedTensor::empty(ctx, &[rows_usize, inter]);
    let u_out = UnifiedTensor::empty(ctx, &[rows_usize, inter]);
    let act_out = UnifiedTensor::empty(ctx, &[rows_usize, inter]);
    let d_act = non_zero_gpu_tensor(ctx, &[rows_usize, inter], 850 + inter as u64, 0.25);
    let dg = UnifiedTensor::empty(ctx, &[rows_usize, inter]);
    let du = UnifiedTensor::empty(ctx, &[rows_usize, inter]);
    let dx_sep = UnifiedTensor::empty(ctx, &[rows_usize, hidden]);
    let dx_fused = UnifiedTensor::empty(ctx, &[rows_usize, hidden]);

    let run_separate = || {
        engine.matmul_f16b(ctx, x, wg, &g_out);
        engine.matmul_f16b(ctx, x, wu, &u_out);
        engine.silu_gate_fused(ctx, &g_out, &u_out, &act_out);
        engine.silu_gate_backward(ctx, &g_out, &u_out, &d_act, &dg, &du);
        engine.matmul_bt_f16b(ctx, &dg, wg, &dx_sep);
        engine.matmul_bt_into(ctx, &du, wu, &dx_sep, Epilogue::ACCUMULATE);
    };
    run_separate();
    ctx.try_synchronize()?;
    let sep_us = median_of_three_us(ctx, iters, || {
        run_separate();
        Ok(())
    })?;

    let outs = [&g_out, &u_out];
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
    let sources = [&dg, &du];
    let packs = engine.matmul_fused_takes_coop((rows_usize, width, hidden), true)
        && ComputeEngine::pack_columns_fits(ctx, rows_usize, width);
    let packed_dgu = packs.then(|| UnifiedTensor::empty(ctx, &[rows_usize, width]));

    let run_fused = || -> Result<(), CalibrationError> {
        engine
            .matmul_fused_into(ctx, &fwd_gu)
            .map_err(CalibrationError::Kernel)?;
        engine.silu_gate_fused(ctx, &g_out, &u_out, &act_out);
        engine.silu_gate_backward(ctx, &g_out, &u_out, &d_act, &dg, &du);
        if let Some(packed) = &packed_dgu {
            engine
                .pack_columns(ctx, &sources, packed)
                .map_err(CalibrationError::Kernel)?;
        }
        let bwd_gu = FusedSpec {
            a: packed_dgu
                .as_ref()
                .map_or(FusedA::Sources(&sources), FusedA::Plain),
            b: wgu,
            transposed_b: true,
            out: FusedOut::AlphaBeta {
                out: &dx_fused,
                epilogue: Epilogue::STORE,
            },
        };
        engine
            .matmul_fused_into(ctx, &bwd_gu)
            .map_err(CalibrationError::Kernel)
    };

    run_fused()?;
    ctx.try_synchronize()?;
    let fused_us = median_of_three_us(ctx, iters, run_fused)?;
    Ok((width as u32, fused_us, sep_us))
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
/// and fused vs separate `QKV` and `GateUp` projections across `[256, 512, 1024]`,
/// recording row-dependent fusion rules (median of 3 samples, 3% margin).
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

    // Shared f16 projection weights reused across the three row buckets.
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

    let _guard = FlashCoopGuard {
        engine,
        was_active: engine.flash_coop_active(),
        was_rows: engine.flash_rows_override(),
    };

    let mut buckets = Vec::with_capacity(FUSION_ROW_BUCKETS.len());
    let mut gate_up_fuse_max_width_by_rows = BTreeMap::new();
    let mut qkv_fuse_min_rows: Option<u32> = None;
    let mut votes_32 = 0usize;
    let mut votes_64 = 0usize;
    let mut votes_std = 0usize;

    for &rows in &FUSION_ROW_BUCKETS {
        let rows_usize = rows as usize;

        // 1. Attention: standard vs Flash-Coop 32 vs Flash-Coop 64.
        let attn_shape = [1, rows_usize, attn_heads, head_dim];
        let attn_elems = rows_usize * attn_heads * head_dim;
        let q = UnifiedTensor::new(ctx, &deterministic_vec(attn_elems, 801), &attn_shape);
        let k = UnifiedTensor::new(ctx, &deterministic_vec(attn_elems, 802), &attn_shape);
        let v = UnifiedTensor::new(ctx, &deterministic_vec(attn_elems, 803), &attn_shape);
        let attn_out = UnifiedTensor::empty(ctx, &attn_shape);

        engine.set_flash_coop(false);
        engine.flash_attention_v2(ctx, &q, &k, &v, &attn_out, true, 0.0, 0, None);
        ctx.try_synchronize()?;
        let flash_std_secs = measure_gpu_seconds(ctx, || {
            for _ in 0..iters {
                engine.flash_attention_v2(ctx, &q, &k, &v, &attn_out, true, 0.0, 0, None);
            }
            Ok(())
        })?;
        let flash_standard_us = (flash_std_secs / iters as f64) * 1e6;

        let mut flash_coop_32_us = None;
        let mut flash_coop_64_us = None;
        if engine.flash_coop_available() {
            engine.set_flash_coop(true);
            engine.set_flash_rows(32);
            engine.flash_attention_v2(ctx, &q, &k, &v, &attn_out, true, 0.0, 0, None);
            ctx.try_synchronize()?;
            let secs_32 = measure_gpu_seconds(ctx, || {
                for _ in 0..iters {
                    engine.flash_attention_v2(ctx, &q, &k, &v, &attn_out, true, 0.0, 0, None);
                }
                Ok(())
            })?;
            flash_coop_32_us = Some((secs_32 / iters as f64) * 1e6);

            if engine.flash_coop_fragment() == 16 {
                engine.set_flash_rows(64);
                engine.flash_attention_v2(ctx, &q, &k, &v, &attn_out, true, 0.0, 0, None);
                ctx.try_synchronize()?;
                let secs_64 = measure_gpu_seconds(ctx, || {
                    for _ in 0..iters {
                        engine.flash_attention_v2(ctx, &q, &k, &v, &attn_out, true, 0.0, 0, None);
                    }
                    Ok(())
                })?;
                flash_coop_64_us = Some((secs_64 / iters as f64) * 1e6);
            }
        }

        let mut best_flash_us = flash_standard_us;
        let mut winning_flash_rows = 0u32;
        if let Some(t32) = flash_coop_32_us {
            if t32 < best_flash_us {
                best_flash_us = t32;
                winning_flash_rows = 32;
            }
        }
        if let Some(t64) = flash_coop_64_us {
            if t64 < best_flash_us {
                winning_flash_rows = 64;
            }
        }
        match winning_flash_rows {
            32 => votes_32 += 1,
            64 => votes_64 += 1,
            _ => votes_std += 1,
        }

        // 2. QKV: fused Split vs 3 separate projections (median of 3, 3% margin).
        let x = UnifiedTensor::new(
            ctx,
            &deterministic_vec(rows_usize * hidden, 810 + u64::from(rows)),
            &[rows_usize, hidden],
        );
        let q_out = UnifiedTensor::empty(ctx, &[rows_usize, q_dim]);
        let k_out = UnifiedTensor::empty(ctx, &[rows_usize, kv_dim]);
        let v_out = UnifiedTensor::empty(ctx, &[rows_usize, kv_dim]);

        engine.matmul_f16b(ctx, &x, &w_q, &q_out);
        engine.matmul_f16b(ctx, &x, &w_k, &k_out);
        engine.matmul_f16b(ctx, &x, &w_v, &v_out);
        ctx.try_synchronize()?;
        let qkv_separate_us = median_of_three_us(ctx, iters, || {
            engine.matmul_f16b(ctx, &x, &w_q, &q_out);
            engine.matmul_f16b(ctx, &x, &w_k, &k_out);
            engine.matmul_f16b(ctx, &x, &w_v, &v_out);
            Ok(())
        })?;

        let qkv_outs = [&q_out, &k_out, &v_out];
        let qkv_spec = FusedSpec {
            a: FusedA::Plain(&x),
            b: &w_qkv,
            transposed_b: false,
            out: FusedOut::Split {
                outs: &qkv_outs,
                bias: None,
                alpha: 1.0,
            },
        };
        engine
            .matmul_fused_into(ctx, &qkv_spec)
            .map_err(CalibrationError::Kernel)?;
        ctx.try_synchronize()?;
        let qkv_fused_us = median_of_three_us(ctx, iters, || {
            engine
                .matmul_fused_into(ctx, &qkv_spec)
                .map_err(CalibrationError::Kernel)
        })?;
        let qkv_fused_wins = fusion_beats_separate(qkv_fused_us, qkv_separate_us);
        if qkv_fused_wins && qkv_fuse_min_rows.is_none() {
            qkv_fuse_min_rows = Some(rows);
        }

        // 3. GateUp narrow and wide widths across the three row buckets.
        let gate_up_narrow = time_gate_up_width(
            ctx,
            engine,
            &x,
            rows_usize,
            hidden,
            gu_narrow_inter,
            iters,
            &w_gn,
            &w_un,
            &w_gun,
        )?;
        let gate_up_wide = time_gate_up_width(
            ctx,
            engine,
            &x,
            rows_usize,
            hidden,
            gu_wide_inter,
            iters,
            &w_gw,
            &w_uw,
            &w_guw,
        )?;

        buckets.push(AttentionFusionBucket {
            rows,
            flash_standard_us,
            flash_coop_32_us,
            flash_coop_64_us,
            winning_flash_rows,
            qkv_fused_us,
            qkv_separate_us,
            qkv_fused_wins,
            gate_up_narrow,
            gate_up_wide,
            gate_up_xwide: None,
            gate_up_max_fuse_width: 0,
        });
    }

    // Release earlier projection buffers before allocating extra-wide weights.
    drop(w_q);
    drop(w_k);
    drop(w_v);
    drop(w_qkv);
    drop(w_gn);
    drop(w_un);
    drop(w_gun);
    drop(w_gw);
    drop(w_uw);
    drop(w_guw);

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
                for bucket in &mut buckets {
                    let rows_usize = bucket.rows as usize;
                    let x = UnifiedTensor::new(
                        ctx,
                        &deterministic_vec(rows_usize * hidden, 810 + u64::from(bucket.rows)),
                        &[rows_usize, hidden],
                    );
                    match time_gate_up_width(
                        ctx,
                        engine,
                        &x,
                        rows_usize,
                        hidden,
                        gu_xwide_inter,
                        iters,
                        &w_gxw,
                        &w_uxw,
                        &w_guxw,
                    ) {
                        Ok(res) => bucket.gate_up_xwide = Some(res),
                        Err(err) => {
                            log::warn!(
                                "skipping extra-wide GateUp probe at rows={}: {err}",
                                bucket.rows
                            );
                            bucket.gate_up_xwide = None;
                        }
                    }
                }
            }
            Err(err) => {
                log::warn!("skipping extra-wide GateUp allocation: {err}");
            }
        }
    }

    // Do not stop at the first loss so non-monotonic widths are evaluated fully.
    for bucket in &mut buckets {
        let mut max_w = 0u32;
        for &(w, fused_us, sep_us) in [
            Some(bucket.gate_up_narrow),
            Some(bucket.gate_up_wide),
            bucket.gate_up_xwide,
        ]
        .iter()
        .flatten()
        {
            if fusion_beats_separate(fused_us, sep_us) {
                max_w = w;
            }
        }
        bucket.gate_up_max_fuse_width = max_w;
        gate_up_fuse_max_width_by_rows.insert(bucket.rows, max_w);
    }

    let flash_rows = if votes_64 >= votes_32 && votes_64 > votes_std {
        64
    } else if votes_32 > votes_std {
        32
    } else {
        0
    };

    Ok(AttentionFusionCalibration {
        qkv_fuse_min_rows,
        gate_up_fuse_max_width_by_rows,
        flash_rows,
        flash_coop_preferred: flash_rows > 0,
        buckets,
    })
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
    if iterations == 0 {
        return Err(CalibrationError::InvalidInput(
            "exchange iterations must be at least 1".to_owned(),
        ));
    }

    let (min_12k, med_12k, p95_12k, max_12k) =
        run_exchange_payload(rank_a, rank_b, EXCHANGE_12KB_ELEMS, iterations)?;
    let (min_1m, med_1m, p95_1m, max_1m) =
        run_exchange_payload(rank_a, rank_b, EXCHANGE_1MB_ELEMS, iterations)?;

    let bytes_1m = (EXCHANGE_1MB_ELEMS * 4) as f64;
    let exchange_1mb_gbps = bytes_1m / (med_1m * 1e-6 * 1e9);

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
        std::fs::write(&path, "adapter=X;vendor=1;device=2;driver=D;backend=Vulkan;ferrotensor=0.7.6;schema=2\nunknown_tag\tfoo=bar\nend\n")
            .expect("write corrupt cache");
        let err = parse_calibration_cache(&path, &std::fs::read_to_string(&path).expect("read"))
            .expect_err("reject corrupt cache");
        assert!(matches!(
            err,
            CalibrationError::CorruptCache { line: 2, .. }
        ));
        assert_eq!(load_calibration_cache(&path, &key), None);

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
        assert!(cal.recommends_fuse_qkv(128));
        assert!(cal.recommends_fuse_qkv(256));
        assert!(!cal.recommends_fuse_qkv(512));
        assert!(cal.recommends_fuse_qkv(1024));
        // Non-monotonic GateUp widths follow the measured bucket directly.
        assert!(!cal.recommends_fuse_gate_up(512, 3072));
        assert!(cal.recommends_fuse_gate_up(512, 8192));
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
