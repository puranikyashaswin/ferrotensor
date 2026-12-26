//! Hardware-adaptive four-probe GPU calibrator and on-disk calibration cache.
//!
//! Runs four compute probes on the active GPU (memory roofline, verified
//! matrix-core tiles, decode matvecs, and attention/projection fusion) and
//! persists verified results in a plain-text cache file keyed on adapter,
//! driver, backend, Ferrotensor version, and schema version.

use crate::engine::autotune_cache::{
    clean_header_field, header_text_with_schema, user_cache_file, write_atomic, Platform,
};
use crate::engine::{
    selfcheck, CoopConfig, CoopTile, Epilogue, FusedA, FusedOut, FusedSpec, MatmulPath,
};
use crate::q4::Q4Group;
use crate::{ComputeEngine, ReadbackError, UnifiedTensor, WgpuContext};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Environment variable overriding the on-disk calibration cache file path.
pub const CALIBRATE_CACHE_ENV: &str = "FERROTENSOR_CALIBRATE_CACHE";

/// Environment variable controlling cached hardware calibration (`0|off`, `auto`, `1|on`).
pub const CALIBRATE_ENV: &str = "FERROTENSOR_CALIBRATE";

/// Policy controlling how cached hardware calibration is applied at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrateMode {
    /// Never load the default calibration cache (`0` or `off`).
    Off,
    /// Default (`auto`): seed unset Probe 3/4 defaults and `FERROTENSOR_AUTOTUNE=1`.
    Auto,
    /// Also seed cooperative matmuls in Probe 2's regime without autotuning (`1` or `on`).
    On,
}

impl CalibrateMode {
    /// Parses a [`CALIBRATE_ENV`] value (`None`: unset) into a [`CalibrateMode`].
    #[must_use]
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off") => Self::Off,
            Some("1" | "on") => Self::On,
            _ => Self::Auto,
        }
    }

    /// Reads [`CALIBRATE_ENV`] from the current process environment.
    #[must_use]
    pub fn current() -> Self {
        Self::from_env_value(std::env::var(CALIBRATE_ENV).ok().as_deref())
    }
}

/// Schema version of [`HardwareCalibration`]; incompatible cache files are ignored.
pub const CALIBRATION_SCHEMA_VERSION: u32 = 6;
/// Number of rotated round-robin rounds used by comparative probe timings.
pub const INTERLEAVED_ROUNDS: usize = 7;
/// Representative row buckets timed by Probe 2 (matrix cores).
pub const MATRIX_CORE_ROW_BUCKETS: [u32; 4] = [64, 256, 512, 1024];
/// Representative row buckets timed by Probe 4 (attention and projection fusion).
pub const FUSION_ROW_BUCKETS: [u32; 3] = [256, 512, 1024];
/// Absolute tolerance floor for Probe 2 `f64` matmul parity verification.
pub const MATMUL_PARITY_ATOL: f64 = 1e-3;
/// Relative tolerance factor for Probe 2 `f64` matmul parity verification.
pub const MATMUL_PARITY_RTOL: f64 = 1e-4;

const CACHE_FILE_NAME: &str = "calibrate.txt";
const FUSION_WIN_MARGIN: f64 = 1.03;
const FLASH_FILL_GROUPS: u64 = 160;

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
            Self::VerificationFailed(msg) => write!(f, "calibration verification failed: {msg}"),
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
            _ => None,
        }
    }
}

impl From<ReadbackError> for CalibrationError {
    fn from(err: ReadbackError) -> Self {
        Self::Readback(err)
    }
}

/// Identity tuple used to validate on-disk calibration cache entries.
/// Two identical cards with the same adapter, driver, and backend share one entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationKey {
    /// Sanitized adapter name reported by the driver.
    pub adapter_name: String,
    /// PCI vendor ID (0 where omitted).
    pub vendor_id: u32,
    /// PCI device ID (`AdapterInfo::device`, 0 where omitted).
    pub device_id: u32,
    /// Sanitized `driver driver_info` reported by the backend.
    pub driver: String,
    /// Sanitized backend name (`Vulkan`, `Metal`, `Dx12`, `Gl`, ...).
    pub backend: String,
}

impl CalibrationKey {
    /// Extracts the cache identity key from an open [`WgpuContext`].
    #[must_use]
    pub fn from_context(ctx: &WgpuContext) -> Self {
        let info = ctx.adapter.get_info();
        Self {
            adapter_name: clean_header_field(&info.name),
            vendor_id: info.vendor,
            device_id: info.device,
            driver: format!(
                "{} {}",
                clean_header_field(&info.driver),
                clean_header_field(&info.driver_info)
            ),
            backend: clean_header_field(&format!("{:?}", info.backend)),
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
    /// Maximum absolute error measured against the exact `f64` host reference.
    pub max_abs_err: f64,
    /// Whether the admitted winner passed the `1e-3 + 1e-4 * |want|` parity gate.
    pub verified: bool,
    /// True when the winner stayed non-monotonic across row sizes after re-measurement.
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
    /// Candidate mode label (`wide`, `wide_metal`, `single`, `single_subgroup`, `q8`, `q4`).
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
    /// Fastest f16 candidate mode.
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
    /// Query heads timed for flash attention (`32` on hardware, `1` on software).
    pub attn_heads: u32,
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
    /// Whether fused QKV beat separate QKV by `> 3%` at this row count.
    pub qkv_fused_wins: bool,
    /// Narrow GateUp forward+backward fused vs separate timings `(width, fused_us, separate_us)`.
    pub gate_up_narrow: (u32, f64, f64),
    /// Wide GateUp forward+backward fused vs separate timings `(width, fused_us, separate_us)`.
    pub gate_up_wide: (u32, f64, f64),
    /// Extra-wide (`16384`) GateUp timings when device memory permits.
    pub gate_up_xwide: Option<(u32, f64, f64)>,
    /// Maximum GateUp summed width at which fusion beat separate by `> 3%` (`0` if none).
    pub gate_up_max_fuse_width: u32,
    /// True when any flash-attention mode at this row count stayed non-monotonic.
    pub flash_spoilt: bool,
    /// True when QKV timing at this row count stayed non-monotonic.
    pub qkv_spoilt: bool,
    /// GateUp summed widths whose timings at this row count stayed non-monotonic.
    pub gate_up_spoilt_widths: Vec<u32>,
}

/// Outcome of checking one cooperative flash-attention row size against scalar
/// flash attention in Probe 4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashCoopCheck {
    /// The kernel did not route (`routed == false`): stays "not measured".
    NotMeasured,
    /// The kernel ran and matched scalar flash attention within [`selfcheck::FLASH_TOLERANCE`].
    Verified,
    /// The kernel ran and produced wrong values (non-finite or above tolerance).
    FoundWrong,
}

/// Classifies one cooperative flash-attention parity check against scalar flash.
#[must_use]
pub fn check_flash_coop_output(
    routed: bool,
    got: &[f32],
    ref_out: &[f32],
) -> (FlashCoopCheck, f32) {
    if !routed {
        return (FlashCoopCheck::NotMeasured, 0.0);
    }
    let (err, _) = selfcheck::compare(got, ref_out);
    if err.is_finite() && err <= selfcheck::FLASH_TOLERANCE {
        (FlashCoopCheck::Verified, err)
    } else {
        (FlashCoopCheck::FoundWrong, err)
    }
}

/// Probe 4 output: attention row size and row-dependent projection fusion rules.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionFusionCalibration {
    /// Smallest row bucket where fused QKV beat separate by `> 3%` (`None` if none).
    pub qkv_fuse_min_rows: Option<u32>,
    /// Maximum GateUp summed width where fusion beat separate by `> 3%`, keyed by row bucket.
    pub gate_up_fuse_max_width_by_rows: BTreeMap<u32, u32>,
    /// Forced flash-coop row size summary (`32` or `64`) for timed shapes, or
    /// `0` when per-call auto or standard scalar flash applies.
    pub flash_rows: u32,
    /// Three-state cooperative flash preference: `None` when cooperative flash
    /// attention was not available or not timed (or all buckets spoilt),
    /// `Some(true)` when cooperative flash beat standard overall, and
    /// `Some(false)` when cooperative flash was timed and standard won or tied
    /// (or every cooperative flash row size was found wrong).
    pub flash_coop_preferred: Option<bool>,
    /// Cooperative flash row sizes (`32` and/or `64`) that ran in Probe 4 and
    /// failed parity ("found wrong", distinct from "not measured").
    pub flash_coop_wrong_rows: Vec<u32>,
    /// Per-bucket detailed timing breakdown.
    pub buckets: Vec<AttentionFusionBucket>,
}

impl AttentionFusionCalibration {
    /// True when Probe 4 ran cooperative flash with `rows` (`32` or `64`) and
    /// found its output wrong.
    #[must_use]
    pub fn is_flash_row_wrong(&self, rows: u32) -> bool {
        self.flash_coop_wrong_rows.contains(&rows)
    }

    /// True when every cooperative flash row size supported by `fragment` (`8`
    /// supports only `32`; `16` supports `32` and `64`) was found wrong.
    #[must_use]
    pub fn all_flash_coop_wrong_for_fragment(&self, fragment: u32) -> bool {
        if fragment == 8 {
            self.is_flash_row_wrong(32)
        } else {
            self.is_flash_row_wrong(32) && self.is_flash_row_wrong(64)
        }
    }

    /// True when every QKV bucket is non-spoilt and separate projections beat
    /// fused QKV by more than 3% (as opposed to ties or spoilt timings, where
    /// training keeps the built-in `Auto` default).
    #[must_use]
    pub fn qkv_all_separate_wins(&self) -> bool {
        !self.buckets.is_empty()
            && self.buckets.iter().all(|b| {
                !b.qkv_spoilt && compare_fusion(b.qkv_fused_us, b.qkv_separate_us) == Some(false)
            })
    }

    /// True when bucket `rows` has no spoilt GateUp widths and separate
    /// projections beat fused GateUp by more than 3% at every measured width.
    #[must_use]
    pub fn gate_up_all_separate_wins(&self, rows: u32) -> bool {
        let Some(b) = self.buckets.iter().find(|b| b.rows == rows) else {
            return false;
        };
        b.gate_up_spoilt_widths.is_empty()
            && [
                Some(b.gate_up_narrow),
                Some(b.gate_up_wide),
                b.gate_up_xwide,
            ]
            .into_iter()
            .flatten()
            .all(|(_, f, s)| compare_fusion(f, s) == Some(false))
    }

    /// Returns a calibrated flash-coop row size (`32` or `64`): when one row
    /// size was found wrong in Probe 4, forces the other valid size across all
    /// shapes; otherwise returns a calibrated size only when `(batch, heads,
    /// seq_q, seq_k)` falls within the shape regime timed by Probe 4.
    #[must_use]
    pub fn recommended_flash_rows(
        &self,
        batch: u32,
        heads: u32,
        seq_q: u32,
        seq_k: u32,
    ) -> Option<u32> {
        let w32 = self.is_flash_row_wrong(32);
        let w64 = self.is_flash_row_wrong(64);
        if w32 && w64 {
            return None;
        }
        if w32 {
            return (self.flash_coop_preferred != Some(false)).then_some(64);
        }
        if w64 {
            return (self.flash_coop_preferred != Some(false)).then_some(32);
        }
        if self.flash_coop_preferred != Some(true)
            || seq_q != seq_k
            || seq_q < 32
            || batch == 0
            || heads == 0
        {
            return None;
        }
        if self
            .buckets
            .iter()
            .any(|b| !b.flash_spoilt && b.flash_coop_32_us.is_some() && b.winning_flash_rows == 32)
            && self.buckets.iter().all(|b| b.flash_coop_64_us.is_none())
        {
            return Some(32);
        }
        let timed: Vec<(u32, u64, u32)> = self
            .buckets
            .iter()
            .filter(|b| {
                !b.flash_spoilt
                    && b.flash_coop_32_us.is_some()
                    && b.flash_coop_64_us.is_some()
                    && matches!(b.winning_flash_rows, 32 | 64)
            })
            .map(|b| {
                let b_groups = u64::from(b.rows.div_ceil(64)) * u64::from(b.attn_heads.max(1));
                (b.rows, b_groups, b.winning_flash_rows)
            })
            .collect();
        if timed.is_empty() {
            return None;
        }
        let groups = u64::from(batch) * u64::from(heads) * u64::from(seq_q.div_ceil(64));
        let min_groups = timed.iter().map(|&(_, g, _)| g).min()?;
        let max_groups = timed.iter().map(|&(_, g, _)| g).max()?;
        let min_seq = timed.iter().map(|&(r, _, _)| r).min()?;
        let max_seq = timed.iter().map(|&(r, _, _)| r).max()?;
        if groups < min_groups
            || groups > max_groups.saturating_mul(3) / 2
            || seq_q < min_seq / 2
            || seq_q > max_seq.saturating_mul(3) / 2
        {
            return None;
        }
        timed
            .iter()
            .min_by_key(|&&(b_rows, b_groups, _)| {
                (groups.abs_diff(b_groups), seq_q.abs_diff(b_rows))
            })
            .map(|&(_, _, win)| win)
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
    /// Total wall seconds spent executing the probes.
    pub calibration_seconds: f64,
}

fn compare_fusion(fused_us: f64, separate_us: f64) -> Option<bool> {
    if !fused_us.is_finite() || !separate_us.is_finite() {
        return None;
    }
    if fused_us * FUSION_WIN_MARGIN < separate_us {
        Some(true)
    } else if separate_us * FUSION_WIN_MARGIN < fused_us {
        Some(false)
    } else {
        None
    }
}

impl HardwareCalibration {
    #[cfg(test)]
    pub(crate) fn test_stub() -> Self {
        Self {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            ferrotensor_version: env!("CARGO_PKG_VERSION").to_owned(),
            adapter_name: "Test GPU".to_owned(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv 1.0".to_owned(),
            backend: "Vulkan".to_owned(),
            memory_roofline: MemoryRoofline {
                vram_gbps: 500.0,
                l2_gbps: 1500.0,
                reduction_gbps: 400.0,
                reduction_gelem_per_s: 100.0,
                subgroup_size: Some(32),
                large_buffer_bytes: 64 << 20,
                l2_buffer_bytes: 1 << 20,
            },
            matrix_cores: MatrixCoresCalibration {
                coop_available: true,
                peak_tflops: 60.0,
                buckets: Vec::new(),
            },
            decode_skinny: DecodeSkinnyCalibration {
                preferred_m1_f16_mode: "wide".to_owned(),
                buckets: Vec::new(),
            },
            attention_fusion: AttentionFusionCalibration {
                qkv_fuse_min_rows: Some(256),
                gate_up_fuse_max_width_by_rows: BTreeMap::new(),
                flash_rows: 0,
                flash_coop_preferred: Some(true),
                flash_coop_wrong_rows: Vec::new(),
                buckets: Vec::new(),
            },
            calibration_seconds: 1.0,
        }
    }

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

    /// True when this calibration matches `key`, schema version, and crate version.
    #[must_use]
    pub fn matches_key(&self, key: &CalibrationKey) -> bool {
        self.schema_version == CALIBRATION_SCHEMA_VERSION
            && self.ferrotensor_version == env!("CARGO_PKG_VERSION")
            && self.cache_key() == *key
    }

    /// Returns calibrated flash-coop rows (`32` or `64`) only on shapes within
    /// Probe 4's timed regime, or `None` so the built-in rule decides.
    #[must_use]
    pub fn recommended_flash_rows(
        &self,
        batch: u32,
        heads: u32,
        seq_q: u32,
        seq_k: u32,
    ) -> Option<u32> {
        self.attention_fusion
            .recommended_flash_rows(batch, heads, seq_q, seq_k)
    }

    /// Returns whether calibrated rules recommend fusing QKV at `rows`, or `None`
    /// when spoilt or within the 3% tie deadband (`Auto`).
    #[must_use]
    pub fn recommends_fuse_qkv(&self, rows: u32) -> Option<bool> {
        let bucket = nearest_fusion_bucket(rows);
        if let Some(b) = self
            .attention_fusion
            .buckets
            .iter()
            .find(|b| b.rows == bucket)
        {
            return (!b.qkv_spoilt)
                .then(|| compare_fusion(b.qkv_fused_us, b.qkv_separate_us))
                .flatten();
        }
        self.attention_fusion
            .qkv_fuse_min_rows
            .map(|min_rows| rows >= min_rows)
    }

    /// Returns whether calibrated rules recommend fusing GateUp of summed width
    /// `width` at `rows`, or `None` when spoilt, tied within 3%, or bracketed by
    /// disagreeing measured widths (`Auto`).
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
            let measured: Vec<(u32, Option<bool>, bool)> = [
                Some(b.gate_up_narrow),
                Some(b.gate_up_wide),
                b.gate_up_xwide,
            ]
            .into_iter()
            .flatten()
            .map(|(w, f, s)| {
                (
                    w,
                    compare_fusion(f, s),
                    b.gate_up_spoilt_widths.contains(&w),
                )
            })
            .collect();
            if let Some(&(_, rec, spoilt)) = measured.iter().find(|&&(w, _, _)| w == width) {
                return (!spoilt).then_some(rec).flatten();
            }
            let below = measured.iter().rev().find(|&&(w, _, _)| w < width);
            let above = measured.iter().find(|&&(w, _, _)| w > width);
            return match (below, above) {
                (Some(&(_, r_lo, sp_lo)), Some(&(_, r_hi, sp_hi))) => {
                    (!sp_lo && !sp_hi && r_lo == r_hi).then_some(r_lo).flatten()
                }
                (Some(&(_, r, sp)), None) | (None, Some(&(_, r, sp))) => {
                    (!sp).then_some(r).flatten()
                }
                (None, None) => None,
            };
        }
        self.attention_fusion
            .gate_up_fuse_max_width_by_rows
            .get(&bucket)
            .copied()
            .map(|max_width| max_width > 0 && width <= max_width)
    }
}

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
#[derive(Clone, Debug, Default)]
pub struct CalibrateOptions {
    /// Ignore any cached calibration and re-run all probes.
    pub retune: bool,
    /// Explicit cache file path overriding [`CALIBRATE_CACHE_ENV`] and defaults.
    pub cache_path: Option<PathBuf>,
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

/// Resolves the default calibration cache path from environment variables.
#[must_use]
pub fn default_calibration_cache_path() -> Option<PathBuf> {
    resolve_cache_path(&|name| std::env::var(name).ok(), Platform::current())
}

#[must_use]
pub(crate) fn resolve_cache_path(
    get: &dyn Fn(&str) -> Option<String>,
    platform: Platform,
) -> Option<PathBuf> {
    let non_empty = |name: &str| get(name).filter(|v| !v.trim().is_empty());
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
    user_cache_file(get, platform, CACHE_FILE_NAME)
}

// ---------------------------------------------------------------------------
// Compact cache codec (one typed field helper; derived values recomputed)
// ---------------------------------------------------------------------------

trait CacheVal: Sized {
    fn fmt_val(&self) -> String;
    fn parse_val(raw: &str) -> Option<Self>;
}

macro_rules! impl_std_val {
    ($($t:ty),+) => {$(
        impl CacheVal for $t {
            fn fmt_val(&self) -> String { self.to_string() }
            fn parse_val(raw: &str) -> Option<Self> { raw.parse().ok() }
        }
    )+};
}
impl_std_val!(u32, u64, usize, bool);

impl CacheVal for f64 {
    fn fmt_val(&self) -> String {
        format!("{self:?}")
    }
    fn parse_val(raw: &str) -> Option<Self> {
        raw.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
    }
}
impl CacheVal for String {
    fn fmt_val(&self) -> String {
        clean_header_field(self)
    }
    fn parse_val(raw: &str) -> Option<Self> {
        Some(raw.to_owned())
    }
}
impl CacheVal for Option<u32> {
    fn fmt_val(&self) -> String {
        self.map_or_else(|| "none".into(), |v| v.to_string())
    }
    fn parse_val(raw: &str) -> Option<Self> {
        if raw == "none" {
            Some(None)
        } else {
            raw.parse().ok().map(Some)
        }
    }
}
impl CacheVal for Option<f64> {
    fn fmt_val(&self) -> String {
        self.map_or_else(|| "none".into(), |v| format!("{v:?}"))
    }
    fn parse_val(raw: &str) -> Option<Self> {
        if raw == "none" {
            Some(None)
        } else {
            raw.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(Some)
        }
    }
}
impl CacheVal for Vec<u32> {
    fn fmt_val(&self) -> String {
        if self.is_empty() {
            "none".into()
        } else {
            self.iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        }
    }
    fn parse_val(raw: &str) -> Option<Self> {
        if raw == "none" {
            return Some(Vec::new());
        }
        let mut out = Vec::new();
        for p in raw.split(',') {
            let v: u32 = p.parse().ok()?;
            if out.last().is_some_and(|&prev| v <= prev) {
                return None;
            }
            out.push(v);
        }
        Some(out)
    }
}

struct RecWriter<'a> {
    out: &'a mut String,
    first: bool,
}
impl<'a> RecWriter<'a> {
    fn begin(out: &'a mut String, tag: &str) -> Self {
        out.push_str(tag);
        out.push('\t');
        Self { out, first: true }
    }
    fn kv(&mut self, k: &str, v: &impl CacheVal) -> &mut Self {
        if !self.first {
            self.out.push(';');
        }
        self.first = false;
        self.out.push_str(k);
        self.out.push('=');
        self.out.push_str(&v.fmt_val());
        self
    }
    fn end(self) {
        self.out.push('\n');
    }
}

struct RecReader<'a> {
    map: BTreeMap<&'a str, &'a str>,
    path: &'a Path,
    line: usize,
}
impl<'a> RecReader<'a> {
    fn parse(s: &'a str, path: &'a Path, line: usize) -> Result<Self, CalibrationError> {
        let mut map = BTreeMap::new();
        for part in s.split(';') {
            let (k, v) = part
                .split_once('=')
                .ok_or_else(|| CalibrationError::CorruptCache {
                    path: path.to_path_buf(),
                    line,
                    reason: "missing '=' in field",
                })?;
            if k.is_empty() || map.insert(k, v).is_some() {
                return Err(CalibrationError::CorruptCache {
                    path: path.to_path_buf(),
                    line,
                    reason: "empty or duplicate field",
                });
            }
        }
        Ok(Self { map, path, line })
    }
    fn get<T: CacheVal>(&self, k: &str) -> Result<T, CalibrationError> {
        self.map
            .get(k)
            .copied()
            .and_then(T::parse_val)
            .ok_or_else(|| CalibrationError::CorruptCache {
                path: self.path.to_path_buf(),
                line: self.line,
                reason: "missing or invalid field",
            })
    }
    fn pos(&self, k: &str) -> Result<f64, CalibrationError> {
        let v: f64 = self.get(k)?;
        (v > 0.0)
            .then_some(v)
            .ok_or_else(|| CalibrationError::CorruptCache {
                path: self.path.to_path_buf(),
                line: self.line,
                reason: "non-positive measurement",
            })
    }
}

struct RawMatrix {
    m_bucket: u32,
    k: u32,
    n: u32,
    winning_kernel: String,
    winning_split: u32,
    time_us: f64,
    candidates_timed: usize,
    max_abs_err: f64,
    spoilt: bool,
}

fn render_calibration_cache(cal: &HardwareCalibration) -> String {
    let mut out = String::with_capacity(1536);
    if cal.ferrotensor_version == env!("CARGO_PKG_VERSION") {
        out.push_str(&header_text_with_schema(
            (&cal.adapter_name, cal.vendor_id, cal.device_id),
            &cal.driver,
            &cal.backend,
            cal.schema_version,
        ));
        out.push('\n');
    } else {
        out.push_str(&format!(
            "adapter={};vendor={};device={};driver={};backend={};ferrotensor={};schema={}\n",
            clean_header_field(&cal.adapter_name),
            cal.vendor_id,
            cal.device_id,
            clean_header_field(&cal.driver),
            clean_header_field(&cal.backend),
            clean_header_field(&cal.ferrotensor_version),
            cal.schema_version,
        ));
    }
    let r = &cal.memory_roofline;
    RecWriter::begin(&mut out, "roofline")
        .kv("coop", &cal.matrix_cores.coop_available)
        .kv("secs", &cal.calibration_seconds)
        .kv("vram", &r.vram_gbps)
        .kv("l2", &r.l2_gbps)
        .kv("red", &r.reduction_gbps)
        .kv("gelem", &r.reduction_gelem_per_s)
        .kv("sg", &r.subgroup_size)
        .kv("large", &r.large_buffer_bytes)
        .kv("l2b", &r.l2_buffer_bytes)
        .kv("fwrong", &cal.attention_fusion.flash_coop_wrong_rows);
    out.push('\n');
    for b in &cal.matrix_cores.buckets {
        RecWriter::begin(&mut out, "matrix")
            .kv("m", &b.m_bucket)
            .kv("k", &b.k)
            .kv("n", &b.n)
            .kv("kern", &b.winning_kernel)
            .kv("split", &b.winning_split)
            .kv("us", &b.time_us)
            .kv("timed", &b.candidates_timed)
            .kv("err", &b.max_abs_err)
            .kv("spoilt", &b.spoilt);
        out.push('\n');
    }
    for b in &cal.decode_skinny.buckets {
        for c in &b.candidates {
            RecWriter::begin(&mut out, "decode")
                .kv("m", &b.m)
                .kv("k", &b.k)
                .kv("n", &b.n)
                .kv("mode", &c.mode)
                .kv("dtype", &c.dtype)
                .kv("us", &c.time_us)
                .kv("gbps", &c.effective_gbps)
                .kv("spoilt", &c.spoilt);
            out.push('\n');
        }
    }
    for b in &cal.attention_fusion.buckets {
        let (xw_w, xw_f, xw_s) = match b.gate_up_xwide {
            Some((w, f, s)) => (Some(w), Some(f), Some(s)),
            None => (None, None, None),
        };
        let mut w = RecWriter::begin(&mut out, "fusion");
        w.kv("rows", &b.rows)
            .kv("heads", &b.attn_heads)
            .kv("std", &b.flash_standard_us)
            .kv("c32", &b.flash_coop_32_us)
            .kv("c64", &b.flash_coop_64_us)
            .kv("qf", &b.qkv_fused_us)
            .kv("qs", &b.qkv_separate_us)
            .kv("nw", &b.gate_up_narrow.0)
            .kv("nf", &b.gate_up_narrow.1)
            .kv("ns", &b.gate_up_narrow.2)
            .kv("ww", &b.gate_up_wide.0)
            .kv("wf", &b.gate_up_wide.1)
            .kv("ws", &b.gate_up_wide.2)
            .kv("xw", &xw_w)
            .kv("xf", &xw_f)
            .kv("xs", &xw_s)
            .kv("fsp", &b.flash_spoilt)
            .kv("qsp", &b.qkv_spoilt)
            .kv("gsp", &b.gate_up_spoilt_widths);
        w.end();
    }
    out.push_str("end\n");
    out
}

fn parse_calibration_cache(
    path: &Path,
    text: &str,
) -> Result<HardwareCalibration, CalibrationError> {
    let corrupt = |line, reason| CalibrationError::CorruptCache {
        path: path.to_path_buf(),
        line,
        reason,
    };
    let body = text
        .strip_suffix("end\n")
        .ok_or_else(|| corrupt(text.lines().count().max(1), "missing completion marker"))?;
    let mut lines = body.lines().enumerate();
    let (_, header_line) = lines.next().ok_or_else(|| corrupt(1, "empty cache file"))?;
    let hdr = RecReader::parse(header_line, path, 1)?;
    let (adapter_name, vendor_id, device_id, driver, backend, ferrotensor_version, schema_version) = (
        hdr.get("adapter")?,
        hdr.get("vendor")?,
        hdr.get("device")?,
        hdr.get("driver")?,
        hdr.get("backend")?,
        hdr.get("ferrotensor")?,
        hdr.get("schema")?,
    );

    let mut meta_roof: Option<(bool, f64, MemoryRoofline, Vec<u32>)> = None;
    let mut raw_matrix = Vec::new();
    let mut raw_decode: Vec<((u32, u32, u32), Vec<DecodeKernelTiming>)> = Vec::new();
    let mut raw_fusion = Vec::new();

    for (idx, raw_line) in lines {
        let ln = idx + 1;
        if raw_line.trim().is_empty() {
            continue;
        }
        let (tag, fields) = raw_line
            .split_once('\t')
            .ok_or_else(|| corrupt(ln, "missing tab"))?;
        let r = RecReader::parse(fields, path, ln)?;
        match tag {
            "roofline" => {
                if meta_roof.is_some() {
                    return Err(corrupt(ln, "duplicate roofline"));
                }
                let fwrong: Vec<u32> = r.get("fwrong")?;
                if fwrong.iter().any(|&rows| rows != 32 && rows != 64) {
                    return Err(corrupt(ln, "invalid flash_coop_wrong_rows"));
                }
                meta_roof = Some((
                    r.get("coop")?,
                    r.get("secs")?,
                    MemoryRoofline {
                        vram_gbps: r.pos("vram")?,
                        l2_gbps: r.pos("l2")?,
                        reduction_gbps: r.pos("red")?,
                        reduction_gelem_per_s: r.pos("gelem")?,
                        subgroup_size: r.get("sg")?,
                        large_buffer_bytes: r.get("large")?,
                        l2_buffer_bytes: r.get("l2b")?,
                    },
                    fwrong,
                ));
            }
            "matrix" => {
                let (split, timed): (u32, usize) = (r.get("split")?, r.get("timed")?);
                if split == 0 || timed == 0 {
                    return Err(corrupt(ln, "invalid matrix count"));
                }
                raw_matrix.push(RawMatrix {
                    m_bucket: r.get("m")?,
                    k: r.get("k")?,
                    n: r.get("n")?,
                    winning_kernel: r.get("kern")?,
                    winning_split: split,
                    time_us: r.pos("us")?,
                    candidates_timed: timed,
                    max_abs_err: r.get("err")?,
                    spoilt: r.get("spoilt")?,
                });
            }
            "decode" => {
                let shape = (r.get("m")?, r.get("k")?, r.get("n")?);
                let cand = DecodeKernelTiming {
                    mode: r.get("mode")?,
                    dtype: r.get("dtype")?,
                    time_us: r.pos("us")?,
                    effective_gbps: r.pos("gbps")?,
                    spoilt: r.get("spoilt")?,
                };
                if let Some((_, list)) = raw_decode.iter_mut().find(|(s, _)| *s == shape) {
                    list.push(cand);
                } else {
                    raw_decode.push((shape, vec![cand]));
                }
            }
            "fusion" => {
                let (nw, ww): (u32, u32) = (r.get("nw")?, r.get("ww")?);
                let (xw, xf, xs): (Option<u32>, Option<f64>, Option<f64>) =
                    (r.get("xw")?, r.get("xf")?, r.get("xs")?);
                let gate_up_xwide = match (xw, xf, xs) {
                    (Some(w), Some(fu), Some(su)) => Some((w, fu, su)),
                    (None, None, None) => None,
                    _ => return Err(corrupt(ln, "inconsistent gate_up_xwide")),
                };
                let gsp: Vec<u32> = r.get("gsp")?;
                if gsp.iter().any(|&w| w != nw && w != ww && Some(w) != xw) {
                    return Err(corrupt(ln, "spoilt width mismatch"));
                }
                raw_fusion.push(AttentionFusionBucket {
                    rows: r.get("rows")?,
                    attn_heads: r.get("heads")?,
                    flash_standard_us: r.pos("std")?,
                    flash_coop_32_us: r.get("c32")?,
                    flash_coop_64_us: r.get("c64")?,
                    winning_flash_rows: 0,
                    qkv_fused_us: r.pos("qf")?,
                    qkv_separate_us: r.pos("qs")?,
                    qkv_fused_wins: false,
                    gate_up_narrow: (nw, r.pos("nf")?, r.pos("ns")?),
                    gate_up_wide: (ww, r.pos("wf")?, r.pos("ws")?),
                    gate_up_xwide,
                    gate_up_max_fuse_width: 0,
                    flash_spoilt: r.get("fsp")?,
                    qkv_spoilt: r.get("qsp")?,
                    gate_up_spoilt_widths: gsp,
                });
            }
            _ => return Err(corrupt(ln, "unknown record tag")),
        }
    }

    let (coop_available, calibration_seconds, memory_roofline, flash_wrong) =
        meta_roof.ok_or_else(|| corrupt(1, "missing roofline"))?;
    let matrix_cores = finalize_matrix_cores(coop_available, memory_roofline.vram_gbps, raw_matrix);
    let decode_skinny = finalize_decode_skinny(backend == "Metal", raw_decode)?;
    let attention_fusion = finalize_attention_fusion_with_wrong(raw_fusion, flash_wrong);

    Ok(HardwareCalibration {
        schema_version,
        ferrotensor_version,
        adapter_name,
        vendor_id,
        device_id,
        driver,
        backend,
        memory_roofline,
        matrix_cores,
        decode_skinny,
        attention_fusion,
        calibration_seconds,
    })
}

/// Loads a cached [`HardwareCalibration`] from `path` if valid and matching `expected_key`.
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
    match parse_calibration_cache(path, &text) {
        Ok(cal) => cal.matches_key(expected_key).then_some(cal),
        Err(e) => {
            log::warn!("ignoring corrupt calibration cache {}: {e}", path.display());
            None
        }
    }
}

/// Loads cached [`HardwareCalibration`] from the default path unless `FERROTENSOR_CALIBRATE=0|off`.
#[must_use]
pub fn load_default_calibration_cache(ctx: &WgpuContext) -> Option<HardwareCalibration> {
    (CalibrateMode::current() != CalibrateMode::Off)
        .then(default_calibration_cache_path)
        .flatten()
        .and_then(|p| load_calibration_cache(&p, &CalibrationKey::from_context(ctx)))
}

/// Persists `calibration` to `path` atomically via [`write_atomic`].
///
/// # Errors
/// Returns [`CalibrationError`] on round-trip validation or I/O failure.
pub fn save_calibration_cache(
    path: &Path,
    calibration: &HardwareCalibration,
) -> Result<(), CalibrationError> {
    let text = render_calibration_cache(calibration);
    if parse_calibration_cache(path, &text)? != *calibration {
        return Err(CalibrationError::InvalidInput(
            "calibration does not round-trip through cache serialization".into(),
        ));
    }
    write_atomic(path, &text).map_err(|source| CalibrationError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Runs the four hardware calibration probes (or serves a valid cached result).
///
/// # Errors
/// Returns [`CalibrationError`] if any probe fails or an explicit cache write fails.
pub fn calibrate_hardware(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    options: &CalibrateOptions,
) -> Result<CalibrationOutcome, CalibrationError> {
    let key = CalibrationKey::from_context(ctx);
    let cache_path = options
        .cache_path
        .clone()
        .or_else(default_calibration_cache_path);
    if !options.retune {
        if let Some(calibration) = cache_path
            .as_deref()
            .and_then(|p| load_calibration_cache(p, &key))
        {
            return Ok(CalibrationOutcome {
                calibration,
                from_cache: true,
                cache_path,
            });
        }
    }
    let started = Instant::now();
    let memory_roofline = probe_memory_roofline(ctx, engine)?;
    let matrix_cores = probe_matrix_cores(ctx, engine, &memory_roofline)?;
    let decode_skinny = probe_decode_skinny(ctx, engine)?;
    let attention_fusion = probe_attention_and_fusion(ctx, engine)?;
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
        calibration_seconds: started.elapsed().as_secs_f64(),
    };
    if let Some(path) = &cache_path {
        if let Err(err) = save_calibration_cache(path, &calibration) {
            if options.cache_path.is_some() {
                return Err(err);
            }
            log::warn!("cannot persist calibration cache: {err}");
        }
    }
    Ok(CalibrationOutcome {
        calibration,
        from_cache: false,
        cache_path,
    })
}

// ---------------------------------------------------------------------------
// Shared timing, monotonicity, and deterministic host helpers
// ---------------------------------------------------------------------------

/// Runs `rounds` rotated round-robin passes over `num_candidates` and returns
/// each candidate's median timing.
///
/// # Errors
/// Returns [`CalibrationError`] on invalid `rounds`, timing error, or non-positive values.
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
    let mut samples = vec![Vec::with_capacity(rounds); num_candidates];
    for round in 0..rounds {
        for i in 0..num_candidates {
            let idx = (round + i) % num_candidates;
            let us = time_one(idx)?;
            if !us.is_finite() || us <= 0.0 {
                return Err(CalibrationError::Kernel(
                    "invalid interleaved timing".into(),
                ));
            }
            samples[idx].push(us);
        }
    }
    Ok(samples
        .iter_mut()
        .map(|s| {
            s.sort_by(f64::total_cmp);
            let n = s.len();
            if n.is_multiple_of(2) {
                s[n / 2 - 1].midpoint(s[n / 2])
            } else {
                s[n / 2]
            }
        })
        .collect())
}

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

/// Returns every smaller row size whose median strictly exceeds the next larger.
#[must_use]
pub fn detect_spoilt_buckets(series: &[(u32, f64)]) -> Vec<u32> {
    series
        .windows(2)
        .filter_map(|p| {
            let ((ms, ts), (ml, tl)) = (p[0], p[1]);
            (ms < ml && ts.is_finite() && tl.is_finite() && ts > tl).then_some(ms)
        })
        .collect()
}

fn resolve_spoilt<const K: usize>(
    rows: &[u32],
    timings: &mut [[f64; K]],
    mut remeasure: impl FnMut(usize, usize) -> Result<([f64; K], [f64; K]), CalibrationError>,
) -> Result<(Vec<bool>, usize), CalibrationError> {
    let n = rows.len();
    let (mut spoilt, mut remeasures) = (vec![false; n], 0usize);
    if n < 2 {
        return Ok((spoilt, remeasures));
    }
    let inverted = |ms, s: [f64; K], ml, l: [f64; K]| {
        (0..K).any(|j| !detect_spoilt_buckets(&[(ms, s[j]), (ml, l[j])]).is_empty())
    };
    let mut ref_idx = n - 1;
    for small in (0..n - 1).rev() {
        if inverted(rows[small], timings[small], rows[ref_idx], timings[ref_idx]) {
            remeasures += 1;
            let (fs, fl) = remeasure(small, ref_idx)?;
            for j in 0..K {
                timings[small][j] = timings[small][j].min(fs[j]);
                timings[ref_idx][j] = timings[ref_idx][j].min(fl[j]);
            }
            if inverted(rows[small], timings[small], rows[ref_idx], timings[ref_idx]) {
                spoilt[small] = true;
                continue;
            }
        }
        ref_idx = small;
    }
    Ok((spoilt, remeasures))
}

fn measure_gpu_seconds(
    ctx: &WgpuContext,
    f: impl FnOnce() -> Result<(), CalibrationError>,
) -> Result<f64, CalibrationError> {
    ctx.try_synchronize()?;
    let start = Instant::now();
    f()?;
    ctx.try_synchronize()?;
    let secs = start.elapsed().as_secs_f64();
    (secs.is_finite() && secs > 0.0)
        .then_some(secs)
        .ok_or_else(|| CalibrationError::Kernel("invalid GPU timing".into()))
}

fn non_zero_gpu_tensor(ctx: &WgpuContext, shape: &[usize], seed: u64, scale: f32) -> UnifiedTensor {
    const SEED_ELEMS: usize = 16_384;
    let elems: usize = shape.iter().product();
    let tile = elems.clamp(1, SEED_ELEMS);
    let mut host = selfcheck::values(tile, seed);
    for (i, v) in host.iter_mut().enumerate() {
        *v = (if v.abs() < 1e-3 {
            if i.is_multiple_of(2) {
                0.125
            } else {
                -0.125
            }
        } else {
            *v
        }) * scale;
    }
    let seed_t = UnifiedTensor::new(ctx, &host, &[tile]);
    if elems <= SEED_ELEMS {
        return seed_t.reshaped(shape);
    }
    let dst = UnifiedTensor::empty(ctx, shape);
    let mut off = 0usize;
    while off < elems {
        let chunk = (elems - off).min(tile);
        ctx.copy_buffer_range(
            seed_t.buffer(),
            0,
            dst.buffer(),
            (off * 4) as u64,
            (chunk * 4) as u64,
        );
        off += chunk;
    }
    dst
}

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

// ---------------------------------------------------------------------------
// Probe 1: Memory roofline (VRAM streaming, L2 streaming, reduction rate)
// ---------------------------------------------------------------------------

/// Probe 1: measures large-buffer VRAM bandwidth, L2-resident bandwidth, and
/// workgroup/subgroup reduction throughput.
///
/// # Errors
/// Returns [`CalibrationError`] on invalid device limits, GPU failure, or verification mismatch.
pub fn probe_memory_roofline(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<MemoryRoofline, CalibrationError> {
    let software = ctx.profile().is_software();
    let max_elems = usize::try_from(
        ctx.profile()
            .max_storage_binding_size
            .min(ctx.profile().max_buffer_size)
            / 4,
    )
    .unwrap_or(usize::MAX);
    if max_elems < 65_536 {
        return Err(CalibrationError::InvalidInput(
            "device binding limit too small".into(),
        ));
    }
    let time_add = |elems: usize, warmup: usize, iters: usize, sa: u64, sb: u64| {
        let bytes = (elems * 4) as u64;
        let (a, b, out) = (
            non_zero_gpu_tensor(ctx, &[elems], sa, 1.0),
            non_zero_gpu_tensor(ctx, &[elems], sb, 1.0),
            UnifiedTensor::empty(ctx, &[elems]),
        );
        for _ in 0..warmup {
            engine.add(ctx, &a, &b, &out);
        }
        ctx.try_synchronize()?;
        let secs = measure_gpu_seconds(ctx, || {
            for _ in 0..iters {
                engine.add(ctx, &a, &b, &out);
            }
            Ok(())
        })?;
        let (av, bv, ov) = (
            pollster::block_on(a.to_vec(ctx))?,
            pollster::block_on(b.to_vec(ctx))?,
            pollster::block_on(out.to_vec(ctx))?,
        );
        if av.len() != ov.len()
            || av
                .iter()
                .zip(&bv)
                .zip(&ov)
                .any(|((&x, &y), &z)| !z.is_finite() || z != x + y)
        {
            return Err(CalibrationError::VerificationFailed(
                "roofline add mismatch".into(),
            ));
        }
        Ok::<_, CalibrationError>(((3.0 * bytes as f64 * iters as f64) / (secs * 1e9), bytes))
    };

    let (vram_gbps, large_buffer_bytes) = time_add(
        (if software { 1 << 20 } else { 16 << 20 }).min(max_elems),
        2,
        if software { 3 } else { 6 },
        11,
        29,
    )?;
    let (l2_gbps, l2_buffer_bytes) = time_add(
        (if software { 65_536 } else { 262_144 }).min(max_elems),
        4,
        if software { 8 } else { 256 },
        47,
        61,
    )?;

    let red_elems = (if software { 262_144 } else { 4 << 20 })
        .min(max_elems)
        .max(crate::SUM_SQUARES_CHUNK.min(max_elems));
    let (red_chunks, red_iters) = (
        red_elems.div_ceil(crate::SUM_SQUARES_CHUNK),
        if software { 4 } else { 12 },
    );
    let (src_red, out_red) = (
        non_zero_gpu_tensor(ctx, &[red_elems], 73, 0.25),
        UnifiedTensor::empty(ctx, &[red_chunks]),
    );
    for _ in 0..2 {
        let _ = engine.sum_squares_partial(ctx, &src_red, &out_red, 0);
    }
    ctx.try_synchronize()?;
    let red_secs = measure_gpu_seconds(ctx, || {
        for _ in 0..red_iters {
            let _ = engine.sum_squares_partial(ctx, &src_red, &out_red, 0);
        }
        Ok(())
    })?;
    let partials = pollster::block_on(out_red.to_vec(ctx))?;
    if partials.len() != red_chunks || partials.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(CalibrationError::VerificationFailed(
            "invalid sum_squares_partial".into(),
        ));
    }
    Ok(MemoryRoofline {
        vram_gbps,
        l2_gbps,
        reduction_gbps: (((red_elems + red_chunks) * 4) as f64 * red_iters as f64)
            / (red_secs * 1e9),
        reduction_gelem_per_s: (red_elems as f64 * red_iters as f64) / (red_secs * 1e9),
        subgroup_size: ctx.profile().fixed_subgroup_size,
        large_buffer_bytes,
        l2_buffer_bytes,
    })
}

// ---------------------------------------------------------------------------
// Probe 2: Matrix cores with exact f64 parity gate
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

/// Diagnostic streaming-bandwidth traffic estimate in microseconds for `[m, k] @ [k, n]`.
#[must_use]
pub fn sol_matmul_lower_bound_us(m: u32, k: u32, n: u32, split: u32, vram_gbps: f64) -> f64 {
    if !vram_gbps.is_finite() || vram_gbps <= 0.0 {
        return 0.0;
    }
    let (m64, k64, n64) = (f64::from(m), f64::from(k), f64::from(n));
    let base = m64 * k64 * 4.0 + k64 * n64 * 2.0 + m64 * n64 * 4.0;
    let extra = if split > 1 {
        2.0 * f64::from(split) * m64 * n64 * 4.0
    } else {
        0.0
    };
    ((base + extra) / (vram_gbps * 1e9)) * 1e6
}

fn finalize_matrix_cores(
    coop_available: bool,
    vram_gbps: f64,
    recs: Vec<RawMatrix>,
) -> MatrixCoresCalibration {
    let mut peak_tflops = 0.0f64;
    let buckets = recs
        .into_iter()
        .map(|r| {
            let tflops =
                (2.0 * f64::from(r.m_bucket) * f64::from(r.k) * f64::from(r.n)) / (r.time_us * 1e6);
            peak_tflops = peak_tflops.max(tflops);
            MatmulBucketResult {
                m_bucket: r.m_bucket,
                k: r.k,
                n: r.n,
                winning_kernel: r.winning_kernel,
                winning_split: r.winning_split,
                time_us: r.time_us,
                achieved_tflops: tflops,
                sol_lower_bound_us: sol_matmul_lower_bound_us(r.m_bucket, r.k, r.n, 1, vram_gbps),
                candidates_timed: r.candidates_timed,
                max_abs_err: r.max_abs_err,
                verified: true,
                spoilt: r.spoilt,
            }
        })
        .collect();
    MatrixCoresCalibration {
        coop_available,
        peak_tflops,
        buckets,
    }
}

/// Verifies `got` (`[m, n]` f32) against an exact `f64` host reference of
/// `a_f16[m, k] @ b_f16[k, n]` under tolerance `1e-3 + 1e-4 * |want|`.
#[must_use]
pub fn verify_matmul_f64(
    got: &[f32],
    a_f16: &[f32],
    b_f16: &[f32],
    (m, k, n): (usize, usize, usize),
) -> MatmulParityResult {
    let fail = |tol| MatmulParityResult {
        passed: false,
        max_abs_err: f64::INFINITY,
        worst_allowed_err: tol,
    };
    if m.checked_mul(n) != Some(got.len())
        || m.checked_mul(k) != Some(a_f16.len())
        || k.checked_mul(n) != Some(b_f16.len())
    {
        return fail(0.0);
    }
    if m == 0 || n == 0 {
        return MatmulParityResult {
            passed: true,
            max_abs_err: 0.0,
            worst_allowed_err: MATMUL_PARITY_ATOL,
        };
    }
    let chunk = (m / 32).max(1);
    let ranges: Vec<_> = (0..m)
        .step_by(chunk)
        .map(|s| s..(s + chunk).min(m))
        .collect();
    let partials = crate::par::map(ranges, |rows| {
        let (mut passed, mut max_err, mut worst_tol) = (true, 0.0f64, MATMUL_PARITY_ATOL);
        let mut acc = vec![0.0f64; n];
        for i in rows {
            acc.fill(0.0);
            for (p, &av) in a_f16[i * k..(i + 1) * k].iter().enumerate() {
                let a_val = f64::from(av);
                for (sum, &bv) in acc.iter_mut().zip(&b_f16[p * n..(p + 1) * n]) {
                    *sum += a_val * f64::from(bv);
                }
            }
            for (&g, &sum) in got[i * n..(i + 1) * n].iter().zip(&acc) {
                let tol = MATMUL_PARITY_ATOL + MATMUL_PARITY_RTOL * sum.abs();
                if !g.is_finite() || !sum.is_finite() {
                    return fail(if tol.is_finite() { tol } else { 0.0 });
                }
                let err = (f64::from(g) - sum).abs();
                passed &= err <= tol;
                if err > max_err {
                    max_err = err;
                    worst_tol = tol;
                }
            }
        }
        MatmulParityResult {
            passed,
            max_abs_err: max_err,
            worst_allowed_err: worst_tol,
        }
    });
    let (mut passed, mut max_err, mut worst_tol) = (true, 0.0f64, MATMUL_PARITY_ATOL);
    for p in partials {
        passed &= p.passed;
        if !p.max_abs_err.is_finite() {
            return p;
        }
        if p.max_abs_err > max_err {
            max_err = p.max_abs_err;
            worst_tol = p.worst_allowed_err;
        }
    }
    MatmulParityResult {
        passed,
        max_abs_err: max_err,
        worst_allowed_err: worst_tol,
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

/// Whether a calibration probe may time cooperative-matrix kernels: the device
/// must expose them and the first-use self-check must not have refused them.
fn probe_allows_coop(available: bool, refused: bool) -> bool {
    available && !refused
}

fn build_matrix_candidates(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    m: u32,
    n: u32,
) -> Vec<MatmulCandidate> {
    let mut out = Vec::new();
    let profile = ctx.profile();
    if probe_allows_coop(engine.coop_matmul_available(), engine.coop_refused()) {
        let mut tiles: Vec<CoopTile> = CoopTile::ALL
            .into_iter()
            .chain(CoopTile::PIPELINED)
            .chain(CoopTile::METAL_ONLY)
            .filter(|t| {
                (t.bm / t.wm) * (t.bn / t.wn) * 32 <= profile.max_workgroup_threads
                    && t.workgroup_bytes(false) <= profile.max_workgroup_storage_bytes
            })
            .collect();
        tiles.sort_by_key(|t| {
            (
                t.bm.saturating_sub(m),
                std::cmp::Reverse(t.bm * t.bn),
                std::cmp::Reverse(u32::from(t.prefetch)),
            )
        });
        tiles.truncate(6);
        let fill = u64::from(profile.fill_target_workgroups());
        for &tile in &tiles {
            out.push(MatmulCandidate::Coop {
                config: CoopConfig { tile, split: 1 },
                name: tile.name(),
            });
        }
        for &tile in tiles.iter().take(3) {
            if u64::from(n.div_ceil(tile.bn)) * u64::from(m.div_ceil(tile.bm)) < 2 * fill {
                for split in [2u32, 4] {
                    out.push(MatmulCandidate::Coop {
                        config: CoopConfig { tile, split },
                        name: tile.name(),
                    });
                }
            }
        }
    }
    out.push(MatmulCandidate::Path {
        path: MatmulPath::Auto,
        name: "auto_f16".into(),
        split: 1,
    });
    out.push(MatmulCandidate::Path {
        path: MatmulPath::Previous,
        name: "blocked_64x64".into(),
        split: 1,
    });
    if m <= 256 {
        for split in [1u32, 2] {
            out.push(MatmulCandidate::Path {
                path: MatmulPath::SmallM {
                    tile: None,
                    split: Some(split),
                },
                name: "small_m".into(),
                split,
            });
        }
    }
    out
}

fn check_cross_size_monotonicity<K: Eq + Clone>(
    ctx: &WgpuContext,
    iters: usize,
    rows: &[u32],
    keys_per_bucket: &[Vec<K>],
    times: &mut [Vec<f64>],
    spoilt: &mut [Vec<bool>],
    mut run: impl FnMut(usize, usize) -> Result<(), CalibrationError>,
) -> Result<(), CalibrationError> {
    let mut unique = Vec::new();
    for list in keys_per_bucket {
        for k in list {
            if !unique.contains(k) {
                unique.push(k.clone());
            }
        }
    }
    for key in &unique {
        let present: Vec<(usize, usize)> = keys_per_bucket
            .iter()
            .enumerate()
            .filter_map(|(bi, list)| list.iter().position(|k| k == key).map(|ci| (bi, ci)))
            .collect();
        if present.len() < 2 {
            continue;
        }
        let m_rows: Vec<u32> = present.iter().map(|&(bi, _)| rows[bi]).collect();
        let mut series: Vec<[f64; 1]> = present.iter().map(|&(bi, ci)| [times[bi][ci]]).collect();
        let (flags, _) = resolve_spoilt(&m_rows, &mut series, |s, l| {
            let pair = measure_interleaved_us(ctx, 2, iters, |idx| {
                let (bi, ci) = if idx == 0 { present[s] } else { present[l] };
                run(bi, ci)
            })?;
            Ok(([pair[0]], [pair[1]]))
        })?;
        for ((&(bi, ci), &[t]), &sp) in present.iter().zip(&series).zip(&flags) {
            times[bi][ci] = t;
            spoilt[bi][ci] = sp;
        }
    }
    Ok(())
}

/// Probe 2: times all usable matrix-core tiles and K-splits across
/// `[64, 256, 512, 1024]`, re-measures non-monotonic series, and verifies every
/// winner in a NaN-poisoned buffer against an exact `f64` host matmul.
///
/// # Errors
/// Returns [`CalibrationError`] if no candidate passes `f64` parity verification or GPU fails.
pub fn probe_matrix_cores(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    roofline: &MemoryRoofline,
) -> Result<MatrixCoresCalibration, CalibrationError> {
    struct MatBucket {
        m: u32,
        a_host: Vec<f32>,
        a: UnifiedTensor,
        out: UnifiedTensor,
        usable: Vec<MatmulCandidate>,
    }
    let software = ctx.profile().is_software();
    let (k, n): (u32, u32) = if software { (128, 128) } else { (1024, 1024) };
    let iters: usize = if software { 2 } else { 4 };
    let coop_available = probe_allows_coop(engine.coop_matmul_available(), engine.coop_refused());

    let mut b_host = selfcheck::values((k * n) as usize, 202);
    UnifiedTensor::round_through_f16(&mut b_host);
    let b_tensor = UnifiedTensor::from_f32_as_f16(ctx, &b_host, &[k as usize, n as usize]);

    let (mut buckets, mut keys, mut times, mut spoilt) = (
        Vec::with_capacity(4),
        Vec::with_capacity(4),
        Vec::with_capacity(4),
        Vec::with_capacity(4),
    );
    for (bi, &m) in MATRIX_CORE_ROW_BUCKETS.iter().enumerate() {
        let mut a_host = selfcheck::values((m * k) as usize, 100 + bi as u64);
        UnifiedTensor::round_through_f16(&mut a_host);
        let a = UnifiedTensor::new(ctx, &a_host, &[m as usize, k as usize]);
        let out = UnifiedTensor::empty(ctx, &[m as usize, n as usize]);
        let usable: Vec<_> = build_matrix_candidates(ctx, engine, m, n)
            .into_iter()
            .filter(|c| c.dispatch(ctx, engine, &a, &b_tensor, &out).is_ok())
            .collect();
        ctx.try_synchronize()?;
        if usable.is_empty() {
            return Err(CalibrationError::Kernel(format!(
                "no matmul candidate ran at M={m}"
            )));
        }
        times.push(measure_interleaved_us(ctx, usable.len(), iters, |idx| {
            usable[idx]
                .dispatch(ctx, engine, &a, &b_tensor, &out)
                .map_err(CalibrationError::Kernel)
        })?);
        keys.push(
            usable
                .iter()
                .map(|c| (c.name().to_owned(), c.split()))
                .collect(),
        );
        spoilt.push(vec![false; usable.len()]);
        buckets.push(MatBucket {
            m,
            a_host,
            a,
            out,
            usable,
        });
    }

    check_cross_size_monotonicity(
        ctx,
        iters,
        &MATRIX_CORE_ROW_BUCKETS,
        &keys,
        &mut times,
        &mut spoilt,
        |bi, ci| {
            buckets[bi].usable[ci]
                .dispatch(ctx, engine, &buckets[bi].a, &b_tensor, &buckets[bi].out)
                .map_err(CalibrationError::Kernel)
        },
    )?;

    let mut recs = Vec::with_capacity(4);
    for (bi, st) in buckets.into_iter().enumerate() {
        let mut order: Vec<_> = times[bi]
            .iter()
            .copied()
            .zip(spoilt[bi].iter().copied())
            .enumerate()
            .collect();
        order.sort_by(|a, b| a.1 .1.cmp(&b.1 .1).then_with(|| a.1 .0.total_cmp(&b.1 .0)));
        let mut admitted = None;
        for (idx, (time_us, sp)) in &order {
            let cand = &st.usable[*idx];
            let out = poisoned_output(ctx, st.m, n)?;
            if cand.dispatch(ctx, engine, &st.a, &b_tensor, &out).is_err() {
                continue;
            }
            let got = pollster::block_on(out.to_vec(ctx))?;
            let parity = verify_matmul_f64(
                &got,
                &st.a_host,
                &b_host,
                (st.m as usize, k as usize, n as usize),
            );
            if parity.passed {
                admitted = Some(RawMatrix {
                    m_bucket: st.m,
                    k,
                    n,
                    winning_kernel: cand.name().to_owned(),
                    winning_split: cand.split(),
                    time_us: *time_us,
                    candidates_timed: order.len(),
                    max_abs_err: parity.max_abs_err,
                    spoilt: *sp,
                });
                break;
            }
            log::warn!(
                "rejecting {} split {} at M={}: err {:.3e} > {:.3e}",
                cand.name(),
                cand.split(),
                st.m,
                parity.max_abs_err,
                parity.worst_allowed_err
            );
        }
        recs.push(admitted.ok_or_else(|| {
            CalibrationError::VerificationFailed(format!(
                "no matmul passed f64 parity at M={}",
                st.m
            ))
        })?);
    }
    Ok(finalize_matrix_cores(
        coop_available,
        roofline.vram_gbps,
        recs,
    ))
}

// ---------------------------------------------------------------------------
// Probe 3: Decode / skinny matvec (M = 1, 4, 16)
// ---------------------------------------------------------------------------

fn m1_f16_decode_specs(is_metal: bool, fixed_subgroup: bool) -> Vec<(&'static str, MatmulPath)> {
    let mut specs = Vec::with_capacity(5);
    if is_metal {
        specs.push((
            "wide_metal",
            MatmulPath::DecodeMatvecWide { cols: 64, rows: 4 },
        ));
    }
    specs.extend([
        ("wide", MatmulPath::DecodeMatvecWide { cols: 64, rows: 8 }),
        (
            "wide_32",
            MatmulPath::DecodeMatvecWide { cols: 32, rows: 8 },
        ),
        ("single", MatmulPath::DecodeMatvec { subgroup: false }),
    ]);
    if fixed_subgroup {
        specs.push((
            "single_subgroup",
            MatmulPath::DecodeMatvec { subgroup: true },
        ));
    }
    specs
}

fn select_preferred_m1_f16_mode(is_metal: bool, candidates: &[DecodeKernelTiming]) -> String {
    let best_of = |pred: &dyn Fn(&DecodeKernelTiming) -> bool| {
        candidates
            .iter()
            .filter(|c| c.dtype == "f16" && pred(c))
            .min_by(|a, b| {
                a.spoilt
                    .cmp(&b.spoilt)
                    .then_with(|| a.time_us.total_cmp(&b.time_us))
            })
    };
    let best_wide = if is_metal {
        best_of(&|c| c.mode == "wide_metal").or_else(|| best_of(&|c| c.mode.starts_with("wide")))
    } else {
        best_of(&|c| c.mode.starts_with("wide"))
    };
    let best_single = best_of(&|c| c.mode.starts_with("single"));
    match (best_wide, best_single) {
        (Some(w), Some(s)) if (w.spoilt, w.time_us) <= (s.spoilt, s.time_us) => "wide".into(),
        (Some(_), None) => "wide".into(),
        _ => "single".into(),
    }
}

fn finalize_decode_skinny(
    is_metal: bool,
    grouped: Vec<((u32, u32, u32), Vec<DecodeKernelTiming>)>,
) -> Result<DecodeSkinnyCalibration, CalibrationError> {
    let mut buckets = Vec::with_capacity(grouped.len());
    let mut preferred_m1_f16_mode = "wide".to_owned();
    let rank = |x: &&DecodeKernelTiming, y: &&DecodeKernelTiming| {
        x.spoilt
            .cmp(&y.spoilt)
            .then_with(|| x.time_us.total_cmp(&y.time_us))
    };
    for ((m, k, n), candidates) in grouped {
        let best = candidates
            .iter()
            .min_by(rank)
            .ok_or_else(|| CalibrationError::Kernel(format!("no decode candidate at M={m}")))?;
        let best_f16 = candidates
            .iter()
            .filter(|c| c.dtype == "f16")
            .min_by(rank)
            .ok_or_else(|| CalibrationError::Kernel(format!("no f16 decode candidate at M={m}")))?;
        if m == 1 {
            preferred_m1_f16_mode = select_preferred_m1_f16_mode(is_metal, &candidates);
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

/// Probe 3: times single-token and small-batch (`M = 1, 4, 16`) matvec kernels
/// (including Metal's 4-row tile) using rotated interleaved turns and NaN checks.
///
/// # Errors
/// Returns [`CalibrationError`] on GPU execution, verification, or quantization failure.
pub fn probe_decode_skinny(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<DecodeSkinnyCalibration, CalibrationError> {
    #[derive(Clone, Copy)]
    enum Kind {
        F16(MatmulPath),
        Q8,
        Q4,
    }
    struct DecCand {
        mode: &'static str,
        dtype: &'static str,
        kind: Kind,
        out: UnifiedTensor,
        bytes: f64,
    }

    let profile = ctx.profile();
    let software = profile.is_software();
    let (k, n): (u32, u32) = if software { (256, 512) } else { (2048, 4096) };
    let iters: usize = if software { 3 } else { 12 };
    let ms = [1u32, 4, 16];

    let w_host = selfcheck::values((k * n) as usize, 505);
    let w_f16 = UnifiedTensor::from_f32_as_f16(ctx, &w_host, &[k as usize, n as usize]);
    let w_q4 =
        UnifiedTensor::from_f32_as_q4(ctx, &w_host, &[k as usize, n as usize], Q4Group::DEFAULT)
            .map_err(|e| CalibrationError::Kernel(format!("q4 weight failed: {e}")))?;
    let w_q8 = engine
        .q8_available(ctx)
        .then(|| {
            UnifiedTensor::from_f32_as_q8(ctx, &w_host, &[k as usize, n as usize])
                .map_err(|e| CalibrationError::Kernel(format!("q8 weight failed: {e}")))
        })
        .transpose()?;

    let dispatch = |kind: Kind, a: &UnifiedTensor, out: &UnifiedTensor| match kind {
        Kind::F16(path) => engine
            .matmul_with_path(ctx, false, a, &w_f16, out, path)
            .map(|_| ())
            .map_err(CalibrationError::Kernel),
        Kind::Q8 => {
            engine.matmul_q8b(
                ctx,
                a,
                w_q8.as_ref()
                    .ok_or_else(|| CalibrationError::Kernel("q8 unavailable".into()))?,
                out,
            );
            Ok(())
        }
        Kind::Q4 => {
            engine.matmul_q4b(ctx, a, &w_q4, out);
            Ok(())
        }
    };

    let (mut a_tensors, mut cands_all, mut keys, mut times, mut spoilt) = (
        Vec::with_capacity(3),
        Vec::with_capacity(3),
        Vec::with_capacity(3),
        Vec::with_capacity(3),
        Vec::with_capacity(3),
    );
    for &m in &ms {
        let a = UnifiedTensor::new(
            ctx,
            &selfcheck::values((m * k) as usize, 600 + u64::from(m)),
            &[m as usize, k as usize],
        );
        let f16_specs: Vec<(&str, MatmulPath)> = match m {
            1 => m1_f16_decode_specs(profile.is_metal(), profile.fixed_subgroup_size.is_some()),
            4 => vec![
                (
                    "multirow",
                    MatmulPath::MultiRow {
                        cols: None,
                        rows: None,
                    },
                ),
                ("auto_f16", MatmulPath::Auto),
                ("previous_f16", MatmulPath::Previous),
            ],
            _ => vec![
                (
                    "small_m",
                    MatmulPath::SmallM {
                        tile: None,
                        split: None,
                    },
                ),
                ("auto_f16", MatmulPath::Auto),
                ("previous_f16", MatmulPath::Previous),
            ],
        };
        let mut specs: Vec<_> = f16_specs
            .into_iter()
            .map(|(mode, p)| (mode, "f16", Kind::F16(p), w_f16.size_in_bytes()))
            .collect();
        if let Some(q8) = &w_q8 {
            specs.push(("q8", "q8", Kind::Q8, q8.size_in_bytes()));
        }
        specs.push(("q4", "q4", Kind::Q4, w_q4.size_in_bytes()));

        let mut cands = Vec::with_capacity(specs.len());
        for (mode, dtype, kind, wb) in specs {
            let out = UnifiedTensor::empty(ctx, &[m as usize, n as usize]);
            if let Err(err) = dispatch(kind, &a, &out) {
                if matches!(kind, Kind::F16(_)) {
                    continue;
                }
                return Err(err);
            }
            let verify_out = poisoned_output(ctx, m, n)?;
            dispatch(kind, &a, &verify_out)?;
            let got = pollster::block_on(verify_out.to_vec(ctx))?;
            if got.len() != (m * n) as usize
                || got.iter().any(|v| !v.is_finite())
                || got.iter().all(|v| *v == 0.0)
            {
                return Err(CalibrationError::VerificationFailed(
                    "invalid decode output".into(),
                ));
            }
            let bytes = (u64::from(m * k) * 4 + wb + u64::from(m * n) * 4) as f64;
            cands.push(DecCand {
                mode,
                dtype,
                kind,
                out,
                bytes,
            });
        }
        ctx.try_synchronize()?;
        times.push(measure_interleaved_us(ctx, cands.len(), iters, |idx| {
            dispatch(cands[idx].kind, &a, &cands[idx].out)
        })?);
        keys.push(cands.iter().map(|c| c.mode).collect());
        spoilt.push(vec![false; cands.len()]);
        cands_all.push(cands);
        a_tensors.push(a);
    }

    check_cross_size_monotonicity(ctx, iters, &ms, &keys, &mut times, &mut spoilt, |bi, ci| {
        dispatch(
            cands_all[bi][ci].kind,
            &a_tensors[bi],
            &cands_all[bi][ci].out,
        )
    })?;

    let grouped = ms
        .into_iter()
        .enumerate()
        .map(|(bi, m)| {
            let list = cands_all[bi]
                .iter()
                .zip(&times[bi])
                .zip(&spoilt[bi])
                .map(|((c, &time_us), &sp)| DecodeKernelTiming {
                    mode: c.mode.to_owned(),
                    dtype: c.dtype.to_owned(),
                    time_us,
                    effective_gbps: c.bytes / (time_us * 1e-6 * 1e9),
                    spoilt: sp,
                })
                .collect();
            ((m, k, n), list)
        })
        .collect();
    finalize_decode_skinny(profile.is_metal(), grouped)
}

// ---------------------------------------------------------------------------
// Probe 4: Attention (Flash-Coop 32 vs 64 vs standard) and QKV / GateUp fusion
// ---------------------------------------------------------------------------

#[doc(hidden)]
pub fn finalize_attention_fusion_with_wrong(
    mut buckets: Vec<AttentionFusionBucket>,
    mut flash_coop_wrong_rows: Vec<u32>,
) -> AttentionFusionCalibration {
    flash_coop_wrong_rows.retain(|&r| r == 32 || r == 64);
    flash_coop_wrong_rows.sort_unstable();
    flash_coop_wrong_rows.dedup();
    let w32 = flash_coop_wrong_rows.contains(&32);
    let w64 = flash_coop_wrong_rows.contains(&64);
    let mut gate_up_fuse_max_width_by_rows = BTreeMap::new();
    let mut qkv_fuse_min_rows = None;
    let (mut votes_std, mut votes_coop, mut under_32, mut under_64, mut filled_32, mut filled_64) =
        (0, 0, 0, 0, 0, 0);

    for b in &mut buckets {
        if w32 {
            b.flash_coop_32_us = None;
        }
        if w64 {
            b.flash_coop_64_us = None;
        }
        b.gate_up_spoilt_widths.sort_unstable();
        b.gate_up_spoilt_widths.dedup();
        let mut best_us = b.flash_standard_us;
        let mut win_rows = 0u32;
        for (rows, opt_us) in [(32, b.flash_coop_32_us), (64, b.flash_coop_64_us)] {
            if let Some(us) = opt_us.filter(|&us| us < best_us) {
                best_us = us;
                win_rows = rows;
            }
        }
        b.winning_flash_rows = win_rows;
        let coop_timed = b.flash_coop_32_us.is_some() || b.flash_coop_64_us.is_some();
        if !b.flash_spoilt && coop_timed {
            let filled = u64::from(b.rows.div_ceil(64)) * u64::from(b.attn_heads.max(1))
                >= FLASH_FILL_GROUPS;
            match (win_rows, filled) {
                (0, _) => votes_std += 1,
                (32, false) => {
                    votes_coop += 1;
                    under_32 += 1;
                }
                (32, true) => {
                    votes_coop += 1;
                    filled_32 += 1;
                }
                (64, false) => {
                    votes_coop += 1;
                    under_64 += 1;
                }
                (64, true) => {
                    votes_coop += 1;
                    filled_64 += 1;
                }
                _ => {}
            }
        }
        b.qkv_fused_wins =
            !b.qkv_spoilt && compare_fusion(b.qkv_fused_us, b.qkv_separate_us) == Some(true);
        if b.qkv_fused_wins && qkv_fuse_min_rows.is_none() {
            qkv_fuse_min_rows = Some(b.rows);
        }
        let max_w = [
            Some(b.gate_up_narrow),
            Some(b.gate_up_wide),
            b.gate_up_xwide,
        ]
        .into_iter()
        .flatten()
        .filter(|&(w, f, s)| {
            !b.gate_up_spoilt_widths.contains(&w) && compare_fusion(f, s) == Some(true)
        })
        .map(|(w, _, _)| w)
        .next_back()
        .unwrap_or(0);
        b.gate_up_max_fuse_width = max_w;
        if b.gate_up_spoilt_widths.is_empty() {
            gate_up_fuse_max_width_by_rows.insert(b.rows, max_w);
        }
    }
    let flash_coop_preferred = if w32 && w64 {
        Some(false)
    } else if votes_coop + votes_std == 0 {
        None
    } else {
        Some(votes_coop > votes_std)
    };
    let flash_rows = if flash_coop_preferred == Some(false) || (w32 && w64) {
        0
    } else if w32 {
        64
    } else if w64 {
        32
    } else if flash_coop_preferred != Some(true) {
        0
    } else if filled_32 > filled_64 {
        32
    } else if under_64 > under_32 && filled_64 >= filled_32 {
        64
    } else {
        0
    };
    AttentionFusionCalibration {
        qkv_fuse_min_rows,
        gate_up_fuse_max_width_by_rows,
        flash_rows,
        flash_coop_preferred,
        flash_coop_wrong_rows,
        buckets,
    }
}

#[cfg(test)]
pub(crate) fn finalize_attention_fusion_for_test(
    buckets: Vec<AttentionFusionBucket>,
) -> AttentionFusionCalibration {
    finalize_attention_fusion(buckets)
}

#[cfg(test)]
fn finalize_attention_fusion(buckets: Vec<AttentionFusionBucket>) -> AttentionFusionCalibration {
    finalize_attention_fusion_with_wrong(buckets, Vec::new())
}

struct GateUpWork {
    bufs: [UnifiedTensor; 5], // g_out, u_out, act_out, dg, du
    d_act: UnifiedTensor,
    dx_sep: UnifiedTensor,
    dx_fused: UnifiedTensor,
    packed_dgu: Option<UnifiedTensor>,
}

impl GateUpWork {
    fn new(
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        rows: usize,
        hidden: usize,
        inter: usize,
    ) -> Self {
        let width = 2 * inter;
        let packs = engine.matmul_fused_takes_coop((rows, width, hidden), true)
            && ComputeEngine::pack_columns_fits(ctx, rows, width);
        Self {
            bufs: std::array::from_fn(|_| UnifiedTensor::empty(ctx, &[rows, inter])),
            d_act: non_zero_gpu_tensor(ctx, &[rows, inter], 850 + inter as u64, 0.25),
            dx_sep: UnifiedTensor::empty(ctx, &[rows, hidden]),
            dx_fused: UnifiedTensor::empty(ctx, &[rows, hidden]),
            packed_dgu: packs.then(|| UnifiedTensor::empty(ctx, &[rows, width])),
        }
    }

    fn run_sep(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        wg: &UnifiedTensor,
        wu: &UnifiedTensor,
    ) {
        let [g, u, act, dg, du] = &self.bufs;
        engine.matmul_f16b(ctx, x, wg, g);
        engine.matmul_f16b(ctx, x, wu, u);
        engine.silu_gate_fused(ctx, g, u, act);
        engine.silu_gate_backward(ctx, g, u, &self.d_act, dg, du);
        engine.matmul_bt_f16b(ctx, dg, wg, &self.dx_sep);
        engine.matmul_bt_into(ctx, du, wu, &self.dx_sep, Epilogue::ACCUMULATE);
    }

    fn run_fused(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        wgu: &UnifiedTensor,
    ) -> Result<(), CalibrationError> {
        let [g, u, act, dg, du] = &self.bufs;
        let outs = [g, u];
        engine
            .matmul_fused_into(
                ctx,
                &FusedSpec {
                    a: FusedA::Plain(x),
                    b: wgu,
                    transposed_b: false,
                    out: FusedOut::Split {
                        outs: &outs,
                        bias: None,
                        alpha: 1.0,
                    },
                },
            )
            .map_err(CalibrationError::Kernel)?;
        engine.silu_gate_fused(ctx, g, u, act);
        engine.silu_gate_backward(ctx, g, u, &self.d_act, dg, du);
        let srcs = [dg, du];
        if let Some(p) = &self.packed_dgu {
            engine
                .pack_columns(ctx, &srcs, p)
                .map_err(CalibrationError::Kernel)?;
        }
        engine
            .matmul_fused_into(
                ctx,
                &FusedSpec {
                    a: self
                        .packed_dgu
                        .as_ref()
                        .map_or(FusedA::Sources(&srcs), FusedA::Plain),
                    b: wgu,
                    transposed_b: true,
                    out: FusedOut::AlphaBeta {
                        out: &self.dx_fused,
                        epilogue: Epilogue::STORE,
                    },
                },
            )
            .map_err(CalibrationError::Kernel)
    }
}

fn time_fused_vs_sep_series(
    ctx: &WgpuContext,
    rows_list: &[u32],
    iters: usize,
    mut run_sep: impl FnMut(usize),
    mut run_fused: impl FnMut(usize) -> Result<(), CalibrationError>,
) -> Result<(Vec<[f64; 2]>, Vec<bool>), CalibrationError> {
    let mut pairs = Vec::with_capacity(rows_list.len());
    for bi in 0..rows_list.len() {
        run_sep(bi);
        run_fused(bi)?;
        ctx.try_synchronize()?;
        let m = measure_interleaved_us(ctx, 2, iters, |idx| {
            if idx == 0 {
                run_sep(bi);
                Ok(())
            } else {
                run_fused(bi)
            }
        })?;
        pairs.push([m[1], m[0]]);
    }
    let (spoilt, _) = resolve_spoilt(rows_list, &mut pairs, |s, l| {
        let m = measure_interleaved_us(ctx, 4, iters, |idx| match idx {
            0 => {
                run_sep(s);
                Ok(())
            }
            1 => run_fused(s),
            2 => {
                run_sep(l);
                Ok(())
            }
            _ => run_fused(l),
        })?;
        Ok(([m[1], m[0]], [m[3], m[2]]))
    })?;
    Ok((pairs, spoilt))
}

fn alloc_gate_up_weights(
    ctx: &WgpuContext,
    hidden: usize,
    inter: usize,
    seed: u64,
) -> (UnifiedTensor, UnifiedTensor, UnifiedTensor) {
    let f16 = |cols, s| {
        UnifiedTensor::from_f32_as_f16(ctx, &selfcheck::values(hidden * cols, s), &[hidden, cols])
    };
    (
        f16(inter, seed),
        f16(inter, seed + 1),
        f16(2 * inter, seed + 2),
    )
}

struct FlashCoopGuard<'a>(
    &'a ComputeEngine,
    bool,
    u32,
    Option<AttentionFusionCalibration>,
);
impl Drop for FlashCoopGuard<'_> {
    fn drop(&mut self) {
        self.0.set_calibrated_attention(self.3.as_ref());
        self.0.set_flash_rows(self.2);
        self.0.set_flash_coop(self.1);
    }
}

/// Probe 4: times Flash-Coop (`32` vs `64`) vs standard flash attention and
/// fused vs separate `QKV` and `GateUp` projections across `[256, 512, 1024]`.
///
/// # Errors
/// Returns [`CalibrationError`] on GPU execution or kernel dispatch failure.
pub fn probe_attention_and_fusion(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<AttentionFusionCalibration, CalibrationError> {
    let software = ctx.profile().is_software();
    let (attn_heads, iters, hidden, kv_dim) = if software {
        (1usize, 1usize, 128usize, 64usize)
    } else {
        (32, 4, 1024, 256)
    };
    let (gu_narrow, gu_wide, gu_xwide) = if software {
        (128usize, 256usize, 8192usize)
    } else {
        (1536, 4096, 8192)
    };
    let xw_need =
        (1024u64 * (2 * gu_xwide as u64) * 4).max((hidden as u64) * (2 * gu_xwide as u64) * 2);
    let run_xwide = !software
        && std::env::var_os("FERROTENSOR_CALIBRATE_XWIDE")
            .is_none_or(|v| v.to_string_lossy().trim() != "0")
        && ctx.profile().max_storage_binding_size >= xw_need * 2
        && ctx.profile().max_buffer_size >= xw_need * 4;

    let rows_list = &FUSION_ROW_BUCKETS;
    let _guard = FlashCoopGuard(
        engine,
        engine.flash_coop_active(),
        engine.flash_rows_override(),
        engine.calibrated_attention(),
    );
    engine.set_calibrated_attention(None);

    let mut flash_modes = vec![0u32];
    if probe_allows_coop(engine.flash_coop_available(), engine.coop_refused()) {
        flash_modes.push(32);
        if engine.flash_coop_fragment() == 16 {
            flash_modes.push(64);
        }
    }
    let flash_bufs: Vec<_> = rows_list
        .iter()
        .map(|&r| {
            let (sh, el) = (
                [1, r as usize, attn_heads, 64],
                r as usize * attn_heads * 64,
            );
            (
                UnifiedTensor::new(ctx, &selfcheck::values(el, 801), &sh),
                UnifiedTensor::new(ctx, &selfcheck::values(el, 802), &sh),
                UnifiedTensor::new(ctx, &selfcheck::values(el, 803), &sh),
                UnifiedTensor::empty(ctx, &sh),
            )
        })
        .collect();
    let run_flash = |bi: usize, mode: u32| {
        let (q, k, v, out) = &flash_bufs[bi];
        engine.set_flash_coop(mode != 0);
        if mode != 0 {
            engine.set_flash_rows(mode);
        }
        engine.flash_attention_v2(ctx, q, k, v, out, true, 0.0, 0, None);
    };

    // Verify each cooperative flash candidate against scalar flash on the
    // smallest bucket before timing, recording any candidate that ran and
    // produced wrong values as "found wrong" (distinct from "not measured").
    let mut flash_wrong_rows = Vec::new();
    if flash_modes.len() > 1 {
        run_flash(0, 0);
        let ref_out = pollster::block_on(flash_bufs[0].3.to_vec(ctx))?;
        let mut verified_modes = vec![0u32];
        for &m in flash_modes.iter().skip(1) {
            let before_runs = engine.flash_coop_runs().0;
            run_flash(0, m);
            let routed = engine.flash_coop_runs().0 > before_runs;
            let got = pollster::block_on(flash_bufs[0].3.to_vec(ctx))?;
            match check_flash_coop_output(routed, &got, &ref_out) {
                (FlashCoopCheck::Verified, _) => verified_modes.push(m),
                (FlashCoopCheck::FoundWrong, err) => {
                    flash_wrong_rows.push(m);
                    log::warn!(
                        "calibration Probe 4 found flash_coop {m}-row kernel wrong (err={err})"
                    );
                }
                (FlashCoopCheck::NotMeasured, _) => {
                    log::warn!(
                        "calibration Probe 4 skipped flash_coop {m}-row kernel (routed=false)"
                    );
                }
            }
        }
        flash_modes = verified_modes;
    }

    let mut flash_times = vec![vec![[0.0f64]; rows_list.len()]; flash_modes.len()];
    for bi in 0..rows_list.len() {
        for &m in &flash_modes {
            run_flash(bi, m);
        }
        ctx.try_synchronize()?;
        let meds = measure_interleaved_us(ctx, flash_modes.len(), iters, |idx| {
            run_flash(bi, flash_modes[idx]);
            Ok(())
        })?;
        for (series, &us) in flash_times.iter_mut().zip(&meds) {
            series[bi] = [us];
        }
    }
    let mut flash_spoilt = vec![false; rows_list.len()];
    for (&mode, series) in flash_modes.iter().zip(&mut flash_times) {
        let (sp, _) = resolve_spoilt(rows_list, series, |s, l| {
            let pair = measure_interleaved_us(ctx, 2, iters, |idx| {
                run_flash(if idx == 0 { s } else { l }, mode);
                Ok(())
            })?;
            Ok(([pair[0]], [pair[1]]))
        })?;
        for (d, flag) in flash_spoilt.iter_mut().zip(sp) {
            *d |= flag;
        }
    }
    drop(flash_bufs);

    let xs: Vec<_> = rows_list
        .iter()
        .map(|&r| {
            UnifiedTensor::new(
                ctx,
                &selfcheck::values(r as usize * hidden, 810 + u64::from(r)),
                &[r as usize, hidden],
            )
        })
        .collect();

    let f16_w = |cols, s| {
        UnifiedTensor::from_f32_as_f16(ctx, &selfcheck::values(hidden * cols, s), &[hidden, cols])
    };
    let (w_q, w_k, w_v, w_qkv) = (
        f16_w(hidden, 701),
        f16_w(kv_dim, 702),
        f16_w(kv_dim, 703),
        f16_w(hidden + 2 * kv_dim, 704),
    );
    let qkv_outs: Vec<_> = rows_list
        .iter()
        .map(|&r| {
            (
                UnifiedTensor::empty(ctx, &[r as usize, hidden]),
                UnifiedTensor::empty(ctx, &[r as usize, kv_dim]),
                UnifiedTensor::empty(ctx, &[r as usize, kv_dim]),
            )
        })
        .collect();
    let (qkv_pairs, qkv_spoilt) = time_fused_vs_sep_series(
        ctx,
        rows_list,
        iters,
        |bi| {
            let (qo, ko, vo) = &qkv_outs[bi];
            engine.matmul_f16b(ctx, &xs[bi], &w_q, qo);
            engine.matmul_f16b(ctx, &xs[bi], &w_k, ko);
            engine.matmul_f16b(ctx, &xs[bi], &w_v, vo);
        },
        |bi| {
            let (qo, ko, vo) = &qkv_outs[bi];
            let outs = [qo, ko, vo];
            engine
                .matmul_fused_into(
                    ctx,
                    &FusedSpec {
                        a: FusedA::Plain(&xs[bi]),
                        b: &w_qkv,
                        transposed_b: false,
                        out: FusedOut::Split {
                            outs: &outs,
                            bias: None,
                            alpha: 1.0,
                        },
                    },
                )
                .map_err(CalibrationError::Kernel)
        },
    )?;
    drop((qkv_outs, w_q, w_k, w_v, w_qkv));

    let measure_gu =
        |inter: usize, (wg, wu, wgu): &(UnifiedTensor, UnifiedTensor, UnifiedTensor)| {
            let works: Vec<_> = rows_list
                .iter()
                .map(|&r| GateUpWork::new(ctx, engine, r as usize, hidden, inter))
                .collect();
            let (pairs, sp) = time_fused_vs_sep_series(
                ctx,
                rows_list,
                iters,
                |bi| works[bi].run_sep(ctx, engine, &xs[bi], wg, wu),
                |bi| works[bi].run_fused(ctx, engine, &xs[bi], wgu),
            )?;
            Ok::<_, CalibrationError>((
                pairs
                    .into_iter()
                    .map(|[f, s]| ((2 * inter) as u32, f, s))
                    .collect::<Vec<_>>(),
                sp,
            ))
        };

    let (narrow_res, narrow_sp) = measure_gu(
        gu_narrow,
        &alloc_gate_up_weights(ctx, hidden, gu_narrow, 711),
    )?;
    let (wide_res, wide_sp) =
        measure_gu(gu_wide, &alloc_gate_up_weights(ctx, hidden, gu_wide, 721))?;
    let mode_us = |mode: u32, bi: usize| {
        flash_modes
            .iter()
            .position(|&m| m == mode)
            .map(|mi| flash_times[mi][bi][0])
    };

    let mut buckets: Vec<_> = (0..rows_list.len())
        .map(|bi| {
            let mut sp = Vec::new();
            if narrow_sp[bi] {
                sp.push(narrow_res[bi].0);
            }
            if wide_sp[bi] {
                sp.push(wide_res[bi].0);
            }
            AttentionFusionBucket {
                rows: rows_list[bi],
                attn_heads: attn_heads as u32,
                flash_standard_us: flash_times[0][bi][0],
                flash_coop_32_us: mode_us(32, bi),
                flash_coop_64_us: mode_us(64, bi),
                winning_flash_rows: 0,
                qkv_fused_us: qkv_pairs[bi][0],
                qkv_separate_us: qkv_pairs[bi][1],
                qkv_fused_wins: false,
                gate_up_narrow: narrow_res[bi],
                gate_up_wide: wide_res[bi],
                gate_up_xwide: None,
                gate_up_max_fuse_width: 0,
                flash_spoilt: flash_spoilt[bi],
                qkv_spoilt: qkv_spoilt[bi],
                gate_up_spoilt_widths: sp,
            }
        })
        .collect();

    if run_xwide {
        if let Ok(weights) = ctx.catch_errors(|| alloc_gate_up_weights(ctx, hidden, gu_xwide, 731))
        {
            if let Ok((xw_res, xw_sp)) = measure_gu(gu_xwide, &weights) {
                for ((b, res), sp) in buckets.iter_mut().zip(xw_res).zip(xw_sp) {
                    b.gate_up_xwide = Some(res);
                    if sp {
                        b.gate_up_spoilt_widths.push(res.0);
                    }
                }
            }
        }
    }
    Ok(finalize_attention_fusion_with_wrong(
        buckets,
        flash_wrong_rows,
    ))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn sample_calibration(key: &CalibrationKey) -> HardwareCalibration {
        let matrix_recs = MATRIX_CORE_ROW_BUCKETS
            .into_iter()
            .map(|m_bucket| RawMatrix {
                m_bucket,
                k: 1024,
                n: 1024,
                winning_kernel: "64x64/w32x32/k32/db/pf".into(),
                winning_split: 1,
                time_us: 12.5,
                candidates_timed: 5,
                max_abs_err: 2.5e-5,
                spoilt: false,
            })
            .collect();
        let decode_groups = [1u32, 4, 16]
            .into_iter()
            .map(|m| {
                (
                    (m, 2048, 4096),
                    vec![DecodeKernelTiming {
                        mode: "wide".into(),
                        dtype: "f16".into(),
                        time_us: 32.3,
                        effective_gbps: 520.0,
                        spoilt: false,
                    }],
                )
            })
            .collect();
        let fusion_buckets = [(256u32, 8192u32), (512, 8192), (1024, 3072)]
            .into_iter()
            .map(|(rows, max_w)| AttentionFusionBucket {
                rows,
                attn_heads: 32,
                flash_standard_us: 120.5,
                flash_coop_32_us: Some(45.25),
                flash_coop_64_us: Some(51.75),
                winning_flash_rows: 0,
                qkv_fused_us: 80.125,
                qkv_separate_us: 95.5,
                qkv_fused_wins: false,
                gate_up_narrow: (3072, 110.0, 125.0),
                gate_up_wide: (8192, 260.0, if max_w >= 8192 { 275.0 } else { 250.0 }),
                gate_up_xwide: Some((16384, 590.0, 540.0)),
                gate_up_max_fuse_width: 0,
                flash_spoilt: false,
                qkv_spoilt: false,
                gate_up_spoilt_widths: Vec::new(),
            })
            .collect();
        let roofline = MemoryRoofline {
            vram_gbps: 600.123456789,
            l2_gbps: 1800.5,
            reduction_gbps: 450.25,
            reduction_gelem_per_s: 112.5625,
            subgroup_size: Some(32),
            large_buffer_bytes: 64 << 20,
            l2_buffer_bytes: 1 << 20,
        };
        HardwareCalibration {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            ferrotensor_version: env!("CARGO_PKG_VERSION").into(),
            adapter_name: key.adapter_name.clone(),
            vendor_id: key.vendor_id,
            device_id: key.device_id,
            driver: key.driver.clone(),
            backend: key.backend.clone(),
            matrix_cores: finalize_matrix_cores(true, roofline.vram_gbps, matrix_recs),
            memory_roofline: roofline,
            decode_skinny: finalize_decode_skinny(key.backend == "Metal", decode_groups)
                .expect("decode"),
            attention_fusion: finalize_attention_fusion(fusion_buckets),
            calibration_seconds: 3.4,
        }
    }

    #[test]
    fn calibrate_mode_and_cache_path_rules() {
        assert_eq!(CalibrateMode::from_env_value(None), CalibrateMode::Auto);
        assert_eq!(
            CalibrateMode::from_env_value(Some(" OFF ")),
            CalibrateMode::Off
        );
        assert_eq!(CalibrateMode::from_env_value(Some("1")), CalibrateMode::On);
        let env = |pairs: &'static [(&str, &str)]| {
            move |name: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| (*v).to_owned())
            }
        };
        assert_eq!(
            resolve_cache_path(
                &env(&[(CALIBRATE_CACHE_ENV, "/tmp/c.txt")]),
                Platform::Other
            ),
            Some(PathBuf::from("/tmp/c.txt"))
        );
        assert_eq!(
            resolve_cache_path(
                &env(&[("FERROTENSOR_AUTOTUNE_CACHE", "/var/ft/autotune.txt")]),
                Platform::Other
            ),
            Some(PathBuf::from("/var/ft/calibrate.txt"))
        );
        assert_eq!(
            resolve_cache_path(&env(&[("HOME", "/h")]), Platform::MacOs),
            Some(PathBuf::from("/h/Library/Caches/ferrotensor/calibrate.txt"))
        );
        assert_eq!(resolve_cache_path(&env(&[]), Platform::Other), None);
    }

    #[test]
    fn calibration_cache_round_trips_and_rejects_mismatched_or_corrupt_entries() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-cal-cache-{}", std::process::id()));
        let path = dir.join("calibrate.txt");
        let key = CalibrationKey {
            adapter_name: "NVIDIA RTX PRO 6000".into(),
            vendor_id: 0x10de,
            device_id: 0x2bb1,
            driver: "NVIDIA 570.124".into(),
            backend: "Vulkan".into(),
        };
        let cal = sample_calibration(&key);
        save_calibration_cache(&path, &cal).expect("save");
        assert_eq!(load_calibration_cache(&path, &key), Some(cal.clone()));
        assert_eq!(
            load_calibration_cache(
                &path,
                &CalibrationKey {
                    driver: "NVIDIA 575".into(),
                    ..key.clone()
                }
            ),
            None
        );
        let mut bad_schema = cal.clone();
        bad_schema.schema_version = CALIBRATION_SCHEMA_VERSION + 1;
        save_calibration_cache(&path, &bad_schema).expect("save bad schema");
        assert_eq!(load_calibration_cache(&path, &key), None);
        let mut nan_cal = cal.clone();
        nan_cal.memory_roofline.vram_gbps = f64::NAN;
        assert!(save_calibration_cache(&path, &nan_cal).is_err());
        let valid = render_calibration_cache(&cal);
        assert!(parse_calibration_cache(&path, valid.strip_suffix("end\n").expect("end")).is_err());
        assert!(parse_calibration_cache(&path, &valid.replace("us=12.5", "us=-1.0")).is_err());
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn fusion_recommendations_apply_three_percent_deadband_and_handle_ties() {
        let key = CalibrationKey {
            adapter_name: "GPU".into(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv 1".into(),
            backend: "Vulkan".into(),
        };
        let mut cal = sample_calibration(&key);
        cal.attention_fusion.buckets[0].qkv_fused_us = 100.0;
        cal.attention_fusion.buckets[0].qkv_separate_us = 101.0;
        cal.attention_fusion.buckets[0].gate_up_narrow = (3072, 100.0, 101.0);
        cal.attention_fusion.buckets[0].gate_up_wide = (8192, 200.0, 202.0);
        cal.attention_fusion.buckets[1].qkv_fused_us = 110.0;
        cal.attention_fusion.buckets[1].qkv_separate_us = 100.0;
        cal.attention_fusion.buckets[1].gate_up_narrow = (3072, 120.0, 110.0);
        cal.attention_fusion.buckets[1].gate_up_wide = (8192, 200.0, 220.0);
        cal.attention_fusion = finalize_attention_fusion(cal.attention_fusion.buckets);
        assert_eq!(cal.recommends_fuse_qkv(256), None);
        assert_eq!(cal.recommends_fuse_gate_up(256, 3072), None);
        assert_eq!(cal.recommends_fuse_gate_up(256, 5120), None);
        assert_eq!(cal.recommends_fuse_qkv(512), Some(false));
        assert_eq!(cal.recommends_fuse_gate_up(512, 3072), Some(false));
        assert_eq!(cal.recommends_fuse_gate_up(512, 8192), Some(true));
        assert_eq!(cal.recommends_fuse_gate_up(512, 5120), None);
    }

    #[test]
    fn interleaved_medians_and_spoilt_recovery_survive_slow_spells() {
        for true_us in [&[100.0, 80.0][..], &[100.0, 80.0, 120.0][..]] {
            let total = true_us.len() * INTERLEAVED_ROUNDS;
            for start in 0..=(total - 5) {
                let mut call = 0usize;
                let med = select_interleaved_medians(true_us.len(), INTERLEAVED_ROUNDS, |idx| {
                    let slow = (start..start + 5).contains(&call);
                    call += 1;
                    Ok(if slow {
                        true_us[idx] * 10.0
                    } else {
                        true_us[idx]
                    })
                })
                .expect("medians");
                assert_eq!(med, true_us);
            }
        }
        let rows = [256u32, 512, 1024];
        let mut pairs = vec![[500.0, 520.0], [6_467.9, 4_255.7], [1_155.5, 1_101.9]];
        assert_eq!(
            detect_spoilt_buckets(&[(256, pairs[0][0]), (512, pairs[1][0]), (1024, pairs[2][0])]),
            vec![512]
        );
        assert_eq!(
            resolve_spoilt(&rows, &mut pairs, |_, _| Ok((
                [700.0, 760.0],
                [1_150.0, 1_100.0]
            )))
            .expect("ok"),
            (vec![false, false, false], 1)
        );
        let mut bad = vec![[500.0, 520.0], [6_467.9, 4_255.7], [1_155.5, 1_101.9]];
        assert_eq!(
            resolve_spoilt(&rows, &mut bad, |_, _| Ok((
                [5_900.0, 3_900.0],
                [1_150.0, 1_100.0]
            )))
            .expect("bad")
            .0,
            vec![false, true, false]
        );
    }

    #[test]
    fn f64_matmul_parity_gate_accepts_accurate_and_rejects_corrupt_results() {
        let (m, k, n) = (8, 16, 6);
        let (mut a, mut b) = (selfcheck::values(m * k, 11), selfcheck::values(k * n, 22));
        UnifiedTensor::round_through_f16(&mut a);
        UnifiedTensor::round_through_f16(&mut b);
        let exact: Vec<f32> = (0..m)
            .flat_map(|i| {
                let (a, b) = (&a, &b);
                (0..n).map(move |j| {
                    (0..k)
                        .map(|p| f64::from(a[i * k + p]) * f64::from(b[p * n + j]))
                        .sum::<f64>() as f32
                })
            })
            .collect();
        assert!(verify_matmul_f64(&exact, &a, &b, (m, k, n)).passed);
        let mut bad = exact.clone();
        bad[3] += 0.05;
        assert!(!verify_matmul_f64(&bad, &a, &b, (m, k, n)).passed);
        assert!(!verify_matmul_f64(&[0.0], &[f32::NAN], &[1.0], (1, 1, 1)).passed);
        assert!(!verify_matmul_f64(&[], &[], &[], (usize::MAX, 0, 2)).passed);
    }

    #[test]
    fn underfilled_32_winner_keeps_per_call_rule_for_large_grids() {
        let mk = |rows, attn_heads, std_us, c32, c64| AttentionFusionBucket {
            rows,
            attn_heads,
            flash_standard_us: std_us,
            flash_coop_32_us: Some(c32),
            flash_coop_64_us: Some(c64),
            winning_flash_rows: 0,
            qkv_fused_us: 80.0,
            qkv_separate_us: 95.0,
            qkv_fused_wins: false,
            gate_up_narrow: (3072, 100.0, 120.0),
            gate_up_wide: (8192, 200.0, 220.0),
            gate_up_xwide: None,
            gate_up_max_fuse_width: 0,
            flash_spoilt: false,
            qkv_spoilt: false,
            gate_up_spoilt_widths: Vec::new(),
        };
        let af_under = finalize_attention_fusion(
            [256, 512, 1024]
                .into_iter()
                .map(|r| mk(r, 8, 120.0, 40.0, 50.0))
                .collect(),
        );
        assert!((af_under.flash_coop_preferred, af_under.flash_rows) == (Some(true), 0));
        let af_split = finalize_attention_fusion(vec![
            mk(256, 32, 120.0, 40.0, 50.0),
            mk(512, 32, 240.0, 95.0, 80.0),
            mk(1024, 32, 480.0, 190.0, 160.0),
        ]);
        assert!((af_split.flash_coop_preferred, af_split.flash_rows) == (Some(true), 0));
        assert_eq!(af_split.recommended_flash_rows(1, 32, 256, 256), Some(32));
        assert_eq!(af_split.recommended_flash_rows(1, 32, 512, 512), Some(64));
        assert_eq!(af_split.recommended_flash_rows(1, 9, 256, 256), None);
        assert_eq!(af_split.recommended_flash_rows(8, 32, 1024, 1024), None);
        assert_eq!(af_split.recommended_flash_rows(1, 32, 256, 512), None);
        let af_32 = finalize_attention_fusion(
            [256, 512, 1024]
                .into_iter()
                .map(|r| mk(r, 32, 120.0, 40.0, 50.0))
                .collect(),
        );
        assert!((af_32.flash_coop_preferred, af_32.flash_rows) == (Some(true), 32));
        let af_std = finalize_attention_fusion(
            [256, 512, 1024]
                .into_iter()
                .map(|r| mk(r, 32, 30.0, 40.0, 50.0))
                .collect(),
        );
        assert!((af_std.flash_coop_preferred, af_std.flash_rows) == (Some(false), 0));
        assert_eq!(af_std.recommended_flash_rows(1, 32, 256, 256), None);

        // Not available (neither 32 nor 64 timed) stays None, distinct from Some(false).
        let mut na_buckets: Vec<_> = [256, 512, 1024]
            .into_iter()
            .map(|r| mk(r, 32, 120.0, 40.0, 50.0))
            .collect();
        for b in &mut na_buckets {
            b.flash_coop_32_us = None;
            b.flash_coop_64_us = None;
        }
        let af_na = finalize_attention_fusion(na_buckets);
        assert!((af_na.flash_coop_preferred, af_na.flash_rows) == (None, 0));
        assert!(!probe_allows_coop(true, true));
        assert!(probe_allows_coop(true, false));
        assert!(!probe_allows_coop(false, false));
    }

    #[test]
    fn found_wrong_flash_coop_sizes_persist_through_cache_and_stay_distinct_from_not_measured() {
        let ref_out = [1.0f32, -0.5, 0.25, 0.75];
        let wrong_out = [1.0f32, 5.0, 0.25, 0.75];
        assert_eq!(
            check_flash_coop_output(true, &ref_out, &ref_out).0,
            FlashCoopCheck::Verified
        );
        assert_eq!(
            check_flash_coop_output(true, &wrong_out, &ref_out).0,
            FlashCoopCheck::FoundWrong
        );
        assert_eq!(
            check_flash_coop_output(false, &wrong_out, &ref_out).0,
            FlashCoopCheck::NotMeasured
        );

        let key = CalibrationKey {
            adapter_name: "Test GPU".into(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv 1.0".into(),
            backend: "Vulkan".into(),
        };
        let mk_bucket = |rows, c32, c64| AttentionFusionBucket {
            rows,
            attn_heads: 32,
            flash_standard_us: 120.0,
            flash_coop_32_us: c32,
            flash_coop_64_us: c64,
            winning_flash_rows: 0,
            qkv_fused_us: 80.0,
            qkv_separate_us: 95.0,
            qkv_fused_wins: false,
            gate_up_narrow: (3072, 100.0, 120.0),
            gate_up_wide: (8192, 200.0, 220.0),
            gate_up_xwide: None,
            gate_up_max_fuse_width: 0,
            flash_spoilt: false,
            qkv_spoilt: false,
            gate_up_spoilt_widths: Vec::new(),
        };
        let roundtrip = |wrong: Vec<u32>, c32: Option<f64>, c64: Option<f64>, tag: &str| {
            let mut cal = sample_calibration(&key);
            cal.attention_fusion = finalize_attention_fusion_with_wrong(
                [256, 512, 1024]
                    .into_iter()
                    .map(|r| mk_bucket(r, c32, c64))
                    .collect(),
                wrong,
            );
            let path = std::env::temp_dir().join(format!(
                "ferrotensor-cal-wrong-{tag}-{}.txt",
                std::process::id()
            ));
            save_calibration_cache(&path, &cal).expect("save calibration");
            let loaded = load_calibration_cache(&path, &key).expect("reload calibration");
            let _ = std::fs::remove_file(&path);
            loaded
        };

        // Only 32 wrong, 64 valid and fastest: never 32 on any shape.
        let cal_w32 = roundtrip(vec![32], None, Some(50.0), "w32");
        assert_eq!(cal_w32.attention_fusion.flash_coop_wrong_rows, vec![32]);
        assert_eq!(cal_w32.attention_fusion.flash_coop_preferred, Some(true));
        assert_eq!(cal_w32.recommended_flash_rows(1, 4, 64, 64), Some(64));
        assert_eq!(cal_w32.recommended_flash_rows(8, 32, 1024, 1024), Some(64));
        assert_eq!(cal_w32.recommended_flash_rows(1, 32, 256, 512), Some(64));
        assert!(cal_w32
            .attention_fusion
            .all_flash_coop_wrong_for_fragment(8));
        assert!(!cal_w32
            .attention_fusion
            .all_flash_coop_wrong_for_fragment(16));

        // Only 64 wrong, 32 valid and fastest: never 64 on any shape.
        let cal_w64 = roundtrip(vec![64], Some(45.0), None, "w64");
        assert_eq!(cal_w64.attention_fusion.flash_coop_wrong_rows, vec![64]);
        assert_eq!(cal_w64.attention_fusion.flash_coop_preferred, Some(true));
        assert_eq!(cal_w64.recommended_flash_rows(1, 4, 64, 64), Some(32));
        assert_eq!(cal_w64.recommended_flash_rows(8, 32, 1024, 1024), Some(32));
        assert_eq!(cal_w64.recommended_flash_rows(1, 32, 256, 512), Some(32));

        // Both 32 and 64 wrong: standard kernel (Some(false)), not "not measured" (None).
        let cal_both = roundtrip(vec![32, 64], None, None, "both");
        assert_eq!(
            cal_both.attention_fusion.flash_coop_wrong_rows,
            vec![32, 64]
        );
        assert_eq!(cal_both.attention_fusion.flash_coop_preferred, Some(false));
        assert_eq!(cal_both.attention_fusion.flash_rows, 0);
        assert_eq!(cal_both.recommended_flash_rows(1, 32, 256, 256), None);
        assert!(cal_both
            .attention_fusion
            .all_flash_coop_wrong_for_fragment(16));

        // Neither ran (routed = false without wrong values): stays "not measured".
        let cal_nm = roundtrip(Vec::new(), None, None, "nm");
        assert!(cal_nm.attention_fusion.flash_coop_wrong_rows.is_empty());
        assert_eq!(cal_nm.attention_fusion.flash_coop_preferred, None);
    }

    #[test]
    fn metal_probe_three_times_four_row_tile_and_selects_wide_from_it() {
        let specs = m1_f16_decode_specs(true, true);
        assert!(specs.iter().any(|(name, p)| *name == "wide_metal"
            && matches!(p, MatmulPath::DecodeMatvecWide { cols: 64, rows: 4 })));
        let mk = |mode: &str, us| DecodeKernelTiming {
            mode: mode.into(),
            dtype: "f16".into(),
            time_us: us,
            effective_gbps: 100.0,
            spoilt: false,
        };
        assert_eq!(
            select_preferred_m1_f16_mode(
                true,
                &[mk("wide_metal", 20.5), mk("wide", 31.0), mk("single", 26.0)]
            ),
            "wide"
        );
        assert_eq!(
            select_preferred_m1_f16_mode(
                true,
                &[mk("wide_metal", 28.0), mk("wide", 22.0), mk("single", 24.0)]
            ),
            "single"
        );
    }
}
