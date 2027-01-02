//! wgpu compute backend for Ferrotensor: GPU tensors and hand-written WGSL kernels.
//!
//! [`WgpuContext`] opens a GPU (Metal, Vulkan, DX12), [`UnifiedTensor`] holds
//! data on it and [`ComputeEngine`] compiles the kernels and dispatches them:
//! matmul (plain and transposed), element-wise ops, softmax, RMSNorm, RoPE,
//! fused flash attention (forward and backward, with GQA, masks, dropout,
//! KV-cache offsets and sliding windows), losses, optimisers and dequantisation.
//!
//! ```no_run
//! use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
//!
//! # fn main() -> Result<(), ferrotensor_backend::ReadbackError> {
//! let ctx = pollster::block_on(WgpuContext::new());
//! let engine = ComputeEngine::new(&ctx);
//! let a = UnifiedTensor::new(&ctx, &[1.0, 2.0, 3.0, 4.0], &[2, 2]);
//! let b = UnifiedTensor::new(&ctx, &[1.0, 0.0, 0.0, 1.0], &[2, 2]);
//! let c = UnifiedTensor::empty(&ctx, &[2, 2]);
//! engine.matmul(&ctx, &a, &b, &c);
//! assert_eq!(pollster::block_on(c.to_vec(&ctx))?, vec![1.0, 2.0, 3.0, 4.0]);
//! # Ok(())
//! # }
//! ```
//!
//! Kernels are checked against CPU references in `tests/gpu_kernels.rs`
//! (run with `cargo test -p ferrotensor-backend --test gpu_kernels -- --ignored
//! --test-threads=1`).

/// The `wgpu` version this crate is built on, re-exported for callers.
pub use wgpu; // Re-export wgpu for downstream crates

pub mod adapters;
mod allocator_view;
mod bind_cache;
pub mod calibrate;
mod clock_hold;
mod context;
pub mod device_profile;
mod engine;
mod kernel_timing;
pub mod machine;
pub mod memory;
#[cfg(target_vendor = "apple")]
mod metal;
#[cfg(not(target_vendor = "apple"))]
#[path = "metal_none.rs"]
mod metal;
#[doc(hidden)]
pub mod par;
mod pin;
/// Size-keyed reuse of GPU buffers.
pub mod pool;
mod profile;
pub mod q4;
pub mod q8;
mod shader_checks;
mod slot_memory;
mod staging;
mod tensor;

pub use allocator_view::{
    AllocatorBlock, AllocatorLabel, AllocatorView, LISTED_BLOCKS, LISTED_LABELS, MEMORY_HINT_ENV,
};
pub use calibrate::{
    calibrate_hardware, default_calibration_cache_path, detect_spoilt_buckets,
    load_calibration_cache, load_default_calibration_cache, probe_attention_and_fusion,
    probe_decode_skinny, probe_matrix_cores, probe_memory_roofline, save_calibration_cache,
    select_interleaved_medians, AttentionFusionBucket, AttentionFusionCalibration, CalibrateMode,
    CalibrateOptions, CalibrationError, CalibrationKey, CalibrationOutcome, DecodeBucketResult,
    DecodeKernelTiming, DecodeSkinnyCalibration, HardwareCalibration, MatmulBucketResult,
    MatmulParityResult, MatrixCoresCalibration, MemoryRoofline, CALIBRATE_CACHE_ENV, CALIBRATE_ENV,
    CALIBRATION_SCHEMA_VERSION, INTERLEAVED_ROUNDS,
};
pub use context::{
    gpu_stalled, record_gpu_stall, ContextError, ErrorWatch, GpuFault, HeldWork, WgpuContext,
    GPU_TIMEOUT_ENV, PASS_DISPATCHES_ENV, PENDING_OPS_ENV, UNIFORM_PARAMS_ENV,
    UPLOAD_RELEASE_BYTES,
};
pub use device_profile::{CoopGeometry, DeviceProfile};
pub use engine::with_fused_adamw;
pub use engine::{
    moe_route, moe_route_skipping, qwen4_index_rope, qwen4_rope_table, AdamParams,
    AttentionOptions, AutotuneReport, ComputeEngine, CoopOverflowScope, CopyRange, DeltaCore,
    DeltaDims, DeltaList, Epilogue, ExpGateError, ExpertEncoding, ExpertSlots, ExpertStore,
    FlatLayout, FusedA, FusedOut, FusedSpec, GateAct, HyperKeep, HyperMixOut, HyperPending,
    HyperWeights, LateExpert, LateInputs, LayerNormError, LinearAttnError, LoraGrad, LoraMirror,
    LoraProj, MoeBlock, MoeRouting, MuonKernels, MuonLimitError, PagedHeads, PagedRowSpan,
    PagedRows, PagedSpan, PendingRoutes, PlacedExperts, Q4LaneRows, QkvSplit, Qwen4AttnArgs,
    Qwen4AttnPath, Qwen4AttnShape, Qwen4IndexArgs, Qwen4IndexShape, Qwen4PageTable, ResidentArgs,
    ResidentPicks, ResidentTable, ResolveSlots, RopeFreqs, RopeTableError, RouteLog, RoutedBlock,
    RowBatch, RowBuffers, RowEntry, RowPicks, StateRows, StateSpan, TableChange, TopAsk, TopRow,
    AUTOTUNE_ENV, COOP_MIN_ROWS, DELTA_CORE_ROWS, FLAT_MAX_ELEMS, HYPER_MIX_ROWS, LATE_ENTRIES_MAX,
    LATE_PLACES_MAX, LORA_GROUP_MAX, LORA_GROUP_MAX_RANK, MASKED_CE_SKIP, MAX_ROUTED_EXPERTS, PAGE,
    QWEN4_MAX_HEAD_DIM, RESIDENT_TOP_K_MAX, SUM_SQUARES_CHUNK,
};
#[doc(hidden)]
pub use engine::{
    CoopConfig, CoopTile, MatmulPath, Q4FastConfig, Q4LaneConfig, SkinnyTile, SmallMLaunch,
    SmallMTile, FLASH_COOP_ENV, FLASH_ROWS_ENV,
};
pub use engine::{DraftConvArgs, MuseRows};
pub use engine::{LoopAct, LoopGrads, LoopSaved, LoopSpec, LoopWeights, SramLoopError};
pub use kernel_timing::{KernelTime, KernelTimes, KernelTiming, KernelTimingMode};
pub use machine::{machine_state, MachineState, PowerMode, PowerSource, Thermal};
pub use memory::{MemoryCategory, MemorySnapshot, MemoryTracker};
pub use pin::{PinHold, PinOptions, PinnedBytes, PIN_ENV};
pub use profile::GpuCounterSnapshot;
pub use shader_checks::{ShaderChecks, SHADER_CHECKS_ENV};
pub use slot_memory::SlotMemory;
pub use staging::MAX_UPLOADS_AHEAD;
pub use tensor::{
    DType, PendingReadback, PendingReadbacks, ReadbackError, StagingPool, StoredFloat,
    UnifiedTensor,
};
